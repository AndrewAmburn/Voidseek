"""Check that a usable Cα trace cannot hide missing backbone or side-chain atoms."""

from dataclasses import replace

import numpy as np

from partner_atlas import read_chains
from partner_atlas.report import make_report


def polymer(chain_id, *, omit=(), zero=()):
    """A small chain with one glycine, a terminal OXT and explicit sequence."""
    residues = ["ALA", "GLY"] + ["ALA"] * 10
    lines = [f"SEQRES   1 {chain_id}   12  " + " ".join(residues)]
    for i, name in enumerate(residues, 1):
        atoms = ["N", "CA", "C", "O"]
        if name != "GLY":
            atoms.append("CB")
        if i == len(residues):
            atoms.append("OXT")
        for j, atom in enumerate(atoms):
            if (i, atom) in omit:
                continue
            occ = 0.0 if (i, atom) in zero else 1.0
            lines.append(
                f"ATOM  {len(lines):5} {(' ' + atom):4} {name} {chain_id}{i:4d}    "
                f"{i * 3.8 + j:8.3f}{float(j == 4):8.3f}{float(j == 1):8.3f}"
                f"{occ:6.2f}{20.0:6.2f}          {atom[0]:>2}  "
            )
    return lines


def test_chain_warnings_follow_visible_atoms_and_reach_the_report(tmp_path):
    a = polymer("A")
    b = polymer("B", omit={(12, "O"), (3, "CB")}, zero={(8, "CB")})
    path = tmp_path / "chains.pdb"
    path.write_text("\n".join([a[0], b[0], *a[1:], "TER", *b[1:], "TER", "END", ""]))
    first, second = read_chains(path)
    assert first.input_warnings == []
    assert first.residues == second.residues
    np.testing.assert_array_equal(first.ca, second.ca)
    notes = second.input_warnings
    assert len(notes) == 2
    assert any("Backbone O is missing at 1 of 12" in note for note in notes)
    assert any("Cβ is missing at 2 of 11" in note for note in notes)
    assert make_report(path.name, second, [])["warnings"] == notes


def test_unknown_and_glycine_do_not_trigger_cb_warning(tmp_path):
    path = tmp_path / "missing.pdb"
    path.write_text("\n".join([*polymer("A", omit={(1, "CB")}), "TER", "END", ""]))
    (chain,) = read_chains(path)
    assert len(chain.input_warnings) == 1
    unknown = replace(chain, residues="X" + chain.residues[1:])
    assert unknown.input_warnings == []


def test_ca_trace_has_only_one_geometry_warning(tmp_path):
    path = tmp_path / "trace.pdb"
    lines = [
        f"ATOM  {i:5}  CA  ALA A{i:4}    {3.8 * i:8.3f}   0.000   0.000  1.00 20.00           C"
        for i in range(1, 31)
    ]
    path.write_text("\n".join([*lines, "TER", "END", ""]))
    (chain,) = read_chains(path)
    notes = chain.input_warnings
    assert any("Only Cα atoms" in note for note in notes)
    assert all("Backbone O" not in note and "Cβ" not in note for note in notes)
