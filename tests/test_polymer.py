"""Retain modified residues in an mmCIF polymer without including free ligands."""

import gemmi
import numpy as np
import pytest

from partner_atlas import read_chains


@pytest.fixture
def modified_chain(tmp_path):
    doc = gemmi.cif.Document()
    block = doc.add_new_block("modified")
    entity = block.init_loop("_entity.", ["id", "type"])
    entity.add_row(["1", "polymer"])
    entity.add_row(["2", "non-polymer"])
    asym = block.init_loop("_struct_asym.", ["id", "entity_id"])
    asym.add_row(["P", "1"])
    asym.add_row(["L", "2"])
    block.set_pair("_entity_poly.entity_id", "1")
    block.set_pair("_entity_poly.type", "'polypeptide(L)'")
    seq = block.init_loop("_entity_poly_seq.", ["entity_id", "num", "mon_id", "hetero"])
    atoms = block.init_loop(
        "_atom_site.",
        [
            "group_PDB",
            "id",
            "type_symbol",
            "label_atom_id",
            "label_alt_id",
            "label_comp_id",
            "label_asym_id",
            "label_entity_id",
            "label_seq_id",
            "pdbx_PDB_ins_code",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "B_iso_or_equiv",
            "auth_seq_id",
            "auth_asym_id",
            "pdbx_PDB_model_num",
        ],
    )
    # Position 3 has no coordinates. ZZQ has no entry in Gemmi's residue table.
    for i in range(1, 13):
        name = {3: "GLY", 6: "ZZQ", 9: "MSE"}.get(i, "ALA")
        seq.add_row(["1", str(i), name, "n"])
        if i == 3:
            continue
        record = "HETATM" if name in ("ZZQ", "MSE") else "ATOM"
        for j, atom in enumerate(("N", "CA", "C")):
            atoms.add_row(
                (
                    f"{record} {3 * i + j} {atom[0]} {atom} . {name} P 1 {i} ? "
                    f"{4 * i + j} 0 0 1 10 {100 + i} A 1"
                ).split()
            )
    # A free amino acid shares the author chain and also has a carbon named CA.
    atoms.add_row(
        [
            "HETATM",
            "99",
            "C",
            "CA",
            ".",
            "ALA",
            "L",
            "2",
            ".",
            "?",
            "99",
            "0",
            "0",
            "1",
            "10",
            "999",
            "A",
            "1",
        ]
    )
    return doc, tmp_path / "modified.cif"


@pytest.mark.parametrize("canonical, parent", [(True, "K"), (False, "X")])
def test_modified_polymer_sequence_and_coordinates(modified_chain, canonical, parent):
    doc, path = modified_chain
    if canonical:
        doc.sole_block().set_pair(
            "_entity_poly.pdbx_seq_one_letter_code_can", gemmi.cif.quote("AAGAAK\nAAMAAA")
        )
    doc.write_file(str(path))
    (chain,) = read_chains(path, chain="A")
    assert chain.has_full_sequence
    assert chain.sequence == f"AAGAA{parent}AAMAAA"
    assert chain.residues == f"AAAA{parent}AAMAAA"
    positions = np.array([1, 2, *range(4, 13)])
    np.testing.assert_array_equal(chain.positions, positions)
    np.testing.assert_array_equal(chain.numbers, 100 + positions)
    np.testing.assert_array_equal(chain.ca[:, 0], 4 * positions + 1)
    np.testing.assert_array_equal(chain.parents, np.repeat(np.arange(11), 3))


def test_conflicting_sequence_length_is_rejected(modified_chain):
    doc, path = modified_chain
    doc.sole_block().set_pair("_entity_poly.pdbx_seq_one_letter_code_can", "AAGAAK")
    doc.write_file(str(path))
    with pytest.raises(ValueError, match="Conflicting polymer sequence lengths"):
        read_chains(path, chain="A")
