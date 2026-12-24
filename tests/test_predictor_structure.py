"""Input handling and atom graph regression tests. No network downloads."""

from importlib.resources import files

import gemmi
import numpy as np
import pytest

from partner_atlas import read_chains
from partner_atlas._features import _backbone, features


@pytest.fixture(scope="module")
def source():
    return files("partner_atlas").joinpath("example/Q7WY78.pdb")


@pytest.fixture(scope="module")
def segment(source):
    return [
        line
        for line in source.read_text().splitlines()
        if line.startswith("ATOM") and int(line[22:26]) <= 12
    ]


def test_pdb_and_mmcif_preserve_features(source, tmp_path):
    raw = gemmi.read_structure(str(source))
    raw.setup_entities()
    raw.assign_label_seq_id()
    path = tmp_path / "upload"
    raw.make_mmcif_document().write_file(str(path))
    pdb = read_chains(source)[0]
    cif = read_chains(path, chain="A")[0]
    assert cif.id == pdb.id == "A"
    assert cif.sequence == pdb.sequence
    assert cif.has_full_sequence and pdb.has_full_sequence
    assert len(cif) == len(pdb) == 322
    np.testing.assert_array_equal(cif.positions, pdb.positions)
    np.testing.assert_array_equal(cif.xyz, pdb.xyz)
    left, right = features(cif), features(pdb)
    assert left.keys() == right.keys()
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


@pytest.mark.parametrize("number,atom,other", [(1, "N", 12), (12, "C", 1), (8, "N", 6)])
def test_incomplete_frames_do_not_span_chain_ends_or_gaps(segment, tmp_path, number, atom, other):
    lines = [
        line
        for line in segment
        if not (int(line[22:26]) == number and line[12:16].strip() == atom)
        and not (number == 8 and int(line[22:26]) == 7)
    ]
    file = tmp_path / "incomplete.pdb"
    file.write_text("\n".join([*lines, "END", ""]))
    chain = read_chains(file)[0]
    target = chain.numbers.index(number)
    remote = chain.numbers.index(other)
    xyz = chain.xyz.astype(float)
    _, cb, frame = _backbone(chain, xyz)
    xyz[chain.parents == remote] += [11.0, 17.0, -23.0]
    _, cb_new, frame_new = _backbone(chain, xyz)
    np.testing.assert_array_equal(frame_new[target], frame[target])
    np.testing.assert_array_equal(cb_new[target], cb[target])
    assert any("Backbone N or C" in text for text in chain.input_warnings)
    assert all(np.isfinite(v).all() for v in features(chain).values())


def test_ca_trace_carries_warning(source, tmp_path):
    lines = [
        line
        for line in source.read_text().splitlines()
        if line.startswith("ATOM") and line[12:16].strip() == "CA"
    ]
    file = tmp_path / "trace.pdb"
    file.write_text("\n".join([*lines, "END", ""]))
    chain = read_chains(file)[0]
    assert any("Only Cα atoms" in text for text in chain.input_warnings)
    assert read_chains(source)[0].input_warnings == []


def test_split_chains_ignore_heteroatoms_and_other_models(segment, tmp_path):
    path = tmp_path / "assembly.pdb"
    other = [line[:21] + "B" + line[22:] for line in segment]
    path.write_text(
        "\n".join(
            [
                "MODEL        1",
                *segment,
                "TER",
                "HETATM  600  O   HOH A 900       0.000   0.000   1.000  1.00  0.00           O",
                *other,
                "ENDMDL",
                "MODEL        2",
                *segment,
                "ENDMDL",
            ]
        )
        + "\n"
    )
    a, b = read_chains(path)
    assert (a.id, b.id) == ("A", "B")
    assert len(a) == len(b) == 12
    assert not a.has_full_sequence
    assert len(a.xyz) == len(segment)
    assert a.sequence == a.residues == b.sequence
    np.testing.assert_array_equal(a.xyz, b.xyz)
    assert [c.id for c in read_chains(path, "B")] == ["B"]
    with pytest.raises(ValueError, match="No eligible protein"):
        read_chains(path, "C")


def test_missing_residue_uses_polymer_sequence(source, tmp_path):
    path = tmp_path / "missing.pdb"
    lines = [
        line
        for line in source.read_text().splitlines()
        if not (line.startswith("ATOM") and int(line[22:26]) == 6)
    ]
    path.write_text("\n".join(lines) + "\n")
    chain = read_chains(path)[0]
    assert len(chain.sequence) == 322
    assert len(chain) == 321
    assert chain.numbers[5] == chain.positions[5] == 7
    assert chain.residues == chain.sequence[:5] + chain.sequence[6:]


def test_insertion_and_altloc_occupancy(segment, tmp_path):
    lines = []
    for line in segment:
        if int(line[22:26]) == 2:
            line = line[:22] + "   1A" + line[27:]
        if line[12:16].strip() == "CB" and int(line[22:26]) == 1:
            for alt, occupancy in (("A", "  0.40"), ("B", "  0.60")):
                coord = "  10.000" if alt == "A" else "  11.000"
                lines.append(
                    line[:16] + alt + line[17:30] + coord + line[38:54] + occupancy + line[60:]
                )
        else:
            lines.append(line)
    path = tmp_path / "altloc.pdb"
    path.write_text("\n".join(lines) + "\n")
    ch = read_chains(path)[0]
    assert ch.numbers[:2] == (1, 1)
    assert ch.insertions[:2] == ("", "A")
    chosen = ch.xyz[(ch.names == b"CB") & (ch.parents == 0)]
    assert chosen.shape == (1, 3)
    assert chosen[0, 0] == 11.0
    assert len(ch) == 12
    assert features(ch)["rr"].shape == (12, 16)


@pytest.mark.parametrize("data", [b"", b"\x00\xff", b"invalid coordinates", b"data_no_atoms\n"])
def test_invalid_input(data, tmp_path):
    path = tmp_path / "bad.pdb"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_chains(path)
