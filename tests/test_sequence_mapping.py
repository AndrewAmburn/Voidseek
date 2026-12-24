"""Check the polymer, coordinate and encoder indexing on synthetic chains."""

import numpy as np
import pytest

from partner_atlas import Predictor, read_chains
from partner_atlas._features import features


def pdb(path, *, alternate=False, insertion=False, seqres=False):
    lines = ["SEQRES   1 A   12  " + " ".join(["ALA"] * 12)] if seqres else []
    serial = 0
    for i in range(1, 13):
        variants = [("ALA", " ", 1.0)]
        if alternate and i == 5:
            variants = [("SER", "A", 0.4), ("CYS", "B", 0.6)]
        site = "   5A" if insertion and i == 6 else f"{i:4d} "
        for name, alt, occupancy in variants:
            for j, atom in enumerate(("N", "CA", "C")):
                serial += 1
                lines.append(
                    f"ATOM  {serial:5} {(' ' + atom):4}{alt}{name:3} A{site}   "
                    f"{i * 3.8 + j:8.3f}{0.1 * (alt == 'B'):8.3f}{float(j == 1):8.3f}"
                    f"{occupancy:6.2f}{20.0:6.2f}          {atom[0]:>2}  "
                )
    path.write_text("\n".join([*lines, "TER", "END", ""]))
    return path


def cif(path, *, sequence=True, labels=None, reorder=False, same_site=False):
    """Twelve positions with a gap at 5, author chain A and label chain P."""
    lines = [
        "data_positions",
        "_entity.id 1",
        "_entity.type polymer",
        "_struct_asym.id P",
        "_struct_asym.entity_id 1",
        "_entity_poly.entity_id 1",
        "_entity_poly.type 'polypeptide(L)'",
    ]
    names = {1: "MET", 2: "GLU"} if reorder else {}
    if sequence:
        lines.append("loop_")
        lines.extend("_entity_poly_seq." + key for key in ("entity_id", "num", "mon_id", "hetero"))
        lines.extend(f"1 {i} {names.get(i, 'ALA')} n" for i in range(1, 13))
    lines.append("loop_")
    columns = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
        "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
        "B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
    )
    lines.extend("_atom_site." + key for key in columns.split())
    order = [1, 2, 3, 4, *range(6, 13)]
    if reorder:
        order[:2] = [2, 1]
    for i in order:
        name = names.get(i, "ALA")
        label = (labels or {}).get(i, i)
        author = 104 if same_site and i == 6 else 100 + i
        for j, atom in enumerate(("N", "CA", "C")):
            lines.append(
                f"ATOM {i * 3 + j} {atom[0]} {atom} . {name} P 1 {label} ? "
                f"{4 * i + j} 0 0 1 20 {author} A 1"
            )
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("seqres", [False, True])
def test_reject_two_identities_for_one_site(tmp_path, seqres):
    path = pdb(tmp_path / "alternate.pdb", alternate=True, seqres=seqres)
    with pytest.raises(ValueError, match="Duplicate"):
        read_chains(path, "A")


def test_ordinary_alternate_conformer_keeps_the_higher_occupancy(tmp_path):
    path = pdb(tmp_path / "conformer.pdb", alternate=True)
    path.write_text(path.read_text().replace("BCYS", "BSER"))
    (chain,) = read_chains(path, "A")
    assert len(chain) == 12
    assert chain.ca[4, 1] == pytest.approx(0.1)


def test_reject_two_unresolved_carbons_merged_at_one_author_site(tmp_path):
    path = cif(tmp_path / "collision.cif", same_site=True)
    with pytest.raises(ValueError, match="Duplicate Cα"):
        read_chains(path, "A")


@pytest.mark.parametrize("seqres", [False, True])
def test_distinct_insertion_codes_remain_separate(tmp_path, seqres):
    path = pdb(tmp_path / "insert.pdb", insertion=True, seqres=seqres)
    (chain,) = read_chains(path, "A")
    assert chain.numbers[4:6] == (5, 5)
    assert chain.insertions[4:6] == ("", "A")
    assert chain.has_full_sequence == seqres
    np.testing.assert_array_equal(chain.positions, np.arange(1, 13))


@pytest.mark.parametrize("sequence", [False, True])
@pytest.mark.parametrize("site", [1, 6, 12])
def test_partial_labels_are_not_inferred(tmp_path, sequence, site):
    path = cif(tmp_path / "partial.cif", sequence=sequence, labels={site: "."})
    with pytest.raises(ValueError, match="label_seq_id"):
        read_chains(path, "A")


@pytest.mark.parametrize("sequence", [False, True])
@pytest.mark.parametrize("bad", [0, 4])
def test_invalid_explicit_labels_are_rejected(tmp_path, sequence, bad):
    path = cif(tmp_path / "invalid.cif", sequence=sequence, labels={6: bad})
    with pytest.raises(ValueError, match="Duplicate or out-of-range"):
        read_chains(path, "A")


@pytest.mark.parametrize("sequence", [False, True])
def test_sort_by_deposited_labels_and_keep_the_gap(tmp_path, sequence):
    path = cif(tmp_path / "ordered.cif", sequence=sequence, reorder=True)
    (chain,) = read_chains(path, "A")
    labels = np.array([1, 2, 3, 4, *range(6, 13)])
    assert chain.id == "A" and chain.has_full_sequence == sequence
    assert chain.residues == "ME" + "A" * 9
    assert chain.sequence == "ME" + "A" * (10 if sequence else 9)
    np.testing.assert_array_equal(chain.numbers, labels + 100)
    np.testing.assert_array_equal(chain.ca[:, 0], labels * 4 + 1)
    if sequence:
        np.testing.assert_array_equal(chain.positions, labels)
    else:
        np.testing.assert_array_equal(chain.positions, np.arange(1, 12))
        np.testing.assert_array_equal(chain.label_positions, labels)
        assert any("deposited mmCIF" in warning for warning in chain.input_warnings)
    with pytest.raises(ValueError, match="No eligible protein"):
        read_chains(path, "P")


def test_no_labels_or_sequence_uses_observed_polymer(tmp_path):
    path = cif(tmp_path / "unlabeled.cif", sequence=False, labels=dict.fromkeys(range(1, 13), "."))
    (chain,) = read_chains(path, "A")
    assert chain.sequence == "A" * 11
    assert not chain.has_full_sequence and chain.label_positions is None
    np.testing.assert_array_equal(chain.positions, np.arange(1, 12))


def test_sequence_gaps_survive_topology_and_export(tmp_path, monkeypatch):
    """Only the encoder compacts the chain when the full polymer is absent."""
    (full,) = read_chains(cif(tmp_path / "full.cif"))
    (partial,) = read_chains(cif(tmp_path / "partial.cif", sequence=False))
    assert len(full.sequence) == 12 and len(partial.sequence) == 11
    np.testing.assert_array_equal(full.polymer_positions, partial.polymer_positions)
    assert partial.positions[4] == 5 and partial.polymer_positions[4] == 6
    reference = features(full)
    for name, value in features(partial).items():
        np.testing.assert_array_equal(reference[name], value, err_msg=name)
    model = Predictor()
    monkeypatch.setattr(model, "logits", lambda *args: np.zeros((11, 8)))
    assert [r["position"] for r in model.predict_chain(partial)] == [1, 2, 3, 4, *range(6, 13)]


def test_cache_distinguishes_gaps_in_repeated_sequence(tmp_path, monkeypatch):
    # Both observed sequences are identical, including their length, but the
    # second structure lacks residue 6 instead of 5.
    (first,) = read_chains(cif(tmp_path / "first.cif"))
    (second,) = read_chains(cif(tmp_path / "second.cif", labels={6: 5}))
    assert first.sequence == second.sequence and first.residues == second.residues
    assert first.positions[4] == 6 and second.positions[4] == 5
    predictor = Predictor()
    monkeypatch.setattr(predictor, "embed", lambda chain: np.zeros((len(chain), 1280), np.float16))
    path = tmp_path / "embedding.safetensors"
    predictor.save_embedding(first, path)
    with pytest.raises(ValueError, match="observed positions"):
        predictor.logits(second, path)
