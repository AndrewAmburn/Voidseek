"""End-to-end tests of the bundled predictor, including a fixed reference."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest
import torch

from partner_atlas import TASKS, Predictor, read_chains


@pytest.fixture(scope="module", autouse=True)
def limit_test_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(3, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def inputs():
    directory = files("partner_atlas").joinpath("example")
    chain = read_chains(directory / "Q7WY78.pdb", "A")[0]
    embedding = np.load(directory / "embedding.npy", allow_pickle=False)
    return chain, embedding


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    return Predictor(device="cpu", esm_path=tmp_path_factory.mktemp("empty") / "absent.safetensors")


def test_bundled_scores_match_reference(inputs, offline):
    chain, embedding = inputs
    observed = offline.logits(chain, embedding)
    assert observed.shape == (322, 8)
    assert np.isfinite(observed).all()
    # Recorded with the original FP32 research network, in release task order.
    reference = np.array(
        [
            [1.434964, -2.521179, -4.600530, -3.221092, -1.170374, 0.127348, -2.685706, -3.493956],
            [0.639696, 2.420617, 2.763174, -0.828346, 3.460934, 4.474705, 4.230679, 3.513038],
            [
                -1.536840,
                -2.982898,
                -7.822274,
                -5.098942,
                -2.717232,
                -5.513034,
                -4.391034,
                -4.387389,
            ],
        ]
    )
    np.testing.assert_allclose(observed[[0, 117, 321]], reference, rtol=0, atol=2e-4)


def test_json_rows_and_score_order(inputs, offline):
    chain, embedding = inputs
    rows = offline.predict_chain(chain, embedding=embedding)
    assert len(rows) == len(chain)
    json.dumps(rows, allow_nan=False)
    assert TASKS == (
        "protein",
        "small_molecule",
        "cofactor",
        "metal",
        "peptide",
        "nucleic_acid",
        "carbohydrate",
        "water_bridge",
    )
    assert [row["number"] for row in rows] == list(chain.numbers)
    assert [row["position"] for row in rows] == chain.positions.tolist()
    assert "".join(row["residue"] for row in rows) == chain.residues
    np.testing.assert_array_equal([[r["x"], r["y"], r["z"]] for r in rows], chain.ca)
    np.testing.assert_allclose(
        [[row[k] for k in TASKS] for row in rows], offline.logits(chain, embedding), atol=2e-5
    )


def test_rigid_transform_rebuilds_both_graphs(inputs, offline):
    chain, embedding = inputs
    # Cyclic permutation of axes is a proper rotation. Rebuild the entire
    # feature graph to include rounding at the half-precision cache boundary.
    moved = replace(chain, xyz=chain.xyz.astype(float)[:, [1, 2, 0]] + [10, 20, 30])
    np.testing.assert_allclose(
        offline.logits(moved, embedding), offline.logits(chain, embedding), rtol=0, atol=1e-3
    )


def test_cached_run_does_not_install_encoder(inputs, offline):
    chain, _ = inputs
    with pytest.raises(FileNotFoundError, match="partner-atlas fetch"):
        offline.embed(chain)
    assert not offline.esm_path.exists()


def test_encoder_integrity_check(inputs, tmp_path):
    chain, _ = inputs
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"incomplete checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        Predictor("cpu", esm_path=path).embed(chain)


def test_reject_misaligned_or_invalid_embeddings(inputs, offline):
    chain, embedding = inputs
    for invalid in (embedding[:-1], embedding.T, np.zeros(embedding.shape, dtype=int)):
        with pytest.raises(ValueError, match="shape"):
            offline.logits(chain, invalid)
    invalid = embedding.copy()
    invalid[12, 23] = np.nan
    with pytest.raises(ValueError, match="finite"):
        offline.predict_chain(chain, invalid)


@pytest.mark.skipif(not os.getenv("PARTNER_ATLAS_TEST_ESM"), reason="Requires local ESM-2 weights")
def test_full_sequence_encoder(inputs):
    chain, embedding = inputs
    predictor = Predictor("cpu", esm_path=os.environ["PARTNER_ATLAS_TEST_ESM"])
    actual = predictor.embed(chain)
    # CPU math kernels vary between platforms. Compare the activations and logits.
    assert actual.shape == embedding.shape == (322, 1280)
    np.testing.assert_allclose(actual, embedding, rtol=2e-3, atol=1e-3)
    np.testing.assert_allclose(
        predictor.logits(chain, actual), predictor.logits(chain, embedding), rtol=0, atol=2e-3
    )


def test_reuse_checked_embedding_across_conformations(tmp_path, inputs, monkeypatch):
    chain, values = inputs
    predictor = Predictor(device="cpu", esm_path=tmp_path / "absent")
    cache = tmp_path / "features.safetensors"
    with monkeypatch.context() as patch:
        patch.setattr(predictor, "embed", lambda _: values)
        predictor.save_embedding(chain, cache)
    moved = replace(chain, id="B", xyz=chain.xyz + 2.0)
    np.testing.assert_array_equal(predictor.logits(moved, cache), predictor.logits(moved, values))
    assert predictor.predict_chain(moved, str(cache))[0]["chain"] == "B"
    with pytest.raises(FileExistsError):
        predictor.save_embedding(chain, cache)
    assert predictor._encoder is None


def test_check_mapping_before_loading_network(tmp_path, inputs, monkeypatch):
    chain, values = inputs
    model = Predictor(esm_path=tmp_path / "absent", weights_path=tmp_path / "absent")
    monkeypatch.setattr(model, "embed", lambda _: values)
    cache = tmp_path / "features.safetensors"
    model.save_embedding(chain, cache)
    for wrong in (
        replace(chain, sequence=chain.sequence[:-1] + "X"),
        replace(chain, positions=chain.positions + 1),
        replace(chain, label_positions=chain.positions + 1),
    ):
        with pytest.raises(ValueError, match="observed positions"):
            model.logits(wrong, cache)
    assert model._model is None
    payload = bytearray(cache.read_bytes())
    payload[-2] ^= 1
    cache.write_bytes(payload)
    with pytest.raises(ValueError, match="Damaged"):
        model.logits(chain, cache)
    cache.write_bytes(b"partial download")
    with pytest.raises(ValueError, match="Invalid embedding cache"):
        model.logits(chain, cache)


def test_mixed_precision_caller_does_not_change_cache_or_scores(inputs, tmp_path):
    chain, embedding = inputs
    model = Predictor("cpu", esm_path=tmp_path / "absent")
    # A small FP32 operation stands in for the frozen encoder. It reproduces
    # the bundled embedding exactly unless a caller's autocast affects it.
    source = torch.from_numpy(embedding.astype(np.float32))
    identity = torch.eye(8)
    model._encoder = lambda _: (source.view(-1, 8) @ identity).view_as(source).half().numpy()
    cache = tmp_path / "checked.safetensors"
    reference = Predictor("cpu").logits(chain, embedding)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        model.save_embedding(chain, cache)
        scored = model.logits(chain, embedding)
    np.testing.assert_array_equal(scored, reference)
    np.testing.assert_array_equal(model.logits(chain, cache), reference)


def test_contact_network_uses_fp32_with_double_default(inputs):
    chain, embedding = inputs
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        predictor = Predictor("cpu")
        observed = predictor.logits(chain, embedding)
        assert observed.dtype == np.float32
    finally:
        torch.set_default_dtype(previous)
