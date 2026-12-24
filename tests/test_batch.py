"""Bounded streaming with private local features and no external downloads."""

import csv
import json
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch

from partner_atlas import Predictor, read_chains
from partner_atlas import predictor as api
from partner_atlas.cli import main
from partner_atlas.report import EXAMPLE, export


@pytest.fixture
def model(monkeypatch):
    torch.set_num_threads(2)
    real_thread = threading.get_ident()
    matrix = np.load(EXAMPLE / "embedding.npy", allow_pickle=False)

    def embed(self, chain):
        assert threading.get_ident() == real_thread
        assert len(matrix) == len(chain)
        return matrix

    monkeypatch.setattr(Predictor, "embed", embed)
    return Predictor("cpu")


def test_batch_order_features_and_cache(model, tmp_path):
    ch = read_chains(EXAMPLE / "Q7WY78.pdb")[0]
    moved = ch.xyz.copy()
    moved[:10] += 0.2
    alt = replace(ch, id="B", xyz=moved)
    pairs = [("native", ch), ("alternate", alt)]
    serial = list(model.predict_many(iter(pairs)))
    assert serial[0][2][0]["small_molecule"] != serial[1][2][0]["small_molecule"]
    for workers in (1, 2):
        streamed = list(model.predict_many(iter(pairs), workers=workers, cache_dir=tmp_path))
        assert [(n, c.id, r) for n, c, r in streamed] == [(n, c.id, r) for n, c, r in serial]
    assert len(list(tmp_path.glob("*.safetensors"))) == 1


def test_streaming_snapshots_reused_coordinate_buffer(model):
    chain = read_chains(EXAMPLE / "Q7WY78.pdb")[0]
    buffer = chain.xyz.copy()
    moved = chain.xyz.copy()
    moved[:30] += 1.0

    def conformations():
        for name, xyz in (("original", chain.xyz), ("moved", moved)):
            buffer[:] = xyz
            yield name, replace(chain, xyz=buffer)

    reference = [model.predict_chain(replace(chain, xyz=xyz)) for xyz in (chain.xyz, moved)]
    for workers in (0, 2):
        results = list(model.predict_many(conformations(), workers=workers))
        assert [name for name, _, _ in results] == ["original", "moved"]
        assert [rows for _, _, rows in results] == reference
        for (_, saved, _), xyz in zip(results, (chain.xyz, moved)):
            np.testing.assert_array_equal(saved.xyz, xyz)
            assert not np.shares_memory(saved.xyz, buffer)


def test_batch_is_lazy_and_bounded(model, monkeypatch):
    ch = read_chains(EXAMPLE / "Q7WY78.pdb")[0]
    submitted = []
    caller = threading.get_ident()
    original = api.features

    def inputs():
        for n in range(9):
            submitted.append(n)
            yield str(n), ch

    def worker(item):
        assert threading.get_ident() != caller
        return original(item)

    monkeypatch.setattr(api, "features", worker)
    batches = model.predict_many(inputs(), workers=2)
    assert not submitted
    assert next(batches)[0] == "0" and submitted == [0, 1]
    assert next(batches)[0] == "1" and submitted == [0, 1, 2]
    batches.close()
    assert submitted == [0, 1, 2]
    assert not any(t.name.startswith("atlas_") for t in threading.enumerate())


@pytest.mark.parametrize("bad", [-1, 1.2, True])
def test_reject_worker_count(model, bad):
    with pytest.raises(ValueError, match="workers"):
        list(model.predict_many([], workers=bad))


@pytest.mark.parametrize("ext", ["csv", "json"])
def test_pipeline_atomic_export(tmp_path, model, ext):
    src = EXAMPLE / "Q7WY78.pdb"
    a, b, c = [tmp_path / name for name in ("a.pdb", "b.pdb", "c.pdb")]
    for p in (a, b, c):
        p.write_bytes(src.read_bytes())
    target = tmp_path / f"batch.{ext}"
    args = [
        "predict",
        str(a),
        str(b),
        str(c),
        "--workers",
        "2",
        "--device",
        "cpu",
        "--out",
        str(target),
    ]
    assert main(args) == 0
    if ext == "json":
        records = json.loads(target.read_text())
        assert [d["name"] for d in records] == [a.name, b.name, c.name]
        assert len(records[2]["residues"]) == 322
    else:
        with target.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 966 and rows[-1]["structure"] == c.name
    c.write_text("invalid")
    before = set(tmp_path.iterdir())
    assert main([*args[:-1], str(tmp_path / f"failure.{ext}")]) == 1
    assert set(tmp_path.iterdir()) == before


def test_streamed_json_does_not_publish_partial_file(tmp_path):
    def failing():
        yield {"name": "first"}
        raise ValueError("late error")

    with pytest.raises(ValueError, match="late error"):
        export(failing(), tmp_path / "batch.json")
    assert not list(tmp_path.iterdir())
