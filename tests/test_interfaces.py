"""Check the HTTP boundary, the CLI and the cached example without network services."""

import csv
import io
import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
import torch

from partner_atlas import TASKS, Predictor, download
from partner_atlas.cli import main
from partner_atlas.report import EXAMPLE, cell
from partner_atlas.server import Viewer, chain_overview


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
    torch.set_num_threads(2)
    weights = tmp_path_factory.mktemp("offline") / "encoder"
    with Viewer(Predictor("cpu", esm_path=weights)) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


def request(viewer, path, data=None, **headers):
    connection = HTTPConnection("127.0.0.1", viewer.server_port, timeout=25)
    try:
        connection.request("GET" if data is None else "POST", path, body=data, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_offline_agreement(viewer, tmp_path):
    status, result = request(viewer, "/api/example")
    assert status == 200
    report = json.loads(result)
    assert report["score_type"] == "logit"
    assert [t["id"] for t in report["tasks"]] == list(TASKS)
    path = tmp_path / "example.csv"
    assert main(["example", "--device", "cpu", "--out", str(path)]) == 0
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(report["residues"]) == 322
    np.testing.assert_allclose(
        [[float(r[t]) for t in TASKS] for r in rows],
        [r["scores"] for r in report["residues"]],
        atol=1e-4,
        rtol=1e-5,
    )
    snapshot = path.read_bytes()
    assert main(["example", "--out", str(path)]) == 1
    assert path.read_bytes() == snapshot
    out = tmp_path / "example.json"
    assert main(["example", "--device", "cpu", "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())[0]["residues"]) == 322


def test_viewer_boundaries(viewer):
    structure = (EXAMPLE / "Q7WY78.pdb").read_bytes()
    headers = {
        "X-Partner-Atlas": "1",
        "X-Filename": "../../Q7WY78.pdb",
        "Content-Type": "application/octet-stream",
    }
    assert request(viewer, "/", Host="outside.invalid")[0] == 403
    assert request(viewer, "/../pyproject.toml")[0] == 404
    assert (
        request(viewer, "/api/predict", structure, Origin="https://outside.invalid", **headers)[0]
        == 403
    )
    assert request(viewer, "/api/chains", structure)[0] == 403
    assert request(viewer, "/api/chains", b"bad", **headers)[0] == 422
    assert request(viewer, "/api/predict?chain=Z", structure, **headers)[0] == 422
    status, body = request(viewer, "/api/chains", structure, **headers)
    assert status == 200 and json.loads(body) == {"chains": [{"id": "A", "length": 322}]}
    status, body = request(viewer, "/api/chains?context=1", structure, **headers)
    assert status == 200 and json.loads(body)["can_batch"] is False
    assert json.loads(body)["chains"][0]["position_source"] == "sequence"
    assert request(viewer, "/api/score-all", structure)[0] == 403
    assert request(viewer, "/api/score-all", structure, Host="wrong", **headers)[0] == 403
    status, body = request(viewer, "/api/score-all", structure, **headers)
    assert status == 422 and b"Score all requires" in body
    status, body = request(viewer, "/api/predict?chain=A", structure, **headers)
    assert status == 422 and b"fetch" in body
    assert not viewer.model.esm_path.exists()
    assert cell("=unsafe") == "'=unsafe"


def test_multichain_context(viewer, monkeypatch):
    lines = [r for r in (EXAMPLE / "Q7WY78.pdb").read_text().splitlines() if r.startswith("ATOM")]
    shifted = [r[:21] + "B" + r[22:30] + f"{float(r[30:38]) + 50:8.3f}" + r[38:] for r in lines]
    data = "\n".join(lines + ["TER"] + shifted + ["END", ""]).encode()
    headers = {
        "X-Partner-Atlas": "1",
        "X-Filename": "two.pdb",
        "Content-Type": "application/octet-stream",
    }
    status, body = request(viewer, "/api/chains?context=1", data, **headers)
    assert status == 200 and json.loads(body)["can_batch"] is True
    left, right = json.loads(body)["chains"]
    assert [left["id"], right["id"]] == ["A", "B"]
    assert left["eligible"] and right["eligible"]
    assert left["position_source"] == right["position_source"] == "observed"
    assert len(left["trace"]) == len(right["trace"]) == 322
    assert len(left["trace"][0]) == 4
    np.testing.assert_allclose(
        np.array(right["trace"]) - np.array(left["trace"]),
        np.tile([0, 50, 0, 0], (322, 1)),
        atol=1.0e-5,
    )
    assert request(viewer, "/api/predict?chain=A&chain=B", data, **headers)[0] == 422
    assert request(viewer, "/api/predict", data, **headers)[0] == 422
    assert request(viewer, "/api/score-all?chain=B", data, **headers)[0] == 422
    assert not viewer.model.esm_path.exists()

    calls = []

    def embed(chain):
        calls.append(chain.id)
        return np.load(EXAMPLE / "embedding.npy", allow_pickle=False)

    monkeypatch.setattr(viewer.model, "embed", embed)
    status, body = request(viewer, "/api/score-all", data, **headers)
    assert status == 200 and calls == ["A"]
    reports = json.loads(body)["reports"]
    for i, cid in enumerate(("A", "B")):
        status, body = request(viewer, f"/api/predict?chain={cid}", data, **headers)
        assert status == 200 and reports[i] == json.loads(body)
    assert len(reports) == 2 and calls == ["A", "A", "B"]


def test_short_chain_is_context_only(viewer, monkeypatch):
    lines = [r for r in (EXAMPLE / "Q7WY78.pdb").read_text().splitlines() if r.startswith("ATOM")]
    keys = list(dict.fromkeys(r[22:27] for r in lines))[:9]
    short = [r[:21] + "B" + r[22:] for r in lines if r[22:27] in keys]
    data = "\n".join(lines + ["TER"] + short + ["END", ""]).encode()
    headers = {
        "X-Partner-Atlas": "1",
        "X-Filename": "short.pdb",
        "Content-Type": "application/octet-stream",
    }
    status, body = request(viewer, "/api/chains?context=1", data, **headers)
    assert status == 200
    view = json.loads(body)
    assert len(view["chains"]) == 1 and not view["can_batch"]
    assert len(view["chains"][0]["trace"]) == 322
    assert view["minimum"] == {"residues": 10, "atoms": 25}
    assert view["context_only"][0]["id"] == "B"
    assert len(view["context_only"][0]["trace"]) == 9
    assert request(viewer, "/api/predict?chain=B", data, **headers)[0] == 422
    assert request(viewer, "/api/score-all", data, **headers)[0] == 422
    assert json.loads(request(viewer, "/api/chains", data, **headers)[1]) == {
        "chains": [{"id": "A", "length": 322}]
    }
    monkeypatch.setattr("partner_atlas.server.MAX_CONTEXT", 330)
    limited = json.loads(request(viewer, "/api/chains?context=1", data, **headers)[1])
    for name in ("chains", "context_only"):
        assert "trace" not in limited[name][0]


def test_context_limits_and_mapping(monkeypatch):
    from dataclasses import replace

    from partner_atlas import read_chains, server

    chain = read_chains(EXAMPLE / "Q7WY78.pdb")[0]
    other = replace(chain, id="", sequence="A" * 2050, label_positions=chain.positions + 8)
    with pytest.raises(ValueError, match="Duplicate"):
        chain_overview([chain, chain], context=True)
    overview = chain_overview([chain, other], context=True)
    assert overview["can_batch"] is False
    a, b = overview["chains"]
    assert a["eligible"] and not b["eligible"]
    assert b["trace"][0][0] == a["trace"][0][0] + 8
    partial = replace(chain, has_full_sequence=False, label_positions=chain.positions + 8)
    assert chain_overview([partial], context=True)["chains"][0]["position_source"] == "deposited"
    monkeypatch.setattr(server, "MAX_CONTEXT", 100)
    c, d = chain_overview([chain, other], context=True)["chains"]
    assert c["eligible"] and not d["eligible"]
    assert "trace" not in c and "trace" not in d


def test_encoder_download_is_explicit_and_atomic(monkeypatch, tmp_path):
    class Stream(io.BytesIO):
        def geturl(self):
            return "https://example.org/mock"

    path = tmp_path / "cache" / "model.safetensors"
    monkeypatch.setattr(download, "urlopen", lambda *a, **kw: Stream(b"partial"))
    with pytest.raises(ValueError, match="verification"):
        download.fetch_encoder(path)
    assert list(path.parent.iterdir()) == []
    path.write_bytes(b"unrelated contents")
    with pytest.raises(ValueError, match="Existing"):
        download.fetch_encoder(path)
    assert path.read_bytes() == b"unrelated contents"
    assert Path(path).is_file()


def test_batch_reuses_only_checked_cache(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("first.pdb", "second.pdb")]
    original = (EXAMPLE / "Q7WY78.pdb").read_bytes()
    for p in paths:
        p.write_bytes(original)
    cache = tmp_path / "cache"
    calls = []

    def embed(self, chain):
        calls.append(chain.id)
        return np.load(EXAMPLE / "embedding.npy", allow_pickle=False)

    monkeypatch.setattr(Predictor, "embed", embed)
    args = [
        "predict",
        *map(str, paths),
        "--device",
        "cpu",
        "--chain",
        "A",
        "--cache-dir",
        str(cache),
        "--out",
    ]
    out = tmp_path / "batch.json"
    assert main([*args, str(out)]) == 0
    assert calls == ["A"]
    first, second = json.loads(out.read_text())
    assert first["residues"] == second["residues"]
    assert first["name"] != second["name"]
    backup = tmp_path / "again.json"
    assert main([*args, str(backup)]) == 0
    assert calls == ["A"] and backup.read_bytes() == out.read_bytes()
    (entry,) = cache.iterdir()
    entry.write_bytes(b"incomplete")
    rejected = tmp_path / "reject.json"
    assert main([*args, str(rejected)]) == 1
    assert not rejected.exists() and calls == ["A"]
    assert entry.read_bytes() == b"incomplete"
