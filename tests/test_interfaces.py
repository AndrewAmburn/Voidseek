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
from partner_atlas.server import Viewer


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
    assert status == 200 and json.loads(body)["chains"] == [{"id": "A", "length": 322}]
    status, body = request(viewer, "/api/predict?chain=A", structure, **headers)
    assert status == 422 and b"fetch" in body
    assert not viewer.model.esm_path.exists()
    assert cell("=unsafe") == "'=unsafe"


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
