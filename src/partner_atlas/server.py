"""Loopback-only interface. Uploaded structures remain local and temporary."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from . import Predictor, read_chains
from ._chainbatch import MAX_SEQUENCE, can_batch, score_all
from .report import example, score
from .structure import _MIN_ATOMS, _MIN_RESIDUES, _load_chains

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/scene.js": ("scene.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
MAX_BYTES = 32 * 1024 * 1024
MAX_CONTEXT = 12_000


def chain_overview(chains, *, context: bool, short=()):
    """Return display coordinates only. Model calls still take one chain."""
    if len({c.id for c in chains}) != len(chains):
        raise ValueError("Duplicate chain identifiers. Use a file with distinct chain IDs.")
    items = [{"id": c.id, "length": len(c)} for c in chains]
    if context:
        total = sum(map(len, chains)) + sum(len(item.points) for item in short)
        draw = len(chains) + len(short) > 1 and total <= MAX_CONTEXT
        for c, info in zip(chains, items, strict=True):
            info["eligible"] = len(c.sequence) <= MAX_SEQUENCE
            # The ESM-2 sequence may be compact even when deposited indices
            # are available. Never infer this distinction from author numbers.
            if c.has_full_sequence:
                info["position_source"] = "sequence"
            elif c.label_positions is not None:
                info["position_source"] = "deposited"
            else:
                info["position_source"] = "observed"
            if draw:
                info["trace"] = [
                    [int(pos), *point]
                    for pos, point in zip(c.polymer_positions, c.ca.tolist(), strict=True)
                ]
        info = {"chains": items, "can_batch": can_batch(chains)}
        if short:
            info["context_only"] = [
                {
                    "id": item.id,
                    "length": len(item.points),
                    "atoms": item.atoms,
                    **({"trace": item.points} if draw else {}),
                }
                for item in short
            ]
            info["minimum"] = {"residues": _MIN_RESIDUES, "atoms": _MIN_ATOMS}
        return info
    return {"chains": items}


class Viewer(ThreadingHTTPServer):
    def __init__(self, model: Predictor, port: int = 0):
        super().__init__(("127.0.0.1", port), Handler)
        self.model = model
        self.lock = threading.Lock()
        self.origin = f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    server: Viewer
    timeout = 45

    def log_message(self, *args):
        # The request URL may contain user-supplied chain IDs.
        pass

    def send_bytes(self, body: bytes, media: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", media + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def reply(self, result, status=200):
        self.send_bytes(json.dumps(result, allow_nan=False).encode(), "application/json", status)

    def allowed(self) -> bool:
        origin = self.server.origin
        if (
            self.headers.get("Host") != origin[7:]
            or self.headers.get("Origin", origin) != origin
            or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")
        ):
            self.reply({"error": "Open the local URL printed in the terminal."}, 403)
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        if path in ASSETS:
            asset, media = ASSETS[path]
            self.send_bytes((STATIC / asset).read_bytes(), media)
        elif path == "/api/example":
            try:
                with self.server.lock:
                    result = example(self.server.model)
                self.reply(result)
            except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
                self.reply({"error": str(exc)}, 500)
        elif path == "/favicon.ico":
            self.send_bytes(b"", "image/x-icon", 204)
        else:
            self.reply({"error": "Unknown path."}, 404)

    def do_POST(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        if url.path not in {"/api/chains", "/api/predict", "/api/score-all"}:
            return self.reply({"error": "Unknown endpoint."}, 404)
        if self.headers.get("X-Partner-Atlas") != "1":
            return self.reply({"error": "Use the local upload form."}, 403)
        if self.headers.get_content_type() != "application/octet-stream":
            return self.reply({"error": "Expected a structure file."}, 415)
        size = self.headers.get("Content-Length", "")
        if (
            not size.isdigit()
            or len(size) > 9
            or int(size) == 0
            or "Transfer-Encoding" in self.headers
        ):
            return self.reply({"error": "Missing or invalid structure file size."}, 400)
        if int(size) > MAX_BYTES:
            return self.reply({"error": "Maximum upload size is 32 MiB."}, 413)
        name = self.headers.get("X-Filename", "protein.pdb").replace(chr(92), "/").split("/")[-1]
        if not name.lower().endswith((".pdb", ".cif", ".mmcif", ".ent")):
            return self.reply({"error": "Choose a PDB or mmCIF file."}, 400)
        try:
            data = self.rfile.read(int(size))
            if len(data) != int(size):
                raise ValueError("The structure upload was interrupted.")
            with TemporaryDirectory(prefix="partner-atlas-") as folder:
                path = Path(folder) / "receptor"
                path.write_bytes(data)
                if url.path == "/api/chains" and parse_qs(url.query).get("context") == ["1"]:
                    short = []
                    chains = _load_chains(path, short=short)
                    return self.reply(chain_overview(chains, context=True, short=short))
                chains = read_chains(path)
            if url.path == "/api/chains":
                return self.reply(chain_overview(chains, context=False))
            if url.path == "/api/score-all":
                if url.query:
                    raise ValueError("Score all accepts a complete structure without selectors.")
                with self.server.lock:
                    reports = score_all(self.server.model, chains, name)
                return self.reply({"reports": reports})
            selected = parse_qs(url.query, keep_blank_values=True).get("chain")
            if selected is not None:
                chains = [c for c in chains if [c.id] == selected]
            if len(chains) != 1:
                raise ValueError("Choose exactly one eligible chain by author identifier.")
            if len(chains[0].sequence) > MAX_SEQUENCE:
                raise ValueError(
                    "The viewer supports up to 2,048 sequence residues. Use the CLI for longer chains."
                )
            with self.server.lock:
                result = score(self.server.model, chains[0], name)
            self.reply(result)
        except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
            self.reply({"error": str(exc)}, 422)


def serve(predictor: Predictor, port: int = 0, open_browser: bool = True):
    with Viewer(predictor, port) as server:
        print(f"Partner Atlas at {server.origin}/   Press Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(server.origin + "/")
        server.serve_forever()
