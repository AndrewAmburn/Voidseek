"""Explicit, integrity-checked download of the frozen sequence encoder."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from . import ESM_SHA256, ESM_URL, default_esm_path


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch_encoder(destination: Path | None = None) -> Path:
    path = (destination or default_esm_path()).expanduser()
    if path.exists():
        if digest(path) != ESM_SHA256:
            raise ValueError(f"Existing file failed SHA-256 verification. Move it first: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(ESM_URL, timeout=90) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Unexpected non-HTTPS redirect.")
            with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as buf:
                temporary = Path(buf.name)
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    buf.write(block)
                buf.flush()
                os.fsync(buf.fileno())
        if digest(temporary) != ESM_SHA256:
            raise ValueError("Encoder download failed SHA-256 verification.")
        os.link(temporary, path)
        return path
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
