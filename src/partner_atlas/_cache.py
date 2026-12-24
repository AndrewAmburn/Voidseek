"""Reuse ESM-2 features only for a matching sequence and residue mapping."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save as encode

from .structure import Chain


def _identity(chain: Chain, checkpoint: str) -> dict[str, str]:
    # Geometry and author numbering may differ between conformations. The ESM
    # sequence and the exact rows drawn from it must agree, even for repeats.
    return {
        "format": "partner-atlas-esm2-v1",
        "checkpoint": checkpoint,
        "sequence": hashlib.sha256(chain.sequence.encode("ascii")).hexdigest(),
        "rows": hashlib.sha256(chain.positions.astype("<i4").tobytes()).hexdigest(),
        "polymer": hashlib.sha256(chain.polymer_positions.astype("<i4").tobytes()).hexdigest(),
    }


def cache_path(directory: Path, chain: Chain, checkpoint: str) -> Path:
    """Use the same identity for the filename and the validation at read time."""
    key = json.dumps(_identity(chain, checkpoint), sort_keys=True).encode("ascii")
    return directory / f"{hashlib.sha256(key).hexdigest()}.safetensors"


def _checksum(values: np.ndarray) -> str:
    return hashlib.sha256(values.astype("<f2", copy=False).tobytes()).hexdigest()


def save(path: Path, chain: Chain, values: np.ndarray, checkpoint: str) -> None:
    if values.shape != (len(chain), 1280) or values.dtype != np.float16:
        raise ValueError("Expected one 1280-dimensional float16 vector per observed residue.")
    if not np.isfinite(values).all():
        raise ValueError("Cannot cache nonfinite ESM-2 features.")
    metadata = {**_identity(chain, checkpoint), "checksum": _checksum(values)}
    data = encode({"embedding": np.ascontiguousarray(values)}, metadata=metadata)
    # Link the complete file into place so concurrent readers never see a
    # partial tensor. An existing destination is never overwritten.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        path.hardlink_to(tmp)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def load(path: Path, chain: Chain, checkpoint: str) -> np.ndarray:
    """Validate a local cache. A checksum detects accidental file damage."""
    try:
        with safe_open(path, framework="numpy") as data:
            meta = data.metadata() or {}
            if any(meta.get(k) != v for k, v in _identity(chain, checkpoint).items()):
                raise ValueError(
                    "Embedding does not match the sequence, observed positions or encoder. "
                    "Create a new cache with save_embedding()."
                )
            if data.keys() != ["embedding"] or data.get_slice("embedding").get_shape() != [
                len(chain),
                1280,
            ]:
                raise ValueError("Unexpected embedding cache layout.")
            values = data.get_tensor("embedding")
    except SafetensorError as exc:
        raise ValueError("Invalid embedding cache. Create it using save_embedding().") from exc
    if values.dtype != np.float16 or meta.get("checksum") != _checksum(values):
        raise ValueError("Damaged embedding cache. Regenerate it from the input chain.")
    return values
