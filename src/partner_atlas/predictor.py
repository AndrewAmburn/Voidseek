"""Reusable, offline prediction API. Loading never downloads model weights."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np

from ._features import features
from .structure import Chain, read_chains

TASKS = (
    "protein",
    "small_molecule",
    "cofactor",
    "metal",
    "peptide",
    "nucleic_acid",
    "carbohydrate",
    "water_bridge",
)
ESM_URL = "https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/model.safetensors"
ESM_SHA256 = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
_BUNDLED_WEIGHTS = Path(__file__).parent / "weights" / "contact.safetensors"
_BUNDLED_SHA256 = "dfe8331d3887cd29a7934b2771bb01035cd269d042ac38c7a019e62c72da0ea5"


def default_esm_path() -> Path:
    """Location of the separately installed frozen sequence model."""
    return Path.home() / ".cache" / "partner_atlas" / "esm650.safetensors"


def _verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check your local weights.")


class Predictor:
    """Rank residues for eight partner classes, processing each chain independently.

    Reuse an instance to keep both networks in memory. The default device is
    CUDA when available, otherwise CPU. Supplying a matching cached embedding
    to `predict_chain` lets you skip loading ESM-2 entirely.
    """

    def __init__(
        self,
        device: str = "auto",
        esm_path: str | Path | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        self.esm_path = default_esm_path() if esm_path is None else Path(esm_path).expanduser()
        self.weights_path = (
            _BUNDLED_WEIGHTS if weights_path is None else Path(weights_path).expanduser()
        )
        self._device = device
        self._model = None
        self._encoder = None
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        import torch

        if self._device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if (
            self._device != "cpu"
            and self._device != "cuda"
            and not self._device.startswith("cuda:")
        ):
            raise ValueError("Expected device auto, cpu, cuda, or cuda:<index>.")
        if self._device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select the CPU device.")
        return self._device

    def _contact_model(self):
        import torch
        from safetensors.torch import load_file

        from ._network import ContactNetwork

        with self._lock:
            if self._model is None:
                if self.weights_path == _BUNDLED_WEIGHTS:
                    _verify(self.weights_path, _BUNDLED_SHA256)
                weights = load_file(self.weights_path, device="cpu")
                with torch.device("meta"):
                    model = ContactNetwork()
                # Copy to aligned tensor storage as in the original FP32 implementation.
                model.to_empty(device=self.device)
                model.load_state_dict(weights, strict=True)
                # The reference keeps parameter flags intact under inference_mode.
                # Changing those flags can select a different CPU matrix kernel.
                self._model = model.eval()
            return self._model

    def embed(self, chain: Chain) -> np.ndarray:
        """Return an [observed residues, 1280] float16 ESM-2 embedding."""
        # ESM's rotary embedding cache depends on sequence length. Serialize
        # calls when an application serves multiple requests from this object.
        with self._lock:
            if self._encoder is None:
                if not self.esm_path.is_file():
                    raise FileNotFoundError(
                        f"ESM-2 weights were not found at {self.esm_path}. "
                        "Run `partner-atlas fetch` or provide an explicit esm_path."
                    )
                _verify(self.esm_path, ESM_SHA256)
                from ._encoder import SequenceEncoder

                self._encoder = SequenceEncoder(self.esm_path, self.device)
            return self._encoder(chain)

    def logits(self, chain: Chain, embedding: np.ndarray | None = None) -> np.ndarray:
        """Raw scores with one row per observed residue and one column per task.

        A cached embedding must come from this exact sequence and these
        observed positions, in the same order. Raw scores are for ranking
        within a chain and task. They are not calibrated probabilities.
        """
        if embedding is None:
            embedding = self.embed(chain)
        values = np.asarray(embedding)
        if values.shape != (len(chain), 1280) or values.dtype.kind != "f":
            raise ValueError(f"Expected a floating point embedding of shape ({len(chain)}, 1280).")
        if not np.isfinite(values).all() or np.max(np.abs(values)) > np.finfo(np.float16).max:
            raise ValueError("Embedding values must be finite and fit in float16.")

        import torch

        model = self._contact_model()
        device = next(model.parameters()).device
        arrays = features(chain)
        arrays["esm"] = values.astype(np.float16, copy=False)
        with torch.inference_mode():
            batch = {
                key: torch.as_tensor(
                    np.ascontiguousarray(value),
                    device=device,
                    dtype=torch.float32 if value.dtype.kind == "f" else torch.long,
                )
                for key, value in arrays.items()
            }
            scores = model(batch).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("The contact network produced nonfinite scores.")
        return scores

    def predict_chain(
        self, chain: Chain, embedding: np.ndarray | None = None
    ) -> list[dict[str, str | int | float]]:
        """Return JSON-compatible rows with chain identifiers, Cα coordinates and logits."""
        scores = self.logits(chain, embedding)
        rows = []
        for i, (xyz, logits) in enumerate(zip(chain.ca, scores)):
            rows.append(
                {
                    "chain": chain.id,
                    "number": chain.numbers[i],
                    "insertion": chain.insertions[i],
                    "residue": chain.residues[i],
                    "position": int(chain.positions[i]),
                    "x": float(xyz[0]),
                    "y": float(xyz[1]),
                    "z": float(xyz[2]),
                    **dict(zip(TASKS, logits.tolist())),
                }
            )
        return rows

    def predict(
        self, path: str | Path, chain: str | None = None
    ) -> list[dict[str, str | int | float]]:
        """Read a PDB or mmCIF, scoring all eligible chains or one author chain ID."""
        return [row for item in read_chains(path, chain) for row in self.predict_chain(item)]
