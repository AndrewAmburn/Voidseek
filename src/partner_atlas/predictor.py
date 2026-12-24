"""Reusable, offline prediction API. Loading never downloads model weights."""

from __future__ import annotations

import hashlib
import threading
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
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
_Row = dict[str, str | int | float]
_Graph = dict[str, np.ndarray]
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


def _snapshot(chain: Chain) -> Chain:
    """Detach array storage before a trajectory iterator reuses its buffers."""
    return replace(
        chain,
        positions=chain.positions.copy(),
        xyz=chain.xyz.copy(),
        elements=chain.elements.copy(),
        names=chain.names.copy(),
        parents=chain.parents.copy(),
        label_positions=None if chain.label_positions is None else chain.label_positions.copy(),
    )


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

        # Construct standard FP32 parameters even inside a caller's inference scope.
        with self._lock, torch.inference_mode(False):
            if self._model is None:
                if self.weights_path == _BUNDLED_WEIGHTS:
                    _verify(self.weights_path, _BUNDLED_SHA256)
                weights = load_file(self.weights_path, device="cpu")
                with torch.device("meta"):
                    model = ContactNetwork().float()
                # Copy to aligned tensor storage as in the original FP32 implementation.
                model.to_empty(device=self.device)
                model.load_state_dict(weights, strict=True)
                # The reference keeps parameter flags intact under inference_mode.
                # Changing those flags can select a different CPU matrix kernel.
                self._model = model.eval()
            return self._model

    def embed(self, chain: Chain) -> np.ndarray:
        """Return an [observed residues, 1280] float16 ESM-2 embedding."""
        import torch

        # The cache key assumes standard encoder precision. Do not let a
        # surrounding mixed-precision training loop change stored features.
        # ESM's rotary embedding cache depends on sequence length. Serialize
        # calls when an application serves multiple requests from this object.
        with self._lock, torch.autocast(torch.device(self.device).type, enabled=False):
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

    def save_embedding(self, chain: Chain, path: str | Path) -> None:
        """Compute and save ESM-2 features for reuse. Existing files are protected."""
        from ._cache import save

        destination = Path(path)
        if destination.exists():
            raise FileExistsError(destination)
        save(destination, chain, self.embed(chain), ESM_SHA256)

    def logits(self, chain: Chain, embedding: np.ndarray | str | Path | None = None) -> np.ndarray:
        """Raw scores with one row per observed residue and one column per task.

        Paths created with save_embedding are checked against the sequence
        and observed positions. For arrays, verify this mapping yourself.
        Raw scores rank residues within one chain and task. They are uncalibrated.
        """
        return self._score(chain, embedding, None)

    def _score(self, chain: Chain, embedding, graph: Future[_Graph] | None) -> np.ndarray:
        if embedding is None:
            embedding = self.embed(chain)
        elif isinstance(embedding, (str, Path)):
            from ._cache import load

            embedding = load(Path(embedding), chain, ESM_SHA256)
        values = np.asarray(embedding)
        if values.shape != (len(chain), 1280) or values.dtype.kind != "f":
            raise ValueError(f"Expected a floating point embedding of shape ({len(chain)}, 1280).")
        if not np.isfinite(values).all() or np.max(np.abs(values)) > np.finfo(np.float16).max:
            raise ValueError("Embedding values must be finite and fit in float16.")

        import torch

        model = self._contact_model()
        device = next(model.parameters()).device
        arrays = features(chain) if graph is None else graph.result()
        arrays["esm"] = values.astype(np.float16, copy=False)
        with torch.inference_mode(), torch.autocast(device.type, enabled=False):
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
        self, chain: Chain, embedding: np.ndarray | str | Path | None = None
    ) -> list[dict[str, str | int | float]]:
        """Return JSON-compatible rows with chain identifiers, Cα coordinates and logits."""
        return self._rows(chain, self.logits(chain, embedding))

    @staticmethod
    def _rows(chain: Chain, scores: np.ndarray) -> list[_Row]:
        rows = []
        for i, (xyz, logits) in enumerate(zip(chain.ca, scores)):
            rows.append(
                {
                    "chain": chain.id,
                    "number": chain.numbers[i],
                    "insertion": chain.insertions[i],
                    "residue": chain.residues[i],
                    "position": int(chain.polymer_positions[i]),
                    "x": float(xyz[0]),
                    "y": float(xyz[1]),
                    "z": float(xyz[2]),
                    **dict(zip(TASKS, logits.tolist())),
                }
            )
        return rows

    def _cached_path(self, chain: Chain, directory: Path | None) -> Path | None:
        if directory is None:
            return None
        from ._cache import cache_path

        directory.mkdir(parents=True, exist_ok=True)
        path = cache_path(directory, chain, ESM_SHA256)
        if not path.exists():
            try:
                self.save_embedding(chain, path)
            except FileExistsError:
                # Another worker finished first. Prediction checks the file on read.
                if not path.is_file():
                    raise
        return path

    def predict_many(
        self,
        items: Iterable[tuple[str, Chain]],
        *,
        workers: int = 0,
        cache_dir: str | Path | None = None,
    ) -> Iterator[tuple[str, Chain, list[_Row]]]:
        """Yield (name, chain, rows) in input order, with bounded CPU preparation.

        Give one (name, chain) per item. Zero workers runs serially. Positive
        values overlap construction of up to that many graphs with inference.
        Both models run on the calling thread, one chain at a time. A cache
        directory is optional and contains only checked sequence features.
        Each returned chain holds a snapshot of the input arrays, so a source
        iterator may reuse its coordinate buffer for the next conformation.
        """
        if type(workers) is not int or not 0 <= workers <= 32:
            raise ValueError("workers must be an integer between 0 and 32.")
        directory = None if cache_dir is None else Path(cache_dir).expanduser()
        source = ((name, _snapshot(chain)) for name, chain in items)
        if not workers:
            for name, chain in source:
                embedding = self._cached_path(chain, directory)
                yield name, chain, self.predict_chain(chain, embedding)
            return

        queue: deque[tuple[str, Chain, Future[_Graph]]] = deque()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="atlas") as pool:
            try:
                while True:
                    while len(queue) < workers:
                        try:
                            name, chain = next(source)
                        except StopIteration:
                            break
                        queue.append((name, chain, pool.submit(features, chain)))
                    if not queue:
                        return
                    name, chain, graph = queue.popleft()
                    path = self._cached_path(chain, directory)
                    scores = self._score(chain, path, graph)
                    del graph
                    yield name, chain, self._rows(chain, scores)
            finally:
                for _, _, pending in queue:
                    pending.cancel()

    def predict(
        self, path: str | Path, chain: str | None = None
    ) -> list[dict[str, str | int | float]]:
        """Read a PDB or mmCIF, scoring all eligible chains or one author chain ID."""
        return [row for item in read_chains(path, chain) for row in self.predict_chain(item)]
