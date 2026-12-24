"""Time the local predictor on the bundled structure or your own receptor."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from partner_atlas import TASKS, Predictor, read_chains


def benchmark(structure, chain_id, predictor, repeat):
    """Time the Python API including structure parsing, features and row creation."""
    device = predictor.device
    on_gpu = device.startswith("cuda")

    def measure(cache):
        if on_gpu:
            torch.cuda.synchronize(device)
        start = perf_counter()
        (chain,) = read_chains(structure, chain_id)
        result = predictor.predict_chain(chain, embedding=cache)
        if on_gpu:
            torch.cuda.synchronize(device)
        return perf_counter() - start, result

    def matrix(rows):
        return np.array([[r[key] for key in TASKS] for r in rows])

    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    first, rows = measure(None)
    expected = matrix(rows)
    if not np.isfinite(expected).all():
        raise RuntimeError("Nonfinite prediction in the initial call.")
    times = {"encoder_and_contact": [], "checked_cache_and_contact": []}
    max_error = 0.0
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "embedding.safetensors"
        (chain,) = read_chains(structure, chain_id)
        predictor.save_embedding(chain, path)
        for i in range(repeat + 1):
            # Alternate call order and omit one warm-up pair.
            for label in list(times)[:: (-1 if i % 2 else 1)]:
                elapsed, result = measure(path if label == "checked_cache_and_contact" else None)
                observed = matrix(result)
                np.testing.assert_allclose(observed, expected, atol=2.0e-3, rtol=1.0e-4)
                max_error = max(max_error, float(np.max(np.abs(observed - expected))))
                if i:
                    times[label].append(elapsed)
    median = {name: float(np.median(values)) for name, values in times.items()}
    return {
        "residues": len(rows),
        "sequence_length": len(chain.sequence),
        "heavy_atoms": len(chain.xyz),
        "device": torch.cuda.get_device_name(device) if on_gpu else platform.machine(),
        "backend": device,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "trials_per_path": repeat,
        "first_uncached_seconds": first,
        "warm_median_seconds": median,
        "warm_seconds": times,
        "cache_speedup": median["encoder_and_contact"] / median["checked_cache_and_contact"],
        "max_logit_difference": max_error,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device) if on_gpu else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structure", type=Path)
    p.add_argument("--chain", default="A", help="Author chain ID (default A)")
    p.add_argument("--device", default="auto")
    p.add_argument("--esm-path", type=Path)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    if args.repeat < 1 or args.threads < 1:
        p.error("Repeat and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    model = Predictor(device=args.device, esm_path=args.esm_path)
    path = args.structure or files("partner_atlas").joinpath("example", "Q7WY78.pdb")
    print(json.dumps(benchmark(path, args.chain, model, args.repeat), indent=2))


if __name__ == "__main__":
    main()
