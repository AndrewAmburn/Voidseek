"""Compare serial and overlapped prediction on a local set of structures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from partner_atlas import TASKS, Predictor, read_chains


def run(model, paths, chain_id, workers):
    """Score whole structures in order and return IDs and a compact score matrix."""
    items = ((str(p), chain) for p in paths for chain in read_chains(p, chain_id))
    cuda = model.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize(model.device)
    start = perf_counter()
    results = list(model.predict_many(items, workers=workers))
    if cuda:
        torch.cuda.synchronize(model.device)
    elapsed = perf_counter() - start
    keys = [
        (name, chain.id, tuple((r["number"], r["insertion"]) for r in rows))
        for name, chain, rows in results
    ]
    scores = np.array([[r[t] for t in TASKS] for _, _, rows in results for r in rows])
    return elapsed, keys, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("structures", type=Path, nargs="+")
    p.add_argument("--esm-path", type=Path)
    p.add_argument("--chain")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--block-size", type=int, default=32)
    cfg = p.parse_args()
    if cfg.workers < 1 or cfg.block_size < 1:
        p.error("Use a positive worker count and block size.")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    model = Predictor(device=cfg.device, esm_path=cfg.esm_path)
    for w in (0, cfg.workers):
        run(model, cfg.structures[:1], cfg.chain, w)
    blocks = []
    maximum = 0.0
    n = 0
    for i, start in enumerate(range(0, len(cfg.structures), cfg.block_size)):
        paths = cfg.structures[start : start + cfg.block_size]
        order = (0, cfg.workers) if i % 2 == 0 else (cfg.workers, 0)
        timed = {w: run(model, paths, cfg.chain, w) for w in order}
        a, ids, x = timed[0]
        b, other, y = timed[cfg.workers]
        if ids != other:
            raise RuntimeError("The two runs returned different chains or residue IDs.")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RuntimeError("Nonfinite scores.")
        np.testing.assert_allclose(x, y, atol=2.0e-3, rtol=1.0e-4)
        maximum = max(maximum, float(np.abs(x - y).max()))
        n += len(ids)
        blocks.append(
            {"chains": len(ids), "first_workers": order[0], "serial_s": a, "overlap_s": b}
        )
    serial = sum(b["serial_s"] for b in blocks)
    overlap = sum(b["overlap_s"] for b in blocks)
    print(
        json.dumps(
            {
                "device": model.device,
                "workers": cfg.workers,
                "chains": n,
                "torch": str(torch.__version__),
                "serial_s": serial,
                "overlap_s": overlap,
                "throughput_ratio": serial / overlap,
                "max_abs_difference": maximum,
                "blocks": blocks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
