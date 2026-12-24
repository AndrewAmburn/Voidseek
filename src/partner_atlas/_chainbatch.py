"""Bounded, request-local sequence reuse for the viewer's Score all action."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from .predictor import Predictor
from .report import score
from .structure import Chain

MAX_CHAINS = 16
MAX_SEQUENCE = 2048
MAX_TOTAL_SEQUENCE = 4096


def can_batch(chains: Sequence[Chain]) -> bool:
    """Check the complete file selection before running either model."""
    return (
        2 <= len(chains) <= MAX_CHAINS
        and len({c.id for c in chains}) == len(chains)
        and all(1 <= len(c) <= len(c.sequence) <= MAX_SEQUENCE for c in chains)
        and sum(len(c.sequence) for c in chains) <= MAX_TOTAL_SEQUENCE
    )


def score_all(predictor: Predictor, chains: Sequence[Chain], name: str) -> list[dict]:
    """Score parsed chains in file order, rebuilding every chain's geometry.

    Keep copies only for future exact matches within this request. Each saved
    row requires a second occurrence, bounding the cache at 2,048 FP16 rows
    (5 MiB), plus the current chain's working embedding.
    """
    if not can_batch(chains):
        raise ValueError(
            f"Score all requires 2–{MAX_CHAINS} distinct protein chains with at most "
            f"{MAX_SEQUENCE:,} sequence residues each and {MAX_TOTAL_SEQUENCE:,} in total."
        )
    # ESM-2 consumes the full sequence and extracts the observed rows. Also
    # require identical polymer numbering when only a partial sequence exists.
    keys = [
        (c.sequence, tuple(c.positions.tolist()), tuple(c.polymer_positions.tolist()))
        for c in chains
    ]
    remaining = Counter(keys)
    saved = {}
    reports = []
    for chain, key in zip(chains, keys, strict=True):
        remaining[key] -= 1
        if key in saved:
            embedding = saved[key].copy() if remaining[key] else saved.pop(key)
        else:
            embedding = predictor.embed(chain)
            if embedding.shape != (len(chain), 1280) or embedding.dtype != np.float16:
                raise ValueError("Expected 1,280 FP16 sequence features per observed residue.")
            if remaining[key]:
                saved[key] = embedding.copy()
        reports.append(score(predictor, chain, name, embedding=embedding))
        del embedding
    return reports
