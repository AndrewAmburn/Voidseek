"""Exports shared by the browser and command line."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from . import TASKS, Predictor, read_chains

EXAMPLE = Path(__file__).with_name("example")
MODEL_ID = "atlas-v0.1"
LABELS = {
    "protein": "Protein",
    "small_molecule": "Small molecule",
    "cofactor": "Cofactor",
    "metal": "Metal",
    "peptide": "Peptide",
    "nucleic_acid": "Nucleic acid",
    "carbohydrate": "Carbohydrate",
    "water_bridge": "Water bridge",
}


def score(predictor: Predictor, chain, name: str, embedding=None) -> dict:
    """Report uncalibrated logits in observed residue order."""
    rows = predictor.predict_chain(chain, embedding=embedding)
    warnings = []
    if not chain.has_full_sequence:
        warnings.append("Polymer sequence unavailable. ESM-2 used the observed residues only.")
    elif len(chain.sequence) != len(chain):
        warnings.append("ESM-2 used the polymer sequence. Only observed residues are scored.")
    return {
        "name": name,
        "model": MODEL_ID,
        "chain": chain.id,
        "score_type": "logit",
        "tasks": [{"id": t, "label": LABELS[t]} for t in TASKS],
        "residues": [
            {
                "chain": r["chain"],
                "num": r["number"],
                "icode": r["insertion"],
                "aa": r["residue"],
                "position": r["position"],
                "ca": [r[k] for k in ("x", "y", "z")],
                "scores": [r[t] for t in TASKS],
            }
            for r in rows
        ],
        "warnings": warnings,
    }


def example(predictor: Predictor) -> dict:
    chain = read_chains(EXAMPLE / "Q7WY78.pdb", "A")[0]
    data = np.load(EXAMPLE / "embedding.npy", allow_pickle=False)
    return score(predictor, chain, "Q7WY78.pdb", data)


def cell(text: str) -> str:
    """Keep text supplied by the input file inert in spreadsheet software."""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def export(results: list[dict], path: Path) -> None:
    """Create a CSV or JSON file, leaving an existing result untouched."""
    if path.suffix.lower() not in (".csv", ".json"):
        raise ValueError("Use a .csv or .json output path.")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            if path.suffix.lower() == ".json":
                json.dump(results, f, indent=2, allow_nan=False)
                f.write("\n")
            else:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "structure",
                        "chain",
                        "number",
                        "insertion",
                        "residue",
                        "position",
                        "x",
                        "y",
                        "z",
                        *TASKS,
                    ]
                )
                for result in results:
                    for r in result["residues"]:
                        writer.writerow(
                            [
                                cell(result["name"]),
                                cell(r["chain"]),
                                r["num"],
                                cell(r["icode"]),
                                r["aa"],
                                r["position"],
                                *r["ca"],
                                *r["scores"],
                            ]
                        )
        path.hardlink_to(tmp)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
