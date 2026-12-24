"""Command-line interface for local contact ranking."""

from __future__ import annotations

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

from . import Predictor, read_chains
from .report import example, export, make_report


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="partner-atlas",
        description="Rank residues for eight types of molecular contact, one chain at a time.",
    )
    root.add_argument("--version", action="version", version=version("partner-atlas"))
    actions = root.add_subparsers(dest="action", required=True)
    predict = actions.add_parser("predict", help="Score one or more local PDB or mmCIF files.")
    predict.add_argument("structures", nargs="+", type=Path)
    predict.add_argument(
        "--chain", help="Select an author chain ID. Defaults to all eligible chains."
    )
    predict.add_argument(
        "--cache-dir",
        type=Path,
        help="Optionally store and reuse checked ESM-2 features for matching chain sequences and positions.",
    )
    demo = actions.add_parser("example", help="Score the bundled example offline.")
    predict.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU threads for overlapping graph preparation with prediction (default: serial).",
    )
    serve = actions.add_parser("serve", help="Start a private viewer on 127.0.0.1.")
    serve.add_argument("--port", default=0, type=int, help="0 selects a free local port.")
    serve.add_argument("--no-browser", action="store_true")
    fetch = actions.add_parser("fetch", help="Download and verify ESM-2 650M (about 2.6 GB).")
    for cmd in (predict, serve, fetch):
        cmd.add_argument("--esm-path", type=Path, help="Location of the ESM-2 safetensors file.")
    for cmd in (predict, demo):
        cmd.add_argument("--out", required=True, type=Path, help="New .csv or .json file.")
    for cmd in (predict, demo, serve):
        cmd.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    return root


def _reports(args, model):
    if args.action == "example":
        yield example(model)
        return
    if len({p.name for p in args.structures}) != len(args.structures):
        raise ValueError("Use distinct input filenames to avoid ambiguous exports.")
    items = ((p.name, chain) for p in args.structures for chain in read_chains(p, args.chain))
    for name, chain, rows in model.predict_many(
        items, workers=args.workers, cache_dir=args.cache_dir
    ):
        yield make_report(name, chain, rows)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.action == "fetch":
            from .download import fetch_encoder

            print(fetch_encoder(args.esm_path))
            return 0
        if args.action == "serve" and not 0 <= args.port <= 65535:
            raise ValueError("Port must be between 0 and 65535.")
        if args.action != "serve":
            if args.out.exists():
                raise FileExistsError(f"Output already exists. Choose a new path for {args.out}.")
            if args.out.suffix.lower() not in {".csv", ".json"}:
                raise ValueError("Use a .csv or .json output path.")
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        model = Predictor(device=args.device, esm_path=getattr(args, "esm_path", None))
        if args.action == "serve":
            from .server import serve

            serve(model, args.port, not args.no_browser)
            return 0
        chains = residues = 0

        def reports():
            nonlocal chains, residues
            for result in _reports(args, model):
                for warning in result["warnings"]:
                    print(f"{result['name']} [{result['chain']}]: {warning}", file=sys.stderr)
                chains += 1
                residues += len(result["residues"])
                yield result

        export(reports(), args.out)
        print(f"Wrote {residues} residues from {chains} chain(s) to {args.out}")
        return 0
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        print(f"partner-atlas: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
