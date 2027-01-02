"""Command-line entry point for Smart Maintenance AI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from smart_maintenance import __version__


def _cmd_download(args: argparse.Namespace) -> int:
    from smart_maintenance.data.download import fetch_cmapss

    raw_dir = fetch_cmapss(archive=args.archive, force=args.force)
    print(f"C-MAPSS data ready in {raw_dir}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from smart_maintenance.training import train_subset

    for subset in args.subsets:
        result = train_subset(
            subset,
            models=tuple(args.models),
            confidence=args.confidence,
            track=not args.no_tracking,
            n_folds=args.folds,
        )
        print(f"\n{subset} leaderboard (test set, last cycle per engine)")
        print(result.leaderboard.round(3).to_string())
        status = "promoted to production" if result.promoted else "kept in staging"
        print(f"best: {result.best_model} -> {result.bundle_path} ({status})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from smart_maintenance.data.loader import load_split
    from smart_maintenance.serving import ModelBundle

    bundle = ModelBundle.load(args.bundle)
    fleet = bundle.predict_fleet(load_split(bundle.subset, "test"))
    fleet = fleet.sort_values("rul_lower").head(args.top)
    print(fleet.drop(columns="top_factors").round(1).to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smart-maintenance", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    dl = sub.add_parser("download-data", help="download and verify the NASA C-MAPSS dataset")
    dl.add_argument("--archive", type=Path, help="use an already downloaded CMAPSSData.zip")
    dl.add_argument("--force", action="store_true", help="re-download even if present")
    dl.set_defaults(func=_cmd_download)

    tr = sub.add_parser("train", help="train, evaluate and register RUL models")
    tr.add_argument("--subsets", nargs="+", default=["FD001"], metavar="FD00X")
    tr.add_argument(
        "--models",
        nargs="+",
        default=["linear", "xgboost"],
        choices=["linear", "xgboost", "lstm"],
    )
    tr.add_argument("--confidence", type=float, default=0.9)
    tr.add_argument("--folds", type=int, default=5, help="engine folds for cross-conformal")
    tr.add_argument("--no-tracking", action="store_true", help="skip MLflow logging")
    tr.set_defaults(func=_cmd_train)

    pr = sub.add_parser("predict", help="score the test fleet with a trained bundle")
    pr.add_argument("bundle", type=Path)
    pr.add_argument("--top", type=int, default=10, help="show the N most at-risk engines")
    pr.set_defaults(func=_cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
