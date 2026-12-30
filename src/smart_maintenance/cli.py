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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smart-maintenance", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    dl = sub.add_parser("download-data", help="download and verify the NASA C-MAPSS dataset")
    dl.add_argument("--archive", type=Path, help="use an already downloaded CMAPSSData.zip")
    dl.add_argument("--force", action="store_true", help="re-download even if present")
    dl.set_defaults(func=_cmd_download)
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
