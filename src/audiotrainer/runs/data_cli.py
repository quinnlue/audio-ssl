"""CLI adapter for checking local audio splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_data_parser(subparsers) -> None:
    data = subparsers.add_parser("data", help="Inspect local audio datasets")
    sub = data.add_subparsers(dest="data_command", required=True)
    check = sub.add_parser("check", help="Validate saved audio splits")
    check.add_argument("directories", nargs="+", type=Path)
    check.add_argument("--sample", type=int, help="Decode only the first N rows of each split")
    check.add_argument("--json", action="store_true")
    check.set_defaults(func=cmd_data_check)


def cmd_data_check(args: argparse.Namespace) -> int:
    from audiossl.data.format import check_dataset

    exit_code = 0
    for directory in args.directories:
        try:
            result = check_dataset(directory, sample=args.sample)
        except Exception as exc:  # noqa: BLE001 - one bad split must not hide the others
            # An exception from a codec can contain multiple lines.
            error = " ".join(str(exc).splitlines())
            if args.json:
                print(json.dumps({"path": str(directory), "ok": False, "error": error}))
            else:
                print(f"{directory} invalid — {error}")
            exit_code = 2
        else:
            if args.json:
                print(json.dumps({"path": str(directory), "ok": True, **result}))
            else:
                print(
                    f"{directory} ok — {result['num_examples']} examples, "
                    f"{result['total_seconds']:.3f} s, {result['decoded_examples']} decoded"
                )
    return exit_code
