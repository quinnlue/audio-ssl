"""CLI adapters for checking local audio splits and showing what a run trains on."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_data_parser(subparsers) -> None:
    data = subparsers.add_parser("data", help="Inspect local audio datasets")
    sub = data.add_subparsers(dest="data_command", required=True)
    check = sub.add_parser("check", help="Validate saved audio splits")
    check.add_argument("directories", nargs="+", type=Path)
    check.add_argument("--sample", type=int, help="Decode only the first N rows of each split")
    check.add_argument("--json", action="store_true")
    check.set_defaults(func=cmd_data_check)
    mix = sub.add_parser("mix", help="Show what a config's filters and weights train on")
    mix.add_argument("config", type=Path)
    mix.add_argument("--json", action="store_true")
    mix.set_defaults(func=cmd_data_mix)


def cmd_data_mix(args: argparse.Namespace) -> int:
    """Print what ``<run>/data/summary.json`` would hold, without training."""
    from audiossl.data.mixture import format_summary
    from audiotrainer.audio_data import LocalAudioSource
    from audiotrainer.data import run_positions

    from .spec import load_run_spec

    try:
        spec = load_run_spec(args.config)
        if not isinstance(spec.data, LocalAudioSource):
            raise ValueError(
                f"{args.config}: data.type={spec.data.type_name!r}, expected 'mixture' or 'audio'"
            )
        summary = spec.data.summary(run_positions(spec.train, spec.devices))
    except Exception as exc:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(exc, file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2) if args.json else format_summary(summary))
    return 0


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
