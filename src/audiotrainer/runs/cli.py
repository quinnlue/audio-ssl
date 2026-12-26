"""``realssl`` command-line interface (single-run ``run`` for issue #3)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from audiotrainer.runs.execute import IdentityMismatchError
from audiotrainer.runs.spec import RunSpecValidationError, load_run_spec


def _pick_device(cpu_flag: bool) -> str:
    if cpu_flag:
        return "cpu"
    if not torch.cuda.is_available():
        print("No CUDA device available; pass --cpu to train on CPU", file=sys.stderr)
        raise SystemExit(2)
    return "cuda"


def _run_worker(
    config: Path,
    run_dir: Path,
    *,
    device: str,
    retry_failed: bool,
) -> int:
    log_path = run_dir / "stdout.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.worker",
        str(config),
        str(run_dir),
        "--device",
        device,
    ]
    if retry_failed:
        cmd.append("--retry-failed")
    with log_path.open("ab") as log_fp:
        proc = subprocess.run(cmd, stdout=log_fp, stderr=subprocess.STDOUT, check=False)
    return proc.returncode


def _print_human(config: Path, run_dir: Path, exit_code: int) -> None:
    result_path = run_dir / "result.json"
    status_path = run_dir / "status.json"
    state = "unknown"
    if status_path.exists():
        state = json.loads(status_path.read_text(encoding="utf-8")).get("state", state)
    print(f"started {config.name} -> {run_dir.name} ({state})")
    if result_path.exists():
        print(f"result {result_path}")


def cmd_run(args: argparse.Namespace) -> int:
    config = Path(args.config).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    try:
        spec = load_run_spec(config)
    except RunSpecValidationError as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": list(exc.messages)}))
        else:
            print("\n".join(exc.messages), file=sys.stderr)
        return 2

    run_dir = out / spec.name
    try:
        device = _pick_device(args.cpu)
    except SystemExit as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": "no_cuda"}))
        raise

    exit_code = _run_worker(
        config,
        run_dir,
        device=device,
        retry_failed=args.retry_failed,
    )
    status = {}
    if (run_dir / "status.json").exists():
        status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result_path = run_dir / "result.json"
    payload = {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "run_dir": str(run_dir),
        "state": status.get("state"),
        "result_json": str(result_path) if result_path.exists() else None,
    }
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        _print_human(config, run_dir, exit_code)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="realssl")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Train one run from a JSON config")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cpu", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--json", action="store_true")
    run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except IdentityMismatchError as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
