"""``realssl`` command-line interface (single-run ``run`` and ``eval``)."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

import torch

from audiotrainer.runs.execute import Action, IdentityMismatchError, plan_run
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
        worker = subprocess.Popen(
            cmd, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True
        )

        def forward(signum: int, _frame: object) -> None:
            worker.send_signal(signum)

        signals = (signal.SIGINT, signal.SIGTERM)
        handlers = {sig: signal.signal(sig, forward) for sig in signals}
        try:
            return worker.wait()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def cmd_run(args: argparse.Namespace) -> int:
    config = Path(args.config).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    try:
        spec = load_run_spec(config)
        if spec.devices != 1:
            raise RunSpecValidationError([
                f"{config}: devices={spec.devices} is unsupported by the single-run worker"
            ])
    except RunSpecValidationError as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": list(exc.messages)}))
        else:
            print("\n".join(exc.messages), file=sys.stderr)
        return 2

    run_dir = out / spec.name
    action = plan_run(spec, run_dir)
    status_path = run_dir / "status.json"
    if action in {Action.SKIP, Action.BUSY}:
        exit_code = 0
    elif action == Action.NEEDS_RETRY_FLAG and not args.retry_failed:
        prior = json.loads(status_path.read_text(encoding="utf-8"))
        exit_code = 3 if prior["state"] == "evals_failed" else 1
    else:
        try:
            device = _pick_device(args.cpu)
        except SystemExit:
            if args.json:
                print(json.dumps({"ok": False, "error": "no_cuda"}))
            raise
        if not args.json:
            print(f"starting {spec.name}", flush=True)
        exit_code = _run_worker(config, run_dir, device=device, retry_failed=args.retry_failed)

    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    result_path = run_dir / "result.json"
    payload = {
        "ok": exit_code == 0 and status.get("state") == "completed",
        "exit_code": exit_code,
        "run_dir": str(run_dir),
        "state": status.get("state"),
        "result_json": str(result_path) if result_path.exists() else None,
    }
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        print(f"{spec.name}: {status.get('state', 'unknown')}")
        if result_path.exists():
            print(f"result {result_path}")
    return exit_code


def _eval_worker(
    run_dir: Path,
    eval_files: list[Path],
    *,
    device: str,
    checkpoint: str,
) -> int:
    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.eval_worker",
        str(run_dir),
        "--device",
        device,
        "--checkpoint",
        checkpoint,
    ]
    for path in eval_files:
        cmd.extend(["--eval", str(path)])
    log_path = run_dir / "stdout.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_fp:
        worker = subprocess.Popen(
            cmd, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True
        )
        return worker.wait()


def cmd_eval(args: argparse.Namespace) -> int:
    from audiotrainer.evals.filespec import load_eval_file
    from audiotrainer.evals.runner import resolve_checkpoint
    from audiotrainer.runs.files import RunLock
    from audiotrainer.runs.spec import RunSpecValidationError as SpecError

    eval_files = [Path(item).expanduser().resolve() for item in args.eval]
    run_dirs = [Path(item).expanduser().resolve() for item in args.run_dirs]
    errors: list[str] = []
    requests = []
    for path in eval_files:
        try:
            request, _plugins = load_eval_file(path)
            requests.append(request)
        except SpecError as exc:
            errors.extend(exc.messages)
    names = [request.name for request in requests]
    if len(names) != len(set(names)):
        errors.append("duplicate eval names in --eval files")

    prepared: list[Path] = []
    skipped: list[dict] = []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            errors.append(f"{run_dir}: run folder not found")
            continue
        if not (run_dir / "config.json").is_file():
            errors.append(f"{run_dir}: missing config.json")
            continue
        if RunLock.is_held(run_dir):
            errors.append(f"{run_dir}: run is still training")
            continue
        status_path = run_dir / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("state") in {"running"} and RunLock.is_held(run_dir):
                errors.append(f"{run_dir}: run is still training")
                continue
        if resolve_checkpoint(run_dir, args.checkpoint) is None:
            skipped.append({"run_dir": str(run_dir), "reason": f"no usable {args.checkpoint} checkpoint"})
            continue
        prepared.append(run_dir)

    if errors:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}))
        else:
            print("\n".join(errors), file=sys.stderr)
        return 2

    try:
        device = _pick_device(args.cpu)
    except SystemExit:
        if args.json:
            print(json.dumps({"ok": False, "error": "no_cuda"}))
        raise

    results = []
    exit_code = 0
    if skipped:
        exit_code = 3
        for item in skipped:
            if not args.json:
                print(f"{item['run_dir']}: {item['reason']}", file=sys.stderr)
            results.append({**item, "exit_code": 3, "state": None})

    for run_dir in prepared:
        if not args.json:
            print(f"evaluating {run_dir.name}", flush=True)
        code = _eval_worker(
            run_dir, eval_files, device=device, checkpoint=args.checkpoint
        )
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        results.append(
            {
                "run_dir": str(run_dir),
                "exit_code": code,
                "state": status.get("state"),
            }
        )
        if code != 0:
            exit_code = code if exit_code == 0 else exit_code
            if code == 3:
                exit_code = 3
            elif exit_code != 3:
                exit_code = code

    payload = {"ok": exit_code == 0, "exit_code": exit_code, "runs": results}
    if args.json:
        print(json.dumps(payload, sort_keys=True))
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

    ev = sub.add_parser("eval", help="Score existing checkpoints")
    ev.add_argument("run_dirs", nargs="+", type=Path)
    ev.add_argument("--eval", dest="eval", action="append", required=True)
    ev.add_argument("--checkpoint", choices=("last", "best"), default="last")
    ev.add_argument("--cpu", action="store_true")
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_eval)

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
