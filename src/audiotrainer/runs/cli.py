"""``realssl`` command-line interface: run, check, status, and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from audiotrainer.runs.check import check_runs, print_status
from audiotrainer.runs.config_tools import add_config_commands
from audiotrainer.runs.data_cli import add_data_parser
from audiotrainer.runs.execute import IdentityMismatchError
from audiotrainer.runs.queue import (
    QueueInputError,
    QueueStopped,
    ScheduledJob,
    queue_exit_code,
    run_jobs,
    run_queue,
    select_slots,
)
from audiotrainer.runs.spec import RunSpecValidationError
from audiotrainer.runs.stop import request_stop


def _pick_device(cpu_flag: bool) -> str:
    if cpu_flag:
        return "cpu"
    if not torch.cuda.is_available():
        print("No CUDA device available; pass --cpu to use CPU", file=sys.stderr)
        raise SystemExit(2)
    return "cuda"


def _print_input_errors(messages: list[str] | tuple[str, ...], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps({"ok": False, "errors": list(messages)}), flush=True)
    else:
        print("\n".join(messages), file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    try:
        results = run_queue(
            args.configs,
            out=args.out,
            gpus=args.gpus,
            cpu=args.cpu,
            cpu_slots=args.cpu_slots,
            retry_failed=args.retry_failed,
            accept_stale=args.accept_stale,
            resume_stopped=args.resume_stopped,
            grace=args.grace,
            json_output=args.json,
        )
    except QueueStopped as exc:
        return 128 + int(exc.signum)
    except (QueueInputError, RunSpecValidationError) as exc:
        messages = list(getattr(exc, "messages", [str(exc)]))
        _print_input_errors(messages, json_output=args.json)
        return 2
    except IdentityMismatchError as exc:
        _print_input_errors([str(exc)], json_output=args.json)
        return 2
    return queue_exit_code(results)


def cmd_stop(args: argparse.Namespace) -> int:
    failed = False
    kill_after = getattr(args, "kill_after", None)
    if kill_after is not None and (kill_after != kill_after or kill_after <= 0):
        print("--kill-after must be a number of seconds greater than 0", file=sys.stderr)
        return 2
    for path in args.run_dirs:
        folder = path.expanduser()
        if not ((folder / "status.json").is_file() or (folder / "config.json").is_file()):
            print(f"{path}: not a run folder (no status.json or config.json)", file=sys.stderr)
            failed = True
            continue
        try:
            if kill_after is None:
                request_stop(folder, args.reason)
                print(f"{path}: stop requested")
            else:
                from audiotrainer.runs.force_stop import force_stop_run

                if force_stop_run(folder, kill_after=float(kill_after), reason=args.reason) != 0:
                    failed = True
        except OSError as exc:
            print(f"{path}: cannot write stop_requested.json: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


def cmd_check(args: argparse.Namespace) -> int:
    try:
        _reports, code = check_runs(
            args.configs,
            smoke=args.smoke,
            steps=args.steps,
            cpu=args.cpu,
            cpu_slots=args.cpu_slots,
            gpus=args.gpus,
            json_output=args.json,
        )
        return code
    except (QueueInputError, RunSpecValidationError) as exc:
        messages = list(getattr(exc, "messages", [str(exc)]))
        _print_input_errors(messages, json_output=args.json)
        return 2


def cmd_status(args: argparse.Namespace) -> int:
    try:
        return print_status(args.out_dir, json_output=args.json)
    except QueueInputError as exc:
        _print_input_errors(list(exc.messages), json_output=args.json)
        return 2


def _eval_worker_command(
    run_dir: Path,
    eval_files: list[Path],
    *,
    device: str,
    checkpoint: str,
    trust_code: bool,
) -> list[str]:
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
    if trust_code:
        cmd.append("--trust-code")
    return cmd


def cmd_push(args: argparse.Namespace) -> int:
    from audiotrainer.hub.uploads import push_run
    from audiotrainer.runs.execute import _StopController
    from audiotrainer.runs.files import RunLock

    run = args.run_dir.expanduser().resolve()
    if not (run / "config.json").is_file():
        _print_input_errors([f"{run}: missing config.json"], json_output=False)
        return 2
    stop = _StopController()
    stop.install()
    try:
        with RunLock(run):
            ok = push_run(run, lambda: stop.requested)
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        _print_input_errors([f"{run}: {exc}"], json_output=False)
        return 2
    finally:
        stop.restore()
    if not ok:
        print(f"{run}: some checkpoints were not published. See hub.json.", file=sys.stderr)
        return 4 if stop.requested else 1
    print(f"{run}: checkpoints published")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from audiotrainer.evals.filespec import load_eval_file
    from audiotrainer.evals.runner import resolve_checkpoint
    from audiotrainer.runs.files import RunLock

    eval_files = [Path(item).expanduser().resolve() for item in args.eval]
    from audiotrainer.hub.download import MARKER, download_step
    from audiotrainer.hub.format import HubError
    from audiotrainer.hub.transport import open_hub

    errors: list[str] = []
    run_dirs: list[Path] = []
    downloaded: set[Path] = set()
    for item in dict.fromkeys(args.run_dirs):
        if not item.startswith("hf://"):
            run_dirs.append(Path(item).expanduser().resolve())
            continue
        if args.out is None or args.checkpoint != "last":
            errors.append("hf:// eval requires --out and uses the named step as the last checkpoint")
            continue
        try:
            path = download_step(
                open_hub(), item, args.out.expanduser(), trust_code=args.trust_code,
            )
        except HubError as exc:
            errors.append(str(exc))
        except Exception as exc:
            errors.append(f"Hub checkpoint download failed ({type(exc).__name__})")
        else:
            run_dirs.append(path)
            downloaded.add(path)
    run_dirs = list(dict.fromkeys(run_dirs))
    # Hub plugins can define the requested eval. Those eval files are built only
    # in their worker, after the downloaded sources pass the trust check.
    if any(not (path / MARKER).is_file() for path in run_dirs):
        requests = []
        for path in eval_files:
            try:
                request, _plugins = load_eval_file(path)
                requests.append(request)
            except RunSpecValidationError as exc:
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
            skipped.append(
                {
                    "run_dir": str(run_dir),
                    "reason": f"no usable {args.checkpoint} checkpoint",
                }
            )
            continue
        prepared.append(run_dir)

    if errors:
        if args.json:
            print(json.dumps({"ok": False, "errors": errors}))
        else:
            print("\n".join(errors), file=sys.stderr)
        return 2

    try:
        device, slots = select_slots(
            cpu=args.cpu,
            cpu_slots=args.cpu_slots,
            gpus=args.gpus,
        )
    except QueueInputError as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": list(exc.messages)}))
        else:
            print("\n".join(exc.messages), file=sys.stderr)
        return 2

    results: list[dict] = []
    exit_code = 0
    if skipped:
        exit_code = 3
        for item in skipped:
            if not args.json:
                print(f"{item['run_dir']}: {item['reason']}", file=sys.stderr)
            results.append({**item, "exit_code": 3, "state": None})

    if not prepared:
        payload = {"ok": exit_code == 0, "exit_code": exit_code, "runs": results}
        if args.json:
            print(json.dumps(payload, sort_keys=True))
        return exit_code

    jobs: list[ScheduledJob] = []
    for run_dir in prepared:
        jobs.append(
            ScheduledJob(
                name=str(run_dir),
                command=_eval_worker_command(
                    run_dir,
                    eval_files,
                    device=device,
                    checkpoint=args.checkpoint,
                    trust_code=args.trust_code,
                ),
                run_dir=run_dir,
                log_path=run_dir / "stdout.log",
            )
        )

    def on_start(job: ScheduledJob, _slot: str) -> None:
        if not args.json:
            print(f"evaluating {job.name}", flush=True)

    outcomes, stop_signum = run_jobs(jobs, slots, device=device, on_start=on_start)
    for run_dir, outcome in zip(prepared, outcomes, strict=True):
        code = outcome.returncode if outcome.returncode is not None else 1
        status_path = run_dir / "status.json"
        status = (
            json.loads(status_path.read_text(encoding="utf-8"))
            if status_path.exists()
            else {}
        )
        row = {
            "run_dir": str(run_dir),
            "exit_code": code,
            "state": status.get("state"),
        }
        results.append(row)
        if code != 0:
            if run_dir in downloaded:
                message = (f"{run_dir}: see stdout.log and evals/*.log for the error. "
                           "The Hub checkpoint does not contain datasets. If the eval needs data, "
                           "set data in the eval JSON to local datasets.")
                row["message"] = message
                if not args.json:
                    print(message, file=sys.stderr)
            if code == 3:
                exit_code = 3
            elif exit_code == 0:
                exit_code = int(code)

    if stop_signum is not None:
        exit_code = 128 + stop_signum
    payload = {"ok": exit_code == 0, "exit_code": exit_code, "runs": results}
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="realssl")
    sub = parser.add_subparsers(dest="command", required=True)
    add_config_commands(sub)

    run = sub.add_parser("run", help="Train one or more runs from JSON configs")
    run.add_argument("configs", nargs="+", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cpu", action="store_true")
    run.add_argument("--cpu-slots", type=int, default=None)
    run.add_argument("--gpus", type=str, default=None)
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--accept-stale", action="store_true", help="Accept changed run inputs")
    run.add_argument("--resume-stopped", action="store_true", help="Resume deliberately stopped runs")
    run.add_argument("--grace", type=float, default=120.0)
    run.add_argument("--json", action="store_true")
    run.set_defaults(func=cmd_run)

    stop = sub.add_parser("stop", help="Request a cooperative stop for one or more runs")
    stop.add_argument("run_dirs", nargs="+", type=Path)
    stop.add_argument("--reason")
    stop.add_argument(
        "--kill-after",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Wait this long for a cooperative stop, then end a hung run",
    )
    stop.set_defaults(func=cmd_stop)

    check = sub.add_parser("check", help="Validate configs and optionally smoke-run them")
    check.add_argument("configs", nargs="+", type=Path)
    check.add_argument("--smoke", choices=("all", "first", "none"), default="all")
    check.add_argument("--steps", type=int, default=3)
    check.add_argument("--cpu", action="store_true")
    check.add_argument("--cpu-slots", type=int, default=None)
    check.add_argument("--gpus", type=str, default=None)
    check.add_argument("--json", action="store_true")
    check.set_defaults(func=cmd_check)

    status = sub.add_parser("status", help="Show state of every run folder")
    status.add_argument("out_dir", type=Path)
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    ev = sub.add_parser("eval", help="Score existing checkpoints")
    ev.add_argument("run_dirs", nargs="+")
    ev.add_argument("--out", type=Path, help="Destination for pinned Hub checkpoint evals")
    ev.add_argument("--trust-code", action="store_true", help="Allow downloaded Hub plugins")
    ev.add_argument("--eval", dest="eval", action="append", required=True)
    ev.add_argument("--checkpoint", choices=("last", "best"), default="last")
    ev.add_argument("--cpu", action="store_true")
    ev.add_argument("--cpu-slots", type=int, default=None)
    ev.add_argument("--gpus", type=str, default=None)
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_eval)

    push = sub.add_parser("push", help="Publish saved checkpoints to the configured Hub repo")
    push.add_argument("run_dir", type=Path)
    push.set_defaults(func=cmd_push)

    add_data_parser(sub)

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
