"""Subprocess entry point: run evals on one finished run folder."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from audiotrainer.evals.filespec import load_eval_file
from audiotrainer.evals.launch import clear_work_folders
from audiotrainer.evals.runner import evals_failed, resolve_checkpoint, run_evals_on_folder
from audiotrainer.runs.execute import RunResult, _StopController, _utc_now
from audiotrainer.runs.files import RunLock, write_json_atomic
from audiotrainer.runs.spec import (
    EvalRequest,
    RunSpec,
    RunSpecValidationError,
    load_run_spec_from_run_folder,
)
from audiotrainer.runs.stop import read_stop_request

STOPPED_EXIT = 4


def _state_after(
    result: RunResult, evals: dict[str, Any], finished: list[EvalRequest], spec: RunSpec,
) -> str:
    """The run's state once ``finished`` have new results. Only an ended run changes state."""
    if result.state == "evals_failed":
        pending = any(
            (evals.get(item.name) or {}).get("state") != "completed" for item in spec.evals
        )
        failed = any((entry or {}).get("state") == "failed" for entry in evals.values())
        return "evals_failed" if pending or failed else "completed"
    if result.state in {"completed", "evaluating"}:
        if evals_failed(evals, finished):
            return "evals_failed"
        if result.state == "evaluating":
            return "completed"
    return result.state


def execute_eval(
    run_dir: Path,
    requests: list[EvalRequest],
    *,
    plugins: list[str],
    device: str,
    checkpoint: str,
    spec: RunSpec | None = None,
) -> int:
    lock = RunLock(run_dir)
    try:
        lock.acquire()
    except RuntimeError:
        print(f"{run_dir}: run lock is held; refusing to eval a live run", file=sys.stderr)
        return 2

    stop = _StopController()
    stop.install()
    try:
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        state = status.get("state")
        if state in {"running", "evaluating"} and not (run_dir / "result.json").exists():
            print(f"{run_dir}: run is still training", file=sys.stderr)
            return 2
        if resolve_checkpoint(run_dir, checkpoint) is None:  # type: ignore[arg-type]
            print(f"{run_dir}: no usable {checkpoint} checkpoint", file=sys.stderr)
            return 3

        clear_work_folders(run_dir)
        spec = spec or load_run_spec_from_run_folder(run_dir)
        before = read_stop_request(run_dir)  # A stopped run can still be scored.

        def show(name: str | None) -> None:
            if status:
                status["current_eval"] = name
                status["updated_at"] = _utc_now()
                write_json_atomic(status_path, status)

        def should_stop() -> bool:
            return stop.requested or read_stop_request(run_dir) not in (None, before)

        summaries, done = run_evals_on_folder(
            run_dir,
            requests,
            device=device,
            checkpoint=checkpoint,  # type: ignore[arg-type]
            spec=spec,
            plugins=plugins,
            on_status=show,
            should_stop=should_stop,
        )
        if (run_dir / "result.json").exists():
            result = RunResult.load(run_dir)
            evals = {**result.evals, **summaries}
            new_state = result.state
            finished = [request for request in requests if request.name in summaries]
            if finished:
                new_state = _state_after(result, evals, finished, spec)
            updated = {**result.to_json(), "evals": evals, "state": new_state}
            if new_state == "completed":
                updated["error"] = None
            write_json_atomic(run_dir / "result.json", updated)
            if status:
                status["state"] = new_state
                if new_state == "completed":
                    status["error"] = None
                show(None)
        if not done:
            print(f"{run_dir}: stopped before every eval had run", file=sys.stderr)
            return STOPPED_EXIT
        return 0 if not evals_failed(summaries, requests) else 3
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        stop.restore()
        lock.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audiotrainer.runs.eval_worker")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--eval", dest="evals", action="append", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--trust-code", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    from audiotrainer.hub.download import verify_downloaded_run
    from audiotrainer.hub.format import HubError

    requests: list[EvalRequest] = []
    plugins: list[str] = []
    spec = None
    try:
        if verify_downloaded_run(run_dir, trust_code=args.trust_code):
            spec = load_run_spec_from_run_folder(run_dir)
            plugins.extend(spec.plugin_entries)
        for eval_path in args.evals:
            request, entries = load_eval_file(
                eval_path, run_plugins=spec.plugins if spec else (),
            )
            requests.append(request)
            plugins.extend(entry for entry in entries if entry not in plugins)
    except RunSpecValidationError as exc:
        print("\n".join(exc.messages), file=sys.stderr)
        return 2
    except (HubError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if len({request.name for request in requests}) != len(requests):
        print("duplicate eval names in --eval files", file=sys.stderr)
        return 2
    return execute_eval(
        run_dir, requests, plugins=plugins, device=args.device, checkpoint=args.checkpoint, spec=spec
    )


if __name__ == "__main__":
    raise SystemExit(main())
