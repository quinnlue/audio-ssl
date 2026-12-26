"""Subprocess entry point: run evals on one finished run folder."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from audiotrainer.evals.filespec import load_eval_file
from audiotrainer.evals.runner import (
    evals_failed,
    load_run_spec_from_folder,
    resolve_checkpoint,
    run_evals_on_folder,
)
from audiotrainer.runs.execute import RunResult, _utc_now
from audiotrainer.runs.files import RunLock, write_json_atomic
from audiotrainer.runs.spec import EvalRequest, RunSpecValidationError


def execute_eval(
    run_dir: Path,
    requests: list[EvalRequest],
    *,
    device: str,
    checkpoint: str,
) -> int:
    lock = RunLock(run_dir)
    try:
        lock.acquire()
    except RuntimeError:
        print(f"{run_dir}: run lock is held; refusing to eval a live run", file=sys.stderr)
        return 2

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

        spec = load_run_spec_from_folder(run_dir)
        summaries = run_evals_on_folder(
            run_dir,
            requests,
            device=device,
            checkpoint=checkpoint,  # type: ignore[arg-type]
            spec=spec,
            status=status if status else None,
        )
        result = None
        if (run_dir / "result.json").exists():
            result = RunResult.load(run_dir)
            evals = dict(result.evals)
            evals.update(summaries)
            new_state = result.state
            if result.state in {"completed", "evaluating", "evals_failed"}:
                if result.state == "evals_failed":
                    config_names = [item.name for item in spec.evals]
                    pending = [
                        name
                        for name in config_names
                        if (evals.get(name) or {}).get("state") != "completed"
                    ]
                    any_failed = any(
                        (entry or {}).get("state") == "failed" for entry in evals.values()
                    )
                    if not pending and not any_failed and not evals_failed(evals, requests):
                        new_state = "completed"
                elif evals_failed(summaries, requests):
                    new_state = "evals_failed"
                elif result.state == "evaluating":
                    new_state = "completed"
            updated = result.to_json()
            updated["evals"] = evals
            updated["state"] = new_state
            if new_state == "completed":
                updated["error"] = None
            write_json_atomic(run_dir / "result.json", updated)
            if status:
                status["state"] = new_state
                status["current_eval"] = None
                status["updated_at"] = _utc_now()
                if new_state == "completed":
                    status["error"] = None
                write_json_atomic(status_path, status)
            return 0 if not evals_failed(summaries, requests) else 3
        return 0 if not evals_failed(summaries, requests) else 3
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        lock.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audiotrainer.runs.eval_worker")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--eval", dest="evals", action="append", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    requests: list[EvalRequest] = []
    try:
        for eval_path in args.evals:
            request, _plugins = load_eval_file(eval_path)
            requests.append(request)
    except RunSpecValidationError as exc:
        print("\n".join(exc.messages), file=sys.stderr)
        return 2
    return execute_eval(
        run_dir, requests, device=args.device, checkpoint=args.checkpoint
    )


if __name__ == "__main__":
    raise SystemExit(main())
