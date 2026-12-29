"""Subprocess entry point for one training run."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import audiotrainer.synthetic_data  # noqa: F401
from audiotrainer.runs.check import execute_worker_smoke
from audiotrainer.runs.ddp import bind_rank_to_launcher, is_torchrun_rank
from audiotrainer.runs.execute import execute_run
from audiotrainer.runs.files import write_invalid_config_failure
from audiotrainer.runs.spec import RunSpecValidationError, load_run_spec


def main(argv: list[str] | None = None) -> int:
    if is_torchrun_rank():
        bind_rank_to_launcher()
    parser = argparse.ArgumentParser(prog="audiotrainer.runs.worker")
    parser.add_argument("config", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--accept-stale", action="store_true")
    parser.add_argument("--resume-stopped", action="store_true")
    parser.add_argument("--resume-request-id")
    parser.add_argument("--from-queue", action="store_true")
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=None,
        help="Miniature train/save/load and smoke evals for realssl check.",
    )
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    from audiotrainer.runs.activity import bind_run_dir, register_stack_dump

    bind_run_dir(run_dir)
    register_stack_dump(run_dir)
    try:
        spec = load_run_spec(args.config)
    except RunSpecValidationError as exc:
        write_invalid_config_failure(run_dir, run_dir.name, "\n".join(exc.messages))
        return 2
    except Exception as exc:  # noqa: BLE001
        write_invalid_config_failure(run_dir, run_dir.name, str(exc))
        return 2

    if args.smoke_steps is not None:
        try:
            execute_worker_smoke(
                spec,
                args.config,
                run_dir,
                device=args.device,
                steps=args.smoke_steps,
            )
            return 0
        except Exception:
            traceback.print_exc()
            return 1

    try:
        _, code = execute_run(
            spec,
            run_dir,
            device=args.device,
            retry_failed=args.retry_failed,
            accept_stale=args.accept_stale,
            resume_stopped=args.resume_stopped,
            resume_request_id=args.resume_request_id,
            allow_current_request=not args.from_queue,
        )
        return code
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    # Torchrun's callable launcher must return on success so it can report the
    # rank's completion through its multiprocessing result queue.
    code = main()
    if code:
        raise SystemExit(code)
