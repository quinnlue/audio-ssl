"""Subprocess entry point for one training run."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import audiotrainer.synthetic_data  # noqa: F401
from audiotrainer.runs.execute import execute_run
from audiotrainer.runs.files import may_write_run_artifacts, write_json_atomic
from audiotrainer.runs.spec import RunSpecValidationError, load_run_spec, run_identity

_SCHEMA = 1


def _write_invalid_run(
    run_dir: Path,
    name: str,
    message: str,
    *,
    expected_identity: str | None = None,
) -> None:
    if not may_write_run_artifacts(run_dir, expected_identity=expected_identity):
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": _SCHEMA,
        "name": name,
        "state": "failed",
        "attempt": 0,
        "devices": 1,
        "pid": None,
        "started_at": None,
        "updated_at": None,
        "optimizer_step": 0,
        "total_optimizer_steps": None,
        "current_eval": None,
        "error": {
            "type": "RunSpecValidationError",
            "message": message,
            "traceback_tail": "",
            "log": "stdout.log",
        },
    }
    write_json_atomic(run_dir / "status.json", payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audiotrainer.runs.worker")
    parser.add_argument("config", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)

    run_dir = args.run_dir.expanduser().resolve()
    expected_identity: str | None = None
    try:
        spec = load_run_spec(args.config)
        expected_identity = run_identity(spec)
    except RunSpecValidationError as exc:
        _write_invalid_run(run_dir, run_dir.name, "\n".join(exc.messages))
        return 2
    except Exception as exc:  # noqa: BLE001
        _write_invalid_run(run_dir, run_dir.name, str(exc))
        return 2

    try:
        _, code = execute_run(
            spec,
            run_dir,
            device=args.device,
            retry_failed=args.retry_failed,
        )
        return code
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
