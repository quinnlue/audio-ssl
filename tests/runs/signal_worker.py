"""Worker subprocess with test-only pause injection (not production API)."""

from __future__ import annotations

import os

import audiotrainer.synthetic_data  # noqa: F401
from audiotrainer.runs import execute as execute_mod
from audiotrainer.runs.worker import main as worker_main

from tests.runs.pause_harness import pause_callbacks

_orig_build = execute_mod._build_trainer


def _build_trainer_with_pause(*args, **kwargs):
    extras = list(kwargs.pop("extra_callbacks", []))
    extras.extend(pause_callbacks())
    return _orig_build(*args, extra_callbacks=extras, **kwargs)


execute_mod._build_trainer = _build_trainer_with_pause

if __name__ == "__main__":
    if os.environ.get("EXIT_AFTER_EVAL_RECORD"):
        from audiotrainer.evals import callback, runner
        from audiotrainer.evals.records import write_result

        def write_then_exit(run_dir, record):
            write_result(run_dir, record)
            os._exit(92)

        callback.write_result = runner.write_result = write_then_exit
    raise SystemExit(worker_main())
