"""Run evals against a run folder, each in the eval process."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch

import audiotrainer.synthetic_data  # noqa: F401
from audiotrainer.evals.launch import run_eval_processes
from audiotrainer.evals.records import (
    new_record,
    step_row,
    stored_record as match_record,
    summarize,
    write_result,
    write_step_row,
)
from audiotrainer.evals.weights import read_checkpoint_step
from audiotrainer.plugins import Eval
from audiotrainer.runs.inputs import checkpoint_sha256
from audiotrainer.runs.spec import (
    EvalRequest,
    RunSpec,
    eval_entry,
    load_run_spec_from_run_folder,
)

CheckpointChoice = Literal["last", "best"]


def _never() -> bool:
    return False


def checkpoint_relpath(choice: CheckpointChoice) -> str:
    if choice == "best":
        return "checkpoints/best.pt"
    return "checkpoints/last.pt"


def resolve_checkpoint(run_dir: Path, choice: CheckpointChoice) -> Path | None:
    path = run_dir / checkpoint_relpath(choice)
    if path.is_file():
        return path
    if choice == "last":
        export = run_dir / "checkpoints" / "model.safetensors"
        if export.is_file():
            return export
    return None


def checkpoint_meta(run_dir: Path, path: Path, step: int | None = None) -> dict[str, Any]:
    """How a result names the checkpoint it belongs to."""
    return {
        "path": path.relative_to(run_dir).as_posix(),
        "optimizer_step": read_checkpoint_step(path) if step is None else step,
        "sha256": checkpoint_sha256(path),
    }


def probe_fingerprint(
    request: EvalRequest, spec: RunSpec, plugins: Sequence[str] | None = None, *,
    should_stop: Callable[[], bool] = _never,
) -> str | None:
    """Check a cache candidate without executing custom fingerprint code here."""
    eval_obj = request.eval
    if (
        getattr(type(eval_obj), "fingerprint", None) is Eval.fingerprint
        and not (eval_obj.resolve_data and getattr(eval_obj, "data", None) is None)
    ):
        return ""
    result = None

    def receive(index: int, record: dict[str, Any]) -> None:
        nonlocal result
        result = record["fingerprint"]

    # Run planning is read-only and can happen without holding the run lock.
    with tempfile.TemporaryDirectory() as directory:
        run_eval_processes(
            [{"name": request.name, "eval": eval_entry(request)}],
            job={
                "plugins": list(spec.plugin_entries if plugins is None else plugins),
                "spec": spec.to_json(), "run_dir": directory, "fingerprint_only": True,
            },
            run_dir=Path(directory), device=torch.device("cpu"), on_record=receive,
            on_start=lambda index: None, on_death=lambda index, error: None,
            should_stop=should_stop,
        )
    return result


def stored_record(
    run_dir: Path, request: EvalRequest, checkpoint: dict[str, Any], spec: RunSpec, *,
    reuse_failed: bool = False, plugins: Sequence[str] | None = None,
    should_stop: Callable[[], bool] = _never,
) -> dict[str, Any] | None:
    return match_record(
        run_dir, request, checkpoint,
        lambda: probe_fingerprint(request, spec, plugins, should_stop=should_stop),
        reuse_failed=reuse_failed,
    )


def score_requests(
    requests: Sequence[EvalRequest],
    *,
    spec: RunSpec,
    plugins: Sequence[str],
    run_dir: Path,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    device: torch.device,
    on_record: Callable[[EvalRequest, dict[str, Any]], None],
    on_start: Callable[[EvalRequest], None] | None = None,
    on_wait: Callable[[], None] | None = None,
    should_stop: Callable[[], bool] = _never,
    smoke: bool = False,
) -> bool:
    """Run ``requests`` in the eval process. Every one that ends gives one record.

    Returns false when ``should_stop`` ended the work; the evals left have no record.
    """
    if not requests:
        return True
    started = [time.monotonic()]

    def begin(index: int) -> None:
        started[0] = time.monotonic()
        print(f"eval {requests[index].name}", flush=True)
        if on_start is not None:
            on_start(requests[index])

    def finish(index: int, record: dict[str, Any]) -> None:
        if record["state"] != "completed":
            error = record["error"]
            print(
                f"eval {record['name']} failed: {error['type']}: {error['message']} "
                f"(see {record['log']})", flush=True,
            )
        on_record(requests[index], record)

    def die(index: int, error: dict[str, Any]) -> None:
        record = new_record(requests[index], checkpoint)
        record["error"] = error
        record["seconds"] = time.monotonic() - started[0]
        finish(index, record)

    return run_eval_processes(
        [{"name": request.name, "eval": eval_entry(request)} for request in requests],
        job={
            "plugins": list(plugins),
            "spec": spec.to_json(),
            "run_dir": str(run_dir),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint": checkpoint,
            "device": device.type,  # The process sees only the GPU it should use.
            "smoke": smoke,
        },
        run_dir=run_dir,
        device=device,
        on_start=begin,
        on_record=finish,
        on_death=die,
        should_stop=should_stop,
        on_wait=on_wait,
    )


def run_evals_on_folder(
    run_dir: str | Path,
    requests: Sequence[EvalRequest],
    *,
    device: str | torch.device,
    checkpoint: CheckpointChoice = "last",
    smoke: bool = False,
    spec: RunSpec | None = None,
    plugins: Sequence[str] | None = None,
    reuse_failed: bool = False,
    log_steps: bool = False,
    on_status: Callable[[str | None], None] | None = None,
    should_stop: Callable[[], bool] = _never,
) -> tuple[dict[str, Any], bool]:
    """Score one run folder, reusing results that are still up to date.

    Returns the summaries for ``result.json`` by eval name, and whether every request
    has one: a stop leaves some out. ``plugins`` are the entries that define the evals,
    by default the run's. With ``log_steps`` a new result also replaces this step's line
    in the step log of an ``every_n_steps`` eval. Does not take the run lock; the caller must hold it.
    """
    run_dir = Path(run_dir).resolve()
    spec = spec or load_run_spec_from_run_folder(run_dir)
    path = resolve_checkpoint(run_dir, checkpoint)
    if path is None:
        raise FileNotFoundError(f"run {run_dir} has no usable {checkpoint} checkpoint")
    meta = checkpoint_meta(run_dir, path)
    status = on_status or (lambda name: None)
    summaries: dict[str, Any] = {}

    def collect(request: EvalRequest, record: dict[str, Any]) -> None:
        if log_steps and request.every_n_steps is not None:
            write_step_row(run_dir, request.name, step_row(record))
        summaries[request.name] = summarize(record)

    todo = []
    for request in requests:
        record = stored_record(
            run_dir, request, meta, spec, reuse_failed=reuse_failed, plugins=plugins,
            should_stop=should_stop,
        )
        if record is None:
            todo.append(request)
        else:
            collect(request, record)

    def save(request: EvalRequest, record: dict[str, Any]) -> None:
        write_result(run_dir, record)
        collect(request, record)

    current: list[str | None] = [None]

    def start(request: EvalRequest) -> None:
        current[0] = request.name
        status(request.name)

    try:
        done = score_requests(
            todo, spec=spec, plugins=spec.plugin_entries if plugins is None else plugins,
            run_dir=run_dir, checkpoint_path=path, checkpoint=meta,
            device=torch.device(device), on_record=save, on_start=start,
            on_wait=lambda: status(current[0]), should_stop=should_stop, smoke=smoke,
        )
    finally:
        status(None)
    return summaries, done


def evals_failed(summaries: dict[str, Any], requests: Sequence[EvalRequest]) -> bool:
    return any(
        (summaries.get(request.name) or {}).get("state") != "completed" for request in requests
    )


__all__ = [
    "checkpoint_meta",
    "checkpoint_relpath",
    "evals_failed",
    "resolve_checkpoint",
    "run_evals_on_folder",
    "score_requests",
]
