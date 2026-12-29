"""Single-run planning and execution (issue #3)."""

from __future__ import annotations

import gc
import json
import os
import signal
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

import audiotrainer.synthetic_data  # noqa: F401 — register built-in data
from audiossl.config import AudioSSLTrainingConfig
from audiossl.config.run import RunConfig
from audiossl.modelling.model import AudioModel
from audiossl.pretrained.download import resolve_checkpoint
from audiossl.pretrained.registry import get_pretrained_spec
from audiossl.distributed import all_reduce_any, is_main
from audiossl.runtime import configure_runtime

from audiotrainer.build import build_trainer
from audiotrainer.callbacks import Callback, Checkpoint
from audiotrainer.data import run_positions
from audiotrainer.callbacks.checkpoint import _atomic_save
from audiotrainer.evals.launch import clear_work_folders
from audiotrainer.fingerprint import config_fingerprint
from audiotrainer.runs.activity import (
    RunActivity,
    register_stack_dump,
    stacks_registered,
)
from audiotrainer.runs.ddp import (
    assert_devices_available,
    collective_timeout,
    destroy_rank_process_group,
    init_rank_process_group,
    is_torchrun_rank,
    launch_training_ranks,
    rank_device,
)
from audiotrainer.runs.files import (
    RunLock,
    ensure_stdout_log,
    reset_metrics,
    truncate_metrics,
    write_attempt_record,
    write_json_atomic,
    write_text_atomic,
)
from audiotrainer.runs.inputs import (
    INPUTS_FILENAME,
    capture_data_fingerprint as _capture_data_fingerprint,
    capture_inputs,
    checkpoint_sha256,
    input_changes,
)
from audiotrainer.runs.processes import (
    announce_stack_signal,
    bind_run_dir,
    linux_start_time,
    register_run_process,
)
from audiotrainer.runs.stop import StopRequest, clear_stop_request, read_stop_request
from audiotrainer.runs.spec import (
    InitFromCheckpoint,
    InitFromPretrained,
    RunSpec,
    run_identity,
    with_device as _with_device,
)
from audiotrainer.state import TrainerState
from audiotrainer.step import StepContext
from audiotrainer.trainer import CooperativeTrainingStop, _run_file_logging


SCHEMA_VERSION = 1
WORKER_REFUSED_EXIT = 6
_RUN_STATES = (
    "pending", "running", "evaluating", "completed", "evals_failed", "failed", "interrupted", "stopped",
)
_TRACEBACK_TAIL_LINES = 40
_STATUS_MIN_INTERVAL_SEC = 10.0


class RunInterrupted(CooperativeTrainingStop):
    """Training stopped by SIGINT/SIGTERM after saving a checkpoint."""


class RunStopped(CooperativeTrainingStop):
    """Training stopped by an explicit request at a checkpoint-safe boundary."""


class IdentityMismatchError(Exception):
    """Existing run folder belongs to a different experiment identity."""


class Action(str, Enum):
    START = "start"
    RESUME = "resume"
    EVALS_ONLY = "evals_only"
    SKIP = "skip"
    BUSY = "busy"
    NEEDS_RETRY_FLAG = "needs_retry_flag"
    STOPPED = "stopped"
    STALE = "stale"
    INVALID = "invalid"


@dataclass(frozen=True)
class RunPlan:
    action: Action
    inputs: dict[str, Any] | None = None
    changes: tuple[str, ...] = ()
    error: str | None = None
    stop_request: StopRequest | None = None


@dataclass
class RunResult:
    schema_version: int
    name: str
    state: str
    identity: str
    config_fingerprint: str
    data_fingerprint: str
    optimizer_steps: int
    train_seconds: float
    final_train_metrics: dict[str, float]
    final_val_metrics: dict[str, float]
    best: dict[str, Any] | None
    evals: dict[str, Any]
    checkpoints: dict[str, str]
    error: dict[str, Any] | None
    stop_reason: str | None = None
    ended: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "name": self.name,
            "state": self.state,
            "identity": self.identity,
            "config_fingerprint": self.config_fingerprint,
            "data_fingerprint": self.data_fingerprint,
            "optimizer_steps": self.optimizer_steps,
            "train_seconds": self.train_seconds,
            "final_train_metrics": self.final_train_metrics,
            "final_val_metrics": self.final_val_metrics,
            "best": self.best,
            "evals": self.evals,
            "checkpoints": self.checkpoints,
            "error": self.error,
            **({"stop_reason": self.stop_reason} if self.state == "stopped" else {}),
        }
        if self.state == "stopped" and self.ended:
            payload["ended"] = self.ended
        return payload

    @classmethod
    def load(cls, run_dir: str | Path) -> RunResult:
        data = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))
        return cls(
            schema_version=int(data["schema_version"]),
            name=str(data["name"]),
            state=str(data["state"]),
            identity=str(data["identity"]),
            config_fingerprint=str(data["config_fingerprint"]),
            data_fingerprint=str(data["data_fingerprint"]),
            optimizer_steps=int(data["optimizer_steps"]),
            train_seconds=float(data["train_seconds"]),
            final_train_metrics=dict(data.get("final_train_metrics") or {}),
            final_val_metrics=dict(data.get("final_val_metrics") or {}),
            best=data.get("best"),
            evals=dict(data.get("evals") or {}),
            checkpoints=dict(data.get("checkpoints") or {}),
            error=data.get("error"),
            stop_reason=data.get("stop_reason"),
            ended=data.get("ended") if isinstance(data.get("ended"), str) else None,
        )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _read_status(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "status.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stored_identity(run_dir: Path) -> str | None:
    config_path = run_dir / "config.json"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise IdentityMismatchError(f"Cannot read run identity from {config_path}: {exc}") from exc
    ident = payload.get("identity") if isinstance(payload, dict) else None
    if not isinstance(ident, str) or not ident:
        raise IdentityMismatchError(f"Existing run config {config_path} has no run identity")
    return ident


def _completed_eval_result_exists(run_dir: Path, name: str) -> bool:
    path = run_dir / "evals" / f"{name}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("state") == "completed"


def _eval_results_missing(spec: RunSpec, run_dir: Path) -> bool:
    if not spec.evals:
        return False
    from audiotrainer.evals.runner import checkpoint_meta, resolve_checkpoint, stored_record

    ckpt = resolve_checkpoint(run_dir, "last")
    try:
        meta = None if ckpt is None else checkpoint_meta(run_dir, ckpt)
    except Exception:  # noqa: BLE001 — an unreadable checkpoint cannot be compared
        meta = None
    if meta is None:
        return any(
            not _completed_eval_result_exists(run_dir, request.name) for request in spec.evals
        )
    return any(stored_record(run_dir, request, meta, spec) is None for request in spec.evals)


def _assert_identity(spec: RunSpec, run_dir: Path) -> None:
    stored = _stored_identity(run_dir)
    if stored is not None and stored != run_identity(spec):
        raise IdentityMismatchError(
            f"run folder {run_dir} has identity {stored!r}, expected {run_identity(spec)!r}"
        )


def _training_finalized_in_result(run_dir: Path) -> bool:
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return False
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if data.get("state") not in {"evaluating", "completed", "evals_failed"}:
        return False
    return (run_dir / "checkpoints" / "model.safetensors").is_file()


def _applied_runtime_for_train(train_config: AudioSSLTrainingConfig):
    return configure_runtime(train_config.model.runtime, apply_global=False)


def _checkpoint_optimizer_step(path: Path) -> int | None:
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return int(payload.get("optimizer_step", 0))


def _known_optimizer_step(
    run_dir: Path, last_ckpt: Path, resumed_step: int | None
) -> int:
    if resumed_step is not None:
        return resumed_step
    result_path = run_dir / "result.json"
    if result_path.exists():
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
            if data.get("optimizer_steps") is not None:
                return int(data["optimizer_steps"])
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    loaded = _checkpoint_optimizer_step(last_ckpt)
    if loaded is not None:
        return loaded
    prior = _read_status(run_dir) or {}
    try:
        return int(prior.get("optimizer_step") or 0)
    except (TypeError, ValueError):
        return 0


def _training_result(
    spec: RunSpec,
    train_config: AudioSSLTrainingConfig,
    run_dir: Path,
    *,
    state: str,
    data_fingerprint: str,
    progress: TrainerState | None = None,
    optimizer_steps: int = 0,
    train_seconds: float = 0.0,
    error: dict[str, Any] | None = None,
) -> RunResult:
    best = None
    if progress is not None:
        data_fingerprint = progress.data_fingerprint
        optimizer_steps = progress.optimizer_step
        if progress.best_metric is not None:
            best = {
                "metric": progress.run_config.checkpoint.monitor,
                "value": progress.best_metric,
                "optimizer_step": progress.best_optimizer_step,
            }
    return RunResult(
        schema_version=SCHEMA_VERSION,
        name=spec.name,
        state=state,
        identity=run_identity(spec),
        config_fingerprint=(
            config_fingerprint(train_config, data_fingerprint=data_fingerprint)
            if data_fingerprint else ""
        ),
        data_fingerprint=data_fingerprint,
        optimizer_steps=optimizer_steps,
        train_seconds=train_seconds,
        final_train_metrics=dict(progress.last_metrics) if progress is not None else {},
        final_val_metrics=dict(progress.last_val_metrics) if progress is not None else {},
        best=best,
        evals={},
        checkpoints=_checkpoint_rel_paths(run_dir),
        error=error,
    )


def _persist_failure(
    run_dir: Path,
    status: dict[str, Any],
    result: RunResult | None,
    err: dict[str, Any],
) -> RunResult | None:
    status = dict(status)
    status["state"] = "failed"
    status["error"] = err
    status["updated_at"] = _utc_now()
    ensure_stdout_log(run_dir)
    write_json_atomic(run_dir / "status.json", status)
    if result is not None:
        failed = replace(result, state="failed", error=err)
        write_json_atomic(run_dir / "result.json", failed.to_json())
        return failed
    return None

def _acquire_run_lock(lock: RunLock, *, attempts: int = 25, delay_s: float = 0.01) -> bool:
    """Take ``run.lock``, retrying briefly if a status probe holds it."""

    for attempt in range(max(int(attempts), 1)):
        try:
            lock.acquire()
            return True
        except RuntimeError:
            if attempt + 1 >= attempts:
                return False
            time.sleep(delay_s)
    return False


def plan_run(
    spec: RunSpec,
    run_dir: str | Path,
    *,
    lock: RunLock | None = None,
    accept_stale: bool = False,
    resume_stopped: bool = False,
) -> Action:
    """Decide what to do for ``spec`` at ``run_dir`` without side effects."""
    return inspect_run(
        spec, Path(run_dir), lock=lock, accept_stale=accept_stale, resume_stopped=resume_stopped,
    ).action


def _plan_action(
    spec: RunSpec,
    run_dir: Path,
    status: dict[str, Any] | None,
    *,
    retry_failed: bool,
) -> tuple[Action, str | None]:
    last = run_dir / "checkpoints" / "last.pt"
    if status is None:
        if last.exists() or (run_dir / "result.json").exists():
            return Action.INVALID, f"{run_dir}/status.json is missing for an existing run"
        return Action.START, None

    state = status.get("state")
    if state in ("running", "evaluating", "interrupted"):
        if status.get("training_finished") or _training_finalized_in_result(run_dir):
            return Action.EVALS_ONLY, None
        return Action.RESUME, None
    if state == "pending":
        return Action.START, None
    if state in ("failed", "evals_failed"):
        if not retry_failed:
            return Action.NEEDS_RETRY_FLAG, None
        if state == "evals_failed" or _training_finalized_in_result(run_dir):
            return Action.EVALS_ONLY, None
        return (Action.RESUME if last.exists() else Action.START), None
    if state == "completed":
        return (Action.EVALS_ONLY if _eval_results_missing(spec, run_dir) else Action.SKIP), None
    if state == "stopped":
        if status.get("training_finished"):
            return Action.EVALS_ONLY, None
        # With no checkpoint there is nothing to continue: train again from step 0.
        return (Action.RESUME if last.is_file() else Action.START), None
    raise AssertionError(f"Unhandled run state: {state!r}")


def _trained_nothing(run_dir: Path, status: dict[str, Any] | None) -> bool:
    """No checkpoint and no training result, so a launch starts from step 0."""
    status = status or {}
    return not (
        status.get("state") in {"completed", "evals_failed"}
        or status.get("training_finished")
        or (run_dir / "checkpoints" / "last.pt").exists()
        or _training_finalized_in_result(run_dir)
    )


def _run_ended(
    spec: RunSpec, run_dir: Path, status: dict[str, Any] | None, *, retry_failed: bool,
) -> bool:
    """Whether the run is over and nothing is left to launch, so there is nothing to stop."""
    if (status or {}).get("state") not in {"completed", "failed", "evals_failed"}:
        return False
    action, _ = _plan_action(spec, run_dir, status, retry_failed=retry_failed)
    return action in {Action.SKIP, Action.NEEDS_RETRY_FLAG}


def inspect_run(
    spec: RunSpec,
    run_dir: Path,
    *,
    lock: RunLock | None = None,
    accept_stale: bool = False,
    resume_stopped: bool = False,
    retry_failed: bool = False,
    resume_request_id: str | None = None,
    allow_current_request: bool = True,
) -> RunPlan:
    """Plan a run and provide any refusal details for queue reporting."""
    _assert_identity(spec, run_dir)
    if RunLock.is_held(run_dir, holder=lock):
        return RunPlan(Action.BUSY)

    try:
        status = _read_status(run_dir)
    except (OSError, ValueError) as exc:
        return RunPlan(Action.INVALID, error=f"{run_dir}/status.json: {exc}")
    if status is not None and not isinstance(status, dict):
        return RunPlan(Action.INVALID, error=f"{run_dir}/status.json must contain an object")

    prior_state = (status or {}).get("state")
    if status is not None and prior_state not in _RUN_STATES:
        return RunPlan(Action.INVALID, error=(
            f"{run_dir}/status.json: state={prior_state!r}; expected one of {', '.join(_RUN_STATES)}"
        ))
    request = read_stop_request(run_dir)
    can_resume_request = resume_stopped and (
        allow_current_request or (request is not None and request.id == resume_request_id)
    )
    if prior_state == "stopped" and not resume_stopped:
        return RunPlan(Action.STOPPED, stop_request=request)
    if (
        request is not None and not can_resume_request
        and _run_ended(spec, run_dir, status, retry_failed=retry_failed)
    ):
        request = None  # Too late to stop anything; keep the outcome the run already has.

    manifest = run_dir / INPUTS_FILENAME
    inputs = None
    changes: tuple[str, ...] = ()
    trained_nothing = _trained_nothing(run_dir, status)
    if manifest.exists():
        try:
            inputs = capture_inputs(spec)
            changes = input_changes(manifest, inputs)
        except (OSError, ValueError) as exc:
            return RunPlan(Action.INVALID, error=f"{manifest}: {exc}")
        if trained_nothing:
            changes = ()  # Nothing old can be passed off; the launch records the new inputs.
        if changes:
            error = "Changed inputs: " + ", ".join(changes)
            if not accept_stale:
                return RunPlan(Action.STALE, changes=changes, error=error + ". Use --accept-stale or a new name.")
            if not inputs["data_fingerprint"]:
                return RunPlan(Action.STALE, changes=changes, error=error + ". The data fingerprint is unavailable.")

    if request is not None and not can_resume_request:
        return RunPlan(Action.STOPPED, stop_request=request)

    action, error = _plan_action(spec, run_dir, status, retry_failed=retry_failed)
    if (
        changes and "data fingerprint" in changes and action == Action.RESUME
        and (run_dir / "checkpoints" / "last.pt").is_file()
    ):
        return RunPlan(Action.STALE, changes=changes, error=(
            "Changed inputs: " + ", ".join(changes)
            + ". The trainer cannot resume a checkpoint with a changed data fingerprint. Use a new name."
        ))
    return RunPlan(action, inputs, changes, error, request)


def _assert_training_data(run_dir: Path, progress: TrainerState, expected: str) -> None:
    if all_reduce_any(progress.data_fingerprint != expected):
        raise ValueError(f"{run_dir}/inputs.json: data fingerprint changed during training startup")


def _stopped_training_result(
    spec: RunSpec, train_config: AudioSSLTrainingConfig, run_dir: Path,
    trainer, status_cb, status: dict[str, Any], data_fingerprint: str,
) -> RunResult:
    return _training_result(
        spec, train_config, run_dir, state="stopped", data_fingerprint=data_fingerprint,
        progress=trainer.state if trainer is not None else None,
        optimizer_steps=int(status.get("optimizer_step") or 0),
        train_seconds=status_cb.training_seconds if status_cb is not None else 0.0,
    )


def _persist_stopped(
    spec: RunSpec,
    run_dir: Path,
    request: StopRequest,
    *,
    status: dict[str, Any] | None = None,
    result: RunResult | None = None,
    ended: str | None = None,
    optimizer_steps: int | None = None,
) -> RunResult:
    if status is None:
        status = _read_status(run_dir) or {}
    training_finished = status.get("training_finished", False) or _training_finalized_in_result(run_dir)
    last_ckpt = run_dir / "checkpoints" / "last.pt"
    if result is None:
        if (run_dir / "result.json").is_file():
            result = RunResult.load(run_dir)
        else:
            result = _training_result(
                spec, spec.train, run_dir, state="stopped", data_fingerprint="",
                optimizer_steps=int(status.get("optimizer_step") or 0),
            )
    steps = optimizer_steps
    if steps is None and ended == "killed":
        saved = _checkpoint_optimizer_step(last_ckpt)
        steps = 0 if saved is None else saved
    if steps is None:
        steps = result.optimizer_steps
    stopped = replace(
        result, state="stopped", error=None, stop_reason=request.reason,
        optimizer_steps=int(steps), ended=ended,
        checkpoints=_checkpoint_rel_paths(run_dir),
    )
    status = {
        "schema_version": SCHEMA_VERSION, "name": spec.name, "attempt": 0,
        "devices": spec.devices, "pid": None, "started_at": None,
        "total_optimizer_steps": spec.train.trainer.loop.max_steps, **status,
        "state": "stopped", "stop_reason": request.reason, "training_finished": training_finished,
        "optimizer_step": stopped.optimizer_steps, "current_eval": None, "error": None,
        "updated_at": _utc_now(),
    }
    if ended:
        status["ended"] = ended
    else:
        status.pop("ended", None)
    if not (run_dir / "config.json").exists():
        _write_config(spec, run_dir)
    write_json_atomic(run_dir / "result.json", stopped.to_json())
    write_json_atomic(run_dir / "status.json", status)
    return stopped


def persist_killed_stop(run_dir: Path) -> RunResult | None:
    """Write ``stopped`` with ``ended: killed`` after this run's processes are gone."""

    run_dir = Path(run_dir)
    request = read_stop_request(run_dir)
    if request is None:
        return None
    lock = RunLock(run_dir)
    if not _acquire_run_lock(lock):
        return None
    try:
        request = read_stop_request(run_dir)
        if request is None:
            return None
        status = _read_status(run_dir) or {}
        state = status.get("state")
        if state in {"completed", "evals_failed", "stopped"}:
            return RunResult.load(run_dir) if (run_dir / "result.json").is_file() else None
        from audiotrainer.runs.spec import load_run_spec_from_run_folder

        spec = load_run_spec_from_run_folder(run_dir)
        if state == "failed" and status.get("ended") != "killed":
            # Convert a signal-death failure recorded while a stop was requested.
            err = status.get("error") if isinstance(status.get("error"), dict) else {}
            if err.get("type") not in {None, "WorkerSignal", "WorkerExit", "WorkerBusy"}:
                return RunResult.load(run_dir) if (run_dir / "result.json").is_file() else None
        return _persist_stopped(spec, run_dir, request, status=status, ended="killed")
    finally:
        lock.release()


def stop_queued_run(
    spec: RunSpec,
    run_dir: Path,
    *,
    resume_request_id: str | None = None,
    retry_failed: bool = False,
) -> None:
    """Record a queued stop if a request arrived after the queue was planned."""
    request = read_stop_request(run_dir)
    if request is None or request.id == resume_request_id:
        return
    lock = RunLock(run_dir)
    if not _acquire_run_lock(lock):
        return
    try:
        request = read_stop_request(run_dir)
        status = _read_status(run_dir) or {}
        if status and status.get("state") not in _RUN_STATES:
            return
        if _run_ended(spec, run_dir, status, retry_failed=retry_failed):
            return
        if request is not None and request.id != resume_request_id and (
            status.get("state") != "stopped" or status.get("stop_reason") != request.reason
        ):
            _persist_stopped(spec, run_dir, request, status=status)
    finally:
        lock.release()


def _failure_error(exc: BaseException) -> dict[str, Any]:
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(tb)[-8000:]
    lines = tail.splitlines()
    if len(lines) > _TRACEBACK_TAIL_LINES:
        tail = "\n".join(lines[-_TRACEBACK_TAIL_LINES :])
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback_tail": tail,
        "log": "stdout.log",
    }


class _StopController:
    def __init__(self) -> None:
        self.requested = False
        self._previous: list[tuple[int, Any]] = []

    def install(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._previous.append((sig, signal.signal(sig, self._handler)))

    def restore(self) -> None:
        for sig, handler in self._previous:
            signal.signal(sig, handler)
        self._previous.clear()

    def _handler(self, signum: int, frame: object) -> None:  # noqa: ARG002
        self.requested = True


class _StatusCallback(Callback):
    phase = "log"
    name = "RunStatus"

    def __init__(self, run_dir: Path, status: dict[str, Any], activity: RunActivity) -> None:
        super().__init__()
        self._run_dir = run_dir
        self._status = status
        self._activity = activity
        self._started: float | None = None
        self._previous_seconds = 0.0

    @property
    def attempt(self) -> int:
        return int(self._status.get("attempt", 0))

    @property
    def training_seconds(self) -> float:
        current = time.monotonic() - self._started if self._started is not None else 0.0
        return self._previous_seconds + current

    def activity(
        self, name: str, *, done: int | None = None, total: int | None = None,
    ) -> None:
        """Record what this rank is doing. Writes at once. Same name keeps activity_since.

        Call only from the training thread. Never raises. Integrators may wrap
        blocking Hub wait with ``status_cb.activity("upload")`` and then restore
        the previous name, or use ``status_cb.holding("upload")``.
        """
        self._activity.activity(name, done=done, total=total)

    def holding(self, name: str, *, done: int | None = None, total: int | None = None):
        """Context manager around :meth:`activity` that restores the previous name."""
        return self._activity.holding(name, done=done, total=total)

    def state_dict(self) -> dict[str, Any]:
        return {"training_seconds": self.training_seconds}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._previous_seconds = float(state.get("training_seconds", 0.0))

    def _touch(self, state: TrainerState, *, force: bool = False) -> None:
        self._activity.note_step(state.optimizer_step, force=force)

    def show_eval(self, state: TrainerState, name: str | None) -> None:
        """Name the eval that training waits for, and keep the status fresh meanwhile."""
        self._status["current_eval"] = name
        if name:
            self.activity("eval")
        self._touch(state, force=True)

    def on_checkpoint_written(self, state: TrainerState, path: Path) -> None:
        self._activity.note_checkpoint(path, state.optimizer_step)

    def on_train_start(self, state: TrainerState) -> None:
        self._started = time.monotonic()
        self.activity("train")
        self._touch(state, force=True)

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:  # noqa: ARG002
        if self._activity.name != "train":
            self.activity("train")
        self._touch(state)

    def on_validation_start(self, state: TrainerState) -> None:
        del state
        if self._activity.name != "validate":
            self.activity("validate")

    def on_validation_end(self, state: TrainerState) -> None:
        del state
        if self._status.get("state") == "running":
            self.activity("train")

    def on_train_end(self, state: TrainerState) -> None:
        self._previous_seconds = self.training_seconds
        self._started = None
        self.activity("finish")
        self._touch(state, force=True)


class _InterruptCallback(Callback):
    phase = "observe"
    name = "RunInterrupt"

    def __init__(self, stop: _StopController, run_dir: Path | None = None) -> None:
        super().__init__()
        self._stop = stop
        self._run_dir = run_dir
        self._request: StopRequest | None = None
        self._checkpoint: Checkpoint | None = None
        self.uploads = None
        self._batches_per_epoch = 0

    def bind_checkpoint(self, checkpoint: Checkpoint, batches_per_epoch: int) -> None:
        self._checkpoint = checkpoint
        self._batches_per_epoch = batches_per_epoch

    def check_startup(self) -> None:
        if is_main() and self._run_dir is not None:
            self._request = read_stop_request(self._run_dir)
        if all_reduce_any(self._request is not None):
            raise RunStopped(self._request)

    def on_train_start(self, state: TrainerState) -> None:
        self.check_startup()

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:  # noqa: ARG002
        if self.uploads is not None:
            self.uploads.check()
        epoch_boundary = self._batches_per_epoch and state.global_step % self._batches_per_epoch == 0
        self._stop_if_requested(state, defer=bool(epoch_boundary))

    def on_train_epoch_end(self, state: TrainerState) -> None:
        self._stop_if_requested(state)

    def requested(self) -> bool:
        """Whether this rank knows of a stop. Not collective."""
        if is_main() and self._request is None and self._run_dir is not None:
            self._request = read_stop_request(self._run_dir)
        return self._stop.requested or self._request is not None

    def _stop_if_requested(self, state: TrainerState, *, defer: bool = False) -> None:
        requested = all_reduce_any(self.requested())
        # Finish the epoch hooks and epoch validation before saving the resume cursor.
        if requested and not defer:
            self.stop(state)

    def stop(self, state: TrainerState, save: bool = True) -> None:
        """Save, unless told that ``last.pt`` is good, and end the run on every rank."""
        deliberate = all_reduce_any(self._request is not None)
        if self._checkpoint is None:
            raise RuntimeError("RunInterrupt callback is missing its Checkpoint binding")
        if save:
            self._checkpoint.ensure_last(state)
            self._checkpoint.offer_last(state)
        if deliberate:
            raise RunStopped(self._request)
        raise RunInterrupted("stopped by signal")


def _build_trainer(
    spec: RunSpec,
    train_config: AudioSSLTrainingConfig,
    run_config: RunConfig,
    *,
    model: AudioModel | None,
    resume_from: Path | None,
    extra_callbacks: list[Callback],
) -> Trainer:
    return build_trainer(
        train_config,
        spec.data,
        run_config=run_config,
        callbacks=extra_callbacks,
        model=model,
        resume_from=resume_from,
        runner_managed=True,
    )


def _apply_init_weights(model: AudioModel, init_from, *, device: torch.device) -> str | None:
    if init_from is None:
        return None
    if isinstance(init_from, InitFromPretrained):
        pretrained = get_pretrained_spec(init_from.pretrained)
        ckpt = resolve_checkpoint(pretrained, source=None, cache_dir=None)
        pretrained.load_fn(ckpt, model, map_location=device)
        return checkpoint_sha256(ckpt)
    if isinstance(init_from, InitFromCheckpoint):
        path = init_from.path
        try:
            payload = torch.load(path, map_location=device, weights_only=False)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{init_from.source_label}: init_from.checkpoint={init_from.checkpoint!r} "
                f"could not be loaded from {str(path)!r}. Set init_from.checkpoint to an "
                "existing file and delete init_from.resolved_checkpoint if present."
            ) from exc
        state = payload.get("model_state")
        if state is None:
            raise ValueError(f"checkpoint missing model_state: {path}")
        model.load_state_dict(state, strict=True)
        return None
    raise TypeError(f"unsupported init_from: {type(init_from)!r}")


def check_publishable(spec: RunSpec, label: str) -> None:
    """With ``run.hub`` set, fail before training if the run could never be uploaded."""
    if spec.run.get("hub") is not None:
        from audiotrainer.hub.format import preflight

        preflight(spec, label)


def _keep_plugin_sources(spec: RunSpec, run_dir: Path, attempt: int) -> None:
    if spec.run.get("hub") is None:
        return
    from audiotrainer.hub.format import snapshot_plugins

    try:
        snapshot_plugins(run_dir, attempt, spec.plugins, spec.plugin_entries)
    except Exception as exc:  # noqa: BLE001 — an upload problem never ends training
        print(f"Hub upload could not copy the plugin sources ({type(exc).__name__})", file=sys.stderr)


def _write_config(spec: RunSpec, run_dir: Path) -> None:
    payload = spec.to_json(resolved=True)
    payload["identity"] = run_identity(spec)
    write_json_atomic(run_dir / "config.json", payload)


def _hub_update(spec: RunSpec, run_dir: Path) -> dict[str, Any] | None:
    """The run folder's config.json with today's ``run.hub``, or None if it has it.

    ``realssl push`` reads these settings, so a run that became private must say so there.
    Nothing else of the stored config changes.
    """
    try:
        stored = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        run = stored.get("run") or {}
        hub = spec.run_config(run_dir).hub
        wanted = None if hub is None else asdict(hub)
        if run.get("hub") == wanted:
            return None
        return {**stored, "run": {**run, "hub": wanted}}
    except (OSError, ValueError, TypeError, AttributeError):
        return None  # No config yet, or one that is reported elsewhere.


def _write_hub_update(spec: RunSpec, run_dir: Path) -> None:
    """The caller holds the run lock."""
    if (updated := _hub_update(spec, run_dir)) is not None:
        write_json_atomic(run_dir / "config.json", updated)


def update_hub_settings(spec: RunSpec, run_dir: Path) -> None:
    """For a run that gets no worker. A run that is busy is left to its own worker."""
    if _hub_update(spec, run_dir) is None:
        return
    lock = RunLock(run_dir)
    if _acquire_run_lock(lock):
        try:
            _write_hub_update(spec, run_dir)
        finally:
            lock.release()


def _checkpoint_rel_paths(run_dir: Path) -> dict[str, str]:
    filenames = {
        "last": "checkpoints/last.pt",
        "best": "checkpoints/best.pt",
        "model": "checkpoints/model.safetensors",
    }
    return {name: path for name, path in filenames.items() if (run_dir / path).is_file()}


def _export_model(model: AudioModel, path: Path) -> None:
    temporary = path.with_suffix(".safetensors.tmp")
    save_file(model.state_dict(), temporary)
    with temporary.open("rb") as blob:
        os.fsync(blob.fileno())
    os.replace(temporary, path)


def _sync_eval_step_logs(run_dir: Path, resumed_step: int | None) -> None:
    """Keep in-training eval step logs aligned with metrics.jsonl on start/resume."""

    evals_dir = run_dir / "evals"
    if not evals_dir.is_dir():
        return
    for path in evals_dir.glob("*.steps.jsonl"):
        if resumed_step is None:
            reset_metrics(path)
        else:
            truncate_metrics(path, resumed_step)


def _release_trainer_for_evals(
    trainer: Any,
    *,
    interrupt_cb: _InterruptCallback | None,
    checkpoint_cb: Checkpoint | None,
) -> None:
    """Drop trainer/optimizer references held by run callbacks before evals."""

    if interrupt_cb is not None:
        interrupt_cb._checkpoint = None
    if checkpoint_cb is not None:
        checkpoint_cb._callback_states_provider = None
        checkpoint_cb._scaler_state_provider = None
    if trainer is None:
        return
    for callback in list(trainer.callbacks):
        callback._emit = None
        if isinstance(callback, Checkpoint):
            callback._callback_states_provider = None
            callback._scaler_state_provider = None
    trainer.callbacks.clear()


def _in_training_evals(
    spec: RunSpec, run_dir: Path, device: torch.device, *, retry_failed: bool,
) -> list[Callback]:
    if all(request.every_n_steps is None for request in spec.evals):
        return []
    from audiotrainer.evals.callback import InTrainingEvals

    return [InTrainingEvals(
        spec.evals, spec=spec, run_dir=run_dir, device=device, retry_failed=retry_failed,
    )]


def _final_training_evals(trainer: Any) -> dict[str, Any]:
    from audiotrainer.evals.callback import InTrainingEvals

    return next(
        (cb.final_summaries for cb in trainer.callbacks if isinstance(cb, InTrainingEvals)), {},
    )


def _bind_callbacks(
    trainer: Any, interrupt_cb: _InterruptCallback, status_cb: _StatusCallback,
    run_config: RunConfig, run_dir: Path,
) -> Checkpoint:
    """Connect the run's callbacks to the checkpoint writer of the built trainer."""
    from audiotrainer.evals.callback import InTrainingEvals

    checkpoint_cb = next((cb for cb in trainer.callbacks if isinstance(cb, Checkpoint)), None)
    if checkpoint_cb is None:
        raise RuntimeError("run worker expected Checkpoint callback to be attached")
    batches = len(trainer.train_loader)
    interrupt_cb.bind_checkpoint(checkpoint_cb, batches)
    from audiotrainer.hub.format import snapshot_recorder

    # Also without run.hub: it may be added later, and then push needs to know.
    checkpoint_cb.bind_snapshot_record(snapshot_recorder(run_dir, status_cb.attempt))
    if run_config.hub is not None and (is_main() or run_config.hub.when_behind == "wait"):
        from audiotrainer.hub.uploads import BackgroundUploads
        from audiotrainer.main_only import run_on_main

        hub = (
            BackgroundUploads(run_dir, run_config.hub, status_cb.attempt) if is_main() else None
        )
        interrupt_cb.uploads = hub
        wait = run_config.hub.when_behind == "wait"

        def upload(state: TrainerState, path: Path, final: bool) -> None:
            previous = status_cb._activity.name or "train"

            def handover(stop_requested: Callable[[], bool]) -> None:
                assert hub is not None
                hub.enqueue(
                    path, state.optimizer_step, stop_requested, final=final,
                    on_wait=lambda: status_cb.activity("upload"),
                    on_resume=lambda: status_cb.activity(previous),
                )

            if wait and path.name != "last.pt":
                # In wait mode, other ranks must wait outside any collective.
                try:
                    if is_main():
                        run_on_main(
                            handover, directory=run_dir, stop_requested=interrupt_cb.requested,
                        )
                    else:
                        # This rank is paused until rank 0 has room or hands the snapshot over.
                        with status_cb.holding("upload"):
                            run_on_main(
                                handover, directory=run_dir,
                                stop_requested=interrupt_cb.requested,
                            )
                except (OSError, RuntimeError) as exc:
                    print(f"Could not hand over Hub checkpoint: {exc}", file=sys.stderr)
            else:
                handover(interrupt_cb.requested)

        checkpoint_cb.bind_snapshot_upload(
            upload, hub.retain if hub is not None else lambda _: set(), upload_barrier=wait,
        )
    for callback in trainer.callbacks:
        if isinstance(callback, InTrainingEvals):
            callback.bind(
                checkpoint=checkpoint_cb, batches_per_epoch=batches,
                stop_requested=interrupt_cb.requested, stop=interrupt_cb.stop,
                on_status=status_cb.show_eval,
            )
    return checkpoint_cb


def _finish_uploads(interrupt_cb: _InterruptCallback, status_cb: _StatusCallback) -> None:
    if interrupt_cb.uploads is None:
        return
    with status_cb.holding("upload"):
        interrupt_cb.uploads.finish(interrupt_cb.requested)


def _reconcile_final_eval_metrics(
    run_dir: Path, result: RunResult, spec: RunSpec, names: set[str], scored: dict[str, Any],
) -> RunResult:
    """Apply final periodic evals scored after the trainer closed its log."""
    names &= scored.keys()
    last = run_dir / "checkpoints" / "last.pt"
    if not names or not last.is_file():
        return result
    payload = torch.load(last, map_location="cpu", weights_only=False)
    step = payload["optimizer_step"]
    if step != result.optimizer_steps:
        return result

    prefixes = tuple(f"val/{name}/" for name in names)
    produced = {
        f"val/{name}/{key}": value
        for name in names for key, value in scored[name].get("metrics", {}).items()
    }
    path = run_dir / "metrics.jsonl"
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    lines = []
    for line in previous.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A partial line left by a crash.
        if row.get("event") == "validation" and row.get("optimizer_step") == step:
            remaining = {key: value for key, value in row.items() if not key.startswith(prefixes)}
            if remaining != row:
                if any(key.startswith("val/") for key in remaining):
                    lines.append(json.dumps(remaining, sort_keys=True))
                continue
        lines.append(line)
    if produced:
        lines.append(json.dumps({
            "event": "validation", "epoch": payload["epoch"], "optimizer_step": step, **produced,
        }, sort_keys=True))
    text = "".join(f"{line}\n" for line in lines)
    if text != previous:
        write_text_atomic(path, text)

    final_metrics = {
        key: value for key, value in result.final_val_metrics.items() if not key.startswith(prefixes)
    }
    final_metrics.update(produced)
    best = result.best
    config = spec.run_config(run_dir).checkpoint
    value = produced.get(config.monitor)
    if config.save_best and value is not None:
        current = best if best and best["metric"] == config.monitor else None
        best_path = last.with_name("best.pt")
        candidate = {"metric": config.monitor, "value": value, "optimizer_step": step}
        if (
            current is None or current["optimizer_step"] == step
            or (value < current["value"] if config.mode == "min" else value > current["value"])
        ):
            if candidate != current or not best_path.is_file():
                # Preserve the checkpoint's optimizer, scaler, RNG and epoch cursor.
                payload["last_val_metrics"] = final_metrics
                payload["best_metric"] = value
                payload["best_optimizer_step"] = step
                _atomic_save(payload, best_path)
            best = candidate
    return replace(
        result, final_val_metrics=final_metrics, best=best, checkpoints=_checkpoint_rel_paths(run_dir),
    )


def run_eval_stage(
    spec: RunSpec,
    run_dir: Path,
    result: RunResult,
    *,
    device: str | torch.device | None = None,
    stop_requested: Callable[[], bool] = lambda: False,
    retry_failed: bool = False,
    training_action: bool = False,
) -> RunResult:
    """Run the evals that have no result for the final checkpoint yet.

    Evals that also ran during training already have one, so they do not run again.
    A failed result is kept too, unless ``retry_failed``. The state is ``stopped`` or
    ``interrupted`` when a request or a signal ended the stage early.
    """
    if read_stop_request(run_dir) is not None:
        return replace(result, state="stopped")
    if not spec.evals:
        return replace(result, state="completed", error=None, stop_reason=None)
    from audiotrainer.evals.runner import evals_failed, run_evals_on_folder

    status = _read_status(run_dir) or {}
    status["state"] = "evaluating"

    def show(name: str | None) -> None:
        status["current_eval"] = name
        status["activity"] = "eval"
        status["activity_since"] = status.get("activity_since") or _utc_now()
        if name is None and status.get("activity") == "eval":
            status["activity_since"] = _utc_now()
        status["updated_at"] = _utc_now()
        try:
            write_json_atomic(run_dir / "status.json", status)
        except OSError:
            return

    summaries = dict(result.evals) if training_action else {}
    pending = [request for request in spec.evals if request.name not in summaries]
    done = True
    if pending:
        show(None)
        scored, done = run_evals_on_folder(
            run_dir,
            pending,
            device=device if device is not None else spec.train.model.runtime.device,
            checkpoint="last",
            spec=spec,
            reuse_failed=not retry_failed,
            log_steps=True,
            on_status=show,
            should_stop=lambda: stop_requested() or read_stop_request(run_dir) is not None,
        )
        summaries.update(scored)
        periodic = {request.name for request in pending if request.every_n_steps is not None}
        result = _reconcile_final_eval_metrics(run_dir, result, spec, periodic, scored)
    evals = {**result.evals, **summaries}
    if read_stop_request(run_dir) is not None:
        return replace(result, state="stopped", evals=evals)
    if not done:
        return replace(result, state="interrupted", evals=evals)
    failed = evals_failed(summaries, spec.evals)
    state = "evals_failed" if failed else "completed"
    error = None
    if failed:
        error = {
            "type": "EvalError",
            "message": "one or more evals failed",
            "traceback_tail": "",
            "log": "stdout.log",
        }
    return replace(result, state=state, evals=evals, error=error, stop_reason=None)


def execute_run(
    spec: RunSpec,
    run_dir: str | Path,
    *,
    device: str | torch.device,
    retry_failed: bool = False,
    accept_stale: bool = False,
    resume_stopped: bool = False,
    resume_request_id: str | None = None,
    allow_current_request: bool = True,
) -> tuple[RunResult | None, int]:
    run_dir = Path(run_dir)
    if is_torchrun_rank():
        return _execute_ddp_rank(
            spec,
            run_dir,
            device=device,
            retry_failed=retry_failed,
        )
    device_obj = torch.device(device)
    try:
        assert_devices_available(spec.devices, device_obj)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return None, 2
    train_config = _with_device(spec.train, device_obj)

    options = dict(
        accept_stale=accept_stale, resume_stopped=resume_stopped, retry_failed=retry_failed,
        resume_request_id=resume_request_id, allow_current_request=allow_current_request,
    )
    try:
        plan = inspect_run(spec, run_dir, **options)
    except IdentityMismatchError as exc:
        print(exc, file=sys.stderr)
        return None, 2

    if plan.action in {Action.STALE, Action.INVALID}:
        if allow_current_request:
            print(plan.error, file=sys.stderr)
        return None, WORKER_REFUSED_EXIT
    if plan.action == Action.BUSY:
        return None, 5
    outdated = _hub_update(spec, run_dir) is not None  # Written below, under the lock.
    if plan.action == Action.SKIP and not plan.changes and plan.stop_request is None and not outdated:
        return RunResult.load(run_dir), 0
    if plan.action == Action.NEEDS_RETRY_FLAG and not outdated:
        status = _read_status(run_dir) or {}
        result = RunResult.load(run_dir) if (run_dir / "result.json").is_file() else None
        return result, 1 if status.get("state") == "failed" else 3
    if allow_current_request:
        # A newer request arriving between the two plans still takes effect.
        options["allow_current_request"] = False
        options["resume_request_id"] = plan.stop_request.id if plan.stop_request else None

    lock = RunLock(run_dir)
    if not _acquire_run_lock(lock):
        return None, 5

    stop = _StopController()
    stop.install()
    result: RunResult | None = None
    status: dict[str, Any] = {}
    status_cb: _StatusCallback | None = None
    interrupt_cb: _InterruptCallback | None = None
    checkpoint_cb: Checkpoint | None = None
    trainer = None
    model: AudioModel | None = None
    attempt = 1
    started_at = _utc_now()
    data_fingerprint = ""
    resumed_step: int | None = None
    last_ckpt = run_dir / "checkpoints" / "last.pt"
    log_cm = None
    try:
        try:
            plan = inspect_run(spec, run_dir, lock=lock, **options)
        except IdentityMismatchError as exc:
            print(exc, file=sys.stderr)
            return None, 2

        action = plan.action
        if action in {Action.STALE, Action.INVALID}:
            if allow_current_request:
                print(plan.error, file=sys.stderr)
            return None, WORKER_REFUSED_EXIT
        if action == Action.BUSY:
            return None, 5
        _write_hub_update(spec, run_dir)
        if action == Action.NEEDS_RETRY_FLAG:
            prior = _read_status(run_dir) or {}
            loaded = RunResult.load(run_dir) if (run_dir / "result.json").is_file() else None
            return loaded, 1 if prior.get("state") == "failed" else 3
        if action == Action.STOPPED:
            if plan.stop_request is not None and (_read_status(run_dir) or {}).get("state") != "stopped":
                return _persist_stopped(spec, run_dir, plan.stop_request), 0
            loaded = RunResult.load(run_dir) if (run_dir / "result.json").is_file() else None
            return loaded, 0
        if resume_stopped and plan.stop_request is not None:
            clear_stop_request(run_dir, plan.stop_request.id)
        # SKIP only records accepted inputs on a finished run; a stop has nothing to stop.
        if action != Action.SKIP and (request := read_stop_request(run_dir)) is not None:
            return _persist_stopped(spec, run_dir, request), 0

        training_action = action in {Action.START, Action.RESUME}
        evals_only = action == Action.EVALS_ONLY
        inputs = plan.inputs
        if training_action and inputs is None:
            inputs = capture_inputs(spec)
        if inputs is not None:
            data_fingerprint = inputs["data_fingerprint"]
            # Resuming from last.pt does not read the initial weights.
            needs_init = training_action and not (action == Action.RESUME and last_ckpt.exists())
            if needs_init and inputs["init_checkpoint_sha256"] == "":
                init = spec.init_from
                path = init.path  # Raises its own error for a path that cannot be resolved.
                raise ValueError(
                    f"{init.source_label}: init_from.checkpoint={init.checkpoint!r} could not be read "
                    f"from {str(path)!r}. Set init_from.checkpoint to an existing file."
                )
            if training_action or plan.changes:
                write_json_atomic(run_dir / INPUTS_FILENAME, inputs)
        if action == Action.SKIP:
            return RunResult.load(run_dir), 0

        clear_work_folders(run_dir)
        log_cm = _run_file_logging(run_dir)
        log_cm.__enter__()

        prior = _read_status(run_dir)
        if training_action:
            attempt = int((prior or {}).get("attempt", 0)) + 1
        else:
            attempt = int((prior or {}).get("attempt", 1))

        resume_from: Path | None = None
        if training_action and action == Action.RESUME and last_ckpt.exists():
            resume_from = last_ckpt
            ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
            resumed_step = int(ckpt.get("optimizer_step", 0))

        if training_action:
            metrics_path = run_dir / "metrics.jsonl"
            (run_dir / "result.json").unlink(missing_ok=True)
            if resume_from is not None and resumed_step is not None:
                truncate_metrics(metrics_path, resumed_step)
                _sync_eval_step_logs(run_dir, resumed_step)
            else:
                reset_metrics(metrics_path)
                _sync_eval_step_logs(run_dir, None)

        if training_action:
            check_publishable(spec, "run config")
        if action == Action.START:
            _write_config(spec, run_dir)
        elif action == Action.RESUME and not (run_dir / "config.json").exists():
            _write_config(spec, run_dir)

        run_config = spec.run_config(str(run_dir))
        train_config = _with_device(spec.train, device_obj)
        total_steps = train_config.trainer.loop.max_steps

        status = {
            "schema_version": SCHEMA_VERSION,
            "name": spec.name,
            "state": "evaluating" if evals_only else "running",
            "training_finished": evals_only,
            "attempt": attempt,
            "devices": spec.devices,
            "pid": os.getpid(),
            "start_time": linux_start_time(os.getpid()),
            "started_at": started_at,
            "updated_at": _utc_now(),
            "optimizer_step": (
                0 if training_action and resume_from is None
                else _known_optimizer_step(run_dir, last_ckpt, resumed_step)
            ),
            "total_optimizer_steps": total_steps,
            "current_eval": None,
            "error": None,
        }
        ensure_stdout_log(run_dir)
        bind_run_dir(run_dir)
        register_run_process(run_dir, role="worker")
        register_stack_dump(run_dir)
        parent_rank = "worker" if spec.devices > 1 else "0"
        activity = RunActivity(
            run_dir, status, rank=parent_rank, owns_status=True,
        )
        activity.activity("startup")
        activity.mark_stacks_ready()
        if stacks_registered():
            announce_stack_signal(run_dir, role="worker")

        if training_action:
            init_ckpt_hash = inputs["init_checkpoint_sha256"] if resume_from is None else None
            interrupt_cb = _InterruptCallback(stop, run_dir)
            interrupt_cb.check_startup()
            status_cb = _StatusCallback(run_dir, status, activity)
            spec.data.prepare_training_run(
                run_dir, train_config, spec.devices,
                resume=resume_from is not None,
            )
            if spec.devices > 1:
                activity.owns_status = False
                write_attempt_record(
                    run_dir,
                    attempt,
                    applied_runtime=_applied_runtime_for_train(train_config),
                    plugins=spec.plugins,
                    resumed_from_step=resumed_step,
                    init_checkpoint_sha256=init_ckpt_hash,
                )
                _keep_plugin_sources(spec, run_dir, attempt)
                with tempfile.TemporaryDirectory(prefix=".rank-config-", dir=run_dir) as directory:
                    launch_cfg = Path(directory) / "config.json"
                    write_json_atomic(launch_cfg, spec.to_json())
                    launch_training_ranks(
                        launch_cfg,
                        run_dir,
                        device=str(device_obj),
                        retry_failed=retry_failed,
                        nproc=spec.devices,
                        stop_requested=lambda: stop.requested,
                    )
                prior_status = _read_status(run_dir) or {}
                status.clear()
                status.update(prior_status)
                activity.adopt_status(status)
                activity.owns_status = True
                state_after = prior_status.get("state")
                if state_after == "stopped":
                    return RunResult.load(run_dir), 0
                if state_after == "interrupted":
                    return None, 4
                if state_after == "failed":
                    loaded = RunResult.load(run_dir) if (run_dir / "result.json").exists() else None
                    return loaded, 1
                if stop.requested and not _training_finalized_in_result(run_dir):
                    status.update(prior_status)
                    status["state"] = "interrupted"
                    status["updated_at"] = _utc_now()
                    write_json_atomic(run_dir / "status.json", status)
                    return None, 4
                if not (run_dir / "result.json").exists():
                    err = {
                        "type": "RuntimeError",
                        "message": "DDP training exited without writing result.json",
                        "traceback_tail": "",
                        "log": "stdout.log",
                    }
                    failed = _persist_failure(run_dir, prior_status or status, None, err)
                    return failed, 1
                result = RunResult.load(run_dir)
                status.update(_read_status(run_dir) or {})
            else:
                model = None
                try:
                    if resume_from is None and spec.init_from is not None:
                        model = AudioModel(train_config.model)
                        loaded_hash = _apply_init_weights(model, spec.init_from, device=device_obj)
                        init_ckpt_hash = loaded_hash or init_ckpt_hash
                    trainer = _build_trainer(
                        spec,
                        train_config,
                        run_config,
                        model=model,
                        resume_from=resume_from,
                        extra_callbacks=[
                            status_cb,
                            interrupt_cb,
                            *_in_training_evals(spec, run_dir, device_obj, retry_failed=retry_failed),
                        ],
                    )
                finally:
                    runtime = (
                        trainer.state.applied_runtime if trainer is not None
                        else _applied_runtime_for_train(train_config)
                    )
                    write_attempt_record(
                        run_dir,
                        attempt,
                        applied_runtime=runtime,
                        plugins=spec.plugins,
                        resumed_from_step=resumed_step,
                        init_checkpoint_sha256=init_ckpt_hash,
                    )
                    _keep_plugin_sources(spec, run_dir, attempt)
                checkpoint_cb = _bind_callbacks(trainer, interrupt_cb, status_cb, run_config, run_dir)
                status["total_optimizer_steps"] = trainer._total_optimizer_steps

                interrupt_cb.check_startup()
                _assert_training_data(run_dir, trainer.state, data_fingerprint)
                try:
                    trainer.fit()
                except RunInterrupted:
                    status["state"] = "interrupted"
                    status["optimizer_step"] = trainer.state.optimizer_step
                    status["updated_at"] = _utc_now()
                    ensure_stdout_log(run_dir)
                    write_json_atomic(run_dir / "status.json", status)
                    return None, 4

                activity.activity("finish")
                (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                _export_model(trainer.model, run_dir / "checkpoints" / "model.safetensors")
                result = _training_result(
                    spec,
                    train_config,
                    run_dir,
                    state="evaluating",
                    data_fingerprint=data_fingerprint,
                    progress=trainer.state,
                    train_seconds=status_cb.training_seconds,
                )
                result = replace(result, evals=_final_training_evals(trainer))
                write_json_atomic(run_dir / "result.json", result.to_json())
                status["state"] = "evaluating"
                status["optimizer_step"] = trainer.state.optimizer_step
                write_json_atomic(run_dir / "status.json", status)
                _finish_uploads(interrupt_cb, status_cb)
                if stop.requested:
                    raise RunInterrupted("stopped during final upload")
                _release_trainer_for_evals(
                    trainer, interrupt_cb=interrupt_cb, checkpoint_cb=checkpoint_cb
                )
                interrupt_cb = None
                status_cb = None
                checkpoint_cb = None
                trainer = None
                model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        elif evals_only and (run_dir / "result.json").exists():
            result = RunResult.load(run_dir)
            # Training already finished; a stop during the final upload leaves
            # checkpoints unpublished. Resume must catch those up.
            if run_config.hub is not None and is_main():
                from audiotrainer.hub.uploads import push_run

                push_run(run_dir, lambda: stop.requested)

        if result is None:
            return None, 1

        if (request := read_stop_request(run_dir)) is not None:
            return _persist_stopped(spec, run_dir, request, status=status, result=result), 0

        if spec.evals:
            from audiotrainer.evals.runner import resolve_checkpoint as resolve_eval_checkpoint

            if resolve_eval_checkpoint(run_dir, "last") is None:
                print(f"{run_dir}: no usable last checkpoint for evals", file=sys.stderr)
                keep_state = result.state
                if keep_state in {"completed", "evals_failed", "evaluating"}:
                    status["state"] = keep_state
                    status["error"] = result.error
                    status["current_eval"] = None
                    status["updated_at"] = _utc_now()
                    write_json_atomic(run_dir / "status.json", status)
                    write_json_atomic(run_dir / "result.json", result.to_json())
                    if keep_state == "completed" and not _eval_results_missing(spec, run_dir):
                        return result, 0
                    return result, 3
                return result, 3

        if spec.evals:
            activity.activity("eval")
        final = run_eval_stage(
            spec, run_dir, result, device=device_obj, stop_requested=lambda: stop.requested,
            retry_failed=retry_failed, training_action=training_action,
        )
        activity.activity("finish")
        if (request := read_stop_request(run_dir)) is not None:
            return _persist_stopped(spec, run_dir, request, status=status, result=final), 0
        if final.state == "interrupted":
            # The result still says "evaluating", so the next start goes on with the evals.
            write_json_atomic(
                run_dir / "result.json", replace(final, state="evaluating").to_json()
            )
            status.update(state="interrupted", current_eval=None, updated_at=_utc_now())
            write_json_atomic(run_dir / "status.json", status)
            return None, 4
        write_json_atomic(run_dir / "result.json", final.to_json())
        status["state"] = final.state
        status["error"] = final.error
        status["current_eval"] = None
        status["optimizer_step"] = final.optimizer_steps
        status["updated_at"] = _utc_now()
        write_json_atomic(run_dir / "status.json", status)
        return final, 0 if final.state == "completed" else 3

    except BaseException as exc:
        if isinstance(exc, RunStopped):
            stopped = _stopped_training_result(
                spec, train_config, run_dir, trainer, status_cb, status, data_fingerprint,
            )
            return _persist_stopped(spec, run_dir, exc.args[0], status=status, result=stopped), 0
        if isinstance(exc, RunInterrupted):
            saved_step = _checkpoint_optimizer_step(last_ckpt)
            if status:
                status["state"] = "interrupted"
                if saved_step is not None:
                    status["optimizer_step"] = saved_step
                status["updated_at"] = _utc_now()
                ensure_stdout_log(run_dir)
                write_json_atomic(run_dir / "status.json", status)
            return None, 4
        if (
            result is not None
            and result.state in {"evaluating", "completed", "evals_failed"}
            and isinstance(exc, FileNotFoundError)
        ):
            print(exc, file=sys.stderr)
            if status:
                status["state"] = result.state
                status["error"] = result.error
                status["current_eval"] = None
                status["updated_at"] = _utc_now()
                ensure_stdout_log(run_dir)
                write_json_atomic(run_dir / "status.json", status)
            write_json_atomic(run_dir / "result.json", result.to_json())
            return result, 3
        err = _failure_error(exc)
        if not status:
            status = {
                "schema_version": SCHEMA_VERSION,
                "name": spec.name,
                "attempt": attempt,
                "devices": spec.devices,
                "pid": os.getpid(),
                "started_at": started_at,
                "optimizer_step": _known_optimizer_step(run_dir, last_ckpt, resumed_step),
                "total_optimizer_steps": train_config.trainer.loop.max_steps,
                "current_eval": None,
            }
        if result is None:
            result = _training_result(
                spec,
                train_config,
                run_dir,
                state="failed",
                data_fingerprint=data_fingerprint,
                progress=trainer.state if trainer is not None else None,
                optimizer_steps=int(status.get("optimizer_step") or 0),
                train_seconds=status_cb.training_seconds if status_cb is not None else 0.0,
                error=err,
            )
        status["optimizer_step"] = result.optimizer_steps
        failed = _persist_failure(run_dir, status, result, err)
        return failed, 1
    finally:
        if interrupt_cb is not None and interrupt_cb.uploads is not None:
            interrupt_cb.uploads.close()
        if log_cm is not None:
            log_cm.__exit__(None, None, None)
        stop.restore()
        lock.release()


def _execute_ddp_rank(
    spec: RunSpec,
    run_dir: Path,
    *,
    device: str | torch.device,
    retry_failed: bool = False,
) -> tuple[RunResult | None, int]:
    """Train on one DDP rank. The parent worker owns the lock, evals, and CLI status."""

    _assert_identity(spec, run_dir)
    bind_run_dir(run_dir)
    rank_id = int(os.environ.get("RANK", "0"))
    register_run_process(run_dir, role="rank", rank=rank_id)
    device_obj = rank_device(device)
    train_config = _with_device(spec.train, device_obj)
    run_config = spec.run_config(str(run_dir))
    last_ckpt = run_dir / "checkpoints" / "last.pt"
    resume_from = last_ckpt if last_ckpt.exists() else None
    stop = _StopController()
    stop.install()
    trainer = None
    status = _read_status(run_dir) or {}
    bind_run_dir(run_dir)
    register_stack_dump(run_dir)
    # Record this rank before the collective so a hang in init is visible.
    activity = RunActivity(run_dir, status, owns_status=False)
    activity.activity("startup")
    activity.mark_stacks_ready()
    if stacks_registered():
        announce_stack_signal(run_dir, role="rank", rank=rank_id)
    init_rank_process_group(
        device_obj, timeout=collective_timeout(run_config.collective_timeout_minutes),
    )
    from audiossl.distributed import is_main

    activity.owns_status = is_main()
    if activity.owns_status:
        activity.mark_stacks_ready()
    status_cb = _StatusCallback(run_dir, status, activity)
    interrupt_cb = _InterruptCallback(stop, run_dir)
    manifest = run_dir / INPUTS_FILENAME
    data_fingerprint = (
        json.loads(manifest.read_text(encoding="utf-8"))["data_fingerprint"]
        if manifest.exists() else _capture_data_fingerprint(spec)
    )
    try:
        interrupt_cb.check_startup()
        model: AudioModel | None = None
        if resume_from is None and spec.init_from is not None:
            model = AudioModel(train_config.model)
            _apply_init_weights(model, spec.init_from, device=device_obj)
        spec.data.use_run(run_dir, num_positions=run_positions(train_config, spec.devices))
        trainer = _build_trainer(
            spec,
            train_config,
            run_config,
            model=model,
            resume_from=resume_from,
            extra_callbacks=[
                status_cb,
                interrupt_cb,
                *_in_training_evals(spec, run_dir, device_obj, retry_failed=retry_failed),
            ],
        )
        _bind_callbacks(trainer, interrupt_cb, status_cb, run_config, run_dir)
        status["total_optimizer_steps"] = trainer._total_optimizer_steps
        interrupt_cb.check_startup()
        _assert_training_data(run_dir, trainer.state, data_fingerprint)
        try:
            trainer.fit()
        except RunInterrupted:
            if is_main():
                status["state"] = "interrupted"
                status["optimizer_step"] = trainer.state.optimizer_step
                status["updated_at"] = _utc_now()
                ensure_stdout_log(run_dir)
                write_json_atomic(run_dir / "status.json", status)
            return None, 4

        activity.activity("finish")
        if is_main():
            (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            _export_model(trainer.model, run_dir / "checkpoints" / "model.safetensors")
            result = _training_result(
                spec,
                train_config,
                run_dir,
                state="evaluating",
                data_fingerprint=data_fingerprint,
                progress=trainer.state,
                train_seconds=status_cb.training_seconds,
            )
            result = replace(result, evals=_final_training_evals(trainer))
            write_json_atomic(run_dir / "result.json", result.to_json())
            status["state"] = "evaluating"
            status["optimizer_step"] = trainer.state.optimizer_step
            status["updated_at"] = _utc_now()
            write_json_atomic(run_dir / "status.json", status)
            _finish_uploads(interrupt_cb, status_cb)
            if stop.requested:
                raise RunInterrupted("stopped during final upload")
            return result, 0
        return None, 0
    except BaseException as exc:
        if isinstance(exc, RunStopped):
            if is_main():
                stopped = _stopped_training_result(
                    spec, train_config, run_dir, trainer, status_cb, status, data_fingerprint,
                )
                return _persist_stopped(spec, run_dir, exc.args[0], status=status, result=stopped), 0
            return None, 0
        if isinstance(exc, RunInterrupted):
            if is_main():
                saved_step = _checkpoint_optimizer_step(last_ckpt)
                status["state"] = "interrupted"
                if saved_step is not None:
                    status["optimizer_step"] = saved_step
                status["updated_at"] = _utc_now()
                ensure_stdout_log(run_dir)
                write_json_atomic(run_dir / "status.json", status)
            return None, 4
        err = _failure_error(exc)
        if is_main():
            result = _training_result(
                spec,
                train_config,
                run_dir,
                state="failed",
                data_fingerprint=data_fingerprint,
                progress=trainer.state if trainer is not None else None,
                error=err,
            )
            _persist_failure(run_dir, status or {"name": spec.name}, result, err)
        return None, 1
    finally:
        if interrupt_cb.uploads is not None:
            interrupt_cb.uploads.close()
        stop.restore()
        destroy_rank_process_group()


__all__ = [
    "Action",
    "IdentityMismatchError",
    "RunInterrupted",
    "RunResult",
    "execute_run",
    "plan_run",
    "run_eval_stage",
]
