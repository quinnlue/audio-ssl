"""WandB logger callback (soft dependency)."""

from __future__ import annotations

import re
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

import torch

from audiossl.config import AudioSSLTrainingConfig, WandBConfig
from audiossl.distributed import is_main

from ..fingerprint import _to_plain
from ..state import TrainerState
from ..step import StepContext
from .callback import Callback

_COUNTER_PREFIXES = ("train/epoch", "train/global_step", "train/optimizer_step")
_SNAPSHOT_NAME = re.compile(r"(?:step|epoch)_[0-9]+\.pt")
# Bound managed-run shutdown. Matches the Hub final upload budget in issue #32.
FINISH_TIMEOUT_SECONDS = 1800.0


def _flatten_config(payload: dict[str, Any], *, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten_config(value, prefix=f"{path}."))
        else:
            flat[path] = value
    return flat


def _to_python_scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.item())
    return float(value)


def _save_handle_target(handle: Any) -> Any:
    """Return the mailbox handle that holds the upload response.

    Installed wandb wraps the response handle in ``_MailboxMappedHandle``,
    which has no public ``check()``. Readiness lives on the inner handle.
    """
    inner = getattr(handle, "_handle", None)
    return handle if inner is None else inner


def _handle_complete(handle: Any) -> bool:
    """True when the save handle already has a response or was abandoned.

    ``wait_or(timeout=0)`` is not used: a timeout cancels the upload.
    """
    target = _save_handle_target(handle)
    if getattr(target, "_abandoned", False) is True:
        return True
    if hasattr(target, "_response"):
        return target._response is not None
    return False


def _consume_artifact_if_ready(artifact: Any) -> None:
    """Call ``wait()`` only after the save handle is already complete.

    Online ``is_draft()`` stays true until ``wait()`` consumes the handle,
    even after the upload itself has finished. ``wait()`` with no timeout is
    safe once the response is present and does not cancel in-flight work.
    """
    if artifact is None:
        return
    handle = getattr(artifact, "_save_handle", None)
    if handle is None or not _handle_complete(handle):
        return
    wait = getattr(artifact, "wait", None)
    if not callable(wait):
        return
    try:
        wait()
    except Exception:
        return


def _artifact_still_sending(artifact: Any) -> bool:
    """True when an online artifact upload is still in flight.

    Offline ``log_artifact`` never attaches a save handle, and the artifact
    stays ``PENDING`` even after ``finish()``. Completion is taken from the
    save handle, not ``is_draft()``.
    """
    if artifact is None:
        return False
    handle = getattr(artifact, "_save_handle", None)
    if handle is None:
        return False
    if _handle_complete(handle):
        _consume_artifact_if_ready(artifact)
        return False
    return True


class WandBLogger(Callback):
    """Stream metrics to a managed W&B run or an existing caller-owned run.

    An existing run keeps its own lifecycle and W&B history counter. Trainer
    step values are logged as metrics so callers can use custom chart axes.
    """

    phase: ClassVar = "log"
    name: ClassVar[str] = "WandBLogger"

    def __init__(
        self,
        *,
        config: WandBConfig,
        train_config: AudioSSLTrainingConfig,
        run: Any = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, WandBConfig):
            raise TypeError(f"WandBLogger.config must be WandBConfig, got {type(config).__name__}")
        if not isinstance(train_config, AudioSSLTrainingConfig):
            raise TypeError(
                "WandBLogger.train_config must be AudioSSLTrainingConfig, "
                f"got {type(train_config).__name__}"
            )
        self._config = config
        self._train_config = train_config
        self._provided_run = run
        self._run: Any = None
        self._run_id: str | None = None
        self._last_logged_step = 0
        self._agg_sum: dict[str, float] = {}
        self._agg_count: dict[str, int] = {}
        self._finished = False
        self._inflight: Any = None
        self._pending_last: tuple[TrainerState, Path] | None = None
        self._logged_checkpoint_step: int | None = None
        self.skipped_checkpoints: list[str] = []

    def state_dict(self) -> dict[str, Any]:
        return {"run_id": self._run_id}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._run_id = state.get("run_id")

    def on_train_start(self, state: TrainerState) -> None:
        if not is_main():
            return
        self._finished = False
        self._last_logged_step = 0
        self._agg_sum.clear()
        self._agg_count.clear()
        self._inflight = None
        self._pending_last = None
        self._logged_checkpoint_step = None
        self.skipped_checkpoints = []
        if self._provided_run is not None:
            self._run = self._provided_run
            self._run_id = self._run.id
            return
        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "WandBLogger requires the 'wandb' package; install it or remove "
                "WandBConfig from RunConfig.loggers"
            ) from exc

        flattened = _flatten_config(_to_plain(asdict(self._train_config)))
        flattened["config_fingerprint"] = state.config_fingerprint
        flattened["data_fingerprint"] = state.data_fingerprint
        init_kwargs: dict[str, Any] = {
            "project": self._config.project,
            "name": self._config.name,
            "entity": self._config.entity,
            "tags": list(self._config.tags),
            "mode": self._config.mode,
            "notes": self._config.notes,
            "config": flattened,
            "settings": wandb.Settings(finish_timeout=FINISH_TIMEOUT_SECONDS),
        }
        if self._config.resume and self._run_id is not None:
            init_kwargs["id"] = self._run_id
            init_kwargs["resume"] = "allow"
        else:
            self._run_id = uuid.uuid4().hex
            init_kwargs["id"] = self._run_id
        self._run = wandb.init(**init_kwargs)
        self._run.define_metric("train/optimizer_step")
        self._run.define_metric("train/*", step_metric="train/optimizer_step")
        self._run.define_metric("val/optimizer_step")
        self._run.define_metric("val/*", step_metric="val/optimizer_step")

    def on_optimizer_step(self, state: TrainerState, ctx: StepContext) -> None:
        del ctx
        if not is_main():
            return
        step = state.optimizer_step
        if self._run is None or step == 0:
            return
        if self._provided_run is None and step == self._last_logged_step:
            return
        metrics = dict(state.last_metrics)
        scalars = {key: _to_python_scalar(value) for key, value in metrics.items()}
        if self._config.aggregate_over_steps:
            for key, value in scalars.items():
                if key in _COUNTER_PREFIXES or key.startswith("train/epoch"):
                    continue
                self._agg_sum[key] = self._agg_sum.get(key, 0.0) + value
                self._agg_count[key] = self._agg_count.get(key, 0) + 1
        if step % self._config.log_every_n_steps != 0:
            return
        if self._config.aggregate_over_steps:
            payload = {key: self._agg_sum[key] / self._agg_count[key] for key in self._agg_sum}
            self._agg_sum.clear()
            self._agg_count.clear()
        else:
            payload = scalars
        self._run.log({**payload, "train/optimizer_step": step})
        self._last_logged_step = step

    def on_checkpoint_written(self, state: TrainerState, path: Path) -> None:
        if not is_main() or not self._config.upload_checkpoints or self._run is None:
            return
        name = path.name
        if path.is_dir() or (
            name not in {"last.pt", "best.pt"} and _SNAPSHOT_NAME.fullmatch(name) is None
        ):
            self._try_log_checkpoint(state, path)
            return
        if name == "best.pt":
            return
        if name == "last.pt":
            self._pending_last = (state, path)
            return
        self._pending_last = None
        self._try_log_checkpoint(state, path)

    def on_validation_end(self, state: TrainerState) -> None:
        if not is_main():
            return
        produced = state.last_produced_val_metrics
        if self._run is None or not produced:
            return
        step = state.optimizer_step
        counters = {"val/optimizer_step": step}
        if self._provided_run is not None:
            counters["train/optimizer_step"] = step
        self._run.log({**produced, **counters})

    def on_train_end(self, state: TrainerState) -> None:
        if not is_main():
            return
        self._flush_pending_last(state)
        self._finish(exit_code=0)

    def on_exception(self, state: TrainerState, exc: BaseException) -> None:
        del exc
        if not is_main():
            return
        self._flush_pending_last(state)
        self._finish(exit_code=1)

    def _flush_pending_last(self, state: TrainerState) -> None:
        pending = self._pending_last
        self._pending_last = None
        if pending is None:
            return
        pending_state, path = pending
        step = pending_state.optimizer_step
        if self._logged_checkpoint_step == step:
            return
        self._try_log_checkpoint(pending_state if pending_state is not None else state, path)

    def _try_log_checkpoint(self, state: TrainerState, path: Path) -> None:
        if self._run is None:
            return
        if _artifact_still_sending(self._inflight):
            self._report_skip(path, "previous artifact is still sending")
            return
        try:
            import wandb
        except ImportError:
            return
        try:
            artifact = wandb.Artifact(
                name=f"ckpt-{state.config_fingerprint[:8]}",
                type="model",
            )
            if path.is_dir():
                artifact.add_dir(str(path))
                alias = path.name
            else:
                artifact.add_file(str(path))
                alias = path.stem
            logged = self._run.log_artifact(
                artifact,
                aliases=[alias, f"step-{state.optimizer_step}"],
            )
        except Exception as exc:  # noqa: BLE001
            self._report_skip(path, type(exc).__name__)
            return
        self._inflight = logged
        self._logged_checkpoint_step = state.optimizer_step

    def _report_skip(self, path: Path, why: str) -> None:
        label = path.name
        self.skipped_checkpoints.append(label)
        print(
            f"W&B checkpoint upload skipped for {label}: {why}",
            file=sys.stderr,
            flush=True,
        )

    def _finish(self, *, exit_code: int) -> None:
        if self._finished:
            return
        self._finished = True
        run, self._run = self._run, None
        if run is None or self._provided_run is not None:
            return
        try:
            run.finish(exit_code=exit_code)
        except TimeoutError:
            print("W&B finish timed out", file=sys.stderr, flush=True)


__all__ = ["FINISH_TIMEOUT_SECONDS", "WandBLogger"]
