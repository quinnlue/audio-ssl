"""Crash-safe checkpoint callback with periodic snapshots, save_best, and resume payload."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import torch

from audiossl.config.run import CheckpointConfig
from audiossl.distributed import gather_objects, is_main, world_size

from ..fingerprint import _to_plain
from ..rng import capture_training_rng
from ..state import TrainerState
from .callback import Callback


def _atomic_save(payload: dict[str, Any], dst: Path) -> None:
    """Crash-safe save: write to ``<dst>.tmp``, fsync, then ``os.replace``."""

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        torch.save(payload, fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, dst)


def build_checkpoint_payload(
    state: TrainerState,
    *,
    callback_states: dict[str, dict[str, Any]] | None = None,
    scaler_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the on-disk checkpoint payload. Exposed for testing and tooling."""

    rng = capture_training_rng(state.objective)
    rng_by_rank = gather_objects(rng)
    # Single source of truth: objective_state includes the student model.
    objective_state = state.objective.state_dict()
    from dataclasses import asdict

    payload = {
        "objective_state": objective_state,
        "model_state": {
            key.removeprefix("model."): value
            for key, value in objective_state.items()
            if key.startswith("model.")
        },
        "optimizer_state": state.optimizer.state_dict(),
        "scheduler_state": state.scheduler.state_dict(),
        "epoch": state.epoch,
        "optimizer_step": state.optimizer_step,
        "global_step": state.global_step,
        "skipped_optimizer_steps": state.skipped_optimizer_steps,
        # Mid-epoch resume cursor: stay on this epoch after `global_step % len` batches.
        "resume_epoch": state.epoch,
        "resume_batch_index": state.global_step,  # interpreted mod len(loader) on resume
        "epoch_complete": False,
        "last_metrics": dict(state.last_metrics),
        "last_loss": state.last_loss,
        "last_val_metrics": dict(state.last_val_metrics),
        "best_metric": state.best_metric,
        "best_optimizer_step": state.best_optimizer_step,
        "rng": rng_by_rank[0],
        "world_size": world_size(),
        "config_fingerprint": state.config_fingerprint,
        "data_fingerprint": state.data_fingerprint,
        "train_config": _to_plain(asdict(state.train_config)),
        "provenance": dict(state.provenance),
        "callbacks": callback_states or {},
        "scaler_state": scaler_state,
    }
    if world_size() > 1:
        payload["rng_by_rank"] = rng_by_rank
    return payload


class Checkpoint(Callback):
    """Periodic + save_best + full resume-state checkpoint callback."""

    phase: ClassVar = "checkpoint"
    name: ClassVar[str] = "Checkpoint"

    def __init__(self, config: CheckpointConfig) -> None:
        super().__init__()
        self.config = config
        self.save_dir = Path(config.save_dir)
        self._last_step_checkpoint: int | None = None
        self._last_last_pt_optimizer_step: int | None = None
        self._last_is_current = False
        self._callback_states_provider: Any = None
        self._scaler_state_provider: Any = None
        self._upload: Callable[[TrainerState, Path, bool], None] | None = None
        self._upload_barrier = False
        self._retain_pending: Callable[[list[Path]], set[Path]] | None = None
        self._written: Callable[[int, Path], None] | None = None

    def bind_snapshot_upload(
        self,
        upload: Callable[[TrainerState, Path, bool], None],
        retain_pending: Callable[[list[Path]], set[Path]],
        *,
        upload_barrier: bool = False,
    ) -> None:
        """Hand periodic and final snapshots to the publisher on rank 0."""
        self._upload = upload
        self._upload_barrier = upload_barrier
        self._retain_pending = retain_pending

    def bind_snapshot_record(self, written: Callable[[int, Path], None] | None) -> None:
        """Call ``written(optimizer_step, path)`` for each checkpoint that can be published."""
        self._written = written

    def on_optimizer_step(self, state: TrainerState, ctx) -> None:
        del ctx
        self._last_is_current = False
        if self.config.save_every_n_steps is None:
            return
        if state.optimizer_step <= 0:
            return
        if state.optimizer_step == self._last_step_checkpoint:
            return
        if state.optimizer_step % self.config.save_every_n_steps != 0:
            return
        self._write_checkpoint(state, f"step_{state.optimizer_step:08d}.pt")
        self._last_step_checkpoint = state.optimizer_step

    def on_train_epoch_end(self, state: TrainerState) -> None:
        self._last_is_current = False
        epoch_completed = state.epoch + 1
        if (
            self.config.save_every_n_epochs is not None
            and epoch_completed % self.config.save_every_n_epochs == 0
        ):
            self._write_checkpoint(state, f"epoch_{epoch_completed:04d}.pt")
        if self.config.save_best and self.config.monitor.startswith("train/"):
            self._maybe_write_best(state)

    def on_train_end(self, state: TrainerState) -> None:
        if state.optimizer_step != self._last_last_pt_optimizer_step:
            self._write_last(state)
        self.offer_last(state, final=True)

    def on_validation_end(self, state: TrainerState) -> None:
        self._last_is_current = False
        if self.config.save_best and self.config.monitor.startswith("val/"):
            self._maybe_write_best(state)

    def _callback_states(self, state: TrainerState) -> dict[str, dict[str, Any]]:
        if self._callback_states_provider is not None:
            return self._callback_states_provider()
        return {}

    def _scaler_state(self) -> dict[str, Any] | None:
        if self._scaler_state_provider is not None:
            return self._scaler_state_provider()
        return None

    def _payload(self, state: TrainerState) -> dict[str, Any]:
        return build_checkpoint_payload(
            state,
            callback_states=self._callback_states(state),
            scaler_state=self._scaler_state(),
        )

    def _write_last(self, state: TrainerState) -> None:
        from audiotrainer.runs.activity import holding

        with holding("save"):
            payload = self._payload(state)
            self._last_last_pt_optimizer_step = state.optimizer_step
            self._last_is_current = True
            if not is_main():
                return
            last_path = self.save_dir / "last.pt"
            _atomic_save(payload, last_path)
            self._record(state, last_path)
            self.emit("checkpoint_written", path=last_path)

    def _record(self, state: TrainerState, path: Path) -> None:
        if self._written is not None:
            self._written(state.optimizer_step, path)

    def write_last(self, state: TrainerState) -> Path:
        """Atomically write ``last.pt`` (for cooperative shutdown without ``on_train_end``)."""
        self._write_last(state)
        return self.save_dir / "last.pt"

    def ensure_last(self, state: TrainerState) -> None:
        """Write ``last.pt`` unless it already describes this exact point of training."""
        if not self._last_is_current:
            self._write_last(state)

    def offer_last(self, state: TrainerState, *, final: bool = False) -> None:
        if is_main() and self._upload is not None:
            self._upload(state, self.save_dir / "last.pt", final)

    def _write_checkpoint(self, state: TrainerState, snapshot_name: str) -> None:
        from audiotrainer.runs.activity import holding

        with holding("save"):
            payload = self._payload(state)
            self._last_last_pt_optimizer_step = state.optimizer_step
            self._last_is_current = True
            snapshot_path = self.save_dir / snapshot_name
            if is_main():
                last_path = self.save_dir / "last.pt"
                _atomic_save(payload, last_path)
                self._record(state, last_path)
                self.emit("checkpoint_written", path=last_path)
                _atomic_save(payload, snapshot_path)
                self._record(state, snapshot_path)
                self.emit("checkpoint_written", path=snapshot_path)
        if self._upload is not None and (is_main() or self._upload_barrier):
            self._upload(state, snapshot_path, False)
        if is_main():
            self._prune_rotated(snapshot_path.name.split("_", maxsplit=1)[0])

    def _maybe_write_best(self, state: TrainerState) -> None:
        metric = self._read_metric(state)
        if metric is None:
            return
        if self._is_better(metric, state.best_metric):
            from audiotrainer.runs.activity import holding

            state.best_metric = metric
            state.best_optimizer_step = state.optimizer_step
            with holding("save"):
                payload = self._payload(state)
                if not is_main():
                    return
                best_path = self.save_dir / "best.pt"
                _atomic_save(payload, best_path)
                self.emit("checkpoint_written", path=best_path)

    def _prune_rotated(self, prefix: str) -> None:
        snapshots = sorted(self.save_dir.glob(f"{prefix}_*.pt"))
        excess = len(snapshots) - self.config.keep_last_n
        candidates = snapshots[: max(excess, 0)]
        retained = self._retain_pending(candidates) if self._retain_pending else set()
        for stale in candidates:
            if stale in retained:
                continue
            try:
                stale.unlink()
            except FileNotFoundError:
                pass

    def _read_metric(self, state: TrainerState) -> float | None:
        monitor = self.config.monitor
        if monitor in state.last_val_metrics:
            return state.last_val_metrics[monitor]
        if monitor in state.last_metrics:
            return state.last_metrics[monitor]
        if monitor == "train/loss" and state.last_loss is not None:
            return state.last_loss
        if monitor == "val/loss":
            return state.last_val_metrics.get("val/loss")
        return None

    def _is_better(self, candidate: float, current: float | None) -> bool:
        if current is None:
            return True
        if self.config.mode == "min":
            return candidate < current
        return candidate > current


__all__ = ["Checkpoint", "build_checkpoint_payload"]
