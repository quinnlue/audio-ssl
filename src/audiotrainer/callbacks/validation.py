"""Validation cadence callback."""

from __future__ import annotations

from typing import Any, ClassVar

from audiossl.distributed import broadcast_object, is_main

from ..evaluation import ClassificationEvaluator, Evaluator, ObjectiveLossEvaluator
from ..evals.rng import isolate_random_state
from ..state import TrainerState
from .callback import Callback
from .checkpoint import missing_monitor_message


class ValidationCallback(Callback):
    """Run an evaluator at the cadence configured by ``RunConfig.evaluation``."""

    phase: ClassVar = "evaluate"
    name: ClassVar[str] = "ValidationCallback"

    def __init__(self, evaluator: Evaluator) -> None:
        super().__init__()
        if not hasattr(evaluator, "evaluate") or not callable(evaluator.evaluate):
            raise TypeError(
                "ValidationCallback.evaluator must provide evaluate(model, state)"
            )
        self.evaluator = evaluator
        self._last_val_step: int | None = None

    def on_train_start(self, state: TrainerState) -> None:
        config = state.run_config.evaluation
        if config is not None and config.before_train:
            self._run_validation(state)

    def on_optimizer_step(self, state: TrainerState, ctx) -> None:
        del ctx
        config = state.run_config.evaluation
        if config is None or config.every_n_steps is None:
            return
        step = state.optimizer_step
        if step <= 0 or step == self._last_val_step:
            return
        if step % config.every_n_steps == 0:
            self._run_validation(state)

    def on_train_epoch_end(self, state: TrainerState) -> None:
        config = state.run_config.evaluation
        if config is None or config.every_n_epochs is None:
            return
        if (state.epoch + 1) % config.every_n_epochs == 0:
            self._run_validation(state)

    def on_train_end(self, state: TrainerState) -> None:
        config = state.run_config.evaluation
        if config is None or not config.at_train_end:
            return
        if state.optimizer_step == self._last_val_step:
            return
        self._run_validation(state)

    def _run_validation(self, state: TrainerState) -> None:
        self.emit("validation_start")
        payload: dict[str, Any]
        if is_main():
            try:
                with isolate_random_state():
                    metrics = self.evaluator.evaluate(state.model, state)
                produced = {
                    key if key.startswith("val/") else f"val/{key}": float(value)
                    for key, value in metrics.items()
                }
                payload = {
                    "ok": True,
                    "metrics": produced,
                    "fixed_metrics": type(self.evaluator) in (
                        ClassificationEvaluator, ObjectiveLossEvaluator,
                    ),
                }
            except Exception as exc:  # noqa: BLE001 — broadcast so other ranks fail too
                payload = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
        else:
            payload = {"ok": True, "metrics": {}}
        payload = broadcast_object(payload)
        if not payload.get("ok", False):
            raise RuntimeError(
                "Validation failed on rank 0: "
                f"{payload.get('error_type')}: {payload.get('error_message')}"
            )
        produced = dict(payload.get("metrics") or {})
        state.last_produced_val_metrics = produced
        merged = dict(state.last_val_metrics)
        merged.update(produced)
        state.last_val_metrics = merged
        self._last_val_step = state.optimizer_step
        if payload["fixed_metrics"] and not state.training_finished:
            self._check_monitor(state, produced)
        self.emit("validation_end")

    @staticmethod
    def _check_monitor(state: TrainerState, produced: dict[str, float]) -> None:
        """Stop on a misspelt ``val/<metric>``: a built-in evaluator never adds one later."""
        config = state.run_config.checkpoint
        if config is None or not config.save_best or config.monitor in produced:
            return
        if config.monitor.startswith("val/") and config.monitor.count("/") == 1:
            raise ValueError(missing_monitor_message(config.monitor, produced))

    def state_dict(self) -> dict[str, Any]:
        return {"last_val_step": self._last_val_step}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._last_val_step = state.get("last_val_step")


__all__ = ["ValidationCallback"]
