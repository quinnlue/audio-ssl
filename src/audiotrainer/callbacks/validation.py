"""Validation cadence callback."""

from __future__ import annotations

from typing import Any, ClassVar

from audiossl.distributed import broadcast_object, is_main, world_size

from audiotrainer.main_only import run_on_main

from ..evaluation import Evaluator
from ..evals.rng import isolate_random_state
from ..state import TrainerState
from .callback import Callback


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
        from audiotrainer.runs.activity import report

        self.emit("validation_start")
        total = _validation_batches(self.evaluator)
        report("validate", done=0, total=total)

        def evaluate_main(_stop=None) -> dict[str, Any]:
            del _stop
            try:
                with isolate_random_state():
                    metrics = self.evaluator.evaluate(state.model, state)
                produced = {
                    key if key.startswith("val/") else f"val/{key}": float(value)
                    for key, value in metrics.items()
                }
                return {"ok": True, "metrics": produced}
            except Exception as exc:  # noqa: BLE001 — broadcast so other ranks fail too
                return {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }

        directory = state.run_config.run_dir
        if world_size() > 1 and directory:
            # Long validation must not sit inside a collective: other ranks poll.
            try:
                payload = run_on_main(evaluate_main, directory=directory)
            except RuntimeError as exc:
                report("train")
                raise RuntimeError(f"Validation failed on rank 0: {exc}") from exc
        else:
            payload = evaluate_main() if is_main() else {"ok": True, "metrics": {}}
            payload = broadcast_object(payload)
        if not payload.get("ok", False):
            report("train")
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
        self.emit("validation_end")
        report("train")


def _validation_batches(evaluator: Evaluator) -> int | None:
    loader = getattr(evaluator, "loader", None)
    if loader is None:
        return None
    try:
        total = len(loader)
    except TypeError:
        return None
    limit = getattr(evaluator, "max_batches", None)
    if isinstance(limit, int) and limit > 0:
        return min(total, limit)
    return total

    def state_dict(self) -> dict[str, Any]:
        return {"last_val_step": self._last_val_step}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._last_val_step = state.get("last_val_step")


__all__ = ["ValidationCallback"]
