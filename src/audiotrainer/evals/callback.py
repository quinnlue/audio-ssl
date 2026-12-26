"""In-training eval callback.

Each run deep-copies the live student model, so the trainer needs memory for a
second copy of the weights while the eval executes.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, ClassVar

import torch
from audiossl.distributed import broadcast_object, is_main
from audiossl.runtime import derive_seed

from audiotrainer.callbacks.callback import Callback
from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.metrics import normalize_eval_metrics
from audiotrainer.evals.rng import isolate_random_state
from audiotrainer.evals.weights import load_eval_weights
from audiotrainer.runs.spec import EvalRequest
from audiotrainer.state import TrainerState

logger = logging.getLogger(__name__)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=True, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fp:
        fp.write(line)
        fp.flush()
        os.fsync(fp.fileno())


class InTrainingEvalCallback(Callback):
    """Run one eval every ``every_n_steps`` and at train end.

    The eval receives ``copy.deepcopy`` of the live student model. That needs
    memory for a second copy of the weights for the duration of ``run``.
    Random state is isolated so the eval cannot change training. Failures are
    logged and recorded; training continues.
    """

    phase: ClassVar = "evaluate"

    def __init__(
        self,
        request: EvalRequest,
        *,
        run_dir: str | Path,
        train_config: Any,
        device: torch.device | str,
    ) -> None:
        super().__init__()
        if request.every_n_steps is None:
            raise ValueError("InTrainingEvalCallback requires every_n_steps")
        self.request = request
        self.run_dir = Path(run_dir)
        self.train_config = train_config
        self.device = torch.device(device)
        self._last_step: int | None = None
        self.name = f"InTrainingEval:{request.name}"

    def on_optimizer_step(self, state: TrainerState, ctx) -> None:
        del ctx
        step = state.optimizer_step
        every = self.request.every_n_steps
        if every is None or step <= 0 or step == self._last_step:
            return
        if step % every == 0:
            self._run_eval(state)

    def on_train_end(self, state: TrainerState) -> None:
        if state.optimizer_step == self._last_step:
            return
        self._run_eval(state)

    def _run_eval(self, state: TrainerState) -> None:
        self.emit("validation_start")
        payload: dict[str, Any]
        if is_main():
            seed = derive_seed(state.applied_runtime.seed, self.request.name)
            metrics: dict[str, float] = {}
            error: dict[str, Any] | None = None
            model_copy = None
            try:
                with isolate_random_state(seed=seed):
                    model_copy = copy.deepcopy(state.model)
                    objective_state = state.objective.state_dict()
                    if self.request.weights == "teacher":
                        load_eval_weights(
                            model_copy, {"objective_state": objective_state},
                            weights="teacher", checkpoint_path=self.run_dir,
                        )
                    ctx = EvalContext(
                        device=self.device,
                        seed=seed,
                        out_dir=self.run_dir / "evals" / self.request.name,
                        run_dir=self.run_dir,
                        optimizer_step=state.optimizer_step,
                        train_config=self.train_config,
                        objective_state=objective_state,
                    )
                    raw = self.request.eval.run(model_copy, ctx)
                produced = normalize_eval_metrics(raw)
                metrics = {
                    f"val/{self.request.name}/{key}": value
                    for key, value in produced.items()
                }
            except (Exception, SystemExit) as exc:  # noqa: BLE001 — training must continue
                logger.exception("in-training eval %s failed", self.request.name)
                error = {"type": type(exc).__name__, "message": str(exc)}
            finally:
                del model_copy
            row = {
                "optimizer_step": state.optimizer_step,
                "metrics": {
                    key.split("/", 2)[-1]: value for key, value in metrics.items()
                },
                "state": "completed" if error is None and metrics else "failed",
                "error": error,
            }
            payload = {"metrics": metrics, "row": row}
        else:
            payload = {"metrics": {}, "row": None}
        payload = broadcast_object(payload)
        metrics = dict(payload.get("metrics") or {})
        if metrics:
            state.last_produced_val_metrics = dict(metrics)
            merged = dict(state.last_val_metrics)
            merged.update(metrics)
            state.last_val_metrics = merged
        else:
            state.last_produced_val_metrics = {}
        row = payload.get("row")
        if is_main() and row is not None:
            _append_jsonl(self.run_dir / "evals" / f"{self.request.name}.steps.jsonl", row)
        self._last_step = state.optimizer_step
        self.emit("validation_end")

    def state_dict(self) -> dict[str, Any]:
        return {"last_step": self._last_step}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._last_step = state.get("last_step")


def in_training_callbacks(
    requests: tuple[EvalRequest, ...] | list[EvalRequest],
    *,
    run_dir: str | Path,
    train_config: Any,
    device: torch.device | str,
) -> list[InTrainingEvalCallback]:
    return [
        InTrainingEvalCallback(
            request, run_dir=run_dir, train_config=train_config, device=device
        )
        for request in requests
        if request.every_n_steps is not None
    ]


__all__ = ["InTrainingEvalCallback", "in_training_callbacks"]
