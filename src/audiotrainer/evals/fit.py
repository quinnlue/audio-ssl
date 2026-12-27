"""Train a scored model further, for :meth:`EvalContext.fit`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from audiossl.config import AudioSSLTrainingConfig, SFTObjectiveConfig, TrainerConfig, validate_config
from audiossl.config.config import ObjectiveConfig
from audiossl.config.json_loader import _build_value
from audiossl.config.run import LoaderConfig, RunConfig
from audiossl.distributed import world_size
from audiossl.modelling.model import AudioModel
from audiossl.modelling.objectives._base import Objective

from audiotrainer.build import build_trainer
from audiotrainer.callbacks import Callback
from audiotrainer.evals.data import build_data_source
from audiotrainer.trainer import CooperativeTrainingStop


class _Enough(CooperativeTrainingStop):
    """The few steps of a ``realssl check`` are done."""


class _StopAfter(Callback):
    name = "StopFitAfter"

    def __init__(self, steps: int) -> None:
        super().__init__()
        self._steps = steps

    def on_optimizer_step(self, state, ctx) -> None:  # noqa: ARG002
        if state.optimizer_step >= self._steps:
            raise _Enough


class _KeepBackboneInEvalMode(Callback):
    name = "KeepBackboneInEvalMode"

    def on_train_batch_start(self, state, batch) -> None:  # noqa: ARG002
        # The trainer sets the objective and its children to train mode each epoch.
        if state.objective.model.training:
            state.objective.model.eval()


def _refuse_devices(**sections: Any) -> None:
    for name, section in sections.items():
        if isinstance(section, Mapping) and section.get("devices", 1) != 1:
            raise ValueError(
                f"ctx.fit: {name}.devices={section['devices']!r}, but an eval trains on one "
                "device. Remove the field."
            )
    if world_size() > 1:
        raise RuntimeError(
            f"ctx.fit trains on one device, but this process is one of {world_size()} ranks"
        )


def fit_model(
    model: AudioModel,
    base: AudioSSLTrainingConfig,
    *,
    objective: Any,
    trainer: Any,
    data: Any,
    loader: Any,
    run_dir: Path,
    stop_after: int | None = None,
) -> Objective:
    """Train ``model`` in place; everything is written under ``run_dir``."""
    _refuse_devices(objective=objective, trainer=trainer, data=data)
    config = replace(
        base,
        model=model.config,
        objective=_build_value(ObjectiveConfig, objective, "objective", strict_scalars=True),
        trainer=_build_value(TrainerConfig, trainer, "trainer", strict_scalars=True),
    )
    validate_config(config)
    if isinstance(data, Mapping):
        data = build_data_source(data, "data", config.model.processor)
    loader = _build_value(LoaderConfig, {} if loader is None else loader, "loader", strict_scalars=True)
    callbacks = [] if stop_after is None else [_StopAfter(stop_after)]
    flags = {}
    modes = {}
    if isinstance(config.objective, SFTObjectiveConfig) and config.objective.freeze_backbone:
        flags = {param: param.requires_grad for param in model.parameters()}
        modes = {module: module.training for module in model.modules()}
        callbacks.append(_KeepBackboneInEvalMode())
    try:
        fitted = build_trainer(
            config,
            data,
            run_config=RunConfig(run_dir=str(run_dir), loader=loader),
            callbacks=callbacks,
            model=model,
        )
        try:
            fitted.fit()
        except _Enough:
            pass
        return fitted.objective
    finally:
        for param, requires_grad in flags.items():
            param.requires_grad_(requires_grad)
        for module, training in modes.items():
            module.training = training


__all__ = ["fit_model"]
