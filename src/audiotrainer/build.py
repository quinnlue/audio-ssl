"""Config-driven construction of a fully wired :class:`Trainer`."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from audiossl.config import AudioSSLTrainingConfig, WandBConfig, validate_config
from audiossl.config.run import RunConfig
from audiossl.modelling.model import AudioModel
from audiossl.modelling.objectives import build_objective
from audiossl.modelling.objectives._base import Objective
from audiossl.modelling.objectives.objective import resolve_objective_class
from audiossl.modelling.objectives.sft.sft import SFTObjective
from audiossl.rng import new_manual_seed_generator
from audiossl.distributed import rank as dist_rank
from audiossl.distributed import world_size as dist_world_size
from audiossl.runtime import derive_seed

from .augment import AugmentationPipeline
from .callbacks import Callback, ValidationCallback, WandBLogger
from .data import DataModule
from .evaluation import ClassificationEvaluator, ObjectiveLossEvaluator
from .trainer import Trainer

logger = logging.getLogger(__name__)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**31
    torch.manual_seed(worker_seed + worker_id)
    _register_data_worker(worker_id)


def _register_data_worker(worker_id: int) -> None:
    try:
        from audiotrainer.runs.processes import register_data_worker

        register_data_worker(worker_id)
    except Exception:
        return


def _prepare_loader(loader: DataLoader, config) -> DataLoader:
    """Apply worker timeout, process identity, and stack dumps without changing samples."""

    workers = int(getattr(loader, "num_workers", 0) or 0)
    if workers <= 0:
        return loader
    timeout = float(getattr(config, "timeout_seconds", 0) or 0)
    if timeout:
        loader.timeout = timeout
    previous = loader.worker_init_fn

    def _init(worker_id: int, previous=previous) -> None:
        from audiotrainer.runs.activity import prepare_data_worker

        prepare_data_worker()
        if previous is None:
            _worker_init_fn(worker_id)
            return
        previous(worker_id)
        _register_data_worker(worker_id)

    loader.worker_init_fn = _init
    return loader


def _rank_component_seed(seed: int, component: str) -> int:
    """Rank 0 keeps ``component``; later ranks use ``component/rank{r}``."""
    current = dist_rank()
    if current <= 0:
        return derive_seed(seed, component)
    return derive_seed(seed, f"{component}/rank{current}")


def _make_train_loader(data: DataModule, batch, loader, *, generator: torch.Generator):
    kwargs = {"generator": generator}
    try:
        parameters = inspect.signature(data.make_train_loader).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    )
    if accepts_var_kw or "rank" in parameters:
        kwargs["rank"] = dist_rank()
    if accepts_var_kw or "world_size" in parameters:
        kwargs["world_size"] = dist_world_size()
    return data.make_train_loader(batch, loader, **kwargs)


@dataclass(frozen=True)
class TrainerBuildComponents:
    """Shared wiring for fresh starts, resumes, and runner-owned run folders."""

    model: AudioModel
    objective: Objective
    train_loader: DataLoader
    data_fingerprint: str
    callbacks: tuple[Callback, ...]


def build_trainer_components(
    train_config: AudioSSLTrainingConfig,
    data: DataModule,
    *,
    run_config: RunConfig | None = None,
    callbacks: Sequence[Callback] = (),
    model: AudioModel | None = None,
) -> TrainerBuildComponents:
    """Build model, objective, loaders, and user callbacks from config + data."""

    validate_config(train_config)
    run_config = run_config or RunConfig()
    validate_config(run_config)

    if not isinstance(data, DataModule):
        raise TypeError(
            f"build_trainer expected DataModule, got {type(data).__name__}"
        )

    if model is None:
        model = AudioModel(train_config.model)
    else:
        if not isinstance(model, AudioModel):
            raise TypeError(
                f"build_trainer expected AudioModel or None, got {type(model).__name__}"
            )
        if model.config != train_config.model:
            raise ValueError(
                "build_trainer: injected model.config does not match train_config.model"
            )
    seed = model.applied_runtime.seed
    rng_device = model.applied_runtime.device

    augmentor = None
    if train_config.trainer.augmentor is not None:
        aug_gen = new_manual_seed_generator(_rank_component_seed(seed, "augment"), rng_device)
        augmentor = AugmentationPipeline(train_config.trainer.augmentor, generator=aug_gen)

    objective_cls = resolve_objective_class(train_config.objective)
    generator = None
    if objective_cls.uses_generator:
        generator = new_manual_seed_generator(
            _rank_component_seed(seed, "objective/masking"), rng_device
        )

    objective = build_objective(
        model,
        train_config.objective,
        augmentor=augmentor,
        generator=generator,
    )

    train_gen = torch.Generator().manual_seed(derive_seed(seed, "data/train"))
    train_loader = _make_train_loader(
        data,
        train_config.trainer.batch,
        run_config.loader,
        generator=train_gen,
    )
    train_loader = _prepare_loader(train_loader, run_config.loader)

    user_callbacks = list(callbacks)
    if run_config.evaluation is not None:
        val_gen = torch.Generator().manual_seed(derive_seed(seed, "data/val"))
        val_loader = data.make_val_loader(
            train_config.trainer.batch,
            run_config.loader,
            generator=val_gen,
        )
        if val_loader is None:
            raise ValueError(
                "RunConfig.evaluation is set but DataModule.make_val_loader returned None"
            )
        val_loader = _prepare_loader(val_loader, run_config.loader)
        mp = train_config.trainer.mixed_precision
        eval_kwargs = {
            "use_autocast": mp is not None,
            "autocast_dtype": mp.dtype if mp is not None else None,
            "eval_seed": derive_seed(seed, "validation"),
        }
        if isinstance(objective, SFTObjective):
            evaluator = ClassificationEvaluator(objective, val_loader, **eval_kwargs)
        else:
            evaluator = ObjectiveLossEvaluator(objective, val_loader, **eval_kwargs)
        if not any(isinstance(cb, ValidationCallback) for cb in user_callbacks):
            user_callbacks.insert(0, ValidationCallback(evaluator))

    for logger_cfg in run_config.loggers:
        if isinstance(logger_cfg, WandBConfig):
            if not any(isinstance(cb, WandBLogger) for cb in user_callbacks):
                user_callbacks.append(
                    WandBLogger(config=logger_cfg, train_config=train_config)
                )
        else:
            raise TypeError(
                f"Unsupported logger config {type(logger_cfg).__name__}; "
                "register a factory or pass an explicit Callback"
            )

    return TrainerBuildComponents(
        model=model,
        objective=objective,
        train_loader=train_loader,
        data_fingerprint=data.fingerprint(),
        callbacks=tuple(user_callbacks),
    )


def build_trainer(
    train_config: AudioSSLTrainingConfig,
    data: DataModule,
    *,
    run_config: RunConfig | None = None,
    callbacks: Sequence[Callback] = (),
    model: AudioModel | None = None,
    resume_from: Path | str | None = None,
    runner_managed: bool = False,
) -> Trainer:
    """Build model, objective, loaders, evaluator, and trainer from config + data.

    When ``resume_from`` is set, builds the same components as a fresh run and
    restores training state via :meth:`Trainer.from_checkpoint`.

    When ``runner_managed`` is true, the caller owns ``config.json`` and
    ``provenance.json``; the trainer still attaches metrics, checkpointing, and
    logging callbacks according to ``run_config``.
    """

    built = build_trainer_components(
        train_config,
        data,
        run_config=run_config,
        callbacks=callbacks,
        model=model,
    )
    run_config = run_config or RunConfig()

    if resume_from is not None:
        return Trainer.from_checkpoint(
            resume_from,
            model=built.model,
            objective=built.objective,
            train_loader=built.train_loader,
            train_config=train_config,
            run_config=run_config,
            data_fingerprint=built.data_fingerprint,
            callbacks=built.callbacks,
            runner_managed=runner_managed,
        )

    return Trainer(
        built.model,
        built.objective,
        built.train_loader,
        train_config,
        run_config=run_config,
        data_fingerprint=built.data_fingerprint,
        callbacks=built.callbacks,
        runner_managed=runner_managed,
    )


__all__ = ["TrainerBuildComponents", "build_trainer", "build_trainer_components"]
