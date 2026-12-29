"""DataModule protocol: caller-owned datasets with a stable fingerprint."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol, runtime_checkable

import torch
from torch.utils.data import DataLoader, Dataset

from audiossl.config import AudioSSLTrainingConfig, BatchConfig
from audiossl.config.run import LoaderConfig
from audiossl.data.sampler import EpochSampler, ResumableSampler


@runtime_checkable
class DataModule(Protocol):
    """Caller-owned data surface used by :func:`audiotrainer.build.build_trainer`.

    The library does not invent a dataset format. Callers implement this
    protocol so loaders and the run fingerprint stay under their control.
    """

    def fingerprint(self) -> str:
        """Stable identity of the dataset/split/crop policy for the run fingerprint."""

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ) -> DataLoader:
        """Build the training DataLoader.

        ``generator`` is seeded by the trainer from ``RuntimeConfig.seed`` and
        must drive any shuffle/sampling randomness owned by the loader.
        """

    def make_val_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
    ) -> DataLoader | None:
        """Build the validation DataLoader, or ``None`` when validation is unused."""


@dataclass(kw_only=True)
class DataSource(DataModule):
    """Base class for registered run data sources.

    Training loaders built for this library must satisfy:

    * The loader exposes a length (``len(loader)`` is defined).
    * Random cropping or augmentation inside a dataset must depend only on the
      run seed, epoch, and example index — not on the DataLoader worker's
      random state — so a resumed run matches an uninterrupted one.
    """

    operational_fields: ClassVar[frozenset[str]] = frozenset()
    identity_omit_empty: ClassVar[frozenset[str]] = frozenset()
    """Fields left out of the run identity while unset or empty."""
    requires_max_steps: ClassVar[bool] = False
    """Whether a run must set ``loop.max_steps`` to use this source."""

    def validate(self) -> None:
        """Optional hook to reject invalid field combinations before training."""

    def prepare_run(
        self, run_dir: Path, *, num_positions: int | None, resume: bool = False
    ) -> None:
        """Optional hook, called once by the runner before training starts.

        It runs in the parent worker, before any DDP rank starts, and may write
        to ``run_dir``. ``num_positions`` is the number of examples the whole run
        reads across all devices, or ``None`` without ``loop.max_steps``.
        """

    def prepare_training_run(
        self, run_dir: Path, train: AudioSSLTrainingConfig, devices: int, *, resume: bool = False
    ) -> None:
        """Prepare a configured run, including data that needs the batch or loop settings."""
        self.prepare_run(run_dir, num_positions=run_positions(train, devices), resume=resume)

    def use_run(self, run_dir: Path, *, num_positions: int | None) -> None:
        """Optional hook for a DDP rank, to use what :meth:`prepare_run` wrote."""

    def fingerprint(self) -> str:
        raise NotImplementedError

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ) -> DataLoader:
        raise NotImplementedError

    def make_val_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
    ) -> DataLoader | None:
        raise NotImplementedError


def run_positions(train: AudioSSLTrainingConfig, devices: int) -> int | None:
    """Examples read by a whole run of ``loop.max_steps``, across all devices."""
    if train.trainer.loop.max_steps is None:
        return None
    batch = train.trainer.batch
    return (
        train.trainer.loop.max_steps
        * batch.gradient_accumulation_steps
        * batch.per_device_batch_size
        * devices
    )


def make_loader(
    dataset: Dataset,
    batch: BatchConfig,
    loader: LoaderConfig,
    *,
    generator: torch.Generator,
    collate_fn: Callable | None,
    rank: int = 0,
    world_size: int = 1,
    carry_epoch: bool = False,
) -> DataLoader:
    """Build a DataLoader using :class:`ResumableSampler` and run configs."""

    sampler_type = EpochSampler if carry_epoch else ResumableSampler
    sampler = sampler_type(
        len(dataset),
        batch_size=batch.per_device_batch_size,
        shuffle=batch.shuffle,
        generator=generator,
        drop_last=batch.drop_last,
        rank=rank,
        world_size=world_size,
    )
    kwargs: dict = {
        "dataset": dataset,
        "batch_size": batch.per_device_batch_size,
        "sampler": sampler,
        "drop_last": batch.drop_last,
        "collate_fn": collate_fn,
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "persistent_workers": loader.persistent_workers,
        "generator": generator,
    }
    if loader.num_workers > 0 and loader.prefetch_factor is not None:
        kwargs["prefetch_factor"] = loader.prefetch_factor
    if loader.num_workers > 0 and loader.timeout_seconds:
        kwargs["timeout"] = float(loader.timeout_seconds)
    return DataLoader(**kwargs)


__all__ = [
    "DataModule",
    "DataSource",
    "ResumableSampler",
    "make_loader",
    "run_positions",
]
