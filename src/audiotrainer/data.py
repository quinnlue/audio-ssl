"""DataModule protocol: caller-owned datasets with a stable fingerprint."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

import torch
from torch.utils.data import DataLoader, Dataset

from audiossl.config import BatchConfig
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

    def validate(self) -> None:
        """Optional hook to reject invalid field combinations before training."""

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
    return DataLoader(**kwargs)


__all__ = [
    "DataModule",
    "DataSource",
    "ResumableSampler",
    "make_loader",
]
