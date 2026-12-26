"""In-memory synthetic waveforms for tests and tiny runs."""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch.utils.data import Dataset

from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig

from .collate_fn import collate_fn, collate_labeled_fn
from .data import DataSource, make_loader
from .plugins import register_data

_SAMPLE_RATE = 16_000


class _SyntheticWaveformDataset(Dataset):
    def __init__(
        self,
        *,
        num_examples: int,
        length: int,
        num_classes: int,
        seed: int,
    ) -> None:
        self.num_examples = num_examples
        self.length = length
        self.num_classes = num_classes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_examples

    def __getitem__(self, index: int) -> dict:
        gen = torch.Generator().manual_seed(self.seed + index * 9_973)
        t = torch.arange(self.length, dtype=torch.float32) / _SAMPLE_RATE
        if self.num_classes > 0:
            label = index % self.num_classes
            frequency = 220.0 * (label + 1)
        else:
            label = None
            frequency = 440.0
        tone = torch.sin(2.0 * math.pi * frequency * t)
        noise = 0.05 * torch.randn(self.length, generator=gen)
        wave = tone + noise
        if label is not None:
            return {"x": wave, "y": label}
        return {"x": wave}


@register_data("synthetic")
class SyntheticDataSource(DataSource):
    """Short tone-plus-noise clips generated in memory."""

    num_examples: int = 64
    num_val_examples: int = 0
    length: int = 4_800
    num_classes: int = 0
    seed: int = 0

    def validate(self) -> None:
        if self.num_examples < 1:
            raise ValueError("synthetic.num_examples must be >= 1")
        if self.num_val_examples < 0:
            raise ValueError("synthetic.num_val_examples must be >= 0")
        if self.length < 1:
            raise ValueError("synthetic.length must be >= 1")
        if self.num_classes < 0:
            raise ValueError("synthetic.num_classes must be >= 0")

    def fingerprint(self) -> str:
        return (
            f"synthetic:n={self.num_examples}:val={self.num_val_examples}:"
            f"len={self.length}:classes={self.num_classes}:seed={self.seed}"
        )

    def _collate(self, items: list[dict]):
        if self.num_classes > 0:
            return collate_labeled_fn(
                {"x": [item["x"] for item in items], "y": [item["y"] for item in items]}
            )
        return collate_fn({"x": [item["x"] for item in items]})

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ):
        dataset = _SyntheticWaveformDataset(
            num_examples=self.num_examples,
            length=self.length,
            num_classes=self.num_classes,
            seed=self.seed,
        )
        return make_loader(
            dataset,
            batch,
            loader,
            generator=generator,
            collate_fn=self._collate,
            rank=rank,
            world_size=world_size,
        )

    def make_val_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
    ):
        if self.num_val_examples == 0:
            return None
        dataset = _SyntheticWaveformDataset(
            num_examples=self.num_val_examples,
            length=self.length,
            num_classes=self.num_classes,
            seed=self.seed + 1,
        )
        return make_loader(
            dataset,
            replace(batch, shuffle=False, drop_last=False),
            loader,
            generator=generator,
            collate_fn=self._collate,
        )


__all__ = ["SyntheticDataSource"]
