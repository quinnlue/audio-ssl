"""Register the standard local audio split as a run data source."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig
from audiossl.data.dataset import AudioDataset, collate_audio, crop_sample_count
from audiossl.data.format import read_manifest

from .data import DataSource, make_loader
from .plugins import register_data


@register_data("audio")
class AudioDataSource(DataSource):
    train: str
    sample_rate: int
    crop_seconds: float
    val: str | None = None
    resolved_train: str | None = None
    resolved_val: str | None = None

    operational_fields = frozenset({"resolved_train", "resolved_val"})

    def resolve_paths(self, config_dir: Path) -> None:
        for split in ("train", "val"):
            written = getattr(self, split)
            resolved = getattr(self, f"resolved_{split}")
            if resolved is not None and (written is None or not Path(resolved).is_absolute()):
                raise ValueError(
                    f"data.resolved_{split}={resolved!r}, expected an absolute path for data.{split}"
                )
            if written is not None:
                if not written.strip():
                    raise ValueError(f"data.{split}={written!r}, expected a non-empty split path")
                path = resolved or str((config_dir / Path(written).expanduser()).resolve())
                setattr(self, f"resolved_{split}", path if path != written else None)

    @property
    def train_path(self) -> Path:
        return Path(self.resolved_train or self.train).expanduser()

    @property
    def val_path(self) -> Path | None:
        return None if self.val is None else Path(self.resolved_val or self.val).expanduser()

    def validate(self) -> None:
        crop_sample_count(self.sample_rate, self.crop_seconds)
        for split, path in (("train", self.train_path), ("val", self.val_path)):
            if path is not None:
                try:
                    read_manifest(path)
                    for filename in ("dataset_info.json", "state.json"):
                        if not (path / filename).is_file():
                            raise ValueError(f"{path / filename}: expected a save_to_disk split file")
                except ValueError as exc:
                    raise ValueError(f"data.{split}={getattr(self, split)!r}: {exc}") from exc

    def fingerprint(self) -> str:
        def split_fingerprint(path: Path | None):
            if path is None:
                return None
            manifest = read_manifest(path)
            return (manifest.decoder, manifest.channels, manifest.content_sha256)

        fields = {
            "train": split_fingerprint(self.train_path),
            "val": split_fingerprint(self.val_path),
            "sample_rate": self.sample_rate,
            "crop_seconds": self.crop_seconds,
        }
        return "audio:v1:" + hashlib.sha256(
            json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ):
        dataset = AudioDataset(
            self.train_path, sample_rate=self.sample_rate, crop_seconds=self.crop_seconds,
            crop_seed=generator.initial_seed(),
        )
        return make_loader(
            dataset, batch, loader, generator=generator, collate_fn=collate_audio,
            rank=rank, world_size=world_size, carry_epoch=True,
        )

    def make_val_loader(self, batch: BatchConfig, loader: LoaderConfig, *, generator: torch.Generator):
        path = self.val_path
        if path is None:
            return None
        dataset = AudioDataset(path, sample_rate=self.sample_rate, crop_seconds=self.crop_seconds)
        return make_loader(
            dataset, replace(batch, shuffle=False, drop_last=False), loader,
            generator=generator, collate_fn=collate_audio,
        )
