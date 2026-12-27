"""The ``audio`` run data source: local ``realssl.audio`` splits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from audiossl.config import BatchConfig
from audiossl.config.json_loader import _build_dataclass
from audiossl.config.run import LoaderConfig
from audiossl.data.dataset import (
    AudioDataset,
    collate_audio,
    crop_sample_count,
    validate_audio_processor,
)
from audiossl.data.format import read_manifest

from .data import DataSource, make_loader
from .plugins import register_data

_SPLITS = ("train", "val")


@register_data("audio")
class AudioDataSource(DataSource):
    """A train split and an optional validation split, cropped to ``crop_seconds``.

    Relative paths are relative to the config file's folder. The paths as written
    are part of the run identity; ``resolved_train`` and ``resolved_val`` are
    filled in by the config loader and are not.
    """

    train: str
    sample_rate: int
    crop_seconds: float
    val: str | None = None
    resolved_train: str | None = None
    resolved_val: str | None = None

    operational_fields = frozenset({"resolved_train", "resolved_val"})

    def prepare(self, config_dir: Path, processor: object | None = None) -> None:
        """Resolve the split paths and check the crop against the model's processor."""
        for split in _SPLITS:
            resolved = _resolve_split(
                split, getattr(self, split), getattr(self, f"resolved_{split}"), config_dir
            )
            setattr(self, f"resolved_{split}", resolved)
        if processor is not None:
            self.check_processor(processor)

    def check_processor(self, processor: object) -> None:
        validate_audio_processor(processor, self.sample_rate, self.crop_seconds)

    def _path(self, split: str) -> Path | None:
        written = getattr(self, split)
        if written is None:
            return None
        return Path(getattr(self, f"resolved_{split}") or written).expanduser()

    def validate(self) -> None:
        crop_sample_count(self.sample_rate, self.crop_seconds)
        for split in _SPLITS:
            self._check_split(split)

    def _check_split(self, split: str) -> Path | None:
        path = self._path(split)
        if path is None:
            return None
        try:
            read_manifest(path)
            for filename in ("dataset_info.json", "state.json"):
                if not (path / filename).is_file():
                    raise ValueError(f"{path / filename}: expected a file written by save_to_disk")
        except ValueError as exc:
            raise ValueError(f"data.{split}={getattr(self, split)!r}: {exc}") from exc
        return path

    def _open_split(self, split: str) -> Path | None:
        """The split to load. A run folder is read without it, so it may be gone by now."""
        try:
            return self._check_split(split)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. If the data moved, set data.{split} to the new folder "
                f"and delete data.resolved_{split}."
            ) from exc

    def fingerprint(self) -> str:
        """Hash the content hashes and loading options. Reads manifests, not audio."""
        fields: dict = {
            "sample_rate": self.sample_rate,
            "crop_seconds": float(self.crop_seconds),
        }
        for split in _SPLITS:
            path = self._path(split)
            manifest = None if path is None else read_manifest(path)
            fields[split] = manifest and (
                manifest.decoder, manifest.channels, manifest.content_sha256
            )
        encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "audio:v1:" + hashlib.sha256(encoded).hexdigest()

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
            self._open_split("train"),
            sample_rate=self.sample_rate,
            crop_seconds=self.crop_seconds,
            # Read before the trainer re-seeds the generator for each epoch.
            crop_seed=generator.initial_seed(),
        )
        return make_loader(
            dataset, batch, loader, generator=generator, collate_fn=collate_audio,
            rank=rank, world_size=world_size, carry_epoch=True,
        )

    def make_val_loader(
        self, batch: BatchConfig, loader: LoaderConfig, *, generator: torch.Generator
    ):
        path = self._open_split("val")
        if path is None:
            return None
        dataset = AudioDataset(path, sample_rate=self.sample_rate, crop_seconds=self.crop_seconds)
        return make_loader(
            dataset, replace(batch, shuffle=False, drop_last=False), loader,
            generator=generator, collate_fn=collate_audio,
        )


def _resolve_split(
    split: str, written: str | None, resolved: str | None, config_dir: Path
) -> str | None:
    """Return the absolute path to store beside ``data.<split>``, or ``None``.

    Follows ``init_from.checkpoint``: a stored resolved path must still match the
    path as written, and a ``~`` path is expanded on whichever host uses it.
    """
    from audiotrainer.runs.spec import _checkpoint_path_matches

    if written is None:
        if resolved is not None:
            raise ValueError(f"data.resolved_{split} requires data.{split}")
        return None
    if not written.strip():
        raise ValueError(f"data.{split}={written!r}, expected the path of a split folder")
    if resolved is not None:
        if not Path(resolved).is_absolute() or not _checkpoint_path_matches(written, resolved):
            raise ValueError(
                f"data.resolved_{split}={resolved!r} is not an absolute path matching "
                f"data.{split}={written!r}. To use another folder, set data.{split} to it "
                f"and delete data.resolved_{split}."
            )
        return resolved
    if written.startswith("~"):
        return None
    absolute = str((config_dir / written).absolute())
    return None if absolute == written else absolute


def resolve_eval_data(
    eval_obj: object,
    config_dir: Path,
    processor: object | None = None,
    *,
    must_exist: bool = True,
) -> None:
    """Treat an ``audio`` source inside a ``linear_probe`` like the run's own data."""
    from audiotrainer.evals.linear_probe import LinearProbe

    if not isinstance(eval_obj, LinearProbe):
        return
    payload = eval_obj.data
    if not isinstance(payload, dict) or payload.get("type") != "audio":
        return
    fields = {key: value for key, value in payload.items() if key != "type"}
    source = _build_dataclass(AudioDataSource, fields, "data", strict_scalars=True)
    source.prepare(config_dir, processor)
    if must_exist:
        source.validate()
    resolved = {f"resolved_{split}": getattr(source, f"resolved_{split}") for split in _SPLITS}
    eval_obj.data = {**payload, **{key: path for key, path in resolved.items() if path}}
