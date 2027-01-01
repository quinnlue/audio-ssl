"""The ``audio`` and ``mixture`` run data sources: local ``realssl.audio`` splits."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch.utils.data import DataLoader

from audiossl.config import AudioSSLTrainingConfig, BatchConfig
from audiossl.config.config import REQUIRED_NON_NULL
from audiossl.config.run import LoaderConfig
from audiossl.data.dataset import (
    AudioDataset,
    MixtureDataset,
    collate_audio,
    crop_sample_count,
    validate_audio_processor,
)
from audiossl.data.filters import check_filter_path, file_sha256
from audiossl.data.format import read_manifest
from audiossl.data.mixture import (
    FilteredSplit,
    check_distinct_keys,
    load_split,
    shared_labels,
    source_summary,
)
from audiossl.data.sampler import ResumableSampler, ScheduleSampler
from audiossl.data.schedule import WEIGHT_UNITS, Schedule, SourceRows, integer_weights
from audiossl.runtime import derive_seed

from .data import DataSource, make_loader, run_positions
from .plugins import register_data

_SPLITS = ("train", "val")
INDEX_FILE = "data/index.npy"
SUMMARY_FILE = "data/summary.json"


class LocalAudioSource(DataSource):
    """What the sources reading ``realssl.audio`` folders share."""

    def prepare(self, config_dir: Path, processor: object | None = None) -> None:
        """Resolve the paths and check the crop against the model's processor."""
        self.resolve(config_dir)
        if processor is not None:
            self.check_processor(processor)

    def resolve(self, config_dir: Path) -> None:
        raise NotImplementedError

    def check_processor(self, processor: object) -> None:
        validate_audio_processor(processor, self.sample_rate, self.crop_seconds)

    def check_objective(self, objective: object) -> None:
        """Reject an objective that the data cannot feed."""
        if getattr(objective, "type", None) == "sft":
            self.check_label_names()

    def check_label_names(self) -> None:
        """Check label IDs when the caller uses labels across splits."""

    def _check_val_label_names(self, train: Path, names: tuple[str, ...]) -> None:
        val = self._path("val")
        if val is None or not names:
            return
        for index, (expected, actual) in enumerate(zip(names, read_manifest(val).label_names)):
            if expected != actual:
                raise ValueError(
                    f"label_names differ at index {index}: {train} has {expected!r}, "
                    f"but {val} has {actual!r}. Rewrite the splits so each shared label ID "
                    "refers to the same class in both folders."
                )

    def _path(self, split: str) -> Path | None:
        written = getattr(self, split)
        if written is None:
            return None
        return Path(getattr(self, f"resolved_{split}") or written).expanduser()

    def _check_split(self, field: str, written: str, path: Path) -> None:
        try:
            read_manifest(path)
            for filename in ("dataset_info.json", "state.json"):
                if not (path / filename).is_file():
                    raise ValueError(f"{path / filename}: expected a file written by save_to_disk")
        except ValueError as exc:
            raise ValueError(f"{field}={written!r}: {exc}") from exc

    def _open(self, field: str, written: str, path: Path, resolved_field: str) -> Path:
        """Check a split that is about to be read. A run folder loads without it, so it may be gone."""
        try:
            self._check_split(field, written, path)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. If the data moved, set {field} to the new folder and delete {resolved_field}."
            ) from exc
        return path

    def _open_split(self, split: str) -> Path | None:
        path = self._path(split)
        if path is None:
            return None
        return self._open(f"data.{split}", getattr(self, split), path, f"data.resolved_{split}")

    def _check_filters(self, field: str, paths: Sequence[Path]) -> None:
        for path in paths:
            try:
                check_filter_path(path)
            except ValueError as exc:
                raise ValueError(f"{field}: {exc}") from exc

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

    def summary_for_run(self, train: AudioSSLTrainingConfig, devices: int) -> dict:
        """Summarize the data planned for the configured run."""
        return self.summary(run_positions(train, devices))

    def _refuse_changed_data(self, run_dir: Path, *, resume: bool) -> None:
        """Before a resume overwrites what the run trained on so far."""
        path = run_dir / SUMMARY_FILE
        if not resume or not path.is_file():
            return
        recorded = json.loads(path.read_text(encoding="utf-8")).get("data_fingerprint")
        current = self.fingerprint()
        if recorded != current:
            raise ValueError(
                f"{path}: data_fingerprint={recorded!r}, but the data and filter files now give "
                f"{current!r}. A run cannot be resumed on other data: restore the files, or "
                "start a new run folder."
            )


@register_data("audio")
class AudioDataSource(LocalAudioSource):
    """A train split and an optional validation split, cropped to ``crop_seconds``.

    ``filters`` drops train examples. Relative paths are relative to the config
    file's folder. The paths as written are part of the run identity; the
    ``resolved_*`` fields are filled in by the config loader and are not.
    """

    train: str
    sample_rate: int
    crop_seconds: float
    val: str | None = None
    resolved_train: str | None = None
    resolved_val: str | None = None
    filters: list[str] | None = None
    resolved_filters: list[str | None] | None = None

    operational_fields = frozenset({"resolved_train", "resolved_val", "resolved_filters"})
    # Left out of the identity when unset, so runs without filters keep theirs.
    identity_omit_empty: ClassVar[frozenset[str]] = frozenset({"filters"})

    def resolve(self, config_dir: Path) -> None:
        for split in _SPLITS:
            resolved = _resolve_path(
                split, getattr(self, split), getattr(self, f"resolved_{split}"), config_dir
            )
            setattr(self, f"resolved_{split}", resolved)
        self.resolved_filters = _resolve_list(
            "filters", "resolved_filters", self.filters, self.resolved_filters, config_dir
        )

    def _filter_paths(self) -> list[Path]:
        return _paths(self.filters or [], self.resolved_filters)

    def validate(self) -> None:
        crop_sample_count(self.sample_rate, self.crop_seconds)
        for split in _SPLITS:
            path = self._path(split)
            if path is not None:
                self._check_split(f"data.{split}", getattr(self, split), path)
        self._check_filters("data.filters", self._filter_paths())

    def check_label_names(self) -> None:
        if self.val is not None:
            train = self._path("train")
            self._check_val_label_names(train, read_manifest(train).label_names)

    def fingerprint(self) -> str:
        """Hash the content hashes, filter files and loading options. Reads no audio."""
        fields: dict = {
            "sample_rate": self.sample_rate,
            "crop_seconds": float(self.crop_seconds),
        }
        for split in _SPLITS:
            path = self._open_split(split)
            manifest = None if path is None else read_manifest(path)
            fields[split] = manifest and _manifest_identity(manifest)
        if self.filters:
            fields["filters"] = sorted(file_sha256(path) for path in self._filter_paths())
        return "audio:v1:" + _digest(fields)

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ):
        path = self._open_split("train")
        dataset = AudioDataset(
            path,
            sample_rate=self.sample_rate,
            crop_seconds=self.crop_seconds,
            # Read before the trainer re-seeds the generator for each epoch.
            crop_seed=generator.initial_seed(),
            rows=load_split(path, self._filter_paths()).kept if self.filters else None,
        )
        return make_loader(
            dataset, batch, loader, generator=generator, collate_fn=collate_audio,
            rank=rank, world_size=world_size, carry_epoch=True,
        )

    def summary_for_run(self, train: AudioSSLTrainingConfig, devices: int) -> dict:
        return self.summary(None, train=train, devices=devices)

    def summary(
        self, num_positions: int | None, *,
        train: AudioSSLTrainingConfig | None = None, devices: int = 1,
    ) -> dict:
        """Report the planned positions and cropped duration."""
        split = load_split(self._path("train"), self._filter_paths())
        seconds = None
        if train is not None:
            num_positions, seconds = _audio_plan(split.micros(self.crop_seconds), train, devices)
        row = source_summary(
            split,
            written_path=self.train,
            written_filters=self.filters or [],
            positions=num_positions,
            total_positions=num_positions,
            seconds=seconds,
            total_seconds=seconds,
            passes=None if num_positions is None else num_positions / len(split.kept),
        )
        return {
            "type": "audio",
            "counts": "planned",
            "crop_seconds": float(self.crop_seconds),
            "positions": num_positions,
            "data_fingerprint": self.fingerprint(),
            "sources": [row],
        }

    def prepare_training_run(
        self, run_dir: Path, train: AudioSSLTrainingConfig, devices: int, *, resume: bool = False
    ) -> None:
        self.prepare_run(run_dir, num_positions=None, resume=resume, train=train, devices=devices)

    def prepare_run(
        self, run_dir: Path, *, num_positions: int | None, resume: bool = False,
        train: AudioSSLTrainingConfig | None = None, devices: int = 1,
    ) -> None:
        if self.filters:
            self._refuse_changed_data(run_dir, resume=resume)
            _write_summary(run_dir, self.summary(num_positions, train=train, devices=devices))


def _audio_plan(
    micros: np.ndarray, train: AudioSSLTrainingConfig, devices: int,
) -> tuple[int, float]:
    """Examples and cropped seconds for the ordinary sampler, assuming every step succeeds."""
    batch, loop = train.trainer.batch, train.trainer.loop
    size, accum = batch.per_device_batch_size, batch.gradient_accumulation_steps
    samplers = [
        ResumableSampler(
            len(micros), batch_size=size, shuffle=batch.shuffle, generator=torch.Generator(),
            drop_last=batch.drop_last, rank=rank, world_size=devices,
        )
        for rank in range(devices)
    ]
    per_rank = len(samplers[0])
    batches = per_rank // size if batch.drop_last else math.ceil(per_rank / size)
    if batches == 0:
        return 0, 0.0
    steps_per_epoch = math.ceil(batches / accum)
    limits = [limit for limit in (
        loop.max_steps, None if loop.max_epochs is None else loop.max_epochs * steps_per_epoch,
    ) if limit is not None]
    epochs, tail_steps = divmod(min(limits), steps_per_epoch)
    epoch_rows = min(per_rank, batches * size)
    tail_rows = min(per_rank, tail_steps * accum * size)
    positions = (epochs * epoch_rows + tail_rows) * devices

    def epoch_micros(epoch: int, rows: int) -> int:
        seed = derive_seed(train.model.runtime.seed, f"data/epoch/{epoch}")
        total = 0
        for sampler in samplers:
            sampler.seed_epoch(seed)
            indices = np.fromiter(islice(sampler, rows), dtype=np.int64, count=rows)
            total += sum(map(int, micros[indices]))
        return total

    if int(micros.min()) == int(micros.max()):
        return positions, positions * int(micros[0]) / 1e6
    total = 0
    if epochs:
        if epoch_rows * devices == len(micros):
            total = epochs * sum(map(int, micros))
        elif not batch.shuffle:
            total = epochs * epoch_micros(0, epoch_rows)
        else:
            total = sum(epoch_micros(epoch, epoch_rows) for epoch in range(epochs))
    if tail_rows:
        total += epoch_micros(epochs, tail_rows)
    return positions, total / 1e6


@dataclass(kw_only=True)
class MixtureSource:
    """One entry of ``data.sources``."""

    path: str
    weight: float
    filters: list[str] | None = None


@register_data("mixture")
class MixtureDataSource(LocalAudioSource):
    """A weighted mixture of splits, walked along one fixed schedule.

    ``weight_unit`` says what the weights are shares of: ``examples``, or
    ``seconds`` of audio after cropping. In a run, ``prepare_run`` writes the
    schedule to ``<run>/data/index.npy``; without it, the train loader makes one
    pass over the kept rows of every source.
    """

    sources: list[MixtureSource]
    sample_rate: int
    crop_seconds: float
    # Required. It has a default only so that leaving it out names the allowed values.
    weight_unit: str | None = field(
        default=None, metadata={REQUIRED_NON_NULL: True, "choices": WEIGHT_UNITS}
    )
    seed: int = 0
    val: str | None = None
    resolved_sources: list[str | None] | None = None
    resolved_filters: list[list[str | None] | None] | None = None
    resolved_val: str | None = None

    operational_fields = frozenset({"resolved_sources", "resolved_filters", "resolved_val"})
    requires_max_steps: ClassVar[bool] = True

    def __post_init__(self) -> None:
        self._splits: list[FilteredSplit] | None = None
        self._index: np.ndarray | None = None

    def resolve(self, config_dir: Path) -> None:
        self.resolved_val = _resolve_path("val", self.val, self.resolved_val, config_dir)
        for name in ("resolved_sources", "resolved_filters"):
            stored = getattr(self, name)
            if stored is not None and len(stored) != len(self.sources):
                raise ValueError(
                    f"data.{name} has {len(stored)} entries, expected {len(self.sources)}, one "
                    f"for each of data.sources. Delete data.{name}."
                )
        stored_paths = self.resolved_sources or [None] * len(self.sources)
        stored_filters = self.resolved_filters or [None] * len(self.sources)
        self.resolved_sources = [
            _resolve_path(
                f"sources[{i}].path", source.path, stored_paths[i], config_dir,
                resolved_field=f"resolved_sources[{i}]",
            )
            for i, source in enumerate(self.sources)
        ]
        self.resolved_filters = [
            _resolve_list(
                f"sources[{i}].filters", f"resolved_filters[{i}]", source.filters,
                stored_filters[i], config_dir,
            )
            for i, source in enumerate(self.sources)
        ]

    def check_objective(self, objective: object) -> None:
        if getattr(objective, "type", None) != "sft":
            return
        names = {}
        for i, source in enumerate(self.sources):
            path = self._source_path(i)
            info = json.loads((path / "dataset_info.json").read_text(encoding="utf-8"))
            if "label" not in info.get("features", {}):
                raise ValueError(
                    f"data.sources[{i}].path={source.path!r}: column 'label' is missing, but an "
                    "sft objective needs it in every source"
                )
            names[source.path] = read_manifest(path).label_names
        if len(set(names.values())) > 1:
            raise ValueError(
                f"data.sources have different label_names {names}; an sft objective needs "
                "every source to use the same classes"
            )
        if names:
            self._check_val_label_names(self._source_path(0), next(iter(names.values())))

    def check_label_names(self) -> None:
        if self.val is None or not self.sources:
            return
        paths = [self._source_path(i) for i in range(len(self.sources))]
        names = [read_manifest(path).label_names for path in paths]
        # Mixture batches carry labels only when the sources use the same class list.
        if all(source_names == names[0] for source_names in names):
            self._check_val_label_names(paths[0], names[0])

    def _source_path(self, number: int) -> Path:
        resolved = self.resolved_sources and self.resolved_sources[number]
        return Path(resolved or self.sources[number].path).expanduser()

    def _open_source(self, number: int) -> Path:
        return self._open(
            f"data.sources[{number}].path", self.sources[number].path,
            self._source_path(number), "data.resolved_sources",
        )

    def _source_filters(self, number: int) -> list[Path]:
        resolved = self.resolved_filters and self.resolved_filters[number]
        return _paths(self.sources[number].filters or [], resolved)

    def validate(self) -> None:
        crop_sample_count(self.sample_rate, self.crop_seconds)
        if self.weight_unit not in WEIGHT_UNITS:
            raise ValueError(
                f"data.weight_unit={self.weight_unit!r}, expected one of {', '.join(WEIGHT_UNITS)}"
            )
        if not self.sources:
            raise ValueError("data.sources=[], expected at least one source")
        for i, source in enumerate(self.sources):
            field = f"data.sources[{i}]"
            if not 0 < source.weight < math.inf:
                raise ValueError(f"{field}.weight={source.weight!r}, expected a positive number")
            self._check_split(f"{field}.path", source.path, self._source_path(i))
            self._check_filters(f"{field}.filters", self._source_filters(i))
        try:
            integer_weights([source.weight for source in self.sources])
        except ValueError as exc:
            raise ValueError(f"data.sources: {exc}") from exc
        if self.val is not None:
            self._check_split("data.val", self.val, self._path("val"))

    def fingerprint(self) -> str:
        """Hash the recipe, content hashes, filter files and seed. Reads no audio.

        The index, its length and the number of devices are left out, so a run
        may be resumed with a larger ``max_steps``.
        """
        val = self._open_split("val")
        return "mixture:v1:" + _digest({
            "weight_unit": self.weight_unit,
            "seed": self.seed,
            "sample_rate": self.sample_rate,
            "crop_seconds": float(self.crop_seconds),
            "weights": integer_weights([source.weight for source in self.sources]),
            "sources": [
                {
                    "content": _manifest_identity(read_manifest(self._open_source(i)), labels=True),
                    "filters": sorted(file_sha256(path) for path in self._source_filters(i)),
                }
                for i in range(len(self.sources))
            ],
            "val": None if val is None else _manifest_identity(read_manifest(val), labels=True),
        })

    def _load(self) -> list[FilteredSplit]:
        """Read every source and its filters, once per process."""
        if self._splits is None:
            splits = [
                load_split(self._open_source(i), self._source_filters(i))
                for i in range(len(self.sources))
            ]
            check_distinct_keys(splits)
            self._splits = splits
        return self._splits

    def _schedule(self) -> Schedule:
        return Schedule(
            [SourceRows(split.kept, split.micros(self.crop_seconds)) for split in self._load()],
            [source.weight for source in self.sources],
            unit=self.weight_unit,
            seed=self.seed,
        )

    def summary(self, num_positions: int | None, *, taken: Sequence[int] | None = None) -> dict:
        """What the first ``num_positions`` positions of the schedule hold."""
        if num_positions is None:
            raise ValueError("data.type='mixture' requires train.trainer.loop.max_steps")
        schedule = self._schedule()
        if taken is None:
            taken = schedule.count(num_positions)
        seconds = schedule.seconds(taken)
        rows = []
        for source, split, positions, planned_seconds in zip(self.sources, self._load(), taken, seconds):
            row = source_summary(
                split,
                written_path=source.path,
                written_filters=source.filters or [],
                positions=positions,
                total_positions=num_positions,
                seconds=planned_seconds,
                total_seconds=sum(seconds),
                passes=positions / len(split.kept),
            )
            rows.append({"weight": source.weight, **row})
        return {
            "type": "mixture",
            "counts": "planned",
            "weight_unit": self.weight_unit,
            "seed": self.seed,
            "crop_seconds": float(self.crop_seconds),
            "positions": num_positions,
            "labels": shared_labels(self._load()),
            "data_fingerprint": self.fingerprint(),
            "sources": rows,
        }

    def prepare_run(
        self, run_dir: Path, *, num_positions: int | None, resume: bool = False
    ) -> None:
        """Write the index of the whole run and its summary."""
        if num_positions is None:
            raise ValueError("data.type='mixture' requires train.trainer.loop.max_steps")
        self._splits = None
        self._refuse_changed_data(run_dir, resume=resume)
        fingerprint = self.fingerprint()
        taken = self._schedule().write(
            run_dir / INDEX_FILE, num_positions, data_fingerprint=fingerprint,
        )
        self._index = self._open_index(run_dir, num_positions, self.fingerprint())
        _write_summary(run_dir, self.summary(num_positions, taken=taken))

    def use_run(self, run_dir: Path, *, num_positions: int | None) -> None:
        """Read the index that :meth:`prepare_run` wrote, in another process."""
        self._splits = None
        self._index = None
        if num_positions is None:
            raise ValueError("data.type='mixture' requires train.trainer.loop.max_steps")
        self._index = self._open_index(run_dir, num_positions, self.fingerprint())

    def _open_index(self, run_dir: Path, num_positions: int, fingerprint: str) -> np.ndarray:
        path = run_dir / INDEX_FILE
        index = np.load(path, mmap_mode="r")
        source = (index.dtype.fields or {}).get("source", ())
        recorded = source[2] if len(source) == 3 else None
        if recorded != fingerprint:
            raise ValueError(
                f"{path}: data_fingerprint={recorded!r}, expected {fingerprint!r}; "
                "prepare the index again using the current mixture recipe"
            )
        if len(index) < num_positions:
            raise ValueError(f"{path}: {len(index)} positions, expected {num_positions}")
        return index[:num_positions]

    def _datasets(self, crop_seed: int) -> MixtureDataset:
        splits = self._load()
        datasets = [
            AudioDataset(
                split.path,
                sample_rate=self.sample_rate,
                crop_seconds=self.crop_seconds,
                rows=split.kept,
            )
            for split in splits
        ]
        return MixtureDataset(datasets, crop_seed=crop_seed, labels=shared_labels(splits))

    def make_train_loader(
        self,
        batch: BatchConfig,
        loader: LoaderConfig,
        *,
        generator: torch.Generator,
        rank: int = 0,
        world_size: int = 1,
    ):
        # Read before the trainer re-seeds the generator for each epoch.
        dataset = self._datasets(generator.initial_seed())
        if self._index is None:
            return make_loader(
                dataset, batch, loader, generator=generator, collate_fn=collate_audio,
                rank=rank, world_size=world_size, carry_epoch=True,
            )
        sampler = ScheduleSampler(
            self._index,
            batch_size=batch.per_device_batch_size,
            rank=rank,
            world_size=world_size,
            extend=self._schedule().positions,
            num_sources=len(self.sources),
        )
        kwargs: dict = {}
        if loader.num_workers > 0 and loader.prefetch_factor is not None:
            kwargs["prefetch_factor"] = loader.prefetch_factor
        return DataLoader(
            dataset,
            batch_size=batch.per_device_batch_size,
            sampler=sampler,
            # The index is whole batches, so this drops nothing; the trainer compares it.
            drop_last=batch.drop_last,
            collate_fn=collate_audio,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            persistent_workers=loader.persistent_workers,
            generator=generator,
            **kwargs,
        )


def _write_summary(run_dir: Path, summary: dict) -> None:
    # Imported late: audiotrainer.runs imports this module.
    from .runs.files import write_json_atomic

    (run_dir / SUMMARY_FILE).parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / SUMMARY_FILE, summary)


def _manifest_identity(manifest, *, labels: bool = False) -> tuple:
    content = (manifest.decoder, manifest.channels, manifest.content_sha256)
    return (*content, manifest.label_names) if labels else content


def _digest(fields: dict) -> str:
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _paths(written: Sequence[str], resolved: Sequence[str | None] | None) -> list[Path]:
    return [
        Path((resolved and resolved[i]) or path).expanduser() for i, path in enumerate(written)
    ]


def _resolve_list(
    field: str,
    resolved_field: str,
    written: list[str] | None,
    resolved: list[str | None] | None,
    config_dir: Path,
) -> list[str | None] | None:
    """:func:`_resolve_path` for each entry of a list of paths."""
    if written is None or resolved is not None and len(resolved) != len(written):
        if resolved is None:
            return None
        raise ValueError(
            f"data.{resolved_field}={resolved!r} does not match data.{field}={written!r}. "
            f"Delete data.{resolved_field}."
        )
    return [
        _resolve_path(
            f"{field}[{i}]", path, None if resolved is None else resolved[i], config_dir,
            resolved_field=f"{resolved_field}[{i}]",
        )
        for i, path in enumerate(written)
    ]


def _resolve_path(
    field: str,
    written: str | None,
    resolved: str | None,
    config_dir: Path,
    *,
    resolved_field: str | None = None,
) -> str | None:
    """Return the absolute path to store beside ``data.<field>``, or ``None``.

    Follows ``init_from.checkpoint``: a stored resolved path must still match the
    path as written, and a ``~`` path is expanded on whichever host uses it.
    """
    from audiotrainer.runs.spec import _checkpoint_path_matches

    resolved_field = resolved_field or f"resolved_{field}"
    if written is None:
        if resolved is not None:
            raise ValueError(f"data.{resolved_field} requires data.{field}")
        return None
    if not written.strip():
        kind = "filter file" if "filters" in field else "split folder"
        raise ValueError(f"data.{field}={written!r}, expected the path of a {kind}")
    if resolved is not None:
        if not Path(resolved).is_absolute() or not _checkpoint_path_matches(written, resolved):
            # Name the top-level field: that is the one to delete.
            raise ValueError(
                f"data.{resolved_field}={resolved!r} is not an absolute path matching "
                f"data.{field}={written!r}. To use another path, set data.{field} to it "
                f"and delete data.{resolved_field.partition('[')[0]}."
            )
        return resolved
    if written.startswith("~"):
        return None
    absolute = str((config_dir / written).absolute())
    return None if absolute == written else absolute
