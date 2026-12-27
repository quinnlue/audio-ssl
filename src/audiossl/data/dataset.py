"""Map-style training access to a realssl.audio split."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from audiossl.config import KaldiFbankProcessorConfig
from audiossl.modelling.processors.kaldi_fbank import kaldi_frame_parameters
from audiossl.runtime import derive_seed

from .collate_fn import collate_fn, collate_labeled_fn
from .decode import crop_audio, open_audio
from .format import open_dataset, read_manifest
from .sampler import EpochIndex, ScheduleIndex


def crop_sample_count(sample_rate: int, crop_seconds: float) -> int:
    if type(sample_rate) is not int or not 0 < sample_rate < 2**31:
        raise ValueError(f"data.sample_rate={sample_rate!r}, expected a positive int32 sample rate")
    if type(crop_seconds) not in (float, int) or not 0 < crop_seconds < math.inf:
        raise ValueError(f"data.crop_seconds={crop_seconds!r}, expected positive finite seconds")
    samples = crop_seconds * sample_rate
    if not 1 <= samples < math.inf:
        raise ValueError(
            f"data.crop_seconds={crop_seconds!r} at data.sample_rate={sample_rate}, "
            "expected a finite crop of at least one sample"
        )
    return round(samples)


def validate_audio_processor(processor: object, sample_rate: int, crop_seconds: float) -> None:
    """Check the waveform rate and the uncapped number of Kaldi frames."""
    samples = crop_sample_count(sample_rate, crop_seconds)
    sr = getattr(processor, "sr", None)
    if sr is not None and sample_rate != sr:
        raise ValueError(f"data.sample_rate={sample_rate}, expected train.model.processor.sr={sr}")
    if isinstance(processor, KaldiFbankProcessorConfig):
        window, shift = kaldi_frame_parameters(processor)
        if window <= 0 or shift <= 0:
            raise ValueError(
                f"train.model.processor.sr={processor.sr} and "
                f"frame_shift_ms={processor.frame_shift_ms} must yield a positive window and shift"
            )
        frames = max(0, 1 + (samples - window) // shift)
        if not 1 <= frames <= processor.target_length:
            raise ValueError(
                f"data.crop_seconds={crop_seconds!r} yields {frames} Kaldi frames, expected "
                f"1 to train.model.processor.target_length={processor.target_length}"
            )


def validate_audio_teacher(objective: object, sample_rate: int) -> None:
    """A teacher gets the waveforms as loaded, so a rate it states must be the data's."""
    rate = getattr(getattr(objective, "teacher", None), "target_sample_rate", None)
    if rate is not None and rate != sample_rate:
        raise ValueError(
            f"data.sample_rate={sample_rate}, "
            f"expected train.objective.teacher.target_sample_rate={rate}"
        )


def crop_generator(seed: int, epoch: int, index: int) -> torch.Generator:
    """The random state of one train crop: nothing but its arguments decides it."""
    return torch.Generator().manual_seed(derive_seed(seed, f"crop/{epoch}/{index}"))


class AudioDataset(Dataset):
    """One split as mono waveforms at ``sample_rate``, at most ``crop_seconds`` long.

    Index with a row number or an :class:`EpochIndex`. With a ``crop_seed`` the
    crop start is random and fixed by (seed, epoch, row); without one every
    crop starts at the beginning. With ``rows``, only those rows are used, and
    an index counts among them; a row's crops stay the same as without ``rows``.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        sample_rate: int,
        crop_seconds: float,
        crop_seed: int | None = None,
        rows: np.ndarray | None = None,
    ):
        self.kept = rows
        self.path = Path(directory)
        self.audio_sample_rate = sample_rate
        self.crop_samples = crop_sample_count(sample_rate, crop_seconds)
        self.crop_seed = crop_seed
        self.manifest = read_manifest(self.path)
        self.rows = open_dataset(self.path, self.manifest)

    def __len__(self) -> int:
        return len(self.rows) if self.kept is None else len(self.kept)

    def __getitem__(self, index: int | EpochIndex) -> dict:
        row_index, epoch = index if isinstance(index, EpochIndex) else (index, 0)
        if self.kept is not None:
            row_index = int(self.kept[row_index])
        generator = None
        if self.crop_seed is not None:
            generator = crop_generator(self.crop_seed, epoch, row_index)
        return self.load_row(self.rows[row_index], generator)

    def load_row(self, row: dict, generator: torch.Generator | None) -> dict:
        """Decode and crop one row; without a ``generator`` the crop starts at 0."""
        key = row["key"]
        try:
            with open_audio(
                (row["audio"] or {}).get("bytes"),
                self.manifest.decoder,
                sampling_rate=row["sampling_rate"],
                channels=self.manifest.channels,
            ) as clip:
                waveform = crop_audio(
                    clip,
                    self.audio_sample_rate,
                    self.crop_samples,
                    frames=round(row["duration"] * row["sampling_rate"]),
                    generator=generator,
                )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"{self.path}: key {key!r}: cannot decode or crop audio ({exc})") from exc
        item = {"key": key, "x": waveform}
        if "label" in row:
            item["y"] = row["label"]
        return item


class MixtureDataset(Dataset):
    """Several splits, each decoded as its own manifest says.

    A :class:`ScheduleIndex` names a source and a row, and its crop is fixed by
    (``crop_seed``, position). A number or an :class:`EpochIndex` counts through
    the kept rows of every source in turn, and its crop by (seed, epoch, source,
    row). ``labels`` drops the labels when the sources do not share them.
    """

    def __init__(
        self,
        sources: Sequence[AudioDataset],
        *,
        crop_seed: int | None = None,
        labels: bool = True,
    ):
        self.sources = list(sources)
        self.crop_seed = crop_seed
        self.labels = labels
        self.audio_sample_rate = self.sources[0].audio_sample_rate
        self.ends = np.cumsum([len(source) for source in self.sources])

    @property
    def label_names(self) -> tuple[str, ...]:
        """The common class names, when batches expose labels."""
        return self.sources[0].manifest.label_names if self.labels else ()

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, index: int | EpochIndex | ScheduleIndex) -> dict:
        generator = None
        if isinstance(index, ScheduleIndex):
            position, number, row = index
            component = f"crop/position/{position}"
        else:
            flat, epoch = index if isinstance(index, EpochIndex) else (index, 0)
            number = int(np.searchsorted(self.ends, flat, side="right"))
            flat -= int(self.ends[number - 1]) if number else 0
            kept = self.sources[number].kept
            row = flat if kept is None else int(kept[flat])
            component = f"crop/{epoch}/{number}/{row}"
        if self.crop_seed is not None:
            generator = torch.Generator().manual_seed(derive_seed(self.crop_seed, component))
        source = self.sources[number]
        item = source.load_row(source.rows[row], generator)
        if not self.labels:
            item.pop("y", None)
        return item


def collate_audio(items: list[dict]):
    batch = {"x": [item["x"] for item in items], "keys": [item["key"] for item in items]}
    if "y" in items[0]:
        return collate_labeled_fn({**batch, "y": [item["y"] for item in items]})
    return collate_fn(batch)
