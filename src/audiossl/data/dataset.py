"""Map-style training access to a realssl.audio split."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from audiossl.config import KaldiFbankProcessorConfig, MelSpectrogramProcessorConfig
from audiossl.modelling.processors.kaldi_fbank import kaldi_frame_parameters
from audiossl.runtime import derive_seed

from .collate_fn import collate_fn, collate_labeled_fn
from .decode import open_audio, crop_audio
from .format import open_dataset, read_manifest
from .sampler import EpochIndex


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
    return int(samples)


def validate_audio_processor(processor: object, sample_rate: int, crop_seconds: float) -> None:
    """Check the waveform rate and the uncapped number of Kaldi frames."""
    samples = crop_sample_count(sample_rate, crop_seconds)
    if isinstance(processor, (MelSpectrogramProcessorConfig, KaldiFbankProcessorConfig)):
        if sample_rate != processor.sr:
            raise ValueError(
                f"data.sample_rate={sample_rate}, expected train.model.processor.sr={processor.sr}"
            )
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


class AudioDataset(Dataset):
    """Read one split with deterministic crops, using (row, epoch) indices."""

    def __init__(
        self,
        directory: str | Path,
        *,
        sample_rate: int,
        crop_seconds: float,
        crop_seed: int | None = None,
    ):
        self.path = Path(directory)
        self.audio_sample_rate = sample_rate
        self.crop_samples = crop_sample_count(sample_rate, crop_seconds)
        self.crop_seed = crop_seed
        self.manifest = read_manifest(self.path)
        self.rows = open_dataset(self.path, self.manifest)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int | EpochIndex) -> dict:
        row_index, epoch = index if isinstance(index, EpochIndex) else (index, 0)
        row = self.rows[row_index]
        return self.load_row(row, row_index, epoch)

    def load_row(self, row: dict, row_index: int, epoch: int) -> dict:
        generator = None
        if self.crop_seed is not None:
            seed = derive_seed(self.crop_seed, f"crop/{epoch}/{row_index}")
            generator = torch.Generator().manual_seed(seed)
        key = row["key"]
        try:
            with open_audio(
                (row["audio"] or {}).get("bytes"),
                self.manifest.decoder,
                sampling_rate=row["sampling_rate"],
                channels=self.manifest.channels,
            ) as clip:
                waveform = crop_audio(
                    clip, self.audio_sample_rate, self.crop_samples, generator=generator
                )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"{self.path}: key {key!r}: cannot decode or crop audio ({exc})") from exc
        item = {"key": key, "x": waveform}
        if "label" in row:
            item["y"] = row["label"]
        return item


def collate_audio(items: list[dict]):
    batch = {"x": [item["x"] for item in items], "keys": [item["key"] for item in items]}
    if "y" in items[0]:
        return collate_labeled_fn({**batch, "y": [item["y"] for item in items]})
    return collate_fn(batch)
