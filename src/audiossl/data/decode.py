"""Decode embedded audio and read only the samples needed for a crop."""

from __future__ import annotations

import io
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

PCM_DTYPES = {"pcm_s16le": np.dtype("<i2"), "pcm_f32le": np.dtype("<f4")}
DECODERS = ("soundfile", *PCM_DTYPES)
_FILTER_WIDTH = 6
_ROLLOFF = 0.99


@dataclass(frozen=True)
class _PCM:
    payload: bytes
    samplerate: int
    channels: int
    dtype: np.dtype

    @property
    def frames(self) -> int:
        return len(self.payload) // (self.channels * self.dtype.itemsize)

    def read_span(self, start: int, count: int) -> np.ndarray:
        values = np.frombuffer(
            self.payload,
            dtype=self.dtype,
            count=count * self.channels,
            offset=start * self.channels * self.dtype.itemsize,
        ).astype(np.float32)
        if self.dtype.kind == "i":
            values /= 32768.0
        return values.reshape(-1, self.channels)


@contextmanager
def open_audio(
    payload: bytes,
    decoder: str,
    *,
    sampling_rate: int | None = None,
    channels: int | None = None,
):
    """Open an encoded clip and expose its native rate and frame count."""
    if not payload:
        raise ValueError("expected non-empty audio bytes")
    if decoder == "soundfile":
        with sf.SoundFile(io.BytesIO(payload)) as clip:
            yield clip
    else:
        if sampling_rate is None or channels is None:
            raise ValueError("headerless PCM requires sampling_rate and channels")
        dtype = PCM_DTYPES[decoder]
        if len(payload) % (channels * dtype.itemsize):
            raise ValueError(f"{len(payload)} bytes do not align to {channels} {decoder} channels")
        yield _PCM(payload, sampling_rate, channels, dtype)


def _discard(clip: sf.SoundFile, frames: int) -> None:
    while frames:
        discarded = len(clip.read(min(frames, 65536), dtype="float32"))
        if not discarded:
            raise ValueError("audio ended before the requested crop")
        frames -= discarded


def _read_span(clip: sf.SoundFile | _PCM, start: int, count: int) -> np.ndarray:
    if isinstance(clip, _PCM):
        return clip.read_span(start, count)
    if start:
        try:
            clip.seek(start)
        except (RuntimeError, OSError):
            # Reopen from frame zero when a codec cannot seek.
            source: BinaryIO = clip.name
            source.seek(0)
            with sf.SoundFile(source) as sequential:
                _discard(sequential, start)
                return sequential.read(count, dtype="float32", always_2d=True)
    return clip.read(count, dtype="float32", always_2d=True)


def decoded_frame_count(clip: sf.SoundFile | _PCM) -> int:
    """Read the full clip in bounded blocks to verify metadata against decoding."""
    if isinstance(clip, _PCM):
        for start in range(0, clip.frames, 65536):
            if not np.isfinite(clip.read_span(start, min(65536, clip.frames - start))).all():
                raise ValueError("expected finite PCM samples")
        return clip.frames
    return sum(len(block) for block in clip.blocks(blocksize=65536, dtype="float32"))


def crop_audio(
    clip: sf.SoundFile | _PCM,
    sample_rate: int,
    crop_samples: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mix down, resample and crop on the output grid. None selects a fixed start."""
    source_rate = clip.samplerate
    output_frames = (clip.frames * sample_rate + source_rate - 1) // source_rate
    length = min(output_frames, crop_samples)
    if length < 1:
        raise ValueError("expected audio with at least one frame")
    start = 0
    if generator is not None and output_frames > length:
        start = int(torch.randint(output_frames - length + 1, (), generator=generator))

    if source_rate == sample_rate:
        left, right, offset = start, start + length, 0
    else:
        # Align the decoded span to the resampler's phase grid and keep its sinc
        # filter context on both sides. Only the requested output samples survive.
        divisor = math.gcd(source_rate, sample_rate)
        input_period = source_rate // divisor
        output_period = sample_rate // divisor
        context = math.ceil(
            _FILTER_WIDTH * input_period / (_ROLLOFF * min(input_period, output_period))
        )
        source_start = start * input_period // output_period
        left = max(0, (source_start - context) // input_period) * input_period
        source_end = ((start + length) * input_period + output_period - 1) // output_period
        right = min(clip.frames, source_end + context)
        offset = start - left // input_period * output_period

    samples = _read_span(clip, left, right - left)
    if len(samples) != right - left:
        raise ValueError(f"expected {right - left} decoded frames, got {len(samples)}")
    waveform = torch.from_numpy(samples).mean(dim=1)
    if source_rate != sample_rate:
        waveform = resample(
            waveform, source_rate, sample_rate, lowpass_filter_width=_FILTER_WIDTH, rolloff=_ROLLOFF
        )
    return waveform[offset : offset + length].contiguous()
