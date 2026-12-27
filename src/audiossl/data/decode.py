"""Decode embedded audio, reading only the cropped span where the codec allows it."""

from __future__ import annotations

import io
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from torchaudio.functional import resample

PCM_DTYPES = {"pcm_s16le": np.dtype("<i2"), "pcm_f32le": np.dtype("<f4")}
DECODERS = ("soundfile", *PCM_DTYPES)
# libsndfile subtypes that can be seeked and read in pieces without changing a
# sample. Every other codec is decoded from the start in a single read: Vorbis
# and variable-bitrate MP3 seek to the wrong samples, MP3 output also depends on
# the size of each read, and GSM and G.72x cannot seek at all.
_EXACT_SEEK = frozenset({
    "PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE", "ULAW", "ALAW",
    "IMA_ADPCM", "MS_ADPCM", "ALAC_16", "ALAC_20", "ALAC_24", "ALAC_32", "OPUS",
})
_BLOCK = 65536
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


def _exact(clip: sf.SoundFile) -> bool:
    return clip.subtype in _EXACT_SEEK and clip.seekable()


def _read_span(clip: sf.SoundFile | _PCM, start: int, count: int) -> np.ndarray:
    """Read ``count`` frames at ``start`` from a freshly opened clip."""
    if isinstance(clip, _PCM):
        return clip.read_span(start, count)
    if _exact(clip):
        clip.seek(start)
        return clip.read(count, dtype="float32", always_2d=True)
    return clip.read(start + count, dtype="float32", always_2d=True)[start:]


def decoded_frame_count(clip: sf.SoundFile | _PCM) -> int:
    """Decode the whole clip and return how many frames it really holds."""
    if isinstance(clip, sf.SoundFile) and not _exact(clip):
        samples = clip.read(clip.frames, dtype="float32")
        if not np.isfinite(samples).all():
            raise ValueError("expected finite samples, got NaN or infinity")
        return len(samples)
    total = 0
    while True:
        if isinstance(clip, _PCM):
            block = clip.read_span(total, min(_BLOCK, clip.frames - total))
        else:
            block = clip.read(_BLOCK, dtype="float32")
        if not len(block):
            return total
        if not np.isfinite(block).all():
            raise ValueError("expected finite samples, got NaN or infinity")
        total += len(block)


def crop_audio(
    clip: sf.SoundFile | _PCM,
    sample_rate: int,
    crop_samples: int,
    *,
    frames: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mix down to mono, resample and crop a freshly opened clip.

    The result equals the same span of the whole resampled clip. ``frames`` is
    the clip's decoded length when the caller knows it better than the header.
    Without a ``generator`` the crop starts at the beginning.
    """
    source_rate = clip.samplerate
    frames = clip.frames if frames is None else frames
    output_frames = (frames * sample_rate + source_rate - 1) // source_rate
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
        right = min(frames, source_end + context)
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
