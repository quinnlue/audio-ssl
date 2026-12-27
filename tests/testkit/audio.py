"""Generated audio and tiny ``realssl.audio`` splits."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from audiossl.data import write_dataset


def noise(frames: int, *, seed: int = 0, channels: int = 1) -> np.ndarray:
    """Float32 noise in [-1, 1], shaped ``(frames,)`` or ``(frames, channels)``."""
    shape = frames if channels == 1 else (frames, channels)
    return (0.2 * np.random.default_rng(seed).standard_normal(shape)).clip(-1, 1).astype("float32")


def encode(samples: np.ndarray, rate: int, fmt: str = "WAV", subtype: str | None = None, **kw) -> bytes:
    """Encode samples as the bytes of one audio file."""
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format=fmt, subtype=subtype, **kw)
    return buffer.getvalue()


def tone_rows(count: int, *, source: str = "tones", rate: int = 16_000, frames: int = 2_400):
    """Two classes of noisy tones; ``label`` is the class."""
    for index in range(count):
        label = index % 2
        wave = np.sin(2 * np.pi * 220 * (1 + 3 * label) * np.arange(frames) / rate)
        samples = (0.5 * wave).astype("float32") + 0.1 * noise(frames, seed=index)
        yield {"key": f"{source}/{index:03d}", "audio": encode(samples, rate), "label": label}


def write_tones(directory: Path, count: int = 8, **kwargs) -> Path:
    write_dataset(tone_rows(count, **kwargs), directory, label_names=["low", "high"])
    return directory
