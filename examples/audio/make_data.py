"""Write a tiny labelled train and val split next to this file, in ``data/``."""

from pathlib import Path

import numpy as np
import soundfile as sf

from audiossl.data import write_dataset

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def make_wavs(split, count):
    """Stand in for your own files: tones of 0.5 to 2 seconds at 22.05 kHz."""
    folder = HERE / "data" / "raw" / split
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        label = i % 2
        t = np.arange(rng.integers(11_025, 44_100)) / 22_050
        wave = 0.5 * np.sin(2 * np.pi * (220, 880)[label] * t) + 0.05 * rng.standard_normal(t.size)
        path = folder / f"{i:02d}.wav"
        sf.write(path, wave.astype("float32"), 22_050)
        rows.append({"key": f"tones-{split}/{path.stem}", "audio": path, "label": label})
    return rows


for split, count in (("train", 16), ("val", 8)):
    write_dataset(make_wavs(split, count), HERE / "data" / split, label_names=["low", "high"])
