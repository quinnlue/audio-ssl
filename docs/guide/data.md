# Your own audio

Turn any audio into the standard form with a short script, check it with one command, and
train on it from a run config. The data has to fit on local disk.

1. Write one folder per split with `write_dataset`.
2. `realssl data check` the folders.
3. Point a run config's `data` at them with `"type": "audio"`.

## A split

A split is a folder holding a Hugging Face dataset (written by `save_to_disk`) and
`audiodata.json`. The audio bytes are inside, so the folder can be copied anywhere.

| Column | Type | Needed | Meaning |
|---|---|---|---|
| `key` | string | yes | `<source>/<id>`, unique and stable. Not a row number |
| `audio` | `Audio(decode=False)` | yes | The bytes of the audio file |
| `duration` | float64 | yes | Seconds |
| `sampling_rate` | int32 | yes | Of the stored audio |
| `label` | int64 | no | Class index from 0. SFT and `linear_probe` need it |

Other columns are kept. Training ignores them; your own evals can read them.

```text
{
  "format": "realssl.audio",
  "version": 1,
  "decoder": "soundfile",
  "num_examples": 8,
  "total_seconds": 9.890702947845806,
  "label_names": [
    "low",
    "high"
  ],
  "content_sha256": "df73a8c51d435b6018bda01968157c9da075b42ad9415cdde36f8c164839f2a4"
}
```

## Writing a split

`write_dataset(rows, folder, decoder="soundfile", channels=None, label_names=())`, imported
from `audiossl.data`.

- `rows` is any iterable of dicts with `key`, `audio` (a file path or the file's bytes) and,
  if you like, `label` and extra columns. It is read once, a few clips at a time.
- The first row decides the columns. Give `label` to every row or to none, and no extra
  column may be `None` in the first row.
- `duration`, `sampling_rate` and the hash are computed for you. Every clip is decoded, and
  one that cannot be, or a WAV, FLAC or MP3 that holds less than its header says, fails here
  and in `data check`. Not every cut-off file can be told apart from a short one: a damaged
  OGG reports the shorter length itself, and an MP3 without a Xing or Info header or a WAV
  written to a pipe states no length.
- With `label_names`, every label must be an index into it.
- It never writes into a non-empty folder. The split appears only when it is complete; a
  killed write can leave a hidden `.<name>-partial-*` folder beside it, which you can delete.

Supervised training (`sft`), linear probes, and supervised fine-tuning evals require train
and validation to use the same class name for each label ID they both name. The lists can
have different lengths if they agree at every shared index. A split without class names
has no indices to compare. `realssl check` and `realssl run` check this before training.
Self-supervised training with no supervised eval on its data allows independent class lists.

`decoder` says how to read the bytes:

| `decoder` | `audio` holds | Also needed |
|---|---|---|
| `soundfile` | A WAV, FLAC, OGG or MP3 file | |
| `pcm_s16le` | Headerless 16-bit integers, little-endian, channels interleaved | `channels=`, and `sampling_rate` in each row |
| `pcm_f32le` | The same with 32-bit floats | The same |

Headerless samples look like this:

<!-- file: pcm.py -->
```python
from pathlib import Path

import numpy as np

from audiossl.data import write_dataset

samples = (0.1 * np.random.default_rng(0).standard_normal((8_000, 2)) * 32767).astype("<i2")
row = {"key": "raw/one", "audio": samples.tobytes(), "sampling_rate": 16_000}
write_dataset([row], Path(__file__).parent / "data" / "pcm", decoder="pcm_s16le", channels=2)
```

## The data source

```text
"data": {"type": "audio", "train": "data/train", "val": "data/val",
         "sample_rate": 16000, "crop_seconds": 10.0}
```

| Field | Needed | Meaning |
|---|---|---|
| `train` | yes | Folder of the training split |
| `val` | no | Folder of the validation split |
| `sample_rate` | yes | Rate the model hears. The processor's `sr`, if it has one, must equal it, and so must a HuBERT teacher's `target_sample_rate` |
| `crop_seconds` | yes | Longest stretch of a clip used at once |

- Relative paths are read from the config file's folder, in eval files too. For those,
  `config.json` in a run folder also records the absolute path as `resolved_train` and
  `resolved_val`.
- Each clip is decoded, mixed to mono, resampled and cropped. Shorter clips are padded and
  masked, not dropped.
- A training crop's start is random and depends only on the run seed, the epoch and the row,
  so a resumed run sees what an uninterrupted one would. Validation crops start at the
  beginning of the clip.
- With `kaldi_fbank`, `crop_seconds` may not give more frames than `target_length`.
- Only the crop is decoded from FLAC, Opus, ALAC, PCM and WAV (PCM, float, µ-law, A-law,
  ADPCM). Other codecs, MP3 and Vorbis among them, cannot be seeked exactly, so they are
  decoded from the start of the file to the end of the crop: split long files, or store them
  as FLAC.
- Every processor needs a minimum length: a clip much shorter than one analysis window can
  stop a run. Leave such clips out when writing the split.
- A run's identity uses the paths as written. Its data fingerprint uses each split's
  `content_sha256`, `decoder` and `channels`, plus `sample_rate` and `crop_seconds`. It reads
  only `audiodata.json`.
- Batches carry `batch.keys`, the keys of the clips in order, for per-clip predictions.

### When data moves

To score a finished run after its data has moved, edit `config.json` in the run folder: set
`data.train` and `data.val` to the new folders' absolute paths and delete
`data.resolved_train` and `data.resolved_val`. Then use `realssl eval` as usual. An eval file
that names its own `data` needs none of this.

A `resolved_` path that does not end in the path as written is refused, so an edited `train`
never reads the old folder by mistake. The paths as written are part of the run's identity:
changing `train` in a config you train from makes it a different run.

`content_sha256` is SHA-256 over the rows in order. For each row: the length of the key as
8 bytes, the key in UTF-8, the length of the audio as 8 bytes, the audio bytes,
`sampling_rate` as 4 bytes, and `label` as 8 signed bytes (-1 without a label column). All
numbers are big-endian. It does not cover `label_names`, `decoder`, `channels` or extra
columns.

## Checking a split

`realssl data check FOLDER... [--sample N] [--json]` checks the columns and the manifest,
that keys are unique, that `duration` and `sampling_rate` match the decoded audio, and that
the hash is right. It prints one line per folder and exits 0, or 2 if any folder is wrong.
`--sample N` decodes only the first N clips of each; everything else is still checked.

## Example

A script that makes some files and writes them as two splits:

<!-- file: make_data.py -->
```python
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
```

A run config that trains on them and then scores the model on them:

<!-- file: mae.json -->
```json
{
  "name": "audio-mae",
  "train": {
    "model": {
      "d_model": 32,
      "processor": {"type": "melspec", "sr": 16000, "n_mels": 16, "n_fft": 512,
                    "win_length": 400, "hop_length": 160, "log_mel": true},
      "tokenizer": {"type": "patchify", "patch_shape": [4, 4], "padding_strategy": "truncate"},
      "embedding": {"type": "linear",
                    "positional_encoding": {"type": "learnable_2d", "max_t": 64, "max_f": 4}},
      "encoder": {"type": "transformer", "num_layers": 2, "final_norm": true,
                  "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}}
    },
    "objective": {
      "type": "mae",
      "decoder_d_model": 32,
      "decoder": {"type": "transformer", "num_layers": 1, "final_norm": true,
                  "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}},
      "decoder_positional_encoding": {"type": "learnable_2d", "max_t": 64, "max_f": 4}
    },
    "trainer": {
      "optimizer": {"type": "adamw", "lr": 0.001},
      "scheduler": {"type": "constant"},
      "batch": {"per_device_batch_size": 4},
      "loop": {"max_steps": 8}
    }
  },
  "data": {"type": "audio", "train": "data/train", "val": "data/val",
           "sample_rate": 16000, "crop_seconds": 1.0},
  "evals": [{"type": "linear_probe", "name": "probe"}]
}
```

## Check it

<!-- run -->
```bash
python make_data.py
python pcm.py
realssl data check data/train data/val data/pcm
realssl check mae.json --cpu
realssl run mae.json --cpu --out runs
grep -o '"accuracy": [0-9.]*' runs/audio-mae/result.json
```

## What success looks like

<!-- output -->
```text
data/train ok — 16 examples, 21.662 s, 16 decoded
data/val ok — 8 examples, 9.891 s, 8 decoded
data/pcm ok — 1 examples, 0.500 s, 1 decoded
audio-mae: ok  params=...
audio-mae: completed
"accuracy": ...
```

## From a folder of WAV files and a CSV

You have `clips/*.wav` and a `labels.csv` with the columns `file,label`. This makes such a
folder to try it on:

<!-- file: make_csv.py -->
```python
from pathlib import Path

import numpy as np
import soundfile as sf

Path("clips").mkdir(exist_ok=True)
lines = ["file,label"]
for i in range(10):
    label, hz = ("dog", 220) if i % 2 else ("cat", 880)
    sf.write(f"clips/{i}.wav", 0.5 * np.sin(2 * np.pi * hz * np.arange(16_000) / 16_000), 16_000)
    lines.append(f"{i}.wav,{label}")
Path("labels.csv").write_text("\n".join(lines) + "\n")
```

Turn it into a train and a validation split:

<!-- file: split_csv.py -->
```python
import csv
import random
from pathlib import Path

from audiossl.data import write_dataset

HERE = Path(__file__).resolve().parent
with open(HERE / "labels.csv", newline="") as f:
    table = list(csv.DictReader(f))
names = sorted({row["label"] for row in table})  # label 0 is names[0]
rows = [{"key": f"clips/{row['file']}", "audio": HERE / "clips" / row["file"],
         "label": names.index(row["label"])} for row in table]

random.Random(0).shuffle(rows)
cut = len(rows) // 5  # 20% for validation
for split, part in (("val", rows[:cut]), ("train", rows[cut:])):
    write_dataset(part, HERE / "data" / "clips" / split, label_names=names)
```

<!-- run -->
```bash
python make_csv.py
python split_csv.py
realssl data check data/clips/train data/clips/val
```

<!-- output -->
```text
data/clips/train ok — 8 examples, 8.000 s, 8 decoded
data/clips/val ok — 2 examples, 2.000 s, 2 decoded
```

Then use `"train": "data/clips/train", "val": "data/clips/val"` in `data`. If several clips come
from one recording or speaker, put them all on the same side of the split.

## Common errors

<!-- file: broken.py -->
```python
import json

config = json.load(open("mae.json"))
config["data"]["sample_rate"] = 8000
json.dump(config, open("rate.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python broken.py
realssl check rate.json --smoke none --cpu
```

<!-- output -->
```text
...rate.json: data.sample_rate=8000, expected train.model.processor.sr=16000
```

<!-- run: exit=2 -->
```bash
realssl data check data/missing
```

<!-- output -->
```text
data/missing invalid — data/missing/audiodata.json: manifest must be a readable JSON object ...
```

| Message | Fix |
|---|---|
| `data.sample_rate=..., expected train.model.processor.sr=...` | Make the two equal |
| `data.crop_seconds=... yields N Kaldi frames, expected 1 to ...target_length=...` | Shorten the crop or raise `target_length` |
| `data.train='...': .../audiodata.json: manifest must be ...` | The path is wrong or the folder is not a split |
| `label_names differ at index ...` | Rewrite the splits with a common class order and the matching numeric labels |
| `data.resolved_train=... is not an absolute path matching data.train=...` | Delete `resolved_train` |
| `dataset destination must be absent or an empty directory` | Write to a new folder, or delete the old one |
| `key='...', expected a unique key (duplicate)` | Give every clip its own key |
| `key='...', expected a stable string shaped <source>/<id>` | Add a source name and a `/` |
| `key '...': audio must hold decodable ... data` | The file is empty, broken, cut off, or in another format than `decoder` says: fix it or leave it out |
| `content_sha256='...', expected ...` | The files changed after writing: write the split again |
