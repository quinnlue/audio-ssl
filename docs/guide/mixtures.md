# Filtering and mixing datasets

Drop examples with filter files, or train on a weighted mixture of datasets, all from the run
config, and inspect the planned training data. The datasets are splits in the
[standard audio form](data.md).

1. Write a filter file: `key` and `keep` for every example.
2. Point `data` at it: `"filters"` on the `audio` source, or `"type": "mixture"`.
3. `realssl data mix CONFIG` prints the data plan without training.

## Filter files

A filter is a `.parquet` or `.jsonl` file with the columns `key` (string) and `keep` (the
integer 0 or 1; cast booleans and floats first). One JSONL line:

```text
{"key": "field/0007", "keep": 0}
```

- **Every key of the dataset must be in each filter.** A missing key is an error.
- Keys the dataset does not have are allowed, so one file can cover several datasets.
  `data mix` says how many there are.
- A key twice is an error.
- With several filters, an example is kept only if all of them say 1.

## One filtered dataset

```text
"data": {"type": "audio", "train": "data/field", "val": "data/val",
         "filters": ["filters/field_snr.parquet"],
         "sample_rate": 16000, "crop_seconds": 10.0}
```

Training is the usual shuffled epochs, over the kept rows only. Filters apply to `train`, not
to `val`: leave unwanted clips out when you write the validation split. A row's random crops are the same with and without a filter.

## A mixture

```text
"data": {"type": "mixture", "seed": 0, "weight_unit": "seconds",
         "sample_rate": 16000, "crop_seconds": 10.0,
         "sources": [
           {"path": "data/field", "weight": 0.7, "filters": ["filters/field_snr.parquet"]},
           {"path": "data/studio", "weight": 0.3}
         ],
         "val": "data/val"}
```

| Field | Needed | Meaning |
|---|---|---|
| `sources` | yes | Each has `path`, `weight` and optionally `filters`. Sources must not share keys |
| `weight_unit` | yes | What the weights are shares of: `examples`, or `seconds` of audio after cropping, `min(duration, crop_seconds)` |
| `sample_rate`, `crop_seconds` | yes | As for the `audio` source. Each source is decoded as its own manifest says |
| `seed` | no | Fixes the order. Default 0. The run's seed does not change the order, only the crops |
| `val` | no | One split, used as it is |

Filters do not apply to a mixture's `val` either. It is one folder, so write one validation
split that holds the clips you want from all sources, with unique keys. For supervised
training (`sft`), a linear probe, or a supervised fine-tuning eval, the sources' shared
class list must agree with `val` at every label ID both lists name. The validation list
can be shorter or longer. Self-supervised training with no supervised eval on the mixture
allows independent class lists.

Weights are relative: `0.7, 0.3` and `7, 3` give the same order. The two units give very
different mixes when clip lengths differ, so there is no default.

A mixture requires `train.trainer.loop.max_steps`. Its order replaces shuffling, so
`batch.shuffle` and `batch.drop_last` do nothing to a mixture run.

An eval that reads a mixture run's own data (`linear_probe` without `data`, or
`run_spec.data` in [your own](evals.md#what-the-eval-gets)) does not get the weighted mix. Its
train loader goes once over every kept row of every source, with the batch settings the eval
passes (`drop_last: false` keeps the last partial batch). `make_val_loader` gives `val`.

### The order

Each source is walked in its own shuffled order, without replacement, and reshuffled after
each pass. Each position goes to the source that is furthest behind its weight, so the shares
hold all through the run, not only at the end. A small source with a large weight is simply
passed over many times.

Before training, the run writes the whole order to `<run>/data/index.npy`: one record per
example, `("source", int32)` and `("row", int64)`, 12 bytes each. `source` counts `sources`
from 0, and `row` is a row of that split. It has
`max_steps × gradient_accumulation_steps × per_device_batch_size × devices` records.
Building it takes seconds even for tens of millions.

- A longer index starts with exactly the shorter one.
- With several devices, rank `r` reads positions `r`, `r + devices`, ..., so all ranks are at
  the same point of the schedule.
- A crop's random start depends on the run seed and the position.
- A run is one long epoch. A resumed run continues at the next position, and a run that
  skipped steps (`nonfinite_policy: skip`) goes past the end of the index to later positions,
  never back to 0. Leave `max_epochs` unset, or the run ends at the end of the index.

`realssl run` resumes a stopped run when the config is unchanged. `max_steps` is part of a
run's identity, so it refuses a larger one in the same run folder. The `Trainer` API does
allow it: call `data.prepare_run(folder, num_positions=..., resume=True)` and then
`build_trainer(..., resume_from=...)`.

## Inspecting the data plan

A run with a mixture, or with filters, writes `<run>/data/summary.json`, and
`realssl data mix CONFIG [--json]` prints the same before training. The JSON field
`"counts": "planned"` describes the position, duration, share, and pass counts. Per source:

| Field | Meaning |
|---|---|
| `examples`, `kept`, `filtered` | Rows of the split, and how many the filters leave and drop |
| `filters` | Each filter's `path`, `sha256` and `extra_keys`, the keys this split does not have |
| `positions`, `seconds` | Planned examples and cropped seconds of audio from the source |
| `share_examples`, `share_seconds` | The source’s share of the planned examples and seconds |
| `passes` | Planned positions divided by the number of kept rows |

The plan assumes that every optimizer step succeeds. When training skips a step, it can
read beyond the plan to reach `max_steps`. For a filtered `audio` source, the plan uses the
ordinary sampler, including partial batches, gradient accumulation, and the configured
`max_steps` or `max_epochs` limits.

## Good to know

- The run's data fingerprint covers the recipe, the content hash of each split, the hash of
  each filter file, mixture label names and the seed. The index is bound to the fingerprint.
  After editing a filter file, start a new run or restore the original file.
- `linear_probe` on the run's own data reads every kept row once; weights do not apply.
- Labels are used only if every source has a `label` column with the same `label_names`.
  Otherwise batches carry none, and an `sft` objective is refused.
- Filter paths, like data paths, are read from the config file's folder.

## Example

Two sources of different lengths, a validation split and a filter for each source. Here the
filters drop quiet clips; yours can use anything you have measured.

<!-- file: make_data.py -->
```python
"""Write two sources, a validation split and their filters next to this file."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from audiossl.data import write_dataset

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def make_split(name, count, seconds):
    """Stand in for your own files: tones of two pitches at various loudness."""
    folder = HERE / "raw" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows, loudness = [], {}
    for i in range(count):
        label = i % 2
        t = np.arange(int(seconds * 16_000)) / 16_000
        level = rng.uniform(0.05, 0.5)
        wave = level * np.sin(2 * np.pi * (220, 880)[label] * t) + 0.01 * rng.standard_normal(t.size)
        path = folder / f"{i:04d}.wav"
        sf.write(path, wave.astype("float32"), 16_000)
        key = f"{name}/{i:04d}"
        rows.append({"key": key, "audio": path, "label": label})
        loudness[key] = level
    write_dataset(rows, HERE / "data" / name, label_names=["low", "high"])
    return loudness


field = make_split("field", 24, 2.0)
studio = make_split("studio", 40, 0.5)
make_split("field_val", 4, 2.0)  # held out, combined below
make_split("studio_val", 4, 0.5)

(HERE / "filters").mkdir(exist_ok=True)
keep = [int(level > 0.15) for level in field.values()]
pq.write_table(pa.table({"key": list(field), "keep": keep}), HERE / "filters" / "field.parquet")
with open(HERE / "filters" / "studio.jsonl", "w") as out:
    for key, level in studio.items():
        out.write(json.dumps({"key": key, "keep": int(level > 0.1)}) + "\n")
```

`val` is one folder. This joins the held-out splits of both sources into `data/val`, copying
the stored audio bytes without decoding them (for `soundfile` splits with labels):

<!-- file: combine_val.py -->
```python
import json
from pathlib import Path

from datasets import load_from_disk

from audiossl.data import write_dataset

data = Path(__file__).resolve().parent / "data"
splits = [data / "field_val", data / "studio_val"]
names = json.loads((splits[0] / "audiodata.json").read_text())["label_names"]  # same in both


def rows():
    for split in splits:
        for row in load_from_disk(str(split)):  # row["audio"] is {"bytes": ..., "path": ...}
            yield {"key": row["key"], "audio": row["audio"]["bytes"], "label": row["label"]}


write_dataset(rows(), data / "val", label_names=names)
```

A run that trains on 70% field and 30% studio audio, by seconds:

<!-- file: mix.json -->
```json
{
  "name": "audio-mix",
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
      "loop": {"max_steps": 20}
    }
  },
  "data": {"type": "mixture", "seed": 0, "weight_unit": "seconds",
           "sample_rate": 16000, "crop_seconds": 1.0,
           "sources": [
             {"path": "data/field", "weight": 0.7, "filters": ["filters/field.parquet"]},
             {"path": "data/studio", "weight": 0.3, "filters": ["filters/studio.jsonl"]}
           ],
           "val": "data/val"},
  "evals": [{"type": "linear_probe", "name": "probe"}]
}
```

To see the planned keys in order:

<!-- file: first_keys.py -->
```python
import json

import numpy as np
from datasets import load_from_disk

summary = json.load(open("runs/audio-mix/data/summary.json"))
index = np.load("runs/audio-mix/data/index.npy", mmap_mode="r")
keys = [load_from_disk(source["path"])["key"] for source in summary["sources"]]
print(len(index), "planned positions")
print(*(keys[source][row] for source, row in index[:6].tolist()))
```

## Check it

<!-- run -->
```bash
python make_data.py
python combine_val.py
realssl data mix mix.json
realssl check mix.json --cpu
realssl run mix.json --cpu --out runs
python first_keys.py
```

## What success looks like

<!-- output -->
```text
mixture: 80 planned positions, weights in seconds, seed 0
data/field: 17 kept, 7 filtered, weight 0.7, 53.75% of examples, 69.92% of seconds, 2.53 passes
data/studio: 35 kept, 5 filtered, weight 0.3, 46.25% of examples, 30.08% of seconds, 1.06 passes
audio-mix: ok  params=...
audio-mix: completed
80 planned positions
field/... studio/...
```

The same data with one source and filtering only:

<!-- file: filtered.py -->
```python
import json

config = json.load(open("mix.json"))
config["name"] = "audio-filtered"
config["data"] = {"type": "audio", "train": "data/field", "val": "data/val",
                  "filters": ["filters/field.parquet"],
                  "sample_rate": 16000, "crop_seconds": 1.0}
json.dump(config, open("filtered.json", "w"), indent=2)
```

<!-- run -->
```bash
python filtered.py
realssl run filtered.json --cpu --out runs
grep -E '"(kept|filtered|passes)"' runs/audio-filtered/data/summary.json
```

<!-- output -->
```text
audio-filtered: completed
"filtered": 7,
"kept": 17,
"passes": 4.7...
```

## Common errors

A filter that does not cover the whole dataset:

<!-- file: short.py -->
```python
import json

open("filters/short.jsonl", "w").write('{"key": "field/0000", "keep": 1}\n')
config = json.load(open("mix.json"))
config["data"]["sources"][0]["filters"] = ["filters/short.jsonl"]
json.dump(config, open("short.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python short.py
realssl data mix short.json
```

<!-- output -->
```text
...short.jsonl: 23 key(s) of ...data/field are missing; first keys: 'field/0001', ...
```

A mixture without `max_steps`:

<!-- file: endless.py -->
```python
import json

config = json.load(open("mix.json"))
config["train"]["trainer"]["loop"] = {"max_epochs": 1}
json.dump(config, open("endless.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python endless.py
realssl check endless.json --smoke none --cpu
```

<!-- output -->
```text
...max_steps=None, but data.type='mixture' needs it set to a positive integer...
```

| Message | Fix |
|---|---|
| `...: N key(s) of ... are missing` | Give the filter a row for every key of the split |
| `...: N duplicated key(s)` | One row per key |
| `...: N key(s) have a 'keep' other than 0 or 1`, `... of type bool` | Write the integers 0 and 1 |
| `...: N line(s) are not a JSON object like ...` | Fix those lines of the JSONL file |
| `...: N key(s) of ... are all dropped by ...` | The filters leave nothing of that split: remove the source or change them |
| `...: N key(s) are also in ..., but sources must not share keys` | The same key is in two sources. Merge them, or give one its own prefix |
| `data.weight_unit=..., expected one of examples, seconds` | Say which of the two the weights mean |
| `train.trainer.loop.max_steps=None, but data.type='mixture' needs it` | Set `max_steps` |
| `label_names differ at index ...` | Rewrite the named splits with a common class order and the matching numeric labels |
| `data.sources have different label_names` | For `sft`, write the splits with the same `label_names` |
| `data.resolved_sources=... is not an absolute path matching ...` | Delete `resolved_sources` |
| `.../summary.json: data_fingerprint=..., but the data and filter files now give ...` | A run cannot be resumed on other data: restore the files, or use a new run folder |
| `identity` mismatch for a run folder | The config changed, `max_steps` included. Use a new `--out` |
