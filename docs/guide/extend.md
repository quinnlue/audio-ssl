# Your own data, objectives and model parts

You add code from outside this repository: put it in a Python file and name the file in the
run config's `plugins`. Nothing in the library has to change.

| You want | Register with |
|---|---|
| A way to load your data | `register_data` ([below](#your-own-data-source)) |
| A training objective | `register_config("objective")` and `OBJECTIVES` ([below](#your-own-objective)) |
| A change to a built-in objective | A subclass of it ([below](#change-a-built-in-objective)) |
| A model part | `register_config(...)` and the part's registry ([below](#your-own-model-part)) |
| An eval | `register_eval` ([evals.md](evals.md#write-your-own)) |

## Plugin rules

- `plugins` lists `.py` paths, read from the config file's folder, or importable module names.
- Every config (and eval file) lists the plugins it uses, even if another config in the queue
  already does.
- A plugin file is imported under its file name, so give it a name no installed module has,
  without dots in it. Files next to it can be imported from it.
- `plugins` is not part of the run's identity, but editing a training plugin makes its runs
  `stale` ([below](#change-a-built-in-objective), [run.md](run.md#stale-runs)).
- A run folder records the plugin files by absolute path. `realssl eval` needs them there.

## Example

Training on a folder of WAV files. The data source reads `<root>/train/<class>/*.wav` and
`<root>/val/<class>/*.wav`, 16 kHz mono. First make some files to try it on:

<!-- file: make_wavs.py -->
```python
import math
from pathlib import Path

import numpy as np
import soundfile as sf

rng = np.random.default_rng(0)
t = np.arange(16_000) / 16_000
for split, count in (("train", 8), ("val", 4)):
    for label, hz in (("low", 220.0), ("high", 880.0)):
        folder = Path("wavs") / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            wave = 0.5 * np.sin(2 * math.pi * hz * t) + 0.05 * rng.standard_normal(t.size)
            sf.write(folder / f"{i}.wav", wave.astype("float32"), 16_000)
```

### Your own data source

A data source is a subclass of `DataSource`. Its annotated fields are read from the config's
`data` section.

<!-- file: wav_data.py -->
```python
import hashlib
from dataclasses import replace
from pathlib import Path

import soundfile as sf
import torch

from audiotrainer import collate_fn, collate_labeled_fn
from audiotrainer.data import DataSource, make_loader
from audiotrainer.plugins import register_data


class _Clips(torch.utils.data.Dataset):
    def __init__(self, files, labels, max_samples):
        self.files, self.labels, self.max_samples = files, labels, max_samples

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        wave, rate = sf.read(self.files[index], dtype="float32")
        if rate != 16_000 or wave.ndim != 1:
            raise ValueError(f"{self.files[index]}: need 16 kHz mono, got {rate} Hz, {wave.ndim}D")
        return torch.from_numpy(wave[: self.max_samples]), self.labels[index]


@register_data("wav_folder")
class WavFolder(DataSource):
    """``<root>/train/<class>/*.wav`` and ``<root>/val/<class>/*.wav``."""

    root: str
    max_samples: int = 16_000
    labeled: bool = False

    def validate(self):
        if not (Path(self.root) / "train").is_dir():
            raise ValueError(f"wav_folder.root={self.root!r} has no train/ folder")

    def fingerprint(self):
        digest = hashlib.sha256()
        for path in sorted(Path(self.root).rglob("*.wav")):
            digest.update(f"{path.relative_to(self.root)}:{path.stat().st_size}\n".encode())
        return f"wav_folder:{digest.hexdigest()}"

    def _loader(self, split, batch, loader, generator, rank=0, world_size=1):
        folder = Path(self.root) / split
        classes = sorted(p.name for p in folder.iterdir() if p.is_dir())
        files = [f for name in classes for f in sorted((folder / name).glob("*.wav"))]
        labels = [classes.index(f.parent.name) for f in files]

        def collate(items):
            waves = [wave for wave, _ in items]
            if self.labeled:
                return collate_labeled_fn({"x": waves, "y": [label for _, label in items]})
            return collate_fn({"x": waves})

        return make_loader(
            _Clips(files, labels, self.max_samples), batch, loader,
            generator=generator, collate_fn=collate, rank=rank, world_size=world_size,
        )

    def make_train_loader(self, batch, loader, *, generator, rank=0, world_size=1):
        return self._loader("train", batch, loader, generator, rank, world_size)

    def make_val_loader(self, batch, loader, *, generator):
        if not (Path(self.root) / "val").is_dir():
            return None
        batch = replace(batch, shuffle=False, drop_last=False)
        return self._loader("val", batch, loader, generator)
```

The config that uses it:

<!-- file: wav_mae.json -->
```json
{
  "name": "wav-mae",
  "train": {
    "model": {
      "d_model": 32,
      "processor": {"type": "melspec", "n_mels": 16, "n_fft": 512, "win_length": 400,
                    "hop_length": 160, "log_mel": true},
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
  "data": {"type": "wav_folder", "root": "wavs"},
  "plugins": ["wav_data.py"]
}
```

## Check it

<!-- run -->
```bash
python make_wavs.py
realssl check wav_mae.json --cpu
realssl run wav_mae.json --cpu --out runs
```

## What success looks like

<!-- output -->
```text
wav-mae: ok  params=...
wav-mae: completed
```

### The data source contract

- `fingerprint()` returns a string that changes when the data changes. A resume is refused if
  it changed.
- `make_train_loader(...)` returns a loader with a length. Build it with `make_loader`, which
  makes resumed runs continue in the same order, and pass it `rank` and `world_size` for
  multi-GPU runs.
- `make_val_loader(...)` returns a loader, or None without a validation split.
- Batches are [`AudioBatch`es](model.md#audiobatch): build them with `collate_fn` (`{"x": [1-D float32 tensors]}`)
  or `collate_labeled_fn` (adds `"y": [ints]`). Clips of different lengths are padded and
  masked.
- Random crops or augmentation in your dataset must depend only on the seed, epoch and index,
  not on worker random state, or resumed runs differ.
- `validate()` is optional; raise there to fail before training starts.
- Every field is part of the run's identity. List fields that do not change the data (a cache
  folder, say) in `operational_fields = frozenset({"cache_dir"})` on the class.
- A relative path such as `root` is read from the folder you run `realssl` in.

## Your own objective

An objective is the training method: it takes a batch of waveforms and returns a loss. It
needs a config class (what the JSON can say), a validator and the class itself. This one
predicts each clip's average spectrum from its embedding:

<!-- file: mean_mel.py -->
```python
from dataclasses import dataclass
from typing import Literal

from torch import nn

from audiossl.config import register_config, register_validator
from audiossl.config.batch_dataclasses import ObjectiveOutput
from audiossl.modelling.objectives import Objective
from audiossl.modelling.registry import OBJECTIVES
from audiossl.runtime import apply_runtime_to_module, runtime_seed_scope


@register_config("objective")
@dataclass(kw_only=True, frozen=True)
class MeanMelConfig:
    type: Literal["mean_mel"] = "mean_mel"
    scale: float = 1.0


@register_validator(MeanMelConfig)
def _validate(config, **context):
    if config.scale <= 0:
        raise ValueError(f"MeanMelConfig.scale must be > 0, got {config.scale!r}")


@OBJECTIVES.register("mean_mel")
class MeanMel(Objective):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        with runtime_seed_scope(model.config.runtime, "objective/mean_mel"):  # seeded init
            self.head = nn.Linear(model.config.d_model, model.config.processor.output_dim)
        apply_runtime_to_module(self.head, model.applied_runtime)  # device and dtype

    def forward(self, batch):
        features = self.model.process(batch)  # processor output (batch, frames, bins)
        layout = self.model.token_layout(features)
        embedded = self.model.embed(self.model.tokenize(features), layout=layout)
        output = self.model.encode_embedded(embedded)
        pooled = self.model.get_cls(output)  # (batch, d_model)

        frames = features.mask.unsqueeze(-1)
        target = (features.x * frames).sum(1) / frames.sum(1)
        loss = self.config.scale * nn.functional.mse_loss(self.head(pooled), target.detach())
        return ObjectiveOutput(loss=loss)

    def metrics(self, output, ctx):  # logged as train/mean_mel/<key>
        return {"rmse": (output.loss.detach() / self.config.scale).sqrt()}
```

<!-- file: custom.py -->
```python
import json

config = json.load(open("wav_mae.json"))
config["name"] = "mean-mel"
config["train"]["objective"] = {"type": "mean_mel"}
config["plugins"] = ["wav_data.py", "mean_mel.py"]
json.dump(config, open("mean_mel.json", "w"), indent=2)
```

<!-- run -->
```bash
python custom.py
realssl run mean_mel.json --cpu --out runs
grep -o '"train/mean_mel/rmse": [0-9.]*' runs/mean-mel/metrics.jsonl | tail -1
```

<!-- output -->
```text
mean-mel: completed
"train/mean_mel/rmse": ...
```

What an objective can use:

- `model.pipeline(batch)` runs the whole model; `process`, `token_layout`, `tokenize`,
  `embed` and `encode_embedded` are its stages.
- `forward` returns an `ObjectiveOutput` (or a subclass) whose `loss` is a scalar. It is
  also how `val/loss` is computed.
- Set the class attribute `uses_generator = True` to receive a seeded `generator=` for masks
  (call `self.register_generator("generator", generator)` so it is checkpointed), and
  `uses_augmentor = True` to receive `augmentor=`.
- Hooks such as `on_after_optimizer_step(ctx)` can be overridden, for a moving-average teacher
  for example.

## Change a built-in objective

Subclass its config and its class, and register both under a new `type`. The built-in fields
and checks still apply; your validator adds its own. This MAE scales its loss:

<!-- file: scaled_mae.py -->
```python
from dataclasses import dataclass, replace
from typing import Literal

from audiossl.config import MAEObjectiveConfig, register_config, register_validator
from audiossl.modelling.objectives.mae.mae import MAEObjective
from audiossl.modelling.registry import OBJECTIVES


@register_config("objective")
@dataclass(kw_only=True, frozen=True)
class ScaledMAEConfig(MAEObjectiveConfig):
    type: Literal["scaled_mae"] = "scaled_mae"  # required: a new name
    scale: float = 1.0


@register_validator(ScaledMAEConfig)
def _validate(config, **context):
    if config.scale <= 0:
        raise ValueError(f"ScaledMAEConfig.scale must be > 0, got {config.scale!r}")


@OBJECTIVES.register("scaled_mae")
class ScaledMAE(MAEObjective):
    def forward(self, batch):
        output = super().forward(batch)
        return replace(output, loss=output.loss * self.config.scale)
```

<!-- file: scaled.py -->
```python
import json

config = json.load(open("wav_mae.json"))
config["name"] = "scaled-mae"
config["train"]["objective"].update(type="scaled_mae", scale=2.0)
config["plugins"] = ["wav_data.py", "scaled_mae.py"]
json.dump(config, open("scaled.json", "w"), indent=2)
```

The second half edits the plugin after the run, which makes the run stale:

<!-- run -->
```bash
python scaled.py
realssl run scaled.json --cpu --out runs
echo "# edited" >> scaled_mae.py
realssl run scaled.json --cpu --out runs || echo "exit code $?"
```

<!-- output -->
```text
scaled-mae: completed
scaled-mae: stale
Changed inputs: plugin scaled_mae:scaled_mae.py. Use --accept-stale or a new name.
exit code 1
```

`--accept-stale` keeps the old result; a new `name` trains with the new code.

## Your own model part

The same three pieces, registered in the part's own registry. This processor replaces the
spectrogram with a learned projection of 10 ms frames:

<!-- file: framed.py -->
```python
from dataclasses import dataclass
from typing import Literal

from torch import nn

from audiossl.config import register_config, register_validator
from audiossl.config.batch_dataclasses import AudioBatch
from audiossl.modelling.processors.base import BaseProcessor
from audiossl.modelling.registry import PROCESSORS

FRAME = 160


@register_config("processor")
@dataclass(kw_only=True, frozen=True)
class FramedConfig:
    type: Literal["framed"] = "framed"
    output_dim: int = 16  # features per frame; the tokenizer reads this


@register_validator(FramedConfig)
def _validate(config, **context):
    if config.output_dim < 1:
        raise ValueError(f"FramedConfig.output_dim must be >= 1, got {config.output_dim!r}")


@PROCESSORS.register("framed")
class Framed(BaseProcessor):
    def __init__(self, *, config):
        super().__init__()
        self.proj = nn.Linear(FRAME, config.output_dim)

    def output_mask(self, input_mask):
        frames = input_mask.shape[1] // FRAME
        kept = input_mask[:, : frames * FRAME]
        return kept.reshape(input_mask.shape[0], frames, FRAME).all(-1)

    def output_lengths(self, input_lengths):
        return input_lengths // FRAME

    def forward(self, batch):
        mask = self.output_mask(batch.mask)
        x = batch.x.masked_fill(~batch.mask, 0.0)[:, : mask.shape[1] * FRAME]
        x = self.proj(x.reshape(x.shape[0], mask.shape[1], FRAME))
        return AudioBatch(x=x.masked_fill(~mask[..., None], 0.0), mask=mask)
```

<!-- file: part.py -->
```python
import json

config = json.load(open("mean_mel.json"))
config["name"] = "framed"
config["train"]["model"]["processor"] = {"type": "framed", "output_dim": 16}
config["plugins"] = ["wav_data.py", "mean_mel.py", "framed.py"]
json.dump(config, open("framed.json", "w"), indent=2)
```

<!-- run -->
```bash
python part.py
realssl check framed.json --cpu
```

<!-- output -->
```text
framed: ok  params=...
```

`mae` does not work with this processor: it needs a processor that provides reconstruction
targets.

The other parts register the same way:

| `register_config` category | Registry, from `audiossl.modelling.registry` |
|---|---|
| `processor` | `PROCESSORS` |
| `tokenizer` | `TOKENIZERS` |
| `embedding` | `EMBEDDINGS` |
| `positional_encoding` | `EMBEDDING_POSITIONAL_ENCODINGS` |
| `encoder` | `ENCODER_BLOCKS` |
| `objective` | `OBJECTIVES` |
| `masking_strategy` | `MASKING_STRATEGIES` |

Optimizers, schedules and augmentations have registries too (`OPTIMIZERS`, `SCHEDULERS`,
`AUGMENTATIONS` in `audiotrainer`); this guide does not cover their function signatures.

## Common errors

<!-- file: forgot.py -->
```python
import json

config = json.load(open("mean_mel.json"))
config["plugins"] = []
json.dump(config, open("forgot.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python forgot.py
realssl check forgot.json --smoke none --cpu
```

<!-- output -->
```text
type='wav_folder' is not registered; available: ...synthetic
```

| Message | Fix |
|---|---|
| `...type='x' is not registered; available: ...` | List the plugin file in this config's `plugins` |
| `train.objective.type='x' must be one of [...]` | The same, for an objective or model part |
| `Failed to import plugin file ...` | Read the traceback below the message |
| `module name 'x' is already provided by ...` | Rename your plugin file |
| `unknown field data.x` | The class has no such annotated field |
