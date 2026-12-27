# The run config and the trainer

A run config is one JSON object. Its `train` section is the training config: `model`,
`objective` and `trainer`. The rest says what to train on and how to run it.

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Name of the run folder. Letters, digits, `.`, `_`, `-`; starts with a letter or digit |
| `train` | yes | `model` ([model.md](model.md)), `objective`, `trainer` |
| `data` | yes | A data source: `type` plus its fields |
| `evals` | no | List of evals ([evals.md](evals.md)) |
| `run` | no | Checkpoints, validation, logging |
| `init_from` | no | Starting weights ([model.md](model.md#start-from-weights-you-already-have)) |
| `devices` | no | GPUs for this run (default 1) |
| `plugins` | no | Your own Python files or modules to load first ([extend.md](extend.md)) |

Unknown fields are errors. How to run the file is in [run.md](run.md).

## Example

<!-- file: mae.json -->
```json
{
  "name": "tiny-mae",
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
      "optimizer": {"type": "adamw", "lr": 0.001, "weight_decay": 0.05},
      "scheduler": {"type": "warmup_cosine", "warmup_steps": 2},
      "batch": {"per_device_batch_size": 4, "gradient_accumulation_steps": 1},
      "loop": {"max_steps": 8, "gradient_clip_norm": 1.0}
    }
  },
  "data": {"type": "synthetic", "num_examples": 16, "num_val_examples": 8, "length": 16000},
  "run": {
    "evaluation": {"every_n_steps": 4},
    "checkpoint": {"save_every_n_steps": 4, "save_best": true, "monitor": "val/loss"}
  }
}
```

## Check it

<!-- run -->
```bash
realssl check mae.json --cpu
realssl run mae.json --cpu --out runs
grep '"validation"' runs/tiny-mae/metrics.jsonl
ls runs/tiny-mae/checkpoints
```

## What success looks like

<!-- output -->
```text
tiny-mae: ok  params=...
tiny-mae: completed
"event": "validation", "optimizer_step": 4, "val/loss": ...
"event": "validation", "optimizer_step": 8, "val/loss": ...
best.pt
last.pt
model.safetensors
```

## Objective

`train.objective` picks the training method with `type`.

| `type` | Required fields | Method |
|---|---|---|
| `mae` | `decoder_d_model`, `decoder` (an encoder section), `decoder_positional_encoding` | Reconstruct masked patches |
| `jepa` | `loss_style` (`mse` or `mae`), `mask_token_init_scale`, `predictor_config.d_ff` | Predict masked tokens of a moving-average teacher |
| `ufo` | `decoder` (may be `{}`) | Masked patches plus a clip-level teacher target |
| `wav2vec2` | `quantizer.temperature_scheduler`, `time_masking` | Contrastive over quantized targets |
| `hubert` | `teacher.encoder_revision`, `time_masking` | Predict cluster labels of a HuBERT teacher ([see below](#objective)) |
| `contrastive` | `view_strategy` (`augmentation` or `dropout`), `projection` | SimCLR |
| `byol` | `projector`, `predictor` | BYOL |
| `dino` | `head` | DINO |
| `sft` | `num_classes`, `head.depth`, `head.hidden_dim` | Supervised classification |

`mae`, `ufo` and `hubert` only fit some models
([which](model.md#which-objectives-fit-which-model)). Each of these replaces
`train.objective` in the example:

<!-- fragment: mae.json at train.objective -->
```json
{"type": "jepa", "loss_style": "mse", "mask_token_init_scale": 0.02,
 "predictor_config": {"d_ff": 64}}
{"type": "contrastive", "view_strategy": "dropout",
 "projection": {"depth": 2, "hidden_dim": 64, "output_dim": 32, "activation": "gelu",
                "final_l2_normalize": true}}
{"type": "byol",
 "projector": {"depth": 2, "hidden_dim": 64, "output_dim": 32, "activation": "gelu",
               "final_l2_normalize": false},
 "predictor": {"depth": 2, "hidden_dim": 64, "output_dim": 32, "activation": "gelu",
               "final_l2_normalize": false}}
{"type": "dino",
 "head": {"depth": 2, "hidden_dim": 64, "bottleneck_dim": 32, "num_prototypes": 64,
          "activation": "gelu"}}
{"type": "wav2vec2", "final_dim": 32, "num_negatives": 8,
 "quantizer": {"vq_dim": 32, "num_vars": 8,
               "temperature_scheduler": {"type": "exponential_decay", "start": 2.0,
                                         "end": 0.5, "decay": 0.999995}},
 "time_masking": {"mask_prob": 0.4, "mask_length": 2}}
```

`byol`, `dino` and `contrastive` with `view_strategy: "augmentation"` learn from two
differently augmented copies, so they also need an [augmentor](#augmentation). Without one the
config validates but the run fails.

`hubert` needs one token every 20 ms, like its teacher, so it needs the waveform front end of
wav2vec2 and replaces the whole `train` section. The teacher is pinned to a commit of its
Hugging Face repository (`teacher.encoder_revision`) and downloaded on first use. It also
needs scikit-learn, which is **not** installed with this library: `uv pip install scikit-learn`.

<!-- fragment: mae.json at train -->
```json
{"model": {
   "d_model": 32,
   "processor": {"type": "wav2vec2_feature_extractor",
                 "conv_dim": [32, 32, 32, 32, 32, 32, 32], "group_norm_num_groups": 32},
   "tokenizer": {"type": "none", "_output_dim": 32},
   "embedding": {"type": "linear",
                 "positional_encoding": {"type": "sinusoidal", "max_len": 2048}},
   "encoder": {"type": "transformer", "num_layers": 2, "final_norm": true,
               "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}}},
 "objective": {"type": "hubert",
               "teacher": {"encoder_revision": "dba3bb02fda4248b6e082697eee756de8fe8aa8a"},
               "time_masking": {"mask_prob": 0.4, "mask_length": 2}},
 "trainer": {"optimizer": {"type": "adamw", "lr": 0.001}, "scheduler": {"type": "constant"},
             "batch": {"per_device_batch_size": 4}, "loop": {"max_steps": 8}}}
```

## Optimizer

`train.trainer.optimizer`; `lr` is required.

<!-- fragment: mae.json at train.trainer.optimizer -->
```json
{"type": "adamw", "lr": 0.001, "weight_decay": 0.05, "betas": [0.9, 0.95]}
{"type": "sgd", "lr": 0.1, "momentum": 0.9, "nesterov": true}
{"type": "lars", "lr": 0.1, "momentum": 0.9, "eta": 0.001}
```

Biases, norms and mask tokens get no weight decay unless `no_weight_decay_1d` is false.

## Schedule

`train.trainer.scheduler` sets how the learning rate changes over the run's optimizer steps.

<!-- fragment: mae.json at train.trainer.scheduler -->
```json
{"type": "constant"}
{"type": "warmup_cosine", "warmup_steps": 2, "min_lr_scale": 0.01}
{"type": "cosine_annealing", "min_lr_scale": 0.01}
{"type": "step_lr", "step_size": 4, "gamma": 0.5}
```

`min_lr_scale` is the final rate as a fraction of `lr`. `warmup_steps` must be less than the
number of steps.

## Batch and loop

| `batch` field | Default | Meaning |
|---|---|---|
| `per_device_batch_size` | required | Clips per batch on each GPU |
| `gradient_accumulation_steps` | 1 | Batches per optimizer step |
| `drop_last` | true | Drop the last, smaller batch |
| `shuffle` | true | New order each epoch |

| `loop` field | Default | Meaning |
|---|---|---|
| `max_steps` | null | Stop after this many optimizer steps |
| `max_epochs` | null | Stop after this many passes over the data |
| `gradient_clip_norm` | null | Clip the gradient norm |
| `nonfinite_policy` | `raise` | `raise` fails the run on a NaN or infinite loss; `skip` drops that step |
| `max_consecutive_skipped_steps` | 20 | With `skip`, fail after this many in a row |

Set `max_steps` or `max_epochs`. With both, training stops at whichever comes first and the
schedule is built over `max_steps`.

`train.trainer.mixed_precision` is null (off) or:

<!-- fragment: mae.json at train.trainer.mixed_precision -->
```json
{"dtype": "bfloat16"}
{"dtype": "float16", "grad_scaler": true}
```

Prefer `bfloat16`. `float16` needs a GPU (a `--cpu` run fails), and it can stop at the first
step with `non-finite grad_norm` when the gradient scaler overflows. Setting
`loop.nonfinite_policy` to `"skip"` gets past that.

## Validation, checkpoints and logging

Everything in `run` is optional, and none of it changes the trained model or the run's
identity.

<!-- fragment: mae.json at run -->
```json
{"evaluation": {"every_n_epochs": 1, "before_train": true, "at_train_end": true},
 "checkpoint": {"save_every_n_epochs": null, "save_every_n_steps": 4, "keep_last_n": 3,
                "save_best": true, "monitor": "val/loss", "mode": "min"},
 "loader": {"num_workers": 2, "pin_memory": true, "persistent_workers": true,
            "prefetch_factor": 2},
 "log_every_n_steps": 10,
 "require_clean_git": false,
 "provenance_mismatch": "warn",
 "loggers": [{"type": "wandb", "project": "audio-ssl", "mode": "offline"}]}
```

- `evaluation` turns on validation (`val/loss`, and `val/accuracy` for `sft`). The data
  source needs a validation split. Give `every_n_steps` or `every_n_epochs`, not both.
- `checkpoint.save_every_n_epochs` is **1 by default**, also when you set
  `save_every_n_steps`. `keep_last_n` limits the numbered copies of each kind.
- `save_best` writes `best.pt` when `monitor` improves (`mode` `min` or `max`). A `val/...`
  monitor needs `evaluation`.
- `loader.num_workers` defaults to 0.
- `loggers` can send metrics to Weights & Biases. Local files are written either way.
- `require_clean_git` refuses to train from a source tree with uncommitted changes.
  `provenance_mismatch: "raise"` refuses to resume on different software or hardware.
- The runner owns all paths: do not set `run_dir` or `checkpoint.save_dir`.

## Data

The built-in source, `synthetic`, makes tones in memory, for trying things out:

| Field | Default | Meaning |
|---|---|---|
| `num_examples`, `num_val_examples` | 64, 0 | Training and validation clips |
| `length` | 4800 | Samples per clip, at 16 kHz |
| `num_classes` | 0 | Above 0, clips have labels and each class has its own pitch |
| `seed` | 0 | Noise seed |

To train on your own audio today, write a data source
([extend.md](extend.md#your-own-data-source)).

## Augmentation

`train.trainer.augmentor` changes the waveforms during training. The built-in augmentation is
`loudness` (random gain). Only `sft`, `contrastive`, `byol` and `dino` accept an augmentor;
with another objective the run fails, so leave it out.

<!-- file: byol.py -->
```python
import json

config = json.load(open("mae.json"))
config["name"] = "tiny-byol"
head = {"depth": 2, "hidden_dim": 64, "output_dim": 32, "activation": "gelu",
        "final_l2_normalize": False}
config["train"]["objective"] = {"type": "byol", "projector": head, "predictor": head}
config["train"]["trainer"]["augmentor"] = {"augmentations": [
    {"type": "loudness", "p": 0.5, "min_gain_db": -6.0, "max_gain_db": 6.0}]}
json.dump(config, open("byol.json", "w"), indent=2)
```

<!-- run -->
```bash
python byol.py
realssl check byol.json --cpu
```

<!-- output -->
```text
tiny-byol: ok  params=...
```

## Supervised fine-tuning

The `sft` objective trains on labeled batches. This takes the `tiny-mae` model trained above,
adds a classifier and fine-tunes both.

<!-- file: sft.json -->
```json
{
  "name": "tiny-sft",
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
    "objective": {"type": "sft", "num_classes": 2, "head": {"depth": 1, "hidden_dim": 32},
                  "freeze_backbone": false, "backbone_lr_scale": 0.1},
    "trainer": {
      "optimizer": {"type": "adamw", "lr": 0.01},
      "scheduler": {"type": "constant"},
      "batch": {"per_device_batch_size": 8},
      "loop": {"max_steps": 20},
      "augmentor": {"augmentations": [
        {"type": "loudness", "p": 0.5, "min_gain_db": -6.0, "max_gain_db": 6.0}]}
    }
  },
  "data": {"type": "synthetic", "num_examples": 32, "num_val_examples": 16, "length": 16000,
           "num_classes": 2},
  "init_from": {"checkpoint": "runs/tiny-mae/checkpoints/last.pt"},
  "run": {
    "evaluation": {"every_n_steps": 4},
    "checkpoint": {"save_best": true, "monitor": "val/accuracy", "mode": "max"}
  }
}
```

<!-- run -->
```bash
realssl run sft.json --cpu --out runs
grep -o '"val/accuracy": [0-9.]*' runs/tiny-sft/metrics.jsonl | tail -1
```

<!-- output -->
```text
tiny-sft: completed
"val/accuracy": ...
```

`freeze_backbone: true` trains only the classifier. `backbone_lr_scale` gives the model a
smaller learning rate than the classifier.

## Common errors

<!-- file: typo.py -->
```python
import json

config = json.load(open("mae.json"))
config["train"]["trainer"]["loop"] = {"max_step": 8}
json.dump(config, open("typo.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python typo.py
realssl check typo.json --smoke none --cpu
```

<!-- output -->
```text
typo.json...max_step...did you mean 'max_steps'?
```

| Message | Fix |
|---|---|
| `...scheduler.type='cosine' does not match...` | Use one of the `type` values in the tables above |
| `...missing 1 required keyword-only argument: 'num_heads'` | Add the field to that section |
| `... requires at least one of max_epochs or max_steps` | Set one in `loop` |
| `RunConfig.evaluation is required when CheckpointConfig.save_best=True...` | Add `run.evaluation`, or monitor a `train/...` metric |
| `RunConfig.evaluation is set but DataModule.make_val_loader returned None` | Give the data source a validation split |
| `SFTObjective.forward requires batch.labels` | The data source must give labels (`synthetic`: `num_classes` above 0) |
| `No module named 'sklearn'` | `hubert` needs `uv pip install scikit-learn` |
| `HuBERT teacher and student frame rates disagree` | Use the wav2vec2 front end for `hubert` |
| `non-finite grad_norm` with `float16` | `"nonfinite_policy": "skip"`, or use `bfloat16` |
| `... does not use an augmentor` | Remove `augmentor` for this objective |
| `... requires a non-None augmentor` | Add `trainer.augmentor` for `byol`, `dino` or `contrastive` |
| Run hangs at step 0 | Fewer training clips than the batch size with `drop_last` true |
