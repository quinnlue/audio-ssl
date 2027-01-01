# The model

`train.model` in a run config describes the network. A waveform goes through four parts:

```text
waveform -> processor -> tokenizer -> embedding -> encoder -> one vector per token
```

What the model is trained to do is a separate section, the objective
([trainer.md](trainer.md)).

## Example

A tiny model, trained with the `jepa` objective on generated tones, then loaded in Python.

<!-- file: model.json -->
```json
{
  "name": "tiny-model",
  "train": {
    "model": {
      "d_model": 32,
      "processor": {"type": "melspec", "n_mels": 16, "n_fft": 512, "win_length": 400,
                    "hop_length": 160, "log_mel": true},
      "tokenizer": {"type": "patchify", "patch_shape": [4, 4], "padding_strategy": "truncate"},
      "embedding": {"type": "linear",
                    "positional_encoding": {"type": "learnable_2d", "max_t": 64, "max_f": 4}},
      "encoder": {"type": "transformer", "num_layers": 2, "final_norm": true,
                  "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}},
      "runtime": {"seed": 0, "dtype": "float32"}
    },
    "objective": {"type": "jepa", "loss_style": "mse", "mask_token_init_scale": 0.02,
                  "predictor_config": {"d_ff": 64}},
    "trainer": {
      "optimizer": {"type": "adamw", "lr": 0.001},
      "scheduler": {"type": "constant"},
      "batch": {"per_device_batch_size": 4},
      "loop": {"max_steps": 8}
    }
  },
  "data": {"type": "synthetic", "num_examples": 16, "length": 16000}
}
```

<!-- file: embed.py -->
```python
import json

import torch
from audiossl.config import load_config
from audiossl.modelling.model import AudioModel
from safetensors.torch import load_file

run = "runs/tiny-model"
config = load_config(json.load(open(f"{run}/config.json"))["train"])
model = AudioModel(config.model)
model.load_state_dict(load_file(f"{run}/checkpoints/model.safetensors"))
model.eval()

waveforms = torch.zeros(2, 16000)  # (clips, samples) at 16 kHz
with torch.no_grad():
    output = model(waveforms)
print("tokens", tuple(output.z.shape))             # (clips, tokens, d_model)
print("per clip", tuple(model.get_cls(output).shape))  # (clips, d_model)
```

## AudioBatch

Data loaders yield `AudioBatch`es (`from audiossl.config.batch_dataclasses import AudioBatch`),
and the model takes them.

| Field | Meaning |
|---|---|
| `x` | float32 waveforms `(clips, samples)`, zero-padded to the longest clip in the batch |
| `mask` | bool, same shape: True where there is audio |
| `labels` | int64 `(clips,)`, or None |
| `keys` | A tuple of clip names, or None (`synthetic` has none) |

`batch.to(device)` returns a copy with its tensors moved. `model(batch)` returns `output.z`
`(clips, tokens, d_model)` and `output.mask` `(clips, tokens)`. A bare tensor, as above, works
only under `torch.no_grad()`.

## One vector per clip

`model.get_cls(output)` returns `(clips, d_model)`. There is usually no CLS token: it averages
the tokens that hold audio, so padding is left out. With `patchify`, a patch counts only if all
of it is audio. Only `alt_transformer` defaults to `"pooling": "cls"`, which returns the CLS
token and needs the `eat` embedding; set `"masked_mean"` to average instead.

## Check it

<!-- run -->
```bash
realssl check model.json --cpu
realssl run model.json --cpu --out runs
python embed.py
```

## What success looks like

<!-- output -->
```text
tiny-model: ok  params=...
tiny-model: completed
tokens (2, 100, 32)
per clip (2, 32)
```

`output.mask` marks real tokens with `True`; padding is `False`.

## The parts

Each part picks an implementation with `type`. "Required" lists the fields with no default;
every field is in [the reference](../reference/README.md).

| Part | `type` | Required | Notes |
|---|---|---|---|
| processor | `melspec` | `n_mels` | Spectrogram. Set `sr`, `n_fft`, `win_length`, `hop_length`; `log_mel` is off by default |
| | `kaldi_fbank` | | Kaldi-style filterbank, `num_mel_bins` 128, `target_length` 1024 frames |
| | `wav2vec2_feature_extractor` | | The wav2vec2 convolution stack |
| | `conv` | `in_channels`, `out_channels`, `kernel_sizes`, `strides` | Plain convolutions on the waveform |
| tokenizer | `patchify` | `patch_shape` `[time, bins]`, `padding_strategy` (`pad` or `truncate`) | Cuts the spectrogram into patches |
| | `none` | `_output_dim` | One token per processor frame. `_output_dim` must equal the processor's output size |
| embedding | `linear`, `conv` | `positional_encoding` | Projects tokens to `d_model` |
| | `eat` | `positional_encoding` (`sinusoidal_2d`) | Adds a CLS token |
| encoder | `transformer`, `alt_transformer` | `mha.num_heads`, `mlp.d_ff` | |
| | `conformer` | `mha`, `mlp`, `conv.kernel_size` | |
| | `branchformer` | `mha`, `cgmlp.linear_units`, `cgmlp.conv_kernel_size`, `merge.method` (`concat`, `learned_ave`, `fixed_ave`) | |
| | `ebranchformer` | `mha`, `cgmlp.linear_units`, `cgmlp.conv_kernel_size`, `merge` (may be `{}`) | |

`num_layers` defaults to **1** and `final_norm` to false. `d_model` must divide by
`num_heads`. `alt_transformer` defaults to `"pooling": "cls"`, which needs the `eat`
embedding; with another embedding set `"pooling": "masked_mean"`.

Positional encodings:

| `type` | Required |
|---|---|
| `learnable_2d` | `max_t`, `max_f` (largest patch grid: time, bins) |
| `sinusoidal_2d` | `max_time_patches`, `max_freq_patches` |
| `learnable`, `sinusoidal`, `none` | |
| `conv1d` | `kernel_size` |

`max_t` must cover your longest clip, or the run fails with `time patch count 250 exceeds
configured max_t 64` (here 250 is what you need). For `melspec` and `patchify` without overlap:

<!-- file: max_t.py -->
```python
import math

crop_seconds, sample_rate = 10.0, 16000  # from `data`
hop_length, patch_time = 160, 16  # processor.hop_length, tokenizer.patch_shape[0]

frames = round(crop_seconds * sample_rate) // hop_length + 1
print(math.ceil(frames / patch_time))  # set max_t to at least this
```

<!-- run -->
```bash
python max_t.py
```

<!-- output -->
```text
63
```

`max_f` is `n_mels / patch_shape[1]`, and `max_time_patches` of `sinusoidal_2d` works like
`max_t`. `transformer`, `conformer`,
`branchformer` and `ebranchformer` also take `"positional_encoding": {"type": "rope"}` inside
`encoder`.

`runtime` has `seed` (default 0), `dtype` (`float32`, `bfloat16`, `float16`),
`deterministic` and `allow_tf32`. `runtime.device` is ignored by `realssl`: the command line
picks the device.

`melspec` also has `batch_norm` (normalize each bin with running statistics). The statistics
move slowly (`batch_norm_momentum` 0.01), so after a very short run, evaluation features are
barely normalized and validation loss can be far from training loss.

With `log_mel` enabled, `log_mel_top_db` sets how far below each clip's peak the
log-mel values can go. Use `null` to disable this floor. The floor also applies
to MAE reconstruction targets. Waveform padding is zero-filled before the
spectrogram, and a change in padded length can still change the windows at a
clip's edge.

## Other encoders

Each of these replaces `train.model.encoder`:

<!-- fragment: model.json at train.model.encoder -->
```json
{"type": "conformer", "num_layers": 2, "mha": {"num_heads": 4}, "mlp": {"d_ff": 64},
 "conv": {"kernel_size": 3}}
{"type": "branchformer", "num_layers": 2, "mha": {"num_heads": 4},
 "cgmlp": {"linear_units": 64, "conv_kernel_size": 3}, "merge": {"method": "concat"}}
{"type": "ebranchformer", "num_layers": 2, "mha": {"num_heads": 4},
 "cgmlp": {"linear_units": 64, "conv_kernel_size": 3}, "merge": {"conv_kernel_size": 3}}
{"type": "alt_transformer", "num_layers": 2, "mha": {"num_heads": 4}, "mlp": {"d_ff": 64},
 "pooling": "masked_mean", "final_norm": true}
{"type": "transformer", "num_layers": 2, "final_norm": true, "mha": {"num_heads": 4},
 "mlp": {"d_ff": 64}, "positional_encoding": {"type": "rope"}}
```

## Other front ends

Each of these replaces the whole `train.model`: convolutions on the raw waveform, and an
EAT-style filterbank with a CLS token.

<!-- fragment: model.json at train.model -->
```json
{"d_model": 32,
 "processor": {"type": "conv", "in_channels": 1, "out_channels": 32,
               "kernel_sizes": [10, 8], "strides": [5, 4]},
 "tokenizer": {"type": "none", "_output_dim": 32},
 "embedding": {"type": "linear", "positional_encoding": {"type": "sinusoidal", "max_len": 2048}},
 "encoder": {"type": "transformer", "num_layers": 2, "final_norm": true,
             "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}}}
{"d_model": 32,
 "processor": {"type": "kaldi_fbank", "num_mel_bins": 32, "target_length": 112},
 "tokenizer": {"type": "patchify", "patch_shape": [16, 16], "padding_strategy": "truncate"},
 "embedding": {"type": "eat",
               "positional_encoding": {"type": "sinusoidal_2d", "max_time_patches": 7,
                                       "max_freq_patches": 2}},
 "encoder": {"type": "alt_transformer", "num_layers": 2, "final_norm": true,
             "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}}}
```

## Which objectives fit which model

| Objective | Needs |
|---|---|
| `mae` | `melspec` and `patchify`. Not `conformer`, `branchformer`, `ebranchformer` |
| `ufo` | `patchify` and `eat` embedding. Not `conformer`, `branchformer`, `ebranchformer` |
| `wav2vec2` | No embedding `subsampling` |
| `hubert` | A front end with the teacher's 20 ms frames: `wav2vec2_feature_extractor` with its default kernels and strides ([example](trainer.md#objective)). No embedding `subsampling` |
| `jepa`, `contrastive`, `byol`, `dino`, `sft` | Any model |

`ufo` with the model it needs, as a replacement for the whole `train` section:

<!-- fragment: model.json at train -->
```json
{"model": {
   "d_model": 32,
   "processor": {"type": "kaldi_fbank", "num_mel_bins": 32, "target_length": 112},
   "tokenizer": {"type": "patchify", "patch_shape": [16, 16], "padding_strategy": "truncate"},
   "embedding": {"type": "eat",
                 "positional_encoding": {"type": "sinusoidal_2d", "max_time_patches": 7,
                                         "max_freq_patches": 2}},
   "encoder": {"type": "alt_transformer", "num_layers": 2, "final_norm": true,
               "mha": {"num_heads": 4}, "mlp": {"d_ff": 64}}},
 "objective": {"type": "ufo", "decoder": {"num_layers": 1},
               "masking": {"mask_ratio": 0.5, "block_size": [1, 1], "num_masks": 1}},
 "trainer": {"optimizer": {"type": "adamw", "lr": 0.001}, "scheduler": {"type": "constant"},
             "batch": {"per_device_batch_size": 4}, "loop": {"max_steps": 8}}}
```

## Start from weights you already have

`init_from` in the run config, one of:

| Value | Loads |
|---|---|
| `{"checkpoint": "runs/tiny-model/checkpoints/last.pt"}` | The model from a run's `.pt` checkpoint (not `model.safetensors`) |
| `{"pretrained": "dasheng-base"}` | A published checkpoint, downloaded on first use |

Either way only the model is loaded, not the objective or the optimizer, and your
`train.model` must match the source exactly.

<!-- file: from_checkpoint.py -->
```python
import json

config = json.load(open("model.json"))
config["name"] = "continued"
config["init_from"] = {"checkpoint": "runs/tiny-model/checkpoints/last.pt"}
json.dump(config, open("continued.json", "w"), indent=2)
```

<!-- run -->
```bash
python from_checkpoint.py
realssl run continued.json --cpu --out runs
```

<!-- output -->
```text
continued: completed
```

A relative checkpoint path is read from the config file's folder.

### Presets and pretrained weights

Four architectures are built in, each with pretrained weights under the same name:
`dasheng-base`, `eat-base`, `hubert-base-ls960`, `wav2vec2-base`. Do not type a preset's model
section by hand. Print it:

<!-- run -->
```bash
realssl schema --preset dasheng-base > preset-model.json
```

or build a config around it. This script writes a fine-tuning config:

<!-- file: finetune.py -->
```python
import json
from dataclasses import asdict

from audiossl.presets import get_config

config = {
    "name": "finetune-dasheng",
    "train": {
        "model": asdict(get_config("dasheng-base")),
        "objective": {"type": "sft", "num_classes": 2,
                      "head": {"depth": 1, "hidden_dim": 256},
                      "freeze_backbone": True},
        "trainer": {
            "optimizer": {"type": "adamw", "lr": 0.001},
            "scheduler": {"type": "constant"},
            "batch": {"per_device_batch_size": 4},
            "loop": {"max_steps": 8},
        },
    },
    "data": {"type": "synthetic", "num_examples": 16, "length": 16000, "num_classes": 2},
    "init_from": {"pretrained": "dasheng-base"},
}
json.dump(config, open("finetune.json", "w"), indent=2)
```

<!-- run -->
```bash
python finetune.py
realssl check finetune.json --smoke none --cpu
```

<!-- output -->
```text
finetune-dasheng: ok
```

`--smoke none` only validates (it still needs `--cpu` on a machine without a GPU). The full check and the run download the weights
(`dasheng-base` is cached in `~/.cache/audiossl/pretrained`, or `$AUDIOSSL_CACHE/pretrained`;
the others use the Hugging Face cache) and want a GPU:

<!-- not-run: downloads pretrained weights -->
```bash
realssl check finetune.json
realssl run finetune.json --out runs
```

## Common errors

<!-- file: wrong.py -->
```python
import json

config = json.load(open("model.json"))
config["name"] = "wrong"
config["train"]["objective"] = {"type": "mae", "decoder_d_model": 32,
                                "decoder": config["train"]["model"]["encoder"],
                                "decoder_positional_encoding":
                                    {"type": "learnable_2d", "max_t": 64, "max_f": 4}}
config["train"]["model"]["encoder"] = {"type": "conformer", "mha": {"num_heads": 4},
                                       "mlp": {"d_ff": 64}, "conv": {"kernel_size": 3}}
json.dump(config, open("wrong.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python wrong.py
realssl check wrong.json --smoke none
```

<!-- output -->
```text
incompatible with model capabilities
```

| Message | Fix |
|---|---|
| `... is incompatible with model capabilities ...` / `requires model capabilities ...` | Use an encoder, embedding or processor the objective allows (table above) |
| `checkpoint missing model_state: ...safetensors` | `init_from.checkpoint` points at `model.safetensors`. Point it at `<run folder>/checkpoints/last.pt` (or `best.pt`). `check --smoke none` does not catch this |
| Missing or unexpected keys, or size mismatch, when loading | `train.model` differs from the source of the weights |
| `AudioModel.pipeline expected AudioBatch while gradients are enabled` | Call a plain tensor model under `torch.no_grad()` |
