# Write and inspect a run config

A run config is one JSON file. `realssl schema` tells you what may go in it, `realssl check` tells you what is wrong with it, and `realssl show` prints it with every default filled in. The commands run on the CPU without a network.

## Example

A masked autoencoder that trains for four steps on generated audio. Save it as `my-mae.json`, then change `name` and `train.trainer.optimizer.lr`.

<!-- file: my-mae.json -->
```json
{
  "name": "my-mae",
  "train": {
    "model": {
      "d_model": 16,
      "processor": {
        "type": "melspec",
        "n_mels": 8,
        "n_fft": 64,
        "win_length": 64,
        "hop_length": 16,
        "f_max": 8000.0,
        "log_mel": true,
        "batch_norm": true
      },
      "tokenizer": {"type": "patchify", "patch_shape": [2, 4], "padding_strategy": "truncate"},
      "embedding": {
        "type": "linear",
        "positional_encoding": {"type": "learnable_2d", "max_t": 128, "max_f": 2}
      },
      "encoder": {
        "type": "transformer",
        "mha": {"num_heads": 2},
        "mlp": {"d_ff": 32},
        "num_layers": 2,
        "final_norm": true
      }
    },
    "objective": {
      "type": "mae",
      "decoder_d_model": 16,
      "decoder": {"type": "transformer", "mha": {"num_heads": 2}, "mlp": {"d_ff": 32}, "final_norm": true},
      "decoder_positional_encoding": {"type": "learnable_2d", "max_t": 128, "max_f": 2},
      "masking": {"mask_ratio": 0.5}
    },
    "trainer": {
      "optimizer": {"type": "adamw", "lr": 0.001},
      "scheduler": {"type": "constant"},
      "batch": {"per_device_batch_size": 2},
      "loop": {"max_steps": 4}
    }
  },
  "data": {"type": "synthetic", "num_examples": 16, "length": 896, "seed": 1}
}
```

Look up what else may go in it:

<!-- run -->
```bash
realssl schema
realssl schema objective
realssl schema objective mae
realssl schema data synthetic --json
realssl schema run run
realssl schema --preset dasheng-base
```

`schema` alone lists the categories. Add a category to list its types, and a type to see each field with its type, default and whether it is required. `--json` prints the same for programs. From Python, call `audiotrainer.runs.config_tools.config_schema(category, type_name)`.

To include the types of your own plugin, pass `--plugin` with a Python file or an importable module. Repeat it for more than one:

<!-- not-run: needs your own plugin file -->
```bash
realssl schema eval --plugin ./my_eval.py
```

`schema --preset` prints a model object to paste into `train.model`. To start from the matching weights as well, set `init_from.pretrained` to the preset name, as in [the Dasheng fine-tune example](../../examples/finetune_dasheng.json).

There are short examples for [MAE](../../examples/synthetic_mae.json), [JEPA](../../examples/synthetic_jepa.json), [UFO](../../examples/synthetic_ufo.json), [wav2vec2](../../examples/synthetic_wav2vec2.json), [HuBERT](../../examples/synthetic_hubert.json), [supervised fine-tuning](../../examples/synthetic_sft.json) and [a Dasheng fine-tune](../../examples/finetune_dasheng.json). HuBERT and the Dasheng fine-tune download weights before they train.

## Check it

<!-- run -->
```bash
realssl show my-mae.json > my-mae.resolved.json
realssl check my-mae.resolved.json --cpu --steps 3
```

`show` writes the complete config to stdout. It imports the config's plugins and writes plugin file paths in full, so you can save the output in another folder. A relative `init_from.checkpoint` stays as written. For paths resolved relative to the config, `init_from.resolved_checkpoint` records the absolute path, and `init_from.resolved_checkpoint_from` records the original spelling. The original and the printed config have the same run identity.

If you edit `init_from.checkpoint`, delete `init_from.resolved_checkpoint` so the new path is resolved from the current config. Older files without `resolved_checkpoint_from` still use the path suffix check and can silently keep the old path after an edit that leaves the suffix unchanged.

A run folder's `config.json` holds the same resolved settings. The runner sets `run.run_dir` and `run.checkpoint.save_dir`, so leave them out of your configs.

To validate without building a model or loading weights, add `--smoke none`. `check` also takes a folder of configs.

## What success looks like

`check` exits with code 0 and prints one line for each run:

<!-- output -->
```text
my-mae: ok...params=...
```

## Common errors

Each error starts with the config file's name, then the path of the field and the value you wrote. Brackets are a position in a list, as in `evals[0].type`. All missing and unknown fields are reported together, so fix them all and run `check` again.

This breaks the config in a way that involves two fields:

<!-- run: exit=2 -->
```bash
sed 's/"num_heads": 2}, "mlp"/"num_heads": 3}, "mlp"/' my-mae.json > bad.json
realssl check bad.json --smoke none
```

<!-- output -->
```text
...train.objective.decoder_d_model=16, train.objective.decoder.mha.num_heads=3: ...must be divisible by...
```

| Error | Fix |
| --- | --- |
| `train.model.processor.type='nope' must be one of ['conv', 'kaldi_fbank', 'melspec', ...]` | Use a listed type. `realssl schema processor TYPE` shows its fields. For your own type, add its file or module to `plugins`. |
| `train.model.encoder.mha.num_heads is required, got <missing>; expected int` | Add `num_heads` under `mha`. |
| `train.model is required, got <missing>; expected AudioModelConfig` | `train` needs `model`, `objective` and `trainer`. Start from one of the examples. |
| `unknown field evals[0].weigths='student'; allowed fields: [...]; did you mean 'weights'?` | Fix the spelling. |
| `init_from.resolved_checkpoint=... does not match init_from.checkpoint=...` | Delete `init_from.resolved_checkpoint` after you edit `init_from.checkpoint`. |
