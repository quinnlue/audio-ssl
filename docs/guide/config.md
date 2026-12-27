# Write and inspect a run config

Start with [the synthetic MAE example](../../examples/synthetic_mae.json). It trains for four steps on generated audio. Copy it, change `name`, then set the learning rate in `train.trainer.optimizer.lr`.

```bash
cp examples/synthetic_mae.json my-mae.json
realssl show my-mae.json > my-mae.resolved.json
realssl check my-mae.resolved.json --cpu --steps 3
```

`show` writes a complete JSON config to stdout with defaults filled in. It imports the config's plugins and expands plugin file paths so the output can be saved in another directory. The source and resolved configs have the same run identity. A successful `check` exits with code 0 and prints a line with the run name and `ok`.

A run folder's `config.json` similarly records the resolved `run` settings. The runner assigns `run.run_dir` and `run.checkpoint.save_dir`. You can pass the recorded file to `show` to get a config you can use again.

## Look up fields and defaults

```bash
realssl schema
realssl schema objective
realssl schema objective mae
realssl schema data synthetic --json
realssl schema eval --plugin ./my_eval.py
realssl schema --preset dasheng-base
```

The first command lists categories. Add a category to list its types and a type to see its fields, defaults, and required inputs. `--plugin` accepts a Python file relative to the working directory or an importable module. Repeat it for multiple plugins. Use `--json` for machine-readable output. In Python, call `audiotrainer.runs.config_tools.config_schema(category, type_name)` with the same selectors. Omit either selector to get the corresponding list.

`schema --preset` prints the model object to paste into `train.model`. To initialize from the matching weights, set `init_from.pretrained` to the preset name, as in [the Dasheng fine-tune example](../../examples/finetune_dasheng.json).

The [HuBERT](../../examples/synthetic_hubert.json) and [Dasheng fine-tune](../../examples/finetune_dasheng.json) examples require downloads to train. The following command checks every shipped config without loading weights or training.

```bash
realssl check examples --cpu --smoke none
```

## Read validation errors

Each error starts with the config filename. Follow the dotted path to the field. Brackets identify an index in an array, such as `evals[0].type`. Repair all the reported missing fields, then rerun `check`.

| Error | Fix |
| --- | --- |
| `train.model.processor.type='nope' must be one of …` | Pick a listed type and use `realssl schema processor TYPE` for its fields. For a custom type, check that its file or module is in `plugins`. |
| `train.model.encoder.mha.num_heads is required, got <missing>; expected int` | Add `num_heads` under `mha`. It must divide `train.model.d_model`. |
| `train.model`, `train.objective`, and `train.trainer` are all missing | Fill the three sections from one of the working examples. |
