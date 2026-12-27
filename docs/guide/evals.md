# Evals

An eval scores a trained model and returns named numbers. List evals in a run config and
they run after training (and during it, if you ask). `realssl eval` scores finished runs
later. One eval class covers both.

## Example

A tiny run with the built-in `linear_probe`: it fits a linear classifier on the frozen
model's embeddings and reports validation accuracy. It needs data with labels and a
validation split.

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
      "optimizer": {"type": "adamw", "lr": 0.001},
      "scheduler": {"type": "constant"},
      "batch": {"per_device_batch_size": 4},
      "loop": {"max_steps": 8}
    }
  },
  "data": {"type": "synthetic", "num_examples": 16, "num_val_examples": 8, "length": 16000,
           "num_classes": 2},
  "evals": [{"type": "linear_probe", "name": "probe"}]
}
```

## Check it

`realssl check` also runs each eval, with `ctx.embed` limited to 2 batches and `ctx.smoke`
set, so a broken eval fails before the real training.

<!-- run -->
```bash
realssl check mae.json --cpu
realssl run mae.json --cpu --out runs
cat runs/tiny-mae/evals/probe.json
```

## What success looks like

<!-- output -->
```text
tiny-mae: completed
"accuracy": ...
"name": "probe",
"state": "completed",
```

The numbers are in `evals/<name>.json` and, per eval, under `evals` in `result.json`.

## Score a finished run

Write the eval to its own file: the same fields as an entry in `evals`, plus `plugins` if it
needs any. `type` is required, `name` defaults to the type.

<!-- file: probe_cls.json -->
```json
{"type": "linear_probe", "name": "probe_pooled", "pooling": "mean", "l2": 0.1,
 "data": {"type": "synthetic", "num_examples": 32, "num_val_examples": 16, "length": 16000,
          "num_classes": 2}}
```

<!-- run -->
```bash
realssl eval runs/tiny-mae --eval probe_cls.json --cpu --json
grep -c probe_pooled runs/tiny-mae/result.json
```

<!-- output -->
```text
{"exit_code": 0, "ok": true, "runs": [{"exit_code": 0, "run_dir": "...", "state": "completed"}]}
```

`--eval` can be given several times and several run folders can be listed. `--checkpoint
best` scores `best.pt` instead of `last.pt`. Exit code 0 means every eval completed, 3 that
one failed or a run has no such checkpoint, 2 that the input is wrong. Without `--json` it
prints only which folders it scores, so read the result files.

A failed eval changes the run's state to `evals_failed`, also when you added it later.

## The eval entry

| Field | Default | Meaning |
|---|---|---|
| `type` | required | Which eval |
| `name` | the type | Result file name; unique within the run |
| `every_n_steps` | null | Also run during training, every N optimizer steps |
| `weights` | `student` | `teacher` scores the moving-average teacher (`jepa`, `byol`, `dino`, `ufo` with `teacher_mode: "ema"`, the default) |
| other | | The eval's own fields |

`linear_probe` fields:

| Field | Default | Meaning |
|---|---|---|
| `data` | the run's `data` | A data source with labels and a validation split |
| `pooling` | `mean` | How to get one vector per clip: `mean`, `cls` (needs a CLS token), `model` (what the encoder config says) |
| `l2` | 1.0 | Ridge penalty |
| `batch_size` | 8 | Batch size for embedding |

## Write your own

An eval is a class with annotated fields (read from the JSON) and a `run(model, ctx)` method
that returns a dict of finite numbers. This one trains a small classifier on the embeddings
of the checkpoint it is given:

<!-- file: mlp_probe.py -->
```python
import torch
from torch import nn

from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig
from audiotrainer.evals import Eval, EvalContext, register_eval
from audiotrainer.plugins import DATA_SOURCES


@register_eval("mlp_probe")
class MLPProbe(Eval):
    """Train a small classifier on the checkpoint's embeddings."""

    data: dict  # a data source entry with labels and a validation split
    steps: int = 100
    lr: float = 0.01

    def validate(self):
        if self.steps < 1:
            raise ValueError(f"mlp_probe.steps must be >= 1, got {self.steps}")

    def run(self, model, ctx: EvalContext):
        fields = dict(self.data)
        source = DATA_SOURCES[fields.pop("type")](**fields)
        batch = BatchConfig(per_device_batch_size=8, shuffle=False, drop_last=False)
        seeded = torch.Generator().manual_seed(ctx.seed)
        train = source.make_train_loader(batch, LoaderConfig(), generator=seeded)
        val = source.make_val_loader(batch, LoaderConfig(), generator=seeded)

        train_x, train_y = ctx.embed(model, train)  # embeddings and labels, on the CPU
        val_x, val_y = ctx.embed(model, val)
        mean, std = train_x.mean(0), train_x.std(0).clamp_min(1e-6)
        train_x, val_x = (train_x - mean) / std, (val_x - mean) / std

        classes = int(train_y.max()) + 1
        head = nn.Sequential(nn.Linear(train_x.shape[1], 32), nn.GELU(), nn.Linear(32, classes))
        optimizer = torch.optim.AdamW(head.parameters(), lr=self.lr)
        for _ in range(1 if ctx.smoke else self.steps):  # ctx.smoke: realssl check
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(train_x), train_y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            predictions = head(val_x).argmax(1)
        (ctx.out_dir / "predictions.txt").write_text("\n".join(map(str, predictions.tolist())))
        return {"accuracy": (predictions == val_y).float().mean(), "train_loss": loss}
```

Name the file in `plugins`. This config also runs it during training and keeps the
checkpoint with the best accuracy:

<!-- file: with_plugin.py -->
```python
import json

config = json.load(open("mae.json"))
config["name"] = "with-plugin"
config["plugins"] = ["mlp_probe.py"]
config["evals"] = [{"type": "mlp_probe", "name": "mlp", "every_n_steps": 4,
                    "data": config["data"]}]
config["run"] = {
    "evaluation": {"every_n_steps": 4},
    "checkpoint": {"save_best": True, "monitor": "val/mlp/accuracy", "mode": "max"},
}
json.dump(config, open("with-plugin.json", "w"), indent=2)
```

<!-- run -->
```bash
python with_plugin.py
realssl run with-plugin.json --cpu --out runs
cat runs/with-plugin/evals/mlp.steps.jsonl
ls runs/with-plugin/evals/mlp runs/with-plugin/checkpoints
```

<!-- output -->
```text
with-plugin: completed
"optimizer_step": 4, "state": "completed"}
"optimizer_step": 8, "state": "completed"}
best.pt
predictions.txt
```

### What the eval gets

`model` is the run's model with the chosen weights loaded. It is a copy: train it or change
it as you like. It is in training mode, so call `model.eval()` before using it directly
(`ctx.embed` does that itself).

| `ctx` | Meaning |
|---|---|
| `device` | Where to put tensors |
| `seed` | Seed for this eval. Random state is seeded with it and restored afterwards |
| `out_dir` | `evals/<name>/`, for files you want to keep |
| `run_dir`, `optimizer_step` | The run folder and the step being scored |
| `smoke` | True under `realssl check`; keep the work small |
| `embed(model, loader, pooling="mean", max_batches=None)` | `(embeddings, labels)` on the CPU. `labels` is None without labels |
| `load_objective()` | The trained objective, with its heads, for example to compute its loss |

Returned metric names may use letters, digits, `_ . @ -`. A value must be a finite number or
a one-element tensor. Field names `type`, `name`, `every_n_steps` and `weights` are taken.

### Using the objective

<!-- file: clip_loss.py -->
```python
import torch

from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig
from audiotrainer.evals import Eval, register_eval
from audiotrainer.plugins import DATA_SOURCES


@register_eval("clip_loss")
class ClipLoss(Eval):
    """The training objective's loss on a few synthetic clips."""

    def run(self, model, ctx):
        source = DATA_SOURCES["synthetic"](num_examples=8, length=16000, seed=123)
        batch = BatchConfig(per_device_batch_size=4, shuffle=False)
        loader = source.make_train_loader(
            batch, LoaderConfig(), generator=torch.Generator().manual_seed(ctx.seed)
        )
        objective = ctx.load_objective().eval()
        with torch.no_grad():
            losses = [objective(clips.to(ctx.device)).loss for clips in loader]
        return {"loss": torch.stack(losses).mean()}
```

<!-- file: clip_loss.json -->
```json
{"type": "clip_loss", "plugins": ["clip_loss.py"]}
```

<!-- run -->
```bash
realssl eval runs/tiny-mae --eval clip_loss.json --cpu
grep -A2 '"metrics"' runs/tiny-mae/evals/clip_loss.json
```

<!-- output -->
```text
"loss": ...
```

## When evals run, and when they are reused

- After training, every eval in the config scores `last.pt`, in its own stage. The state is
  `evaluating`, then `completed` or `evals_failed`. Training is not repeated on a rerun.
- With `every_n_steps`, the eval also runs **inside the training process** every N steps and
  once when training ends. Those values go to `evals/<name>.steps.jsonl` and to
  `metrics.jsonl` as `val/<name>/<metric>`. A failure there is recorded and training goes on.
  Keep such evals light: training waits for them.
- To monitor `val/<name>/<metric>` with `save_best`, `run.evaluation` must be set too, so the
  data needs a validation split.
- A completed result is reused, not recomputed, when the eval's fields, its source file, the
  weights and the checkpoint are all unchanged. A replaced result moves to `evals/history/`.
  Changing a file the eval **reads** is not noticed: give the eval a new `name`.
- Adding an eval to a finished run's config and rerunning `realssl run` runs only that eval.

## Common errors

<!-- file: nolabels.json -->
```json
{"type": "linear_probe", "name": "nolabels",
 "data": {"type": "synthetic", "num_examples": 16, "num_val_examples": 8, "length": 16000}}
```

<!-- run: exit=3 -->
```bash
code=0
realssl eval runs/tiny-mae --eval nolabels.json --cpu || code=$?
grep message runs/tiny-mae/evals/nolabels.json
realssl status runs
exit $code
```

<!-- output -->
```text
"message": "linear_probe data source must provide labels",
tiny-mae: evals_failed
```

| Message | Fix |
|---|---|
| `linear_probe needs a validation split...` | `num_val_examples` above 0, or a source with validation data |
| `linear_probe data source must provide labels` | Use labeled data, in the eval's `data` if the run's has none |
| `...type='x' is not registered; available: ...` | Spell the type, and list its file in `plugins` |
| `...type='x' requires '/path/file.py' in plugins` | Every config that uses a plugin must list it itself |
| `this objective has no teacher` | Use `weights: "student"` |
| `run is still training` | Wait for the run to finish |
| `no usable best checkpoint` | The run did not set `save_best`; use `--checkpoint last` |
| `evals_failed` after `run` | Read `evals/<name>.json`, fix, then `realssl run ... --retry-failed` |
| A relative path in `data` is not found | It is read from the folder you run `realssl` in |
