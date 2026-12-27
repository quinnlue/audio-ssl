# Evals

An eval scores a trained model and returns named numbers. List evals in a run config and
they run after training (and during it, if you ask). `realssl eval` scores finished runs
later. One eval class covers both.

Every eval runs in its own process, on a saved checkpoint and one device. It can train on
that checkpoint, crash or run out of memory without touching the run.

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

`realssl check` also runs each eval, with `ctx.embed` limited to 2 batches, `ctx.fit` to 2
steps and `ctx.smoke` set, so a broken eval fails before the real training.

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

| In the run folder | Content |
|---|---|
| `evals/<name>.json` | The last result: metrics, checkpoint, settings, and the error if it failed |
| `evals/<name>.log` | What the eval printed |
| `evals/<name>/step_<N>/` | The eval's files for step N (8 digits), such as `predictions.parquet` |
| `evals/<name>.steps.jsonl` | One line per result, for evals that run during training |
| `result.json` | All final results, under `evals` |

`linear_probe` and `sft` save `predictions.parquet`: one row per validation example, with
`key`, `label` and `prediction` (`sft` adds `score`, the probability of the prediction).
`key` is the example's key, or its position if the data has no keys.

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

## Fine-tune the checkpoint

`sft` trains a classifier on a copy of the checkpoint and reports validation `accuracy` and
`loss`. `trainer` is written like `train.trainer` in a run config.

<!-- file: sft.json -->
```json
{
  "type": "sft",
  "name": "finetune",
  "backbone_lr_scale": 0.1,
  "trainer": {
    "optimizer": {"type": "adamw", "lr": 0.001},
    "scheduler": {"type": "constant"},
    "batch": {"per_device_batch_size": 8},
    "loop": {"max_steps": 10}
  }
}
```

<!-- run -->
```bash
realssl eval runs/tiny-mae --eval sft.json --cpu
grep -A3 '"metrics"' runs/tiny-mae/evals/finetune.json
ls runs/tiny-mae/evals/finetune/step_00000008
```

<!-- output -->
```text
"accuracy": ...
"loss": ...
fit
predictions.parquet
```

`fit/metrics.jsonl` has the fine-tuning's own losses. They are not added to the run's
metrics or to W&B. To fine-tune during training too, put the same entry in the run config's
`evals` with `every_n_steps`:

<!-- fragment: mae.json at evals -->
```json
[{"type": "sft", "name": "finetune", "every_n_steps": 4, "freeze_backbone": true,
  "trainer": {"optimizer": {"type": "adamw", "lr": 0.001}, "scheduler": {"type": "constant"},
              "batch": {"per_device_batch_size": 8}, "loop": {"max_steps": 10}}}]
```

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

`sft` fields:

| Field | Default | Meaning |
|---|---|---|
| `trainer` | required | Optimizer, scheduler, batch, loop, `mixed_precision`, `augmentor` |
| `data` | the run's `data` | A data source with labels and a validation split |
| `freeze_backbone` | false | Train only the classification head and keep the backbone in eval mode |
| `backbone_lr_scale` | 1.0 | Learning rate of the backbone, relative to the head's |
| `label_smoothing` | 0.0 | As in the `sft` objective |
| `head` | one linear layer | `depth`, `hidden_dim` and so on, as in the `sft` objective |
| `num_classes` | from the data | Set it if the data source does not tell |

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
from audiotrainer.evals.data import build_data_source, eval_data_source


@register_eval("mlp_probe")
class MLPProbe(Eval):
    """Train a small classifier on the checkpoint's embeddings."""

    resolve_data = True  # relative paths in `data` start at the config file

    data: dict | None = None  # left out: the run's own data; needs labels and validation
    steps: int = 100
    lr: float = 0.01

    def validate(self):
        if self.steps < 1:
            raise ValueError(f"mlp_probe.steps must be >= 1, got {self.steps}")

    def fingerprint(self):  # changes when the data changes, so old results are not reused
        if self.data is None:
            return ""  # the run's data fingerprint is added for you
        return build_data_source(self.data, "mlp_probe.data").fingerprint()

    def run(self, model, ctx: EvalContext):
        source = eval_data_source(self.data, "mlp_probe.data", ctx)
        batch = BatchConfig(per_device_batch_size=8, shuffle=False, drop_last=False)
        seeded = torch.Generator().manual_seed(ctx.seed)
        train = source.make_train_loader(batch, LoaderConfig(), generator=seeded)
        val = source.make_val_loader(batch, LoaderConfig(), generator=seeded)

        train_x, train_y = ctx.embed(model, train)  # embeddings and labels, on the CPU
        val_x, val_y, keys = ctx.embed(model, val, return_keys=True)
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
        ctx.save_predictions(
            {"key": key, "label": label, "prediction": prediction}
            for key, label, prediction in zip(keys, val_y.tolist(), predictions.tolist())
        )
        return {"accuracy": (predictions == val_y).float().mean(), "train_loss": loss}
```

For an eval that uses the run's own data when `data` is left out, as here: declare
`data: dict | None = None`, set `resolve_data = True` and call `eval_data_source`. The run's
data fingerprint then counts toward the eval's, so changed data reruns it.

To try an eval file quickly, run it on a small finished run, for example
`realssl eval runs/tiny-mae --eval my_eval.json --cpu`. It runs in full (`ctx.smoke` is
False). The traceback of a failure is in `evals/<name>.log`, and the run then shows
`evals_failed`, so do not try it on a run that matters.

Name the file in `plugins`. This config also runs it during training and keeps the
checkpoint with the best accuracy:

<!-- file: with_plugin.py -->
```python
import json

config = json.load(open("mae.json"))
config["name"] = "with-plugin"
config["plugins"] = ["mlp_probe.py"]
config["evals"] = [{"type": "mlp_probe", "name": "mlp", "every_n_steps": 4}]  # no `data`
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
ls runs/with-plugin/checkpoints runs/with-plugin/evals/mlp/step_00000008
```

<!-- output -->
```text
with-plugin: completed
"optimizer_step": 4, ... "state": "completed"}
"optimizer_step": 8, ... "state": "completed"}
best.pt
predictions.parquet
```

### What the eval gets

`model` is the run's model with the chosen weights loaded. It is a copy: train it or change
it as you like. It is in training mode, so call `model.eval()` before using it directly
(`ctx.embed` does that itself).

| `ctx` | Meaning |
|---|---|
| `device` | Where to put tensors |
| `seed` | Seed for this eval, from the run's seed and the eval's name, so the same at every step. Random state is seeded with it and restored afterwards |
| `out_dir` | `evals/<name>/step_<N>/`, for files you want to keep |
| `run_dir`, `optimizer_step` | The run folder and the step being scored |
| `run_spec` | The run's config: `run_spec.train`, `run_spec.data` |
| `smoke` | True under `realssl check`; keep the work small |
| `loader_config()` | The run's `run.loader` settings, to pass to `make_train_loader` |
| `embed(model, loader, pooling="mean", max_batches=None, return_keys=False)` | `(embeddings, labels)` on the CPU. `labels` is None without labels. `return_keys=True` adds a list of keys |
| `fit(model, objective=, trainer=, data=)` | Train `model` in place and get the trained objective; see below |
| `save_predictions(rows)` | Write `predictions.parquet` in `out_dir`. Each row is a dict with string column names and a text `key` |
| `load_objective()` | The trained objective, with its heads, for example to compute its loss |

`run_spec.data` is a data source object, already built, not a dict: do not pass it to
`build_data_source`. Call `make_train_loader(batch, ctx.loader_config(), generator=g)` and
`make_val_loader(...)` (None without a validation split) on it, with a `BatchConfig` as
`batch`. Loaders yield [`AudioBatch`](model.md#audiobatch)es. The
[loop below](#train-with-your-own-loop) does this.

From `audiotrainer.evals.data`, `build_data_source(entry, field)` takes a dict like a config's
`data` and a name for error messages, and returns a checked data source (not loaders).
`eval_data_source(entry, field, ctx)` does the same, or returns `ctx.run_spec.data` when
`entry` is None.

Crops (`audio` and `mixture` data): validation loaders crop from the start of each clip. Train
loaders crop at a random point set by the generator's seed and the row, the same on every
pass unless you call `train.sampler.set_epoch(n)`. Seed with `ctx.seed` for the same crops at
every checkpoint, and set `shuffle=False` for the same order.

Returned metric names may use letters, digits, `_ . @ -`. A value must be a finite number or
a one-element tensor. Field names `type`, `name`, `every_n_steps` and `weights` are taken.

The eval process imports your plugin file when it starts, so do not edit the file while a run
that uses it is going.

### Train inside an eval

`ctx.fit` trains the model with the library's trainer. The arguments are written as in a run
config: `objective` and `trainer` as under `train`, `data` as at the top.

<!-- file: more_mae.py -->
```python
import json

from audiotrainer.evals import Eval, register_eval


@register_eval("more_mae")
class MoreMAE(Eval):
    """The training loss after a few more steps of the run's own objective."""

    trainer: dict

    def run(self, model, ctx):
        spec = ctx.run_spec
        ctx.fit(model, objective=spec.train.objective, trainer=self.trainer, data=spec.data)
        rows = (ctx.out_dir / "fit" / "metrics.jsonl").read_text().splitlines()
        return {"loss": json.loads(rows[-1])["train/loss"]}
```

<!-- file: more_mae.json -->
```json
{"type": "more_mae", "plugins": ["more_mae.py"],
 "trainer": {"optimizer": {"type": "adamw", "lr": 0.001}, "scheduler": {"type": "constant"},
             "batch": {"per_device_batch_size": 4}, "loop": {"max_steps": 4}}}
```

<!-- run -->
```bash
realssl eval runs/tiny-mae --eval more_mae.json --cpu
grep -A2 '"metrics"' runs/tiny-mae/evals/more_mae.json
```

<!-- output -->
```text
"loss": ...
```

It writes only to `out_dir/fit`, uses one device, and stops after 2 steps under `realssl
check`.

### Train with your own loop

Use `ctx.fit` when an objective does what you need (`sft` to classify, or the run's own): you
get the trainer's schedule, mixed precision, gradient accumulation and logs. Write a loop when
the loss or head is your own. This one fine-tunes the model with a linear head:

<!-- file: own_loop.py -->
```python
import torch
from torch import nn

from audiossl.config import BatchConfig
from audiotrainer.evals import Eval, register_eval
from audiotrainer.evals.data import eval_data_source


@register_eval("own_loop")
class OwnLoop(Eval):
    """Fine-tune the model and a linear head with a plain loop."""

    resolve_data = True

    classes: int
    data: dict | None = None
    epochs: int = 2
    lr: float = 0.001

    def run(self, model, ctx):
        source = eval_data_source(self.data, "own_loop.data", ctx)
        generator = torch.Generator().manual_seed(ctx.seed)
        train = source.make_train_loader(
            BatchConfig(per_device_batch_size=4), ctx.loader_config(), generator=generator)
        val = source.make_val_loader(
            BatchConfig(per_device_batch_size=4, shuffle=False, drop_last=False),
            ctx.loader_config(), generator=generator)

        head = nn.Linear(model.config.d_model, self.classes).to(ctx.device)
        optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=self.lr)
        model.train()
        for _ in range(1 if ctx.smoke else self.epochs):
            for batch in train:
                batch = batch.to(ctx.device)
                logits = head(model.get_cls(model(batch)))  # one vector per clip
                loss = nn.functional.cross_entropy(logits, batch.labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if ctx.smoke:  # realssl check: one step is enough
                    break

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val:
                batch = batch.to(ctx.device)
                predictions = head(model.get_cls(model(batch))).argmax(1)
                correct += (predictions == batch.labels).sum().item()
                total += len(predictions)
        return {"accuracy": correct / total}
```

<!-- file: own_loop.json -->
```json
{"type": "own_loop", "classes": 2, "plugins": ["own_loop.py"]}
```

<!-- run -->
```bash
realssl eval runs/with-plugin --eval own_loop.json --cpu
cat runs/with-plugin/evals/own_loop.json
```

<!-- output -->
```text
"accuracy": ...
"state": "completed",
```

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

## When evals run

- Final evals score `last.pt` in config order. Runs with only final evals enter `evaluating`
  before scoring. The terminal state is `completed` or `evals_failed`.
- With `every_n_steps`, the eval also runs every N steps and once at the end. The run saves
  `last.pt`, waits for the eval process, and goes on. Weights, optimizer and random state are
  the same as without evals.
- Those values go to `evals/<name>.steps.jsonl`, to W&B, and to `metrics.jsonl` as
  `val/<name>/<metric>`. W&B plots validation against `val/optimizer_step`, including
  evals completed after a resume. The result at the last step is also the final result.
- On resume, evals without a reusable result for the saved step run again.
- To monitor `val/<name>/<metric>` with `save_best`, `run.evaluation` must be set too, so the
  data needs a validation split.
- Adding an eval to a finished run's config and rerunning `realssl run` runs only that eval.

Training waits during an eval, so mind the cost: a few seconds to start the process, plus the
eval itself. Each eval uses the first of the run's GPUs. During training, the trainer
still holds its memory there.

If an eval fails, the error and the end of its traceback are recorded, and training goes on.
`realssl stop` and Ctrl-C give a running eval 2 seconds, then end it; it runs again when you
resume.

## When results are reused

A completed result is kept as long as nothing that decides it has changed: the eval's fields,
its source file and the helper files it imports, the weights choice, the checkpoint's
SHA-256, and `fingerprint()`. Otherwise the eval runs again and the old result moves to
`evals/history/`. Older results without a checkpoint hash can be reused when the
fingerprint is empty.

`linear_probe` and `sft` cover the data they read, also the run's own data. If your eval
reads files, return something from `fingerprint()` that changes with them, as `mlp_probe`
does above. Without it, a change in those files is not noticed.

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
| `EvalProcessDied` | The process crashed or was killed. `traceback_tail` in `evals/<name>.json` has the end of its log |
| `sft.data has no validation split...` | Set `val`, or `num_val_examples` above 0 |
| `no usable best checkpoint` | The run did not set `save_best`; use `--checkpoint last` |
| `evals_failed` after `run` | Read `evals/<name>.json`, fix, then `realssl run ... --retry-failed` |
| A relative path in `data` is not found | It is read from the folder of the config or eval file. In your own eval, set `resolve_data = True` |
