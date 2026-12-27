# Watch runs from outside

Everything about a run is in files, so a script or an agent can follow it without talking to
the training process. This page lists those files and their fields. How to start runs is in
[run.md](run.md).

Read them any time: the JSON files are replaced in one step, so you never see half a file.
`metrics.jsonl` is appended to, so skip a last line that does not parse.

## Example

Train a tiny run, then read its files.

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
  "data": {"type": "synthetic", "num_examples": 16, "num_val_examples": 8, "length": 16000},
  "run": {"evaluation": {"every_n_steps": 4}, "checkpoint": {"save_best": true}}
}
```

<!-- file: watch.py -->
```python
import json
from pathlib import Path

run = Path("runs/tiny-mae")
status = json.loads((run / "status.json").read_text())
print("state", status["state"], status["optimizer_step"], "of", status["total_optimizer_steps"])

result = json.loads((run / "result.json").read_text())
print("steps", result["optimizer_steps"], "best", result["best"]["metric"])
print("model at", run / result["checkpoints"]["model"])

rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
steps = [row for row in rows if row.get("event") != "validation"]
validations = [row for row in rows if row.get("event") == "validation"]
print("first and last loss", steps[0]["train/loss"], steps[-1]["train/loss"])
print("validations at steps", [row["optimizer_step"] for row in validations])
```

## Check it

<!-- run -->
```bash
realssl run mae.json --cpu --out runs
python watch.py
realssl status runs --json
```

## What success looks like

<!-- output -->
```text
tiny-mae: completed
state completed 8 of 8
steps 8 best val/loss
model at runs/tiny-mae/checkpoints/model.safetensors
first and last loss ... ...
validations at steps [4, 8]
{"error": null, "name": "tiny-mae", "optimizer_step": 8, "seconds_since_update": ..., "state": "completed", "total_optimizer_steps": 8}
```

## status.json

The current state of a run.

| Field | Meaning |
|---|---|
| `schema_version` | 1 |
| `name` | Run name |
| `state` | `pending`, `running`, `evaluating`, `completed`, `interrupted`, `failed` or `evals_failed` ([what they mean](run.md#states)) |
| `attempt` | 0 while queued, 1 on the first start, +1 each time training starts again |
| `devices` | GPUs of this run |
| `pid` | Process working on the run (null while queued) |
| `started_at`, `updated_at` | UTC times. `started_at` is null while queued |
| `optimizer_step`, `total_optimizer_steps` | Progress |
| `current_eval` | Name of the eval running after training, else null |
| `error` | null, or `type`, `message`, `traceback_tail`, `log` (file name in the run folder) |

During training, `status.json` is rewritten at most every 10 seconds, and not while one eval
runs. An old `updated_at` alone does not mean the process died. `realssl status` checks that:
it shows `interrupted` for a `running` or `evaluating` run whose process is gone.

`realssl status OUT_DIR --json` prints one line per run with `name`, `state`,
`optimizer_step`, `total_optimizer_steps`, `seconds_since_update` and `error` (the message).

## result.json

Written when training ends, then updated after the evals. It is removed when training starts
again. A failed run has one too.

| Field | Meaning |
|---|---|
| `schema_version`, `name` | As above |
| `state` | `evaluating`, `completed`, `evals_failed` or `failed` |
| `identity` | Hash of `train`, `data`, `init_from`, `devices` |
| `config_fingerprint`, `data_fingerprint` | Hashes of the training config and data. Can be empty on a failed run |
| `optimizer_steps`, `train_seconds` | Weight updates done, time spent training |
| `final_train_metrics` | The last training row's `train/...` values |
| `final_val_metrics` | The last `val/...` values, `{}` without validation |
| `best` | null, or `metric`, `value`, `optimizer_step` (needs `save_best`) |
| `evals` | Per eval name: `state`, `path`, and `metrics` or `error` |
| `checkpoints` | Paths, relative to the run folder, under `last`, `best`, `model` (only those that exist) |
| `error` | As in `status.json` |

Paths are relative to the run folder, so you can copy a run folder elsewhere.

## metrics.jsonl

One JSON object per line.

- **Step rows**, one per optimizer step: `optimizer_step` (weight updates), `global_step`
  (batches, larger with gradient accumulation), `epoch`, `train/loss`, `train/lr` (the rate
  for the next step), `train/grad_norm`, `train/input_seconds`,
  `train/throughput_audio_seconds_per_sec` (from the second step), and the objective's own
  `train/<objective type>/...` values. After a validation they also repeat the latest
  `val/...` values.
- **Validation rows** have `"event": "validation"`, `optimizer_step`, `epoch` and the
  `val/...` values produced then: `val/loss`, `val/accuracy` for `sft`, and
  `val/<eval name>/<metric>` for evals that run during training.

When a run resumes, rows after the checkpoint's step are removed.

## Exit codes and events

`realssl run` exits 0 (all completed), 1 (at least one run is not completed), 2 (bad input,
nothing started) or 128 + the signal number (stopped). With `--json` it prints one JSON
object per line, with `event` set to:

| `event` | Other fields |
|---|---|
| `summary_plan` | `line` |
| `start` | `name`, `slot` |
| `state` | `name`, `state`, and usually `error`, `log` |
| `final` | `completed`, `failed`, `total`, `line` |

Bad input gives a single `{"ok": false, "errors": [...]}` object instead.

`queue.json` in the output folder lists `name`, `state`, `gpu` (the slot, or null if the run
was not started this time) and `run_dir` for the runs of the last command.

## Common errors

<!-- run: exit=2 -->
```bash
realssl status no-such-folder
```

<!-- output -->
```text
.../no-such-folder: not a directory
```

| Problem | Fix |
|---|---|
| `no runs` | Point `status` at the `--out` folder, not at one run folder |
| `result.json` is missing | The run has not finished training. Read `status.json` |
| `best` is null | Set `run.checkpoint.save_best` and `run.evaluation` |
| `updated_at` is old | Use `realssl status`, which checks whether a process still holds the run |
