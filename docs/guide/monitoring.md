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
print("activity", status.get("activity"), "since", status.get("activity_since"))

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
activity finish since ...
steps 8 best val/loss
model at runs/tiny-mae/checkpoints/model.safetensors
first and last loss ... ...
validations at steps [4, 8]
{"activity": "finish", "activity_done": null, "activity_seconds": ..., "activity_total": null, "error": null, "name": "tiny-mae", "optimizer_step": 8, "seconds_since_update": ..., "state": "completed", "total_optimizer_steps": 8}
```

## Requesting a stop

A monitor can stop runs without signalling any process:
`realssl stop RUN_DIR... --reason "text"`. It writes `stop_requested.json` into each run
folder and returns at once; read `status.json` to see when the run has stopped.

<!-- file: long.py -->
```python
import json

config = json.load(open("mae.json"))
config["name"] = "long-mae"
config["run"] = {}
config["train"]["trainer"]["loop"]["max_steps"] = 1000
json.dump(config, open("long.json", "w"), indent=2)
```

<!-- run -->
```bash
python long.py
realssl run long.json --cpu --out runs > queue.log 2>&1 &
queue=$!
until [ -s runs/long-mae/metrics.jsonl ] || ! kill -0 $queue; do sleep 0.2; done
realssl stop runs/long-mae --reason "loss is flat"
wait $queue
cat queue.log
realssl status runs
realssl run long.json --cpu --out runs
realssl run long.json --cpu --out runs --resume-stopped
```

<!-- output -->
```text
runs/long-mae: stop requested
long-mae: stopped
0 completed, 0 failed, 1 stopped, 0 other
long-mae: stopped  step .../1000  updated ... ago ... reason: loss is flat
1 runs: 0 to start, 0 to resume, 0 done, 1 stopped
long-mae: completed
```

- Training stops after the current optimizer step, saves `checkpoints/last.pt` and records
  the state. Validation already running finishes first. All devices of a run stop together.
- A queued run stops before training. A running eval gets 2 seconds to finish and is then
  ended; finished results are kept.
- A run that already ended (`completed`, `failed`, `evals_failed`) keeps its state.
- A normal rerun skips a `stopped` run, and stopped runs do not make the exit code fail.
  `--resume-stopped` continues it. `realssl eval` can score it if it has a checkpoint.

## Ending a hung run

`realssl stop` is read between optimizer steps. A run that hangs never reads it.
`realssl stop RUN_DIR --kill-after SECONDS` writes the same request and waits. A healthy
run still saves `checkpoints/last.pt` and stops. When the time is over, the command asks
for stacks from processes that announced `stack_signal`, waits 2 seconds, then ends only
this run's processes: the worker, the DDP launcher, ranks, DataLoader workers, and their
descendants such as a Hub upload. Other runs of the same queue go on.

The command checks each PID against the start time recorded for this run (`/proc/<pid>/stat`
field 22) before it sends a signal, so a reused PID is left alone. It does not assume the
run has its own process group.

If every process of the run is gone, the state becomes `stopped` with `"ended": "killed"`
and `optimizer_step` of the last checkpoint. `--resume-stopped` continues from `last.pt`.
If a process is still alive after 30 seconds (for example waiting on disk or a driver),
the command prints an error and leaves the state as it was, so a second writer is not started.

Without a queue process, `stop --kill-after` writes that final state itself. With a queue,
a worker that died from a signal is `stopped` when `stop_requested.json` is present, not
`failed`.

<!-- not-run: ends a hung training process after a wait -->
```bash
realssl stop runs/long-mae --kill-after 30 --reason "status is stale"
realssl run long.json --cpu --out runs --resume-stopped
```

## status.json

The current state of a run.

| Field | Meaning |
|---|---|
| `schema_version` | 1 |
| `name` | Run name |
| `state` | `pending`, `running`, `evaluating`, `completed`, `interrupted`, `failed`, `evals_failed` or `stopped` ([what they mean](run.md#states)) |
| `attempt` | 0 while queued, 1 on the first start, +1 each time training starts again |
| `devices` | GPUs of this run |
| `pid` | Process working on the run (null while queued) |
| `started_at`, `updated_at` | UTC times. `started_at` is null while queued |
| `optimizer_step`, `total_optimizer_steps` | Progress |
| `current_eval` | Name of the eval running after training, else null |
| `error` | null, or `type`, `message`, `traceback_tail`, `log` (file name in the run folder) |
| `stop_reason` | Only when `stopped`: the `--reason` text, or null |
| `activity` | `startup`, `train`, `validate`, `eval`, `save`, `upload` or `finish` |
| `activity_since` | UTC time this activity started |
| `activity_done`, `activity_total` | Progress inside the activity, for example validation batches. Null when there is nothing to count |
| `last_checkpoint` | null, or `optimizer_step`, `path`, `saved_at`, `seconds` of the latest save |
| `stack_signal` | `SIGUSR1` once that process can dump stacks. Do not send the signal if this field is missing |
| `start_time` | Linux start time of `pid` (`/proc/<pid>/stat` field 22) |

`activity` is written as soon as it changes. During training the rest of `status.json` is
rewritten at most every 10 seconds. Only the training thread writes these files, so a hang
leaves `activity_since` and `updated_at` where they were. An old `updated_at` alone does not
mean the process died. `realssl status` checks that: it shows `interrupted` for a `running`
or `evaluating` run whose process is gone, and it prints the activity and how long it has
lasted.

Each device writes `ranks/<rank>.json` with `rank`, `pid`, `start_time`, `activity`,
`activity_since`, `optimizer_step`, `updated_at`, and `stack_signal` after the handler is
registered. With several devices the interesting hang is often not rank 0. DataLoader workers
write `workers/<pid>.json` with the same `pid` and `start_time`.

When `stack_signal` is `SIGUSR1`, `kill -USR1 PID` writes every thread's stack to
`stacks/<rank>-<pid>.txt` and the process continues. A process that has not registered the
handler would be killed by that signal.

`realssl status OUT_DIR --json` prints one line per run with `name`, `state`,
`optimizer_step`, `total_optimizer_steps`, `seconds_since_update`, `activity`,
`activity_seconds`, `activity_done`, `activity_total` and `error` (the message).

## result.json

Written when training ends, then updated after the evals. It is removed when training starts
again. A failed run has one too.

| Field | Meaning |
|---|---|
| `schema_version`, `name` | As above |
| `state` | `evaluating`, `completed`, `evals_failed`, `failed` or `stopped` |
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

Follow `train/loss` (and `val/loss` when there is validation). The `train/<objective type>/...`
values are that method's diagnostics, such as the variance of predictions and targets, to help
explain a loss that behaves oddly.
For `mae`, `target_var` is of the raw target features, while `per_patch_loss_mean` and `_std`
compare the prediction with that raw target. With `norm_pix_loss` on (the default) the model
predicts a normalized target, so those two are not on `train/loss`'s scale: ignore them.

- **Step rows**, one per optimizer step: `optimizer_step` (weight updates), `global_step`
  (batches, larger with gradient accumulation), `epoch`, `train/loss`, `train/lr` (the rate
  for the next step), `train/grad_norm`, `train/input_seconds`
  (seconds of audio in the step, padding excluded; on several devices, the first one's share),
  `train/throughput_audio_seconds_per_sec` (from the second step), `train/skipped_steps`
  (optimizer steps skipped so far, including `nonfinite_policy: "skip"`), and the objective's
  own `train/<objective type>/...` values. After a validation they also repeat the latest
  `val/...` values.
- **Validation rows** have `"event": "validation"`, `optimizer_step`, `epoch` and the
  `val/...` values produced then: `val/loss`, `val/accuracy` for `sft`, and
  `val/<eval name>/<metric>` for evals that run during training.

When a run resumes, rows after the checkpoint's step are removed.

## hub.json

When `run.hub` is configured, read this file alongside training status.

| Field | Meaning |
|---|---|
| `uploader` | State (`idle`, `uploading`, `retrying`, `refused`, `stopped`), PID, step, and available timestamps |
| `uploader.bytes_total` | Size of the bundle once it has been prepared. `bytes_sent` is omitted when the Hub client gives no byte counts |
| `last_ok` | Highest optimizer step confirmed on the Hub and the time it was confirmed |
| `waiting` | Steps ready or waiting to retry, newest handover first |
| `skipped` | Dropped steps with their time and reason |
| `steps` | Per-step state, number of attempts and latest error |
| `failed_in_a_row` | Consecutive attempts that did not publish |
| `training_waited_seconds` | Time the training thread waited for room with `when_behind: "wait"` |

Training normally continues while the uploader runs. `activity: "upload"` in
`status.json` means the training thread is waiting for room or giving the
final checkpoint time to publish. Once the final wait expires, a run can finish
with unpublished steps. If the host disappears, checkpoints that were only on
that host are lost. See [hub.md](hub.md) for publishing steps that still exist.

## W&B checkpoints

Set `run.loggers` to a `wandb` entry with `"upload_checkpoints": true` to log checkpoints
as W&B artifacts. Each save logs one artifact: the numbered snapshot when
`save_every_n_steps` or `save_every_n_epochs` writes one, otherwise `last.pt`. `best.pt` is
not uploaded.

If the previous artifact is still sending, the new one is skipped and the skip is printed.
The run does not queue a second upload behind the first. The same skip applies at the end
of training: a last checkpoint is not waited on if an earlier artifact is still sending.
At the end of a managed W&B run, `finish` waits at most 1800 seconds. Unfinished uploads
stay in the local W&B run directory and can be sent later with `wandb sync`. A caller-owned
run passed as `WandBLogger(..., run=wandb_run)` keeps its own finish.

If the machine disappears, local checkpoints remain only if the disk still has them.
W&B artifacts that had not finished sending are missing until that local run is synced.

## Exit codes and events

`realssl run` exits 0 (every run `completed` or `stopped`), 1 (any other state), 2 (bad
input, nothing started) or 128 + the signal number (the queue got a signal). With `--json` it prints one JSON
object per line, with `event` set to:

| `event` | Other fields |
|---|---|
| `summary_plan` | `line` |
| `start` | `name`, `slot` |
| `state` | `name`, `state`, and usually `error`, `log` |
| `final` | `completed`, `failed`, `stopped`, `stale`, `total`, `line` |

Bad input gives a single `{"ok": false, "errors": [...]}` object instead.

`queue.json` in the output folder lists `name`, `state`, `gpu` (the slot, or null if the run
was not started this time) and `run_dir` for the runs of the last command. A refused run has
`state` `stale` (or `failed`) and an `error`; a stale one also lists `changes`, for example
`"plugin scaled_mae:scaled_mae.py"`, `"data fingerprint"` or `"init_from.checkpoint"`. Its
`status.json` is left as it was.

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
