# Run training from config files

One JSON file describes one run. `realssl run` trains one file or a whole folder of them,
and writes a run folder for each. Running the same command again is safe: finished runs
are skipped and interrupted ones resume.

## Example

A tiny masked-autoencoder (MAE) run on generated tones. It needs no audio files and takes
seconds on a CPU.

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
      "scheduler": {"type": "warmup_cosine", "warmup_steps": 2},
      "batch": {"per_device_batch_size": 4},
      "loop": {"max_steps": 8}
    }
  },
  "data": {"type": "synthetic", "num_examples": 16, "length": 16000},
  "run": {"checkpoint": {"save_every_n_steps": 4}}
}
```

What each part means is in [trainer.md](trainer.md) and [model.md](model.md).

`--cpu` runs on the CPU. Without it `realssl` uses every visible NVIDIA GPU.

## Check it

`realssl check` validates the file, then really trains 3 steps in a temporary folder, saves
a checkpoint, loads it back and tries the evals. It changes nothing in your output folder.
Run it before a long run.

<!-- run -->
```bash
realssl check mae.json --cpu
```

<!-- output -->
```text
tiny-mae: ok  params=...  s/step=...  peak_gpu_mem=0  est_train_hours=... (excludes evals and checkpointing)
```

| Option | Meaning |
|---|---|
| `--smoke all` (default), `first`, `none` | Try every config, only the first, or only validate the files (`none` still needs `--cpu` without a GPU) |
| `--steps N` | Optimizer steps to try (default 3). Must not exceed the run's own length |
| `--json` | One JSON line per config |

Then train:

<!-- run -->
```bash
realssl run mae.json --cpu --out runs
realssl status runs
```

## What success looks like

<!-- output -->
```text
1 runs: 1 to start, 0 to resume, 0 done
starting tiny-mae on cpu:0
tiny-mae: completed
1 completed, 0 failed, 0 other
tiny-mae: completed  step 8/8  updated ... ago  finish ...
```

The exit code is 0 only when every run is `completed`. The same command again trains nothing:

<!-- run -->
```bash
realssl run mae.json --cpu --out runs
```

<!-- output -->
```text
1 runs: 0 to start, 0 to resume, 1 done
```

## The run folder

`--out runs` gives one folder per run, named by the config's `name`:

```text
runs/
  queue.json          name, state and device of each run in the last command
  tiny-mae/
    config.json       the resolved run config and its identity hash
    status.json       current state
    ranks/            one JSON file per device: what that rank is doing
    workers/          one JSON file per live DataLoader worker
    stacks/           thread stacks after kill -USR1
    result.json       written when training ends; the file to read
    metrics.jsonl     one line per optimizer step and per validation
    stdout.log        everything the training process printed
    train.log         the library's log
    provenance.json   environment of the latest attempt
    inputs.json       hashes of the plugin code, data and init checkpoint it trained with
    attempts/         one record per attempt, plus the uncommitted code diff
    checkpoints/      last.pt, model.safetensors, best.pt if asked for, numbered copies
    evals/            eval results, when the config has evals
    run.lock          locked while a process is working on the run
```

Numbered copies are `epoch_0001.pt` (every `save_every_n_epochs`, default 1) and
`step_00000100.pt` (every `save_every_n_steps`, default off). `keep_last_n` (default 1) of
each kind are kept. These are fields of `run.checkpoint`.

The fields of these files are in [monitoring.md](monitoring.md). `last.pt` holds everything
needed to resume. `model.safetensors` holds only the model weights, written when training
ends ([model.md](model.md) shows how to load it).

## States

| State | Meaning | Next `realssl run` |
|---|---|---|
| `pending` | Queued, not started | Starts it |
| `running` | Training | Leaves it alone if a process holds `run.lock`, else resumes |
| `evaluating` | Training done, evals in progress | Same, but does not train again |
| `completed` | Training and evals done | Skips it; runs only evals without an up-to-date result |
| `interrupted` | Stopped by Ctrl-C or SIGTERM after saving | Resumes |
| `failed` | Training raised an error, or its process was killed without a stop request | Skips it unless `--retry-failed` |
| `evals_failed` | Training done, an eval failed | Skips it unless `--retry-failed`, which only reruns evals |
| `stopped` | Stopped on request (`realssl stop`) | Skips it unless `--resume-stopped` |

`realssl stop RUN_DIR... --reason "text"` asks runs to stop and keep a checkpoint
([monitoring.md](monitoring.md#requesting-a-stop)).
`realssl stop RUN_DIR --kill-after SECONDS` waits, then ends a run that never reads the
request ([monitoring.md](monitoring.md#ending-a-hung-run)). Resume it with `--resume-stopped`.

`realssl status` shows `interrupted` for a `running` run whose process is gone (for example
after a reboot), even though `status.json` still says `running`. While a run is alive it also
shows the activity (`train`, `validate`, `save`, …) and how long that activity has lasted.

## Time limits

Both limits are off or at today's default unless you set them. They are `run` fields, so they
are not part of the run identity.

| Field | Default | Does |
|---|---|---|
| `run.loader.timeout_seconds` | 0 | A DataLoader worker that does not answer in time ends the run as `failed`. The error names this field. Used only when `num_workers` is above 0 |
| `run.collective_timeout_minutes` | 60 | How long a rank waits in a collective for the others |

A long validation, eval or upload used to sit inside a collective. Evals and uploads already
wait outside one (`main_only`). Validation now does the same on several devices, so lowering
`collective_timeout_minutes` is safe for those waits. Keep it above the slowest remaining
collective: a training step, or gathering checkpoint RNG. On a busy machine, 10 to 15 minutes
is a reasonable starting point; leave 60 if you are unsure.

For a DataLoader that sometimes stalls, set `timeout_seconds` above the slowest normal batch,
for example 120. Leave 0 to wait forever, as before.

## Where a hang is stuck

When `status.json` has `"stack_signal": "SIGUSR1"`, dump stacks without stopping the run:

<!-- not-run: needs a live training PID -->
```bash
kill -USR1 PID
```

The stacks go to `stacks/<rank>-<pid>.txt`. Read `ranks/<rank>.json` to see which device is
behind. Do not send `SIGUSR1` if `stack_signal` is missing: the process would die.

## Stop and resume

Ctrl-C or `SIGTERM` to `realssl run` saves a checkpoint and marks running runs
`interrupted`. They have `--grace` seconds (default 120) to save; a second signal kills
them at once. Rerun the same command to continue. This example stops a longer copy of the
run, then finishes it:

<!-- file: longer.py -->
```python
import json

config = json.load(open("mae.json"))
config["name"] = "long-mae"
config["train"]["trainer"]["loop"]["max_steps"] = 400
json.dump(config, open("long.json", "w"), indent=2)
```

<!-- run -->
```bash
python longer.py
realssl run long.json --cpu --out runs > run.log 2>&1 &
queue=$!
# wait for the first training step, then stop the queue
until [ -s runs/long-mae/metrics.jsonl ] || ! kill -0 $queue; do sleep 0.2; done
kill -TERM $queue
wait $queue || echo "exit code $?"
cat run.log
realssl run long.json --cpu --out runs
```

<!-- output -->
```text
exit code 143
long-mae: interrupted
1 runs: 0 to start, 1 to resume, 0 done
long-mae: completed
```

A killed process saves nothing on the way out, so a resume starts from the last `last.pt`,
which is written after every epoch by default. Set `run.checkpoint.save_every_n_steps` when
an epoch is long.

- If the machine or the whole queue dies, the next `realssl run` resumes the run.
- If only the training process is killed (`kill -9`, out of memory), the queue marks the run
  `failed`. `--retry-failed` resumes it.
- If `realssl stop --kill-after` ended a hung run, the state is `stopped` with `"ended": "killed"`.
  `--resume-stopped` continues from the last checkpoint.

If only the `realssl run` process is killed, its training processes keep going. A second
`realssl run` reports them as `already running` and leaves them alone.

## Many runs

Give several files, or a folder (every `*.json` in it). All configs are validated before the
first run starts, one failed run does not stop the others, and each run name must be unique.

<!-- file: two_runs.py -->
```python
import json
from pathlib import Path

base = json.load(open("mae.json"))
Path("sweep").mkdir(exist_ok=True)
for seed in (0, 1):
    base["name"] = f"mae-seed{seed}"
    base["train"]["model"]["runtime"] = {"seed": seed}
    json.dump(base, open(f"sweep/mae-seed{seed}.json", "w"), indent=2)
```

<!-- run -->
```bash
python two_runs.py
realssl run sweep/ --cpu --cpu-slots 2 --out sweep-runs
```

<!-- output -->
```text
2 runs: 2 to start, 0 to resume, 0 done
2 completed, 0 failed, 0 other
```

| Option | Meaning |
|---|---|
| `--out DIR` | Required. Where the run folders go |
| `--cpu` | One CPU slot |
| `--cpu-slots N` | N runs at once on the CPU |
| `--gpus 0,2` | Which of the visible GPUs to use (positions in `CUDA_VISIBLE_DEVICES`) |
| `--retry-failed` | Also rerun `failed` and `evals_failed` runs |
| `--accept-stale` | Accept changed inputs ([stale runs](#stale-runs)) |
| `--resume-stopped` | Continue runs stopped with `realssl stop` |
| `--grace SECONDS` | Time to save after a stop signal |
| `--json` | Events as JSON lines |

A queue is one of two kinds. Either every config has `"devices": 1` (the default) and the
queue runs one per GPU, or there is exactly **one** config with `"devices": N`, which trains
that run across N GPUs. With `--cpu`, `"devices": 2` runs two CPU processes, which is only
useful for trying it out. The effective batch is then
`per_device_batch_size * gradient_accumulation_steps * devices`; the learning rate is not
scaled for you.

## Which changes make a different run

Each run has an identity hash of `train`, `data`, `init_from` and `devices`. If a run folder
with the same name has a different identity, `realssl run` refuses the whole queue before
starting anything. Use a new `name` (or another `--out`).

`run`, `evals` and `plugins` are not in the identity. You can add an eval to a finished
run's config and rerun: only the new eval runs.

## Stale runs

A run can also go out of date while its config stays the same. After a run starts,
`inputs.json` records:

- each training plugin's source file and the local Python files it imports. Only files in
  the plugin's own folder or below are tracked;
- the data fingerprint;
- the contents of `init_from.checkpoint`, if set.

If one of these changed, `realssl run` reports the run as `stale`, leaves its folder alone,
runs the rest of the queue and exits nonzero. `queue.json` lists the changes. Here a run
starts from a checkpoint file that is then overwritten:

<!-- file: warm.py -->
```python
import json
import shutil

config = json.load(open("mae.json"))
config["name"] = "warm-mae"
config["init_from"] = {"checkpoint": "init.pt"}
json.dump(config, open("warm.json", "w"), indent=2)
shutil.copy("runs/tiny-mae/checkpoints/last.pt", "init.pt")
```

<!-- run -->
```bash
python warm.py
realssl run warm.json --cpu --out runs
cp runs/long-mae/checkpoints/last.pt init.pt
realssl run warm.json --cpu --out runs || echo "exit code $?"
realssl run warm.json --cpu --out runs --accept-stale
```

<!-- output -->
```text
warm-mae: completed
1 runs: 0 to start, 0 to resume, 0 done, 1 stale
warm-mae: stale
Changed inputs: init_from.checkpoint. Use --accept-stale or a new name.
exit code 1
1 runs: 0 to start, 0 to resume, 1 done
```

- `--accept-stale` records the new inputs: a finished run keeps its result, an unfinished
  one resumes. Resuming from a checkpoint still needs the same data fingerprint.
- To train again with the new inputs, use a new `name`.
- A run that trained nothing yet (for example a plugin crashed at startup) is never stale.
  Fix it and use `--retry-failed`.

Plugins that only register evals are not inputs: [evals.md](evals.md) says when eval results
are reused.

## Common errors

Running on a machine without a GPU needs `--cpu`, and a changed config needs a new name:

<!-- file: changed.py -->
```python
import json

config = json.load(open("mae.json"))
config["train"]["trainer"]["optimizer"]["lr"] = 0.01
json.dump(config, open("mae-lr.json", "w"), indent=2)
```

<!-- run: exit=2 -->
```bash
python changed.py
realssl run mae.json --out runs || true
realssl run mae-lr.json --cpu --out runs
```

<!-- output -->
```text
No CUDA device available; pass --cpu or --cpu-slots to use CPU slots
run folder .../runs/tiny-mae has identity '...', expected '...'
```

| Message | Fix |
|---|---|
| `unknown field evls; did you mean 'evals'?` | Spell the field as suggested |
| `name must match '^[A-Za-z0-9][A-Za-z0-9._-]*$'` | No spaces or slashes in `name` |
| `run.run_dir is owned by the runner; remove it` | Delete `run_dir` and `checkpoint.save_dir` from `run` |
| `smoke run ended at optimizer step 2 before reaching 3` | The run is shorter than the check: `realssl check --steps 2` |
| `... 1 failed earlier (use --retry-failed)` | Read `error` in `status.json` and `stdout.log`, fix, add `--retry-failed` |
| `Changed inputs: ... Use --accept-stale or a new name.` | See [stale runs](#stale-runs) |
| `Trainer.from_checkpoint: fingerprint mismatch` | The data changed since the checkpoint. Use a new `name` |
| `worker died from signal 9` | The process was killed, often for memory. Lower the batch size, `--retry-failed` |
| `GPU mode error: ...` | Do not mix `devices: 1` and `devices: N` in one queue |
| `another queue holds .../.queue.lock` | A `realssl run` is already using this `--out` |
| `Trainer: train_loader has zero batches` | Fewer clips than `per_device_batch_size` (times `devices`) while `drop_last` is true. Lower the batch size or set `"drop_last": false` |

Relative paths in `plugins`, `init_from.checkpoint` and the built-in
[`audio` data source](data.md) are read from the config file's folder. Paths in your own data
sources and evals are read from the folder you run `realssl` in.
