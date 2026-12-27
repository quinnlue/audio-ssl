# Requesting a stop

An external monitor can request a stop for one or more existing run folders.

```bash
realssl stop runs/mae-seed0 runs/mae-seed1 --reason "Monitor threshold reached"
```

A run folder has a `status.json` or a `config.json`. Any other path is reported
as an error and left untouched, the other folders are still handled, and the
command exits nonzero.

The command atomically writes `stop_requested.json` to each run folder. The
optional reason is copied to `status.json` and shown by `realssl status` after
the runner reaches `stopped`. The command returns when the request is written.
Read `status.json` to see when the worker has handled it.

- A queued run with a stop request stops before training. If startup is already
  in progress, the worker checks again before fitting. A stop before the first
  update leaves any previous checkpoint available.
- During training, the worker checks at every optimizer step. It finishes
  validation already in progress and writes `checkpoints/last.pt` before
  recording the stop. All distributed ranks stop together. A request seen at
  an epoch boundary lets the epoch hooks finish before the checkpoint is saved.
- After training, the worker checks before launching each eval and after the
  eval stage. An eval already running finishes and keeps its result. Remaining
  evals wait until the run is explicitly resumed.
- A run that already ended as `completed`, `failed` or `evals_failed` keeps its
  state, error and exit code: there is nothing to stop. The request stays in the
  folder. It applies if the run is later queued with work to do, such as a
  `--retry-failed` retry or an eval that is still missing.

Resume a stopped run with `realssl run CONFIG --out runs --resume-stopped`.
