# Publish and evaluate Hub checkpoints

Set `run.hub.repo_id` to a Hugging Face model repository. The runner publishes one
folder per optimizer step saved by the step or epoch checkpoint schedule, plus
the final step. Changing `run.hub` leaves the run identity unchanged, and every
`realssl run` brings it up to date in the run folder, which `push` reads. A stale
run is left as it is.

Give each run its own repository. A second run is refused, and so are different
weights for a step that is already published.

| `run.hub` field | Default | Meaning |
|---|---|---|
| `repo_id` | required | `owner/name` of a model repository |
| `private` | `true` | `false` allows a public repository |
| `timeout_seconds` | `300` | Limit for one upload attempt |
| `max_waiting` | `2` | Number of snapshots allowed to wait behind an active upload |
| `when_behind` | `"skip"` | Drop the oldest waiting snapshot. Set `"wait"` to pause training until there is room |
| `final_timeout_seconds` | `1800` | How long the run waits for uploads after writing the training result |

Rank 0 hands checkpoints to a CPU publisher. It uploads the final checkpoint
first when one is waiting, then takes the newest waiting snapshot. By default
training continues while the publisher runs. A retryable failure waits 30
seconds, then 2 minutes, then 10 minutes between attempts. In the default mode
a newer checkpoint can replace a failed one. Permission and visibility refusals
need a settings change or an explicit `push`.

The uploader hard-links checkpoints into `uploads/` so it can read the saved
file after rotation. On a filesystem without hard links it pins the snapshot
in the checkpoint directory during the upload. Disk use includes snapshots held
for upload and the files being prepared for the current commit.

## What may be uploaded

Plugin sources are uploaded as they are, also to a private repository: everyone
who can read it can read your plugin code. `realssl check` and `realssl run`
refuse the run before training if a plugin or the config holds:

- a home directory path (`/home/<name>`, `/Users/<name>`, `/root/...`,
  `C:\Users\<name>` or this machine's home), also in comments;
- `<you>@...` or `~<you>`, or this machine's host name (6 characters or more,
  with a dot or a digit);
- a quoted literal of 8 characters or more for a name with `secret`, `password`,
  `passwd` or `api_key`, unless it is only a variable name such as `HF_TOKEN`;
- for a name with `token` (but not `tokenizer`), a literal of 16 or more letters,
  digits, `_` or `-` with a digit in it, so `pad_token = "<pad>"` is fine;
- an access token (`hf_`, `ghp_`, `gho_`, `github_pat_`, `sk-`, `xox?-`, `AKIA`,
  `Bearer ...`, or 40 hex characters given to `login` or `key=`);
- a URL with a password, `scheme://user:password@host`.

Read such values from the environment. Other absolute paths are fine in plugin
code. In `data` and `evals` they are published as `local-path/<last part>`, or
`local-path/removed` if that part names you or this machine.

## Example

Save this as `hub-run.json` and replace `owner/checkpoint-example` with your
repository. This four-step run publishes one checkpoint at the end.

<!-- file: hub-run.json -->
```json
{
  "name": "checkpoint-example",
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
  "data": {"type": "synthetic", "num_examples": 16, "num_val_examples": 8,
           "length": 896, "num_classes": 2, "seed": 1},
  "run": {
    "hub": {"repo_id": "owner/checkpoint-example"},
    "checkpoint": {"save_every_n_steps": 10, "save_every_n_epochs": 10}
  }
}
```

Save a probe as `eval.json`. It uses the synthetic data settings in the checkpoint.
For audio data on disk, give the eval its own `data` entry with paths relative to
`eval.json`.

<!-- file: eval.json -->
```json
{"type": "linear_probe", "name": "probe", "weights": "student"}
```

## Check it

Validate the run config and view the resolved Hub defaults on the CPU.

<!-- run -->
```bash
realssl check hub-run.json --smoke none --cpu
realssl show hub-run.json
python -m json.tool eval.json >/dev/null
```

<!-- output -->
```text
"repo_id": "owner/checkpoint-example"
"private": true
```

With write permission, authenticate using the Hugging Face login cache or
`HF_TOKEN`, then run the example. The runner creates a private repository by
default. A public repository requires `"private": false`.

<!-- not-run: writes a checkpoint to Hugging Face with the owner's credentials -->
```bash
realssl run hub-run.json --out runs/ --cpu
```

Score the checkpoint from a branch, tag, or commit. The command resolves the
revision to one commit before downloading the step. Choose `"weights": "teacher"`
in the eval JSON to score the EMA teacher of an objective that has one.

<!-- not-run: downloads an uploaded checkpoint from Hugging Face -->
```bash
realssl eval hf://owner/checkpoint-example@main/step_00000004 --eval eval.json --out scratch/ --cpu
```

## What success looks like

The Hub step contains `weights.safetensors` with the objective tensors,
`config.json`, any bundled Python files under `plugins/`, and `meta.json` with
file hashes, code hashes, the data fingerprint, the training Git commit, and
available checkpoint metrics. The files appear together in one commit.

The local run records upload attempts and any dropped steps in `hub.json`. Resuming a stopped run publishes checkpoints that are still on disk. If
the final wait expires, training can still end as `completed`. The log lists
unpublished steps and gives the `realssl push` command. If the machine is
lost, only checkpoints already published or copied elsewhere survive.

The eval writes its usual
`evals/probe.json` under
`scratch/owner/checkpoint-example/<commit>/step_00000004/`.

## Common errors

- **An upload fails or falls behind.** Read `steps` and `skipped` in `hub.json`.
  Use `realssl push` to publish checkpoints that still exist on disk, including
  `last.pt`. During training the command passes the request to the uploader.
  After training an explicit push has no time limit and can be interrupted.
  It uses the plugin sources copied when the attempt that trained the step started.
- **The repository is public or its visibility is unknown.** Check the repository
  and your permission to access it. Uploads to public repositories require an
  explicit opt-in in `config.json`.
- **The checkpoint contains plugin code.** Review the named Python files at the
  pinned commit. Pass `--trust-code` only if you are willing to run that code.
  Package dependencies outside the bundle must be installed locally.
- **The eval cannot open the data.** Dataset files stay local. Provide `data` in
  the eval JSON, or place the data at the relative paths in the downloaded
  `config.json`. Paths that were absolute or escaped the run folder use portable
  paths such as `data/train` and `data/val`.
- **The step is incomplete.** Retry publishing from the original run. Evaluations
  require all files listed in the step manifest.

<!-- not-run: retries writes to the configured Hugging Face repo -->
```bash
realssl push runs/checkpoint-example
```
