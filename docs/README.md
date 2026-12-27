# realssl documentation

These pages are enough to train and evaluate models without reading the source.

## Find your task

| You want to | Read |
|---|---|
| Train one run or a folder of runs, stop and resume them, understand a run folder | [guide/run.md](guide/run.md) |
| Write a run config: objective, optimizer, schedule, batch, checkpoints, fine-tuning | [guide/trainer.md](guide/trainer.md) |
| Choose the model, or start from pretrained weights or a checkpoint | [guide/model.md](guide/model.md) |
| Score a model, or write your own eval | [guide/evals.md](guide/evals.md) |
| Train on your own audio, or add an objective or model part | [guide/extend.md](guide/extend.md) |
| Follow runs from a script or another agent | [guide/monitoring.md](guide/monitoring.md) |

[contracts/](contracts/README.md) holds internal design rules for people changing the
library. You do not need it to use the library.

## Setup

```bash
uv sync
source .venv/bin/activate
realssl --help
```

The pages write commands as `realssl ...` and `python ...`, which assumes the environment is
activated. From the repository root `uv run realssl ...` works too. Each page's example runs
in an empty folder of your own: save the files under the names used in the commands.

The four commands:

| Command | Does |
|---|---|
| `realssl check CONFIG...` | Validates configs and tries a few real steps |
| `realssl run CONFIG... --out DIR` | Trains |
| `realssl status DIR` | Shows the state of every run |
| `realssl eval RUN_DIR... --eval FILE` | Scores finished runs |

## Writing a page

Each page in `guide/` covers one task, can be read on its own, and has these headings:
`## Example`, `## Check it`, `## What success looks like`, `## Common errors`. Add it to the
table above. Use short, plain English.

Tests run the pages as written (`tests/test_docs.py`, `tests/test_docs_examples.py`), so
mark each code block with a comment on the line just above it. The comment does not show in
the rendered page.

| Comment above the block | The test |
|---|---|
| `<!-- file: NAME -->` | Saves the block as `NAME`. A JSON file with `train` must load as a run config |
| `<!-- fragment: FILE at a.b.c -->` | Puts each JSON value of the block at that place in `FILE` and loads the result |
| `<!-- run -->` or `<!-- run: exit=2 -->` | Runs the `bash` block and checks the exit code |
| `<!-- output -->` | Each line must appear, in order, in the last command's output. `...` matches anything |
| `<!-- not-run: REASON -->` | Skips a `bash` block, for downloads or a GPU |

Every `json`, `python` and `bash` block needs one of these. Blocks run top to bottom in one
empty folder per page, on the CPU, without network. A fragment is only loaded, so try it by
hand before you add it.
