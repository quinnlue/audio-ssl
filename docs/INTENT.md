# What this project is for

Read this before you change the library. It says what the owner wants it to be, so that you
can decide the cases no issue covers. To use the library, start at [README.md](README.md).

## The goal

**An AI agent can train and evaluate audio models by reading markdown, not source code.**

The users are AI agents, not people at a keyboard. An agent writes config files, calls one
command and reads JSON files:

```text
folder of run configs  ->  queue  ->  one training run per config  ->  checkpoints + eval results on disk
```

After reading the docs, an agent can:

- build a model and a trainer from a config,
- write an eval or reuse one, and hook it into training,
- turn any audio data into the standard format, then filter and mix it,
- publish checkpoints and score them again later.

The test for this: give a fresh agent the docs without `src/` and set it a real task. Each
time it needs the source, or a command fails for a reason the docs do not explain, that is
a bug.

## What "easy to use" means here

1. **One config file describes one whole run.** No required setting lives only in a
   command-line flag or in Python code. A single run is a queue of one.
2. **Fail before spending GPU time.** Every config is validated before the first run starts.
3. **Files are the interface.** A run folder tells everything about its run.
4. **Rerunning the same command is always safe.** Finished runs are skipped, interrupted ones
   resume, and the folder of a different run is never overwritten. A run whose code or data
   changed is reported, not reused silently.
5. **One bad run never stops the others.**
6. **Errors say what to fix:** the file, the field, the bad value and the allowed values.
7. **Quiet output.** About one line per state change. Logs go to files, because agents pay
   for every line they read.
8. **Easy to extend from outside.** An eval or a data source is a plugin file in the agent's
   own folder. It needs no change to this repo.

## What belongs here, and what does not

| In scope | Out of scope |
|---|---|
| Validating configs, training, resuming, checkpoints | Generating sweeps: another tool writes the config files |
| Running evals, also ones that train on a checkpoint | Comparing runs, statistics, plots, reports, leaderboards |
| A standard audio format, filtering and mixing | Watching runs and deciding when to stop them, for example on collapse |
| Results in a fixed file layout | Renting or managing machines |
| Publishing checkpoints to the Hugging Face Hub | A database, a web UI or a background service |

Outside tools get what they need from the files, and can ask a run to stop with
`realssl stop`. Fix bugs that exist, but do not add machine learning features that nobody
asked for.

## Limits chosen on purpose

These keep the library simple. Only the owner changes them.

- Two GPU modes: many runs on one GPU each, or one run across several GPUs. No general
  scheduler.
- Evals run one after the other while training waits, and each uses one GPU.
- Datasets fit on the local disk. No streaming.

## Before you change something

- **Could it live in a plugin or in another tool?** Then leave it out.
- **Can an agent use it from the docs alone?** Update the page in `docs/guide/` in the same
  pull request.
- **Do today's configs still give the same weights, `config_fingerprint` and run identity?**
  Unless an issue says otherwise, they must. Never weaken a test to make it pass.
- **Does it need a new dependency?** Ask first.
- **Do the tests run without a GPU and without network?** New ones must. Say in the pull
  request what was not tested on a GPU.
- **Does it keep the two packages apart?** `audiossl` must not import `audiotrainer`. Three
  old imports inside functions remain; do not add more.

If an issue disagrees with this page, ask the owner. When the owner decides something new,
update this page.
