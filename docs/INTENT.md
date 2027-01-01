# Intent

Read this page and [RULES.md](RULES.md) before you change the library. This page says what
the owner wants. The rules say what makes it true. If your case is not covered, or the two
pages disagree, ask the owner. Only the owner changes them.

> **The code does not meet this standard yet**, and has not been fully checked against it.
> Until it has, do not treat a result as meeting this standard.

## In one sentence

An AI agent that has read only the documentation can run an experiment and write the methods
section of a paper about it with no questions, and the owner can trust the result.

## Who it is for

The library is used almost entirely by AI agents. An agent writes config files, runs one
command and reads files.

"Read no code" is the bar for the documentation, not a ban. An agent that changes the library
reads code.

## What the owner wants

### 1. Correct

Correctness comes before pretty much everything.

The worst failure is not a crash. It is a run that finishes cleanly with wrong numbers:
nobody reads the code, so nobody notices, and the numbers get published.

A method named after a paper is that method. Where it differs, the documentation says how. Each
published method, and each part on its own, is proven. Proven parts may be combined freely: an
EAT objective on another backbone is a normal use, not an exception. A part that has not been
proven is refused unless the config allows it.

### 2. Nothing hidden

Every setting that shapes a result is written in the config, down to epsilons and data types.
The config and the documentation are enough to reproduce the result.

### 3. Reproducible

The same config, seed included, makes the same random choices. Every result says which commit
and which software produced it.

Bit-for-bit identical numbers are not required. They cost too much.

### 4. Results, not conclusions

The library trains and measures. It does not judge what it measured. Analysis happens outside
it. Built-in evals keep the raw records, per example or per token, and put only simple averages
on top. Agents can write their own evals, and are asked to reduce the raw outputs as little as
possible. Reading meaning into them is the job of whoever runs the experiment.

### 5. Clean

Like a clean room: no old code, no outdated documentation, no backwards compatibility.
Whoever needs older behaviour uses an older commit.

The code is highly organised and plain, so that another agent can understand it easily.
Tools that give the same answer every time enforce as much of this as they can.

## The test of success

Give a fresh agent the documentation, without `src/`, and a real task. It must be able to:

- run it,
- say exactly what was computed,
- write the methods section, with every sentence true,
- run it again from the run folder and make the same random choices.

Each time the agent needs the source, has to guess, or writes a sentence that turns out to be
false, that is a bug.

## What it does

```text
folder of run configs  ->  queue  ->  one training run per config  ->  checkpoints + eval records on disk
```

After reading the documentation, an agent can:

- build a model and a training run from a config,
- write an eval or reuse one, and run it during training,
- turn any audio data into the standard format, then filter and mix it,
- publish checkpoints and score them again later.

It should behave like this:

1. **One config file describes one whole run.** A single run is a queue of one.
2. **Fail before spending GPU time.** Every config is validated before the first run starts.
3. **Files are the interface.** A run folder tells everything about its run.
4. **Running the same command again is safe.** Finished runs are skipped, interrupted ones
   resume, and the folder of a different run is never overwritten.
5. **One bad run never stops the others.**
6. **Errors say what to fix:** the file, the field, the bad value and the allowed values.
7. **Quiet output.** About one line per state change. Logs go to files, because agents pay
   for every line they read.
8. **A monitor can wake an agent.** Whenever something fails, is skipped or needs a look, an
   outside tool can see it in the files at once.
9. **Extended from outside.** An eval, data source, objective or model part can be a plugin
   file in the agent's own folder, named by the config.

## What belongs here

| In scope | Out of scope |
|---|---|
| Validating configs, training, resuming, saving checkpoints | Generating sweeps: another tool writes the config files |
| Running evals, also ones that train on a checkpoint | Comparing runs, statistics, plots, reports, leaderboards |
| A standard audio format, filtering and mixing | Choosing a best checkpoint, or stopping a run because of its metrics |
| Raw records and results in a fixed file layout | Renting or managing machines |
| Publishing checkpoints to the Hugging Face Hub | A database, a web UI or a background service |
| The `realssl` command and config files | A Python API for running training or evals |

Outside tools get what they need from the files, and can ask a run to stop with
`realssl stop`. Fix bugs that exist, but do not add machine learning features that nobody
asked for.

## Limits chosen on purpose

These keep the library simple.

- Two GPU modes: many runs on one GPU each, or one run across several GPUs. No general
  scheduler.
- Evals run one after the other while training waits, and each uses one GPU.
- Datasets fit on the local disk. No streaming.

## What the promise does not cover

Say these out loud when they matter to a claim.

- **Identical digits.** A rerun makes the same random choices, but GPU arithmetic can still
  change the numbers, and over a long run the difference can grow.
- **Long training runs.** Training is proven against its source over a few steps. Published
  scores are checked with released weights. Full pretraining runs are not repeated.
- **Another environment.** With different hardware or dependency versions the library warns
  and records it. It does not promise the same numbers.
- **New combinations.** Published methods are checked whole, and parts are checked one by one.
  A new combination of parts is assumed to work, and is not compared with any source.
- **Plugins.** The library records a plugin's source. It does not vouch for what it computes.
- **Your experiment design.** Which data you score on, how you tune an eval, how many seeds you
  run and what you compare against are recorded, not judged. A trustworthy result still needs a
  sound experiment.
