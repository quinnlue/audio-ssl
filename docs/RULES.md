# Rules

These rules make [INTENT.md](INTENT.md) true. They bind every change to this repository.

- **This is the standard, not a description of today's code.** The code does not meet all of
  it, and many of the checks named here do not exist yet. New work follows the rules. Where
  old code falls short, fix the code or record the gap; do not soften the rule.
- **Only the owner changes the rules** (P1).
- **Checked by** says what catches a broken rule: a **tool** (a check that gives the same
  answer every time), a **test**, or **review** (an agent or the owner reading the change).

## How the intent is guaranteed

| The intent | Rules |
|---|---|
| Correct | [Correctness](#correctness), [Testing](#testing) |
| Nothing hidden | [Configs and inputs](#configs-and-inputs) |
| Reproducible | [Reproducibility](#reproducibility) |
| Results, not conclusions | [Results](#results) |
| Clean and easy for agents | [Code](#code) |
| The documentation is enough | [Documentation](#documentation) |
| It stays that way | [Process](#process) |

## Correctness

**C1. Correctness comes first.** It wins over speed, convenience, short configs and
compatibility. *Checked by: review.*

**C2. Everything that computes numbers is proven against something outside this library.**

- Each published method, built from a config, matches its source (C3).
- Each part, and each option of a part, passes its own tests: audio processing, tokenizing,
  positional encoding, encoder, masking, augmentation, loss, optimizer parameter groups,
  schedule, teacher updates and eval metrics.
- Parts that pass their own tests are assumed to work together. A new combination, such as an
  EAT objective on another backbone, needs no proof and no permission.

`docs/PROOFS.md` lists every method and part with its source, the source's commit, the test
that proves it, and the commit on which that test last ran. A skipped test proves nothing.
*Checked by: test (T2; every method and part is listed).*

**C3. The source of truth is the authors' code at a pinned commit.** Where there is none,
it is a canonical implementation, made to be extremely easy to verify:

- written from the paper, or the owner's description, by an agent that has not read ours,
- imports nothing from this library,
- one short file that reads from top to bottom, with no clever abstractions,
- each step names the equation or section it implements.

*Checked by: tool (no library imports); review.*

**C4. A paper's name is a promise.** A method, model or preset named after a paper matches the
paper or the authors' code. Where those two differ, its page says which one is followed.
Every difference is listed on that page, with the config field that controls it.
*Checked by: test; review.*

**C5. Unproven is refused.** A method, part or option without proof (C2) fails validation
unless the config allows it explicitly, and the run records that it was allowed. A new
combination of proven parts is not unproven. A plugin is never proven: naming it in the config
is the permission, and the run records it as a plugin. *Checked by: test.*

**C6. Fail loudly.** No silent fallback. A bad value, a missing input or an unexpected state
stops the run with an error that names the file, the field, the bad value and the allowed
values. Never catch an error in order to carry on differently.

- An error is contained in three places only. A failed run does not stop the queue. A failed
  eval and a failed upload do not stop training. Each is recorded, raises an alert (O4), and
  keeps that run from being marked `completed`.
- Anything that skips work, such as a step with a non-finite loss, happens only if the config
  asks for it, and every skip is recorded.

*Checked by: tool (no broad `except` outside named places); test.*

**C7. A fix that changes numbers is made in the open.** No switch keeps the old behaviour.
Add an entry to `docs/CORRECTIONS.md` (create it with the first one): what was wrong, which
configs it affected and the commit that fixed it. That is how old results are recognised.
*Checked by: review.*

**C8. Padding has no hidden effect.** Matching the source comes first: where the source lets
padding change a result, so does ours. That part declares it, its page says so, and
`realssl check` and the run warn about it. Any other effect of padding is a bug.
*Checked by: test.*

## Configs and inputs

**H1. One route.** Training and evals run only through the `realssl` command and config
files. There is no supported Python entry point: no passing in a built model, no
caller-driven updates, no callbacks added from outside. Plugins are files named in the
config. *Checked by: test; review.*

**H2. Everything is written out.** Config classes are frozen, keyword-only dataclasses with no
default values. A missing or unknown field is an error. A feature that is off is written as
off. Function parameters have no default for anything that can change a result.
*Checked by: tool (custom check); test.*

**H3. Every choice is a field.** Any number, data type or option that can change a result, and
that someone could reasonably set differently, is a config field: hyperparameters, epsilons,
data types, filter settings, normalisation statistics, initialisation scales, thresholds.
Numbers that are part of a formula itself, such as the 2 in a square, stay in the code. So may
numbers that cannot change a result, such as a timeout. *Checked by: tool (custom check for
number literals); review.*

**H4. Every field does what it says.** Each field is declared as one that changes results or
one that must not, such as the number of data loading workers. A test proves each: changing the
first kind changes the weights or outputs, changing the second kind changes neither. The test
also proves that the effect is the one the field's page describes: a frozen backbone, for
example, gets no updates and no dropout. No field is ever accepted and ignored. A setting that
applies only when another is on lives inside that other setting's block. *Checked by: test.*

**H5. Nothing else goes in.** No environment variable, command-line flag, detected value (such
as device or precision) or network lookup may change what is computed. A flag or variable may
say where files go and which GPUs to use. *Checked by: tool (custom check); test.*

**H6. Named content is pinned.** For data, weights, outside code and plugins, the config gives
the hash, and for anything downloaded the exact revision. Each file is hashed the first time a
run reads it, and a mismatch stops the run. A large dataset is not hashed in full before every
start. Plugin source is copied into the run folder. *Checked by: test.*

## Reproducibility

**R1. The seed fixes every random choice.** The same commit and config, seed included, give
the same starting weights, data order, crops, augmentations, masks and dropout, however many data
loading workers there are, however often you log or evaluate, and whether or not the run was
stopped and resumed. Final digits may still differ on a GPU. *Checked by: test.*

**R2. Randomness comes only from the seed.** Every random draw uses a generator derived from
the config's seed. Where PyTorch offers only its global generator, as for dropout, the library
seeds it and saves and restores its state. Nothing is seeded from the time, the operating
system or whatever ran before. *Checked by: tool (custom check); test.*

**R3. Every result says what produced it.** Each training result and eval result carries, or
points to in its run folder:

- the library commit,
- every installed package with its version, and a hash of that list and of `uv.lock`,
- the Python, CUDA and driver versions, and the hardware,
- the full config,
- the hashes of data, weights, outside code and plugins.

*Checked by: test.*

**R4. No uncommitted code in a result.** A run or eval refuses to start if the library has
uncommitted changes, or if its commit cannot be determined. Static checks, tests and
`realssl check` do run on uncommitted code, so that an agent can use them before it commits. A
run started by a test says so in its records and is never a result. *Checked by: test.*

**R5. Refuse a different input or commit, warn on a different environment.**

- Data, weights, outside code or a plugin that does not match its hash: refuse.
- Resuming a run with another library commit: refuse. One commit trains one run.
- Another PyTorch or dependency version, or other hardware: warn, and record it in the result.
- Scoring a saved checkpoint with another commit is allowed, and both commits are recorded.
  If that code cannot load it exactly, it refuses. No code translates checkpoints or configs
  written by an older version of this library. Importing weights that other people published,
  such as the authors' own, is a feature and not covered by this.

*Checked by: test.*

## Results

**O1. Measure, do not judge.** No best checkpoint, no monitored metric, no early stopping, no
collapse detection, no comparison between runs, no statistics, plots or leaderboards.
Checkpoints are saved on the schedule in the config. *Checked by: test; review.*

**O2. Reduce as little as possible.** Analysis happens outside this library.

- An agent can write its own eval as a plugin and save any records from it. The guide asks it
  to save the raw outputs and to summarise as little as possible. That is advice: the library
  does not check it.
- Every built-in eval saves one record per scored example, or per token or frame where the task
  scores those.
- A number that exists only for a batch, such as a loss over the whole batch, is recorded per
  batch with the batch's size.
- Training metrics are recorded for every optimizer step.
- A built-in summary is a simple average or count that can be recomputed from the records. Its
  page gives the formula. An average over examples or tokens weights each of them once, not
  each batch once.

*Checked by: test.*

**O3. Files are documented.** Every file and field in a run folder is documented, and a test
fails on an undocumented one. *Checked by: test.*

**O4. Everything that needs a look raises an alert.** A monitor outside this library wakes
agents, so it must be able to find every problem in one documented place, without reading logs.

- A failed run, eval or upload, a skipped step and every warning each write one alert when they
  happen. It has a fixed code, the time, the run, the step and a message.
- A process that was killed or hangs cannot write an alert. The run's status shows when it last
  made progress, so that a monitor can tell.

*Checked by: test (each kind of alert).*

## Code

**K1. Plain over clever.** Write the obvious version. There is one way to do each thing. No
layer that only passes things on, and no abstraction before it has two real uses.
*Checked by: review.*

**K2. Clean room.** No unused code, commented-out code, `TODO` notes, deprecated paths,
aliases, version switches or migration code. Removed means deleted. An old config or
checkpoint is wrong like any other wrong input, and is refused.
*Checked by: tool (unused code, notes); review.*

**K3. One map.** Each thing lives in one place. Things of the same kind sit together and have
the same shape: same file names, same class layout. `audiossl` (models, objectives, data,
config) never imports `audiotrainer` (training, evals, runs), not even inside a function.
*Checked by: tool (import rules); review.*

**K4. Every static check passes with no errors:**

| Check | Tool |
|---|---|
| Formatting | `ruff format` |
| Lint | `ruff check` |
| Types, strict | `mypy --strict` |
| Package boundaries | `import-linter` |
| Unused code | `vulture` |
| File length, config shape, number literals, outside inputs, broad `except` | checks written in this repository |

Tool versions are pinned. One command runs all checks and CPU tests, it runs on every pull
request, and a pull request that fails it is not merged. *Checked by: tool.*

**K5. Size limits.** At most 500 lines per file, a cyclomatic complexity of 10, and 100
characters per line. Functions have no length limit: one that follows a paper step by step is
easier to verify in one piece. *Checked by: tool.*

**K6. Types and shapes.** Every function is fully typed. Every tensor that crosses a function
boundary states its shape, and what its mask means, in the docstring. Use `B` batch, `S`
samples, `T` time, `F` frequency, `N` tokens, `D` model width. Masks mean the same thing
everywhere: in a validity mask `True` means valid, and in a selection mask `True` means
selected. The docstring says which kind it is, and selected for what. *Checked by: tool
(types); review (shapes, masks).*

**K7. Say what and why.** Every module, class and public function has a docstring saying what
it computes, and citing the equation where it implements one. Comments say why, not what.
*Checked by: tool (docstrings present); review.*

**K8. No silent exceptions to a check.** A `noqa` or `type: ignore` names the exact check and
gives the reason on that line. Turning a check off for a file or the project needs the owner
(P2). *Checked by: tool.*

## Documentation

**D1. The documentation is enough.** An agent can use the library, know exactly what a config
computes and write the methods section without reading source. *Checked by: for every method,
and again when it changes, an agent with only the documentation writes the methods section, and
a second agent checks every sentence against the code.*

**D2. Every method has a page** with: what it computes, as equations in order; every config
field and its effect; every difference from the paper; what proves it (test, source and
commit); and what is not proven. *Checked by: test (page exists, every field listed); review.*

**D3. A document that disagrees with the code is a bug.** Behaviour and documentation change
in the same pull request. *Checked by: test; review.*

**D4. Describe only what exists.** No history, plans or removed features. The exceptions are
`CORRECTIONS.md`, which is history on purpose, and a list of gaps between the code and these
rules, which is deleted once empty.
*Checked by: review.*

**D5. Generate and run.** The field reference is generated from the code, and every example
runs in a test. *Checked by: test.*

**D6. Short, plain English.** *Checked by: review.*

## Testing

**T1. A test needs a source of truth that is not our code:** the paper, the authors' code, a
canonical implementation, or a promise made in these rules. Running our code and copying what
came out proves nothing, except that it has not changed (T6). A formula written inside a test
and fed with our own intermediate outputs is not a source either. *Checked by: review.*

**T2. Four layers.**

| Layer | What it compares or promises |
|---|---|
| Reference | Every published method, built from a config, against its source (C3): outputs, loss, gradients, and the weights after several steps with the real optimizer and schedule. Every part and option alone, against its source |
| Behaviour | A clip's result does not depend on the rest of its batch, unless the method defines it so and its page says so. Padding has only the effects its part declares (C8). R1 holds. Every field passes H4. Every refusal refuses, with its message |
| Whole run | Each kind of config goes through `realssl` on synthetic audio, and every file and field of the run folder is checked |
| Published score | Released weights on a public dataset, with the published protocol, reach the paper's number within a tolerance written down before the first run |

**T3. When they run.**

- Reference, behaviour and whole-run tests: on every change, on a CPU.
- Published-score tests that the change can affect: before merging it, on a GPU. Renting one
  needs the owner's yes. A change whose CPU outputs are bit-identical to before does not need
  them. Several changes may share one GPU run, on a branch that holds all of them.
- The pull request records what ran and what it showed.

*Checked by: tool; review.*

**T4. Nothing is skipped.** No skipped tests and no expected failures. Reference code, weights
and data are pinned and fetched by a setup step, and tests use no network. GPU tests are a
separate set that is run whole, not skipped on a CPU. If a test is skipped anyway, merging that
commit shows a large warning that names the commit and every skipped test.
*Checked by: tool; test.*

**T5. Tests are tested.** A mutation tool (`mutmut`) breaks the code that computes numbers,
one change at a time, and some test must fail. A change that survives gets a new test, or a
written reason why it cannot alter any result. Run it on changed numeric code before merging.
*Checked by: tool; review of the reasons.*

**T6. Expected numbers are frozen.** Stored outputs, tolerances, published scores and
canonical implementations change only with the owner's yes. A stored output shows that
something changed, never that it is right. *Checked by: tool; review.*

**T7. A bug fix brings a test** that fails without the fix and, where possible, catches other
bugs of the same kind. *Checked by: review.*

## Process

**P1. Only the owner changes the rules.** An agent edits `INTENT.md`, this page, or a check
that enforces them only when the owner says so. An agent that thinks a rule is wrong says so,
and follows it meanwhile.

**P2. Weakening a check is changing a rule.** Turning off a check, loosening a limit or
tolerance, adding an exclusion, removing a test of behaviour that still exists, or changing an
expected number needs the owner's yes.

**P3. Merging into `main` needs the owner's yes.** Ask in batches: collect merges, changed
expected numbers and exclusions into one request, each with its evidence.

**P4. Ask when unsure.** If a task conflicts with a rule, or no rule covers a case that could
change results, ask the owner.

**P5. No new dependency without the owner's yes.**

**P6. Report plainly.** Every pull request says what was checked, what was not, what failed,
and whether any result changes.

*Process rules are checked by: review.*
