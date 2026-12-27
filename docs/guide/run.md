## Stale and stopped runs

After a run starts, `inputs.json` records the SHA-256 of each training plugin
source file and its local Python imports, the data fingerprint, and the SHA-256
of a local `init_from.checkpoint` when configured. Each entry in the code map is
named `<plugin module>:<path relative to that plugin's folder>`, so the same code
in another checkout matches. Plugins that register only evals use the normal
eval result checks. Existing folders without `inputs.json` can still be skipped
or resumed.

Only files inside a plugin's own folder are hashed: the folder of the plugin file
or, for a plugin given by module name, the folder of that module. Local code it
imports from anywhere else, including a parent or sibling package of a module
plugin, is not tracked, and editing it does not make a run stale.

If an input changes, `realssl run` reports `stale` with the changed inputs in
its output and in `queue.json`. It leaves the run folder untouched, continues
with the rest of the queue, and exits nonzero. An unavailable data fingerprint
also reports stale.

A run that has trained nothing yet (no checkpoint and no training result) is
never stale: it starts from step 0 and records the new inputs. So after fixing a
plugin that crashed at startup, `--retry-failed` is enough.

Use `--accept-stale` to record the new inputs and keep a finished result or
resume an unfinished run. Resuming from a checkpoint requires the same data
fingerprint as the checkpoint. Use a new config `name` to train from scratch.

Request a stop with `realssl stop RUN_DIR... --reason "reason"`. The reason is
optional. A deliberately stopped run has state `stopped` in `status.json` and
`realssl status`. A normal rerun skips it, and a queue can succeed with stopped
runs. Use `--resume-stopped` to acknowledge the prior stop request. This starts a
run stopped before training, resumes from `checkpoints/last.pt` if training was
in progress, or continues the eval stage if training already finished. The runner checks
for stale inputs when a stopped run is explicitly resumed. A new stop request
written after queue planning still takes effect. `realssl eval` can
score a stopped run that has a checkpoint.

See [Requesting a stop](monitoring.md) for the command and the boundaries at
which the runner handles requests.
