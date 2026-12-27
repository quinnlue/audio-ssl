"""Stale input reporting and checkpoint-safe, file-based stops."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from audiossl.modelling.model import AudioModel
from audiotrainer.callbacks.validation import ValidationCallback
from audiotrainer.plugins import load_plugins, plugin_code_files, plugin_code_hashes
from audiotrainer.runs import execute, queue
from audiotrainer.runs.cli import main
from audiotrainer.runs.execute import Action, execute_run, inspect_run, plan_run
from audiotrainer.runs.files import write_json_atomic
from audiotrainer.runs.spec import load_run_spec
from audiotrainer.runs.stop import request_stop

from tests.runs.test_run_recovery import write_config


def _read(path: Path):
    return json.loads(path.read_text())


def _update(path: Path, **changes):
    payload = _read(path)
    payload.update(changes)
    write_json_atomic(path, payload)


def _snapshot(path: Path):
    return {file.relative_to(path): (file.stat().st_mtime_ns, file.read_bytes())
            for file in path.rglob("*") if file.is_file()}


def _run(config: Path, run_dir: Path, **flags):
    return execute_run(load_run_spec(config), run_dir, device="cpu", **flags)


def _cli(*args: str | Path) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)]
    with subprocess.Popen(
        command, env={**os.environ, "OMP_NUM_THREADS": "1"}, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=10)
            raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _score_plugin(path: Path) -> Path:
    path.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "from audiotrainer.runs.stop import request_stop\n"
        "@register_eval('controlled_stop_score', overwrite=True)\n"
        "class Score(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        marker = ctx.run_dir / 'arm-stop'\n"
        "        if marker.exists():\n"
        "            marker.unlink()\n"
        "            request_stop(ctx.run_dir, 'monitor threshold')\n"
        "        return {'score': 1.0}\n"
    )
    return path


def test_registry_classification_and_recursive_files(tmp_path, monkeypatch):
    package = tmp_path / "issue14_package"
    package.mkdir()
    init = package / "__init__.py"
    init.touch()
    plugin = package / "plugin.py"
    helper = package / "helper.py"
    deeper = package / "deeper.py"
    helper.write_text("from . import deeper\n")
    deeper.write_text("from . import helper\n")
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "from audiossl.config import register_config\n"
        "from audiossl.modelling.registry import OBJECTIVES\n"
        "from dataclasses import dataclass\n"
        "from typing import Literal\n"
        "@register_config('objective')\n"
        "@dataclass(frozen=True)\n"
        "class ObjectiveConfig:\n"
        "    type: Literal['issue14_local_objective'] = 'issue14_local_objective'\n"
        "@OBJECTIVES.register('issue14_local_objective')\n"
        "class Objective: pass\n"
        "@register_eval('issue14_mixed')\n"
        "class Mixed(Eval): pass\n"
        "def local_import():\n"
        "    from . import helper\n"
    )
    eval_plugin = _score_plugin(tmp_path / "issue14_eval_only.py")
    passive = tmp_path / "issue14_passive.py"
    passive.write_text("# Registers nothing\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    records = load_plugins(["issue14_package.plugin", eval_plugin.name, passive.name], tmp_path)
    assert [record.eval_only for record in records] == [False, True, False]
    assert set(plugin_code_files(records, training_only=True)) == {init, plugin, helper, deeper, passive}
    before = plugin_code_hashes(records)
    deeper.write_text("from . import helper\n# another edit\n")
    after = plugin_code_hashes(records)
    assert {path for path in before if before[path] != after[path]} == {deeper}


def test_queue_reports_plugin_staleness_without_changing_folder(tmp_path, capsys):
    plugin = tmp_path / "issue14_train_entry.py"
    helper = tmp_path / "issue14_train_helper.py"
    plugin.write_text("def deferred():\n    import issue14_train_helper\n")
    helper.write_text("VALUE = 1\n")
    eval_plugin = _score_plugin(tmp_path / "issue14_train_eval.py")
    cfg = write_config(tmp_path / "train.json", name="train", max_steps=2)
    _update(cfg, plugins=[plugin.name, eval_plugin.name])
    out = tmp_path / "runs"
    run_dir = out / "train"
    assert _run(cfg, run_dir)[1] == 0
    inputs = _read(run_dir / "inputs.json")
    names = {f"{plugin.stem}:{path.name}" for path in (plugin, helper)}
    assert set(inputs["code"]) == names

    with eval_plugin.open("a") as fp:
        fp.write("# eval edit\n")
    assert plan_run(load_run_spec(cfg), run_dir) == Action.SKIP
    legacy_inputs = run_dir / "inputs.json"
    legacy_inputs.unlink()
    plugin.write_text(plugin.read_text() + "# plugin edit\n")
    assert plan_run(load_run_spec(cfg), run_dir) == Action.SKIP
    write_json_atomic(legacy_inputs, inputs)
    assert plan_run(load_run_spec(cfg), run_dir) == Action.STALE
    helper.write_text("VALUE = 200\n")
    before = _snapshot(run_dir)
    other = write_config(tmp_path / "other.json", name="other", max_steps=1)
    stale_run = _cli("run", cfg, other, "--out", out, "--cpu", "--json")
    assert stale_run.returncode == 1, stale_run.stderr
    rows = [json.loads(line) for line in stale_run.stdout.splitlines()]
    stale = next(row for row in rows if row.get("state") == "stale")
    expected = {f"plugin {name}" for name in names}
    assert set(stale["changes"]) == expected
    summary = {row["name"]: row for row in _read(out / "queue.json")["runs"]}
    assert set(summary["train"]["changes"]) == expected
    assert summary["other"]["state"] == "completed"
    assert _snapshot(run_dir) == before

    assert main(["run", str(cfg), "--out", str(out), "--cpu"]) == 1
    assert "train: stale" in capsys.readouterr().out
    accepted = _cli("run", cfg, "--out", out, "--cpu", "--accept-stale")
    assert accepted.returncode == 0, accepted.stderr
    after = _snapshot(run_dir)
    assert {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)} == {
        Path("inputs.json")
    }


def test_checkpoint_and_data_changes_and_interrupted_acceptance(tmp_path, monkeypatch):
    cfg = write_config(tmp_path / "seed.json", max_steps=1)
    seed_dir = tmp_path / "seed"
    assert _run(cfg, seed_dir)[1] == 0
    checkpoint = seed_dir / "checkpoints" / "last.pt"
    plugin = tmp_path / "issue14_fingerprint_source.py"
    plugin.write_text(
        "from pathlib import Path\n"
        "from audiotrainer.plugins import register_data\n"
        "from audiotrainer.synthetic_data import SyntheticDataSource\n"
        "@register_data('issue14_fingerprint')\n"
        "class Source(SyntheticDataSource):\n"
        "    fingerprint_file: str\n"
        "    def fingerprint(self):\n"
        "        return Path(self.fingerprint_file).read_text()\n"
    )
    data_file = tmp_path / "fingerprint"
    data_file.write_text("original fingerprint")
    cfg = write_config(tmp_path / "init.json", max_steps=4)
    data = _read(cfg)["data"] | {"type": "issue14_fingerprint", "fingerprint_file": str(data_file)}
    _update(cfg, plugins=[plugin.name], init_from={"checkpoint": str(checkpoint)}, data=data)
    finished = tmp_path / "finished"
    interrupted = tmp_path / "interrupted"
    assert _run(cfg, finished)[1] == 0
    manifest = _read(finished / "inputs.json")
    assert manifest["data_fingerprint"] == "original fingerprint"
    assert _read(finished / "attempts" / "0001.json")["init_checkpoint_sha256"] == manifest["init_checkpoint_sha256"]
    assert len(manifest["init_checkpoint_sha256"]) == 64

    hook = execute._InterruptCallback.on_optimizer_step

    def interrupt(callback, state, ctx):
        callback._stop.requested = True
        hook(callback, state, ctx)

    with monkeypatch.context() as patch:
        patch.setattr(execute._InterruptCallback, "on_optimizer_step", interrupt)
        assert _run(cfg, interrupted)[1] == 4

    # A valid checkpoint at the same path, with identical model weights.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.save(payload | {"extra_metadata": "replaced"}, checkpoint)
    spec = load_run_spec(cfg)
    assert inspect_run(spec, finished).changes == ("init_from.checkpoint",)
    data_file.write_text("changed fingerprint")
    before = _snapshot(interrupted)
    blocked = inspect_run(spec, interrupted, accept_stale=True)
    assert blocked.action == Action.STALE
    assert blocked.changes == ("data fingerprint", "init_from.checkpoint")
    assert "cannot resume" in blocked.error
    assert _run(cfg, interrupted, accept_stale=True)[1] != 0
    assert _snapshot(interrupted) == before

    result, code = _run(cfg, finished, accept_stale=True)
    assert code == 0 and result.data_fingerprint == "original fingerprint"
    assert _read(finished / "inputs.json")["data_fingerprint"] == "changed fingerprint"
    data_file.write_text("original fingerprint")
    with plugin.open("a") as fp:
        fp.write("# safe training code edit\n")
    assert plan_run(spec, interrupted) == Action.STALE
    assert _run(cfg, interrupted, accept_stale=True)[1] == 0
    assert _read(interrupted / "attempts" / "0002.json")["resumed_from_optimizer_step"] == 1

    data_file.write_text("")
    _update(finished / "inputs.json", data_fingerprint="")
    assert plan_run(spec, finished) == Action.STALE
    assert plan_run(spec, finished, accept_stale=True) == Action.STALE
    data_file.unlink()
    assert plan_run(spec, finished) == Action.STALE


def test_legacy_interrupted_and_unknown_state(tmp_path):
    cfg = write_config(tmp_path / "config.json", max_steps=2)
    run_dir = tmp_path / "run"
    assert _run(cfg, run_dir)[1] == 0
    (run_dir / "inputs.json").unlink()
    (run_dir / "result.json").unlink()
    _update(run_dir / "status.json", state="future-state")
    before = _snapshot(run_dir)
    assert plan_run(load_run_spec(cfg), run_dir) == Action.INVALID
    assert _run(cfg, run_dir)[1] != 0
    assert _snapshot(run_dir) == before
    (run_dir / "checkpoints" / "model.safetensors").unlink()
    _update(run_dir / "status.json", state="interrupted")
    assert plan_run(load_run_spec(cfg), run_dir) == Action.RESUME
    assert _run(cfg, run_dir)[1] == 0
    assert _read(run_dir / "attempts" / "0002.json")["resumed_from_optimizer_step"] == 2


@pytest.mark.parametrize("devices", [1, 2])
def test_stop_before_queue_launch_and_resume(tmp_path, monkeypatch, devices):
    cfg = write_config(tmp_path / "config.json", name="queued", max_steps=2)
    _update(cfg, devices=devices)
    out = tmp_path / "runs"
    run_dir = out / "queued"
    schedule = queue.run_jobs

    def request_after_planning(jobs, slots, **kwargs):
        assert len(jobs) == 1
        assert main(["stop", str(run_dir), "--reason", "before launch"]) == 0
        outcomes, signal = schedule(jobs, slots, **kwargs)
        assert not outcomes[0].started
        return outcomes, signal

    with monkeypatch.context() as patch:
        patch.setattr(queue, "run_jobs", request_after_planning)
        # Even --resume-stopped must honor a new request after planning.
        assert main(["run", str(cfg), "--out", str(out), "--cpu", "--resume-stopped"]) == 0
    status = _read(run_dir / "status.json")
    assert (status["state"], status["attempt"], status["stop_reason"]) == ("stopped", 0, "before launch")
    assert not (run_dir / "attempts").exists()
    before = _snapshot(run_dir)
    assert main(["run", str(cfg), "--out", str(out), "--cpu"]) == 0
    assert _snapshot(run_dir) == before

    resumed = _cli("run", cfg, "--out", out, "--cpu", "--resume-stopped")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _read(run_dir / "status.json")["state"] == "completed"
    assert not (run_dir / "stop_requested.json").exists()


def test_stop_during_startup(tmp_path, monkeypatch):
    cfg = write_config(tmp_path / "config.json")
    run_dir = tmp_path / "run"
    build = execute._build_trainer

    def build_and_stop(*args, **kwargs):
        trainer = build(*args, **kwargs)
        request_stop(run_dir, "trainer startup")
        return trainer

    monkeypatch.setattr(execute, "_build_trainer", build_and_stop)
    result, code = _run(cfg, run_dir)
    assert code == 0 and result.state == "stopped" and result.optimizer_steps == 0
    assert result.stop_reason == "trainer startup"
    assert not (run_dir / "checkpoints" / "last.pt").exists()


def test_stop_during_validation(tmp_path, monkeypatch):
    cfg = write_config(tmp_path / "config.json", max_steps=5)
    _update(cfg, data=_read(cfg)["data"] | {"num_val_examples": 4}, run={
        "evaluation": {"every_n_steps": 2, "at_train_end": False},
    })
    run_dir = tmp_path / "run"
    validate = ValidationCallback._run_validation

    def validate_and_stop(callback, state):
        request_stop(run_dir, "validation")
        validate(callback, state)

    monkeypatch.setattr(ValidationCallback, "_run_validation", validate_and_stop)
    result, code = _run(cfg, run_dir)
    assert code == 0 and result.state == "stopped"
    assert result.optimizer_steps == 2 and result.final_val_metrics
    assert (run_dir / "checkpoints" / "last.pt").is_file()


def test_stop_during_final_evals_and_explicit_eval(tmp_path):
    cfg = write_config(tmp_path / "config.json", name="evals", max_steps=2)
    plugin = _score_plugin(tmp_path / "issue14_final_eval.py")
    _update(cfg, plugins=[plugin.name], evals=[
        {"type": "controlled_stop_score", "name": "first"},
        {"type": "controlled_stop_score", "name": "second"},
    ])
    out = tmp_path / "runs"
    run_dir = out / "evals"
    run_dir.mkdir(parents=True)
    (run_dir / "arm-stop").touch()
    result, code = _run(cfg, run_dir)
    assert code == 0 and result.state == "stopped"
    assert set(result.evals) == {"first"}
    assert not (run_dir / "evals" / "second.json").exists()
    assert _read(run_dir / "status.json")["training_finished"]
    checkpoint = (run_dir / "checkpoints" / "last.pt").read_bytes()
    request = tmp_path / "eval.json"
    write_json_atomic(request, {"type": "controlled_stop_score", "name": "manual", "plugins": [str(plugin)]})
    manual = _cli("eval", run_dir, "--eval", request, "--cpu")
    assert manual.returncode == 0, manual.stdout + manual.stderr
    assert _read(run_dir / "status.json")["state"] == "stopped"
    assert (run_dir / "evals" / "manual.json").is_file()
    result, code = _run(cfg, run_dir, resume_stopped=True)
    assert code == 0 and result.state == "completed"
    assert set(result.evals) == {"first", "second", "manual"}
    assert _read(run_dir / "status.json")["attempt"] == 1
    assert (run_dir / "checkpoints" / "last.pt").read_bytes() == checkpoint


@pytest.mark.parametrize("devices", [1, 2])
def test_stop_during_training_resume_matches_uninterrupted(tmp_path, devices, capsys):
    cfg = write_config(tmp_path / "config.json", name="resume", max_steps=5)
    plugin = _score_plugin(tmp_path / f"issue14_ddp_score_{devices}.py")
    _update(cfg, devices=devices, plugins=[plugin.name], evals=[
        {"type": "controlled_stop_score", "name": "score", "every_n_steps": 2},
    ])
    if devices == 2:
        initial = tmp_path / "initial.pt"
        model = AudioModel(load_run_spec(cfg).train.model)
        torch.save({"model_state": model.state_dict()}, initial)
        _update(cfg, init_from={"checkpoint": str(initial)})
    out = tmp_path / "stoppable"
    run_dir = out / "resume"
    run_dir.mkdir(parents=True)
    (run_dir / "arm-stop").touch()
    stopped = _cli("run", cfg, "--out", out, "--cpu")
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    status = _read(run_dir / "status.json")
    assert (status["state"], status["optimizer_step"], status["stop_reason"]) == (
        "stopped", 2, "monitor threshold",
    )
    assert not (run_dir / "evals" / "score.json").exists()
    if devices == 2:
        digest = _read(run_dir / "inputs.json")["init_checkpoint_sha256"]
        assert len(digest) == 64
        assert _read(run_dir / "attempts" / "0001.json")["init_checkpoint_sha256"] == digest
    assert main(["status", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "stopped"
    resumed = _cli("run", cfg, "--out", out, "--cpu", "--resume-stopped")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _read(run_dir / "attempts" / "0002.json")["resumed_from_optimizer_step"] == 2
    assert not (run_dir / "stop_requested.json").exists()

    baseline = tmp_path / "uninterrupted"
    full = _cli("run", cfg, "--out", baseline, "--cpu")
    assert full.returncode == 0, full.stdout + full.stderr
    actual = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    expected = torch.load(baseline / "resume/checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert actual["optimizer_step"] == expected["optimizer_step"] == 5
    assert actual["config_fingerprint"] == expected["config_fingerprint"]
    assert actual["model_state"].keys() == expected["model_state"].keys()
    for key, value in expected["model_state"].items():
        torch.testing.assert_close(actual["model_state"][key], value, rtol=0, atol=0)


def test_relative_init_from_is_hashed_beside_its_config(tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    cfg = write_config(folder / "config.json", max_steps=1)
    model = AudioModel(load_run_spec(cfg).train.model)
    torch.save({"model_state": model.state_dict()}, folder / "seed.pt")
    _update(cfg, init_from={"checkpoint": "seed.pt"})
    run_dir = tmp_path / "run"
    result, code = _run(cfg, run_dir)
    assert code == 0, result.error
    digest = hashlib.sha256((folder / "seed.pt").read_bytes()).hexdigest()
    assert _read(run_dir / "inputs.json")["init_checkpoint_sha256"] == digest
    assert plan_run(load_run_spec(cfg), run_dir) == Action.SKIP


def test_helper_symlinked_out_of_the_plugin_folder_is_hashed(tmp_path):
    folder = tmp_path / "plugins"
    folder.mkdir()
    target = tmp_path / "shared_source.py"
    target.write_text("VALUE = 1\n")
    helper = folder / "issue14_linked_helper.py"
    helper.symlink_to(target)
    plugin = folder / "issue14_linked_entry.py"
    plugin.write_text("import issue14_linked_helper\n")
    records = load_plugins([plugin.name], folder)
    before = plugin_code_hashes(records, training_only=True)
    assert set(before) == {plugin, helper}
    target.write_text("VALUE = 2\n")
    after = plugin_code_hashes(records, training_only=True)
    assert after[helper] != before[helper]


@pytest.mark.parametrize("ended", ["completed", "failed", "evals_failed"])
def test_stop_after_a_run_ended_leaves_it_alone(tmp_path, monkeypatch, ended):
    out = tmp_path / "runs"
    run_dir = out / "ended"
    cfg = write_config(tmp_path / "config.json", name="ended", max_steps=1)
    if ended == "evals_failed":
        plugin = tmp_path / "issue14_raising_eval.py"
        plugin.write_text(
            "from audiotrainer.evals import Eval, register_eval\n"
            "@register_eval('issue14_raises')\n"
            "class Raises(Eval):\n"
            "    def run(self, model, ctx):\n"
            "        raise RuntimeError('broken eval')\n"
        )
        _update(cfg, plugins=[plugin.name], evals=[{"type": "issue14_raises", "name": "score"}])
    with monkeypatch.context() as patch:
        if ended == "failed":
            def broken(*args, **kwargs):
                raise RuntimeError("broken trainer")
            patch.setattr(execute, "_build_trainer", broken)
        _run(cfg, run_dir)
    assert _read(run_dir / "status.json")["state"] == ended
    request_stop(run_dir, "too late")
    before = _snapshot(run_dir)
    expected = 0 if ended == "completed" else 1
    spec = load_run_spec(cfg)

    # Both the queue and a lone worker, including a request that lands after planning.
    queue.stop_queued_run(spec, run_dir)
    assert plan_run(spec, run_dir) == (
        Action.SKIP if ended == "completed" else Action.NEEDS_RETRY_FLAG
    )
    assert main(["run", str(cfg), "--out", str(out), "--cpu"]) == expected
    result, code = _run(cfg, run_dir)
    assert result.state == ended and code == {"completed": 0, "failed": 1, "evals_failed": 3}[ended]
    after = _snapshot(run_dir)
    after.pop(Path("run.lock"), None)
    before.pop(Path("run.lock"), None)
    assert after == before

    if ended == "completed":
        # Nothing left to launch even when the operator records new inputs.
        _update(run_dir / "inputs.json", data_fingerprint="older")
        result, code = _run(cfg, run_dir, accept_stale=True)
        assert code == 0 and result.state == "completed"
        assert _read(run_dir / "status.json")["state"] == "completed"
        # A missing eval is work the request still prevents.
        plugin = _score_plugin(tmp_path / "issue14_late_eval.py")
        _update(cfg, plugins=[plugin.name], evals=[{"type": "controlled_stop_score", "name": "new"}])
        assert plan_run(load_run_spec(cfg), run_dir) == Action.STOPPED
    else:
        assert inspect_run(spec, run_dir, retry_failed=True).action == Action.STOPPED
        assert main(["run", str(cfg), "--out", str(out), "--cpu", "--retry-failed"]) == 0
        assert _read(run_dir / "status.json")["state"] == "stopped"


@pytest.mark.parametrize("first", ["helper", "aggregate"])
def test_eval_aggregator_is_eval_only_in_either_plugin_order(tmp_path, first):
    helper = _score_plugin(tmp_path / f"issue14_ev_{first}.py")
    helper.write_text(helper.read_text().replace("controlled_stop_score", f"issue14_ev_{first}"))
    aggregate = tmp_path / f"issue14_ev_all_{first}.py"
    aggregate.write_text(f"import {helper.stem}\n")
    entries = [helper.name, aggregate.name] if first == "helper" else [aggregate.name, helper.name]
    records = load_plugins(entries, tmp_path)
    assert [record.eval_only for record in records] == [True, True]
    assert plugin_code_files(records, training_only=True) == ()


def test_deleted_init_checkpoint_can_be_accepted_unless_it_is_needed(tmp_path, monkeypatch):
    cfg = write_config(tmp_path / "config.json", name="deleted", max_steps=4)
    seed = tmp_path / "seed.pt"
    model = AudioModel(load_run_spec(cfg).train.model)
    torch.save({"model_state": model.state_dict()}, seed)
    _update(cfg, init_from={"checkpoint": str(seed)})
    out = tmp_path / "runs"
    finished, interrupted = out / "deleted", tmp_path / "interrupted"
    assert _run(cfg, finished)[1] == 0
    hook = execute._InterruptCallback.on_optimizer_step

    def interrupt(callback, state, ctx):
        callback._stop.requested = True
        hook(callback, state, ctx)

    with monkeypatch.context() as patch:
        patch.setattr(execute._InterruptCallback, "on_optimizer_step", interrupt)
        assert _run(cfg, interrupted)[1] == 4
    saved = seed.read_bytes()
    seed.unlink()
    spec = load_run_spec(cfg)

    assert inspect_run(spec, finished).changes == ("init_from.checkpoint",)
    # last.pt already holds the weights, so an interrupted run needs the flag but not the file.
    assert plan_run(spec, interrupted) == Action.STALE
    assert plan_run(spec, interrupted, accept_stale=True) == Action.RESUME
    never_started = tmp_path / "never_started"
    failed, code = _run(cfg, never_started)
    assert code != 0 and "seed.pt" in failed.error["message"], failed
    assert plan_run(spec, finished, accept_stale=True) == Action.SKIP
    assert main(["run", str(cfg), "--out", str(out), "--cpu", "--accept-stale"]) == 0
    assert _read(finished / "status.json")["state"] == "completed"
    # The acceptance holds, until the file comes back with other contents.
    assert plan_run(spec, finished) == Action.SKIP
    assert inspect_run(spec, finished).changes == ()
    seed.write_bytes(saved + b"different")
    assert plan_run(spec, finished) == Action.STALE

    # A folder from before inputs.json resumes from last.pt as it used to, repeatedly.
    seed.unlink()
    (interrupted / "inputs.json").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(execute._InterruptCallback, "on_optimizer_step", interrupt)
        assert _run(cfg, interrupted)[1] == 4
    result, code = _run(cfg, interrupted)
    assert code == 0 and result.optimizer_steps == 4, result


def test_identical_code_in_another_checkout_is_not_stale(tmp_path):
    out = tmp_path / "runs"
    configs = []
    for checkout in ("first", "second"):
        folder = tmp_path / checkout
        folder.mkdir()
        (folder / "issue14_checkout_entry.py").write_text("import issue14_checkout_helper\n")
        (folder / "issue14_checkout_helper.py").write_text("VALUE = 1\n")
        cfg = write_config(folder / "config.json", name="moved", max_steps=1)
        _update(cfg, plugins=["issue14_checkout_entry.py"])
        configs.append(cfg)
    first = _cli("run", configs[0], "--out", out, "--cpu")
    assert first.returncode == 0, first.stdout + first.stderr
    before = _snapshot(out / "moved")
    second = _cli("run", configs[1], "--out", out, "--cpu")
    assert second.returncode == 0, second.stdout + second.stderr
    assert _snapshot(out / "moved") == before
    (tmp_path / "second" / "issue14_checkout_helper.py").write_text("VALUE = 2\n")
    changed = _cli("run", configs[1], "--out", out, "--cpu")
    assert changed.returncode == 1
    assert "plugin issue14_checkout_entry:issue14_checkout_helper.py" in changed.stdout + changed.stderr


def test_unimported_local_file_with_a_syntax_error_is_hashed_not_parsed(tmp_path):
    broken = tmp_path / "issue14_broken_helper.py"
    broken.write_text("import issue14_behind_broken\ndef half(:\n")
    (tmp_path / "issue14_behind_broken.py").write_text("VALUE = 1\n")
    plugin = tmp_path / "issue14_broken_entry.py"
    plugin.write_text("def never_called():\n    import issue14_broken_helper\n")
    records = load_plugins([plugin.name], tmp_path)
    before = plugin_code_hashes(records, training_only=True)
    assert set(before) == {plugin, broken}
    broken.write_text("def still_broken(:\n")
    assert plugin_code_hashes(records, training_only=True)[broken] != before[broken]


def test_stopped_after_a_kill_before_the_first_checkpoint_restarts(tmp_path, monkeypatch):
    cfg = write_config(tmp_path / "config.json", max_steps=4, save_every=100)
    run_dir = tmp_path / "run"
    hook = execute._InterruptCallback.on_optimizer_step

    def interrupt(callback, state, ctx):
        callback._stop.requested = True
        hook(callback, state, ctx)

    with monkeypatch.context() as patch:
        patch.setattr(execute._InterruptCallback, "on_optimizer_step", interrupt)
        assert _run(cfg, run_dir)[1] == 4
    # What a kill at step 3 leaves behind: still "running", with no checkpoint.
    (run_dir / "checkpoints" / "last.pt").unlink()
    _update(run_dir / "status.json", state="running", optimizer_step=3)
    request_stop(run_dir, "dead worker")
    assert _run(cfg, run_dir)[0].state == "stopped"

    assert plan_run(load_run_spec(cfg), run_dir, resume_stopped=True) == Action.START
    build = execute._build_trainer
    seen = []

    def watch(*args, **kwargs):
        seen.append(_read(run_dir / "status.json")["optimizer_step"])
        return build(*args, **kwargs)

    monkeypatch.setattr(execute, "_build_trainer", watch)
    result, code = _run(cfg, run_dir, resume_stopped=True)
    assert code == 0 and result.state == "completed" and result.optimizer_steps == 4
    assert seen == [0]
    assert _read(run_dir / "attempts" / "0002.json")["resumed_from_optimizer_step"] is None
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) > 0


def test_stop_rejects_folders_that_are_not_runs(tmp_path, capsys):
    good = tmp_path / "good"
    pending = tmp_path / "config-only"
    empty = tmp_path / "empty"
    missing = tmp_path / "missing"
    for folder, name in ((good, "status.json"), (pending, "config.json")):
        folder.mkdir()
        (folder / name).write_text("{}")
    empty.mkdir()
    assert main(["stop", str(empty), str(good), str(missing), str(pending)]) == 1
    output = capsys.readouterr()
    assert str(empty) in output.err and str(missing) in output.err
    assert "not a run folder" in output.err
    assert str(empty) not in output.out and str(missing) not in output.out
    assert (good / "stop_requested.json").is_file()
    assert (pending / "stop_requested.json").is_file()
    assert list(empty.iterdir()) == [] and not missing.exists()


def test_run_that_trained_nothing_is_not_stale(tmp_path):
    plugin = tmp_path / "issue14_startup_entry.py"
    helper = tmp_path / "issue14_startup_helper.py"
    plugin.write_text(
        "from audiotrainer.plugins import register_data\n"
        "from audiotrainer.synthetic_data import SyntheticDataSource\n"
        "@register_data('issue14_startup')\n"
        "class Source(SyntheticDataSource):\n"
        "    def make_train_loader(self, *args, **kwargs):\n"
        "        import issue14_startup_helper\n"
        "        issue14_startup_helper.check()\n"
        "        return super().make_train_loader(*args, **kwargs)\n"
    )
    helper.write_text("def check():\n    raise RuntimeError('crash at startup')\n")
    cfg = write_config(tmp_path / "config.json", name="startup", max_steps=1)
    _update(cfg, plugins=[plugin.name], data=_read(cfg)["data"] | {"type": "issue14_startup"})
    out = tmp_path / "runs"
    run_dir = out / "startup"
    crashed = _cli("run", cfg, "--out", out, "--cpu")
    assert crashed.returncode == 1 and "crash at startup" in _read(run_dir / "status.json")["error"]["message"]
    recorded = _read(run_dir / "inputs.json")

    helper.write_text("def check():\n    return None\n")
    spec = load_run_spec(cfg)
    assert plan_run(spec, run_dir) == Action.NEEDS_RETRY_FLAG
    plan = inspect_run(spec, run_dir, retry_failed=True)
    assert plan.action == Action.START and plan.changes == ()
    retried = _cli("run", cfg, "--out", out, "--cpu", "--retry-failed")
    assert retried.returncode == 0, retried.stdout + retried.stderr
    assert _read(run_dir / "inputs.json")["code"] != recorded["code"]
    # It has a result now, so the same kind of edit is stale.
    helper.write_text("def check():\n    return 1\n")
    assert plan_run(spec, run_dir) == Action.STALE
