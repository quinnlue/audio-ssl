"""Hub regressions. All Hub calls, including from CLI subprocesses, stay local."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from audiotrainer.evals.weights import export_objective, load_checkpoint_payload
from audiotrainer.hub.download import download_step
from audiotrainer.hub.format import HubError, build_bundle, json_object, sha256
from audiotrainer.hub.publish import publish
from audiotrainer.plugins import PluginRecord, plugin_bundle_layout
from audiotrainer.runs.spec import load_run_spec, run_identity
from audiossl.config.run import HubConfig
from testkit import configs
from tests.runs.fake_hub import FakeHub, prohibit_network
from tests.runs.test_evals import write_run_config
from tests.runs.test_run_recovery import write_config

REPO = "research/checkpoints"
URL = f"hf://{REPO}@refs/heads/main/step_00000002"
TIMEOUT = 120

PLUGIN = """
from audiotrainer.evals import Eval, register_eval
from hub_eval_helper import metric

@register_eval("checkpoint_metric")
class CheckpointMetric(Eval):
    def run(self, model, ctx):
        objective = ctx.load_objective()
        prefix = "teacher_model.module." if self.teacher else "model."
        expected = objective.state_dict()[prefix + next(iter(model.state_dict()))]
        value = next(iter(model.state_dict().values()))
        assert value.equal(expected)
        return {"score": metric(value), "step": ctx.optimizer_step}

    teacher: bool = False
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    inject = tmp_path / "inject"
    inject.mkdir()
    (inject / "sitecustomize.py").write_text(
        "import os\n"
        "try:\n"
        "    from pathlib import Path\n"
        "    from tests.runs.fake_hub import FakeHub, prohibit_network\n"
        "    from audiotrainer.hub import transport\n"
        "    prohibit_network()\n"
        "    transport.open_hub = lambda: FakeHub(Path(os.environ['FAKE_HUB_ROOT']))\n"
        "except BaseException:\n"
        "    os._exit(90)\n"
    )
    monkeypatch.setenv("FAKE_HUB_ROOT", str(root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    prohibit_network(monkeypatch.setattr)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    workspace = Path(__file__).resolve().parents[2]
    ordered = [str(inject)]
    for item in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if item and item not in ordered:
            ordered.append(item)
    for item in (workspace / "src", workspace, workspace / "tests"):
        path = str(item)
        if path not in ordered:
            ordered.append(path)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(ordered))
    yield FakeHub(root)
    assert not (root / "network-attempt").exists()


def _write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _cmd(*args, code=0):
    result = subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)],
        capture_output=True, text=True, timeout=TIMEOUT, check=False,
    )
    assert result.returncode == code, (result.stdout, result.stderr)
    return result


def _run_config(path: Path, max_steps=2) -> Path:
    config = write_config(path, max_steps=max_steps, save_every=1)
    value = json_object(config)
    value["run"]["hub"] = {"repo_id": REPO}
    return _write(config, value)


def _calls(hub: FakeHub) -> list[list]:
    path = hub.root / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _tree(hub: FakeHub) -> Path:
    return hub._commit(REPO, hub.revision(REPO).commit)


def test_objective_safetensors_roundtrip(tmp_path):
    backing = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    state = OrderedDict([
        ("model.a", backing),
        ("model.tied", backing),
        ("teacher_model.module.a", backing.T),
        ("head.bias", backing[:, 2]),
    ])
    state._metadata = {"": {"version": 1}}
    path = tmp_path / "weights.safetensors"
    export_objective(path, {"objective_state": state, "optimizer_step": 40})
    payload = load_checkpoint_payload(path)
    assert payload["objective_state"].keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(payload["objective_state"][name], tensor)
    assert payload["objective_state"]._metadata == state._metadata
    assert set(payload["model_state"]) == {"a", "tied"}
    assert payload["optimizer_step"] == 40


def test_module_bundle_keeps_package_sources_but_not_installed_dependencies(tmp_path):
    pkg = tmp_path / "plugin_package"
    pkg.mkdir()
    entry = pkg / "evaluation.py"
    entry.write_text("import dependency_package\nfrom . import helper\n")
    helper = pkg / "helper.py"
    helper.write_text("VALUE = 1\n")
    dependency = tmp_path / "dependency_package"
    dependency.mkdir()
    (dependency / "__init__.py").write_text("")
    record = PluginRecord(path=str(entry), module="plugin_package.evaluation", sha256=sha256(entry))
    root, main, sources = plugin_bundle_layout(record, module_entry=True)
    assert (root, main, set(sources)) == (tmp_path, entry, {entry, helper})


def test_hub_config_is_operational(tmp_path):
    cfg = write_config(tmp_path / "config.json")
    identity = run_identity(load_run_spec(cfg))
    raw = json_object(cfg)
    raw["run"]["hub"] = {"repo_id": REPO}
    _write(cfg, raw)
    assert run_identity(load_run_spec(cfg)) == identity
    assert json.loads(_cmd("show", cfg).stdout)["run"]["hub"]["private"] is True
    assert REPO not in _cmd("schema", "run", "run").stdout
    assert '"HubConfig"' in _cmd("schema", "run", "run", "--json").stdout
    raw["run"]["hub"]["repo_id"] = "../name"
    _write(cfg, raw)
    assert "hub.repo_id" in _cmd("show", cfg, code=2).stderr


def test_portable_config_and_source_paths(tmp_path, fake):
    run = tmp_path / "run"
    run.mkdir()
    root = tmp_path / getpass.getuser()
    local = str(root / "dataset")
    filt = str(root / "keys.parquet")
    mixture = {
        "type": "mixture", "sources": [{"path": local, "filters": [filt]}],
        "val": local, "resolved_sources": [local],
        "resolved_filters": [[filt]], "resolved_val": local,
    }
    audio = {
        "type": "audio", "train": local, "val": local, "filters": [filt],
        "resolved_train": local, "resolved_val": local, "resolved_filters": [filt],
    }
    raw = {
        "name": "portable", "train": {}, "run": {"hub": {"repo_id": REPO},
                                                  "loggers": [{"dir": local}]},
        "plugins": [], "data": mixture, "evals": [{"name": "probe", "data": audio}],
        "init_from": {"checkpoint": local, "resolved_checkpoint": local},
        "identity": "b" * 64,
    }
    _write(run / "config.json", raw)
    payload = {
        "objective_state": {"model.value": torch.ones(1)},
        "optimizer_state": {"secret": torch.zeros(1)},
        "optimizer_step": 2, "data_fingerprint": local,
        "provenance": {"hostname": "hostname", "git": {"commit": "a" * 40}},
        "last_metrics": {"train/loss": 1.5, local: 20.0},
    }
    checkpoint = run / "last.pt"
    torch.save(payload, checkpoint)
    target = tmp_path / "staging"
    target.mkdir()
    publish(fake, HubConfig(repo_id=REPO), run, checkpoint, target, "step_00000002")
    uploaded = _tree(fake) / "step_00000002"
    assert {p.name for p in uploaded.iterdir()} == {"weights.safetensors", "config.json", "meta.json"}
    config = json_object(uploaded / "config.json")
    assert config["init_from"] == {"checkpoint": "inputs/checkpoint.pt"}
    assert config["data"]["sources"] == [{
        "path": "data/sources/0/audio", "filters": ["data/sources/0/filters/0.parquet"],
    }]
    assert config["evals"][0]["data"]["val"] == "data/evals/0/val"
    meta = json_object(uploaded / "meta.json")
    assert meta["git_commit"] == "a" * 40
    assert meta["metrics"] == {"train/loss": 1.5}
    for path in uploaded.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for private in (str(tmp_path), getpass.getuser(), "resolved_", "optimizer_state"):
                assert private.encode() not in content


@pytest.mark.parametrize("permission", ["public", "unknown", "changed"])
def test_visibility_is_checked_at_each_write(tmp_path, fake, permission):
    fake.create(REPO, private=permission != "public")
    if permission == "unknown":
        (fake._repo(REPO) / "private").write_text("null")
    if permission == "changed":
        (fake.root / "flip-visibility").write_text("1")
    run = tmp_path / "run"
    run.mkdir()
    _write(run / "config.json", {"identity": "b" * 64, "name": "portable"})
    checkpoint = run / "last.pt"
    torch.save({"optimizer_step": 2, "objective_state": {"model.a": torch.ones(1)}}, checkpoint)
    with pytest.raises(HubError, match="public|visibility"):
        publish(fake, HubConfig(repo_id=REPO), run, checkpoint, run, "step_00000002")
    assert not any(row[0] == "publish" for row in _calls(fake))
    if permission == "public":
        publish(fake, HubConfig(repo_id=REPO, private=False), run, checkpoint, run, "step_00000002")
        assert fake.revision(REPO).private is False


def test_failed_upload_retains_snapshot_push_repairs_partial_step(tmp_path, fake):
    config = _run_config(tmp_path / "config.json")
    raw = json_object(config)
    raw["run"]["checkpoint"]["keep_last_n"] = 2
    _write(config, raw)
    fail = fake.root / "fail-step_00000001"
    fail.touch()
    _cmd("run", config, "--out", tmp_path / "runs", "--cpu")
    run = tmp_path / "runs" / "tiny-run"
    assert json_object(run / "status.json")["state"] == "completed"
    ledger = json_object(run / "hub.json")["steps"]
    assert ledger["step_00000001"]["state"] == "failed"
    # A slow run can reach the 30s retry; the snapshot must still be kept.
    assert ledger["step_00000001"]["attempts"] >= 1
    assert (run / "checkpoints" / "step_00000001.pt").is_file()
    assert ledger["step_00000002"]["state"] == "completed"
    fail.unlink()
    partial = _tree(fake) / "step_00000001"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    with pytest.raises(HubError, match="incomplete"):
        download_step(fake, f"hf://{REPO}@main/step_00000001", tmp_path / "out", trust_code=False)
    _cmd("push", run)
    head = fake.revision(REPO).commit
    assert (fake._commit(REPO, head) / "step_00000001" / "meta.json").is_file()
    _cmd("push", run)
    assert fake.revision(REPO).commit == head


def test_hub_eval_matches_local_student_and_teacher(tmp_path, fake, monkeypatch):
    gpu = os.environ.get("REALSSL_TEST_GPU") == "1"
    if gpu:
        assert torch.cuda.is_available()
    slot = [] if gpu else ["--cpu"]
    plugin = tmp_path / "checkpoint_probe.py"
    plugin.write_text(PLUGIN)
    helper = tmp_path / "hub_eval_helper.py"
    helper.symlink_to(tmp_path / "helper_source.py")
    helper.resolve().write_text("def metric(value):\n    return value.detach().double().sum().item()\n")
    pkg = tmp_path / "fixture_hub_plugin"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "checkpoint_probe.py").write_text("from .helper import VALUE\nassert VALUE == 1\n")
    (pkg / "helper.py").write_text("VALUE = 1\n")
    other = tmp_path / "second"
    other.mkdir()
    (other / plugin.name).write_text("VALUE = 2\n")
    monkeypatch.setenv("PYTHONPATH", os.environ["PYTHONPATH"] + os.pathsep + str(tmp_path))
    cfg = write_run_config(
        tmp_path / "config.json", name="checkpoint", objective=configs.dino_objective(),
        max_steps=2, plugins=[str(plugin), "fixture_hub_plugin.checkpoint_probe",
                              str(other / plugin.name)],
    )
    raw = json_object(cfg)
    raw["run"]["hub"] = {"repo_id": REPO}
    raw["run"]["checkpoint"] = {"save_every_n_steps": 10, "save_every_n_epochs": 10}
    if gpu:
        raw["train"]["trainer"]["mixed_precision"] = {"dtype": "bfloat16"}
    _write(cfg, raw)
    _cmd("run", cfg, "--out", tmp_path / "runs", *slot)
    run = tmp_path / "runs" / "checkpoint"
    step = _tree(fake) / "step_00000002"
    assert step.is_dir() and not (_tree(fake) / "step_00000001").exists()
    bundled = json_object(step / "meta.json")["code_hashes"]
    assert len([name for name in bundled if name.endswith("checkpoint_probe.py")]) == 3
    assert any(name.endswith("hub_eval_helper.py") for name in bundled)
    assert any(name.endswith("fixture_hub_plugin/helper.py") for name in bundled)
    for path in step.rglob("*"):
        if path.is_file():
            assert str(tmp_path).encode() not in path.read_bytes()
            assert getpass.getuser().encode() not in path.read_bytes()
    local, remote, outputs = [], [], tmp_path / "out"
    for weights in ("student", "teacher"):
        ev = {"name": weights, "type": "checkpoint_metric", "weights": weights,
              "teacher": weights == "teacher"}
        local += ["--eval", _write(tmp_path / f"{weights}-local.json", {
            **ev, "plugins": [str(plugin)],
        })]
        remote += ["--eval", _write(tmp_path / f"{weights}-hub.json", ev)]
    denied = _cmd("eval", URL, *remote, "--out", outputs, *slot, code=2)
    assert "--trust-code" in denied.stderr
    assert all(name in denied.stderr for name in bundled)
    assert not outputs.exists()
    _cmd("eval", run, *local, *slot)
    helper.resolve().unlink()
    plugin.unlink()
    shutil.rmtree(other)
    shutil.rmtree(pkg)
    result = _cmd("eval", URL, *remote, "--out", outputs, "--trust-code", "--json", *slot)
    hub_run = Path(json.loads(result.stdout)["runs"][0]["run_dir"])
    commit = hub_run.parent.name
    assert all(row[1] == commit for row in _calls(fake) if row[0] == "download")
    assert "--trust-code" in _cmd("show", hub_run / "config.json", code=2).stderr
    for name in ("student", "teacher"):
        a = json_object(run / "evals" / f"{name}.json")
        b = json_object(hub_run / "evals" / f"{name}.json")
        assert a["metrics"] == b["metrics"]
        assert a["checkpoint"]["optimizer_step"] == b["checkpoint"]["optimizer_step"] == 2

    if not gpu:
        missing = _write(tmp_path / "missing.json", {
            "name": "missing", "type": "linear_probe", "data": {
                "type": "audio", "train": "missing-train", "val": "missing-val",
                "sample_rate": 16000, "crop_seconds": 1.0,
            },
        })
        result = _cmd(
            "eval", URL, "--eval", missing, "--out", outputs, "--trust-code", "--json", *slot,
            code=2,
        )
        assert "does not contain datasets" in json.loads(result.stdout)["runs"][0]["message"]
        assert "missing-train" in (hub_run / "stdout.log").read_text()


def test_config_traversal_is_rejected_before_plugin_download(tmp_path, fake, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    entry = "plugins/file-0000/evil.py"
    raw = {"identity": "a" * 64, "name": "test", "plugins": [entry]}
    _write(run / "config.json", raw)
    (run / "attempts").mkdir()
    source = tmp_path / "evil.py"
    source.write_text("raise RuntimeError('this plugin was imported')\n")
    raw["plugins"] = [str(source)]
    _write(run / "config.json", raw)
    (run / "attempts" / "0001.json").write_text(json.dumps({"plugins": [{
        "path": str(source), "module": "evil", "sha256": sha256(source),
    }]}))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build_bundle(run, {"objective_state": {"model.a": torch.zeros(1)}, "optimizer_step": 2}, bundle)
    fake.create(REPO, private=True)
    existing = _tree(fake) / "step_00000002"
    shutil.copytree(bundle, existing)
    config = json_object(existing / "config.json")
    config["evals"] = [{"data": {"type": "audio", "train": "../private", "val": "public"}}]
    _write(existing / "config.json", config)
    meta = json_object(existing / "meta.json")
    meta["files"]["config.json"] = sha256(existing / "config.json")
    _write(existing / "meta.json", meta)
    with pytest.raises(HubError, match=r"evals\[0\].data.train"):
        download_step(fake, URL, tmp_path / "out", trust_code=True)
    assert not any(row[0] == "download" and row[2].endswith(".py") for row in _calls(fake))

    original_files = fake.files
    monkeypatch.setattr(fake, "files", lambda *args: original_files(*args) | {
        "step_00000002/plugins/file-0000/../../escape.py",
    })
    with pytest.raises(HubError, match="unsafe file paths"):
        download_step(fake, URL, tmp_path / "out", trust_code=True)
    assert not (tmp_path / "out").exists()

    source.write_text("LOCAL_FILE = '/home/somebody/private-data'\n")
    record = json_object(run / "attempts" / "0001.json")
    record["plugins"][0]["sha256"] = sha256(source)
    _write(run / "attempts" / "0001.json", record)
    with pytest.raises(HubError, match="line 1: contains a home directory path"):
        build_bundle(
            run, {"objective_state": {"model.a": torch.zeros(1)}, "optimizer_step": 2}, bundle,
        )


def test_sigterm_cancels_upload_and_keeps_checkpoint(tmp_path, fake):
    config = _run_config(tmp_path / "config.json")
    (fake.root / "block-step_00000001").touch()
    run = tmp_path / "run"
    reached, release = tmp_path / "reached", tmp_path / "release"
    env = {
        **os.environ,
        "RENDEZVOUS_MARKER": str(reached),
        "RENDEZVOUS_RELEASE": str(release),
        "RENDEZVOUS_STEP": "1",
        "RENDEZVOUS_TIMEOUT": "120",
    }
    cmd = [
        sys.executable, "-m", "tests.runs.signal_worker",
        str(config), str(run), "--device", "cpu",
    ]
    with subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    ) as process:
        try:
            deadline = time.monotonic() + 120
            while not reached.exists() or not (fake.root / "uploading").exists():
                assert process.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            release.touch()
            assert process.wait(timeout=20) == 4
        finally:
            release.touch()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    record = json_object(run / "hub.json")["steps"]["step_00000001"]
    assert record["state"] == "interrupted" and record["attempts"] == 1
    assert (run / "checkpoints" / "step_00000001.pt").is_file()

def test_resume_after_stop_publishes_final_checkpoint(tmp_path, fake):
    config = _run_config(tmp_path / "config.json")
    (fake.root / "block-step_00000001").touch()
    (fake.root / "block-step_00000002").touch()
    out = tmp_path / "runs"
    run = out / "tiny-run"
    process = subprocess.Popen(
        [
            sys.executable, "-m", "audiotrainer.runs.cli", "run",
            str(config), "--out", str(out), "--cpu",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 120
        while not (run / "result.json").is_file():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        _cmd("stop", run)
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    assert json_object(run / "status.json")["state"] == "stopped"
    (fake.root / "block-step_00000001").unlink()
    (fake.root / "block-step_00000002").unlink()
    _cmd("run", config, "--out", out, "--cpu", "--resume-stopped")
    assert (_tree(fake) / "step_00000002" / "meta.json").is_file()
