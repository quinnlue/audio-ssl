"""Regressions from the review of Hub publishing. Every Hub call stays in a local folder."""

from __future__ import annotations

import getpass
import json
import os
import platform
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

from audiossl.config.run import HubConfig
from audiotrainer.evals.weights import export_objective
from audiotrainer.hub.download import download_step
from audiotrainer.hub.format import HubError, build_bundle, json_object, sha256
from audiotrainer.hub.publish import publish
from audiotrainer.hub.uploads import HubUploads
from tests.runs.test_hub import (
    REPO,
    TIMEOUT,
    URL,
    _calls,
    _cmd,
    _run_config,
    _tree,
    _write,
    fake,  # noqa: F401 — fixture
)
from tests.runs.test_run_recovery import write_config

ROOT = Path(__file__).resolve().parents[2]
STEP = "step_00000002"
HEX40 = "0123456789abcdef" * 2 + "01234567"


def _checkpoint(path: Path, value: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"optimizer_step": 2, "objective_state": {"model.a": torch.full((2,), value)}}, path)
    return path


def _plain_run(folder: Path, /, **config) -> Path:
    """A run folder that only holds what publishing reads."""
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / "config.json", {"identity": "b" * 64, "name": "portable", **config})
    return folder


def _plugin_run(tmp_path: Path, source: str, name: str = "probe_plugin.py") -> Path:
    plugin = tmp_path / "src" / name
    plugin.parent.mkdir(parents=True, exist_ok=True)
    plugin.write_text(source, encoding="utf-8")
    run = _plain_run(tmp_path / "run", plugins=[str(plugin)])
    (run / "attempts").mkdir(exist_ok=True)
    _write(run / "attempts" / "0001.json", {"plugins": [{
        "path": str(plugin), "module": plugin.stem, "sha256": sha256(plugin),
    }]})
    return run


def _bundle(tmp_path: Path, run: Path) -> Path:
    target = tmp_path / "bundle"
    target.mkdir(exist_ok=True)
    build_bundle(run, {"optimizer_step": 2, "objective_state": {"model.a": torch.zeros(1)}}, target)
    return target


def _publish(tmp_path: Path, fake, run: Path, value: float) -> None:
    work = tmp_path / f"work-{value}"
    work.mkdir(exist_ok=True)
    publish(fake, HubConfig(repo_id=REPO), run, _checkpoint(run / "last.pt", value), work, STEP)


# 1. Downloaded code is never imported without --trust-code.


def test_no_way_of_loading_downloaded_config_imports_without_trust(tmp_path, fake, monkeypatch):
    source = (
        "import os\n"
        "if 'HUB_SENTINEL' in os.environ:\n"
        "    open(os.environ['HUB_SENTINEL'], 'w').close()\n"
    )
    run = _plugin_run(tmp_path, source)
    stored = json_object(run / "config.json")
    full = json_object(write_config(tmp_path / "base.json", max_steps=2))
    _write(run / "config.json", {**full, **stored})
    _checkpoint(run / "checkpoints" / "last.pt")
    publish(fake, HubConfig(repo_id=REPO), run, run / "checkpoints" / "last.pt",
            tmp_path, STEP)
    folder = download_step(fake, URL, tmp_path / "out", trust_code=True)

    sentinel = tmp_path / "imported"
    monkeypatch.setenv("HUB_SENTINEL", str(sentinel))
    config = folder / "config.json"
    ev = _write(tmp_path / "eval.json", {"type": "linear_probe", "name": "probe"})
    for command in (
        ["check", config, "--smoke", "none", "--cpu"],
        ["check", folder, "--smoke", "none", "--cpu"],
        ["run", config, "--out", tmp_path / "runs", "--cpu"],
        ["run", folder, "--out", tmp_path / "runs", "--cpu"],
        ["show", config],
        ["show", folder],
        ["eval", folder, "--eval", ev, "--cpu"],
        ["eval", config, "--eval", ev, "--cpu"],
        ["eval", run, "--eval", config, "--cpu"],
        ["eval", run, "--eval", folder, "--cpu"],
    ):
        result = _cmd(*command, code=2)
        assert not sentinel.exists(), command
        if command[0] in {"check", "run"} or command[1:4] == [run, "--eval", config]:
            assert "--trust-code" in result.stdout + result.stderr, command
    assert "--trust-code" in (folder / "stdout.log").read_text()


# 2. A published step is only skipped when its weights match.


def test_changed_weights_are_not_reported_as_published(tmp_path, fake):
    run = _plain_run(tmp_path / "run")
    _publish(tmp_path, fake, run, 1.0)
    head = fake.revision(REPO).commit
    _publish(tmp_path, fake, run, 1.0)
    assert fake.revision(REPO).commit == head
    with pytest.raises(HubError, match=f"{STEP}.*another repository"):
        _publish(tmp_path, fake, run, 2.0)
    assert fake.revision(REPO).commit == head
    # A step that lost a file is still repaired.
    (_tree(fake) / STEP / "weights.safetensors").unlink()
    _publish(tmp_path, fake, run, 2.0)
    assert (_tree(fake) / STEP / "weights.safetensors").is_file()


def test_exported_weights_have_the_same_bytes_every_time(tmp_path):
    payload = {"optimizer_step": 2, "objective_state": {"model.a": torch.ones(3)}}
    digests = set()
    for index in range(12):
        export_objective(tmp_path / f"{index}.safetensors", payload)
        digests.add(sha256(tmp_path / f"{index}.safetensors"))
    assert len(digests) == 1


def test_ledger_of_an_earlier_process_does_not_hide_changed_weights(tmp_path, fake, monkeypatch):
    run = _plain_run(tmp_path / "run", run={"hub": {"repo_id": REPO}})
    cfg = HubConfig(repo_id=REPO)
    path = _checkpoint(run / "checkpoints" / "step_00000002.pt", 1.0)
    assert HubUploads(run, cfg).upload(path, 2, lambda: False) == (True, False)
    _checkpoint(path, 2.0)
    assert HubUploads(run, cfg).upload(path, 2, lambda: False) == (False, False)
    assert json_object(run / "hub.json")["steps"][STEP]["state"] == "failed"


# 3. Ordinary code is accepted; home paths, names and credentials are not.


def _machine(monkeypatch, user="root", home="/root", host="train"):
    monkeypatch.setattr(getpass, "getuser", lambda: user)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path(home)))
    monkeypatch.setattr(platform, "node", lambda: host)


ALLOWED = [
    'ROOT = "x"  # the project root\n',
    'def f(root):\n    return f"{root}/train"\n',
    'SHM = "/dev/shm"\n',
    'S = "s: "\nFILE = "file: x"\n',
    'import os\napi_key = os.environ["X"]\ntoken = os.environ.get("HF_TOKEN")\n',
    "def f(access_token=None, password=''):\n    return access_token\n",
    f'REVISION = "{HEX40}"\nDIGEST = "{"ab" * 32}"\n',
    'tokenizer = "patchify_2d"\nTOKENIZERS = {"tokenizer_type": "patchify_2d"}\n',
    'def f(data, root):\n    return ~data, data@root\n',
    'password = "short"\n',
    'URL = "https://example.com/api/train"\n',
    'HOSTS = "train on the training set"\n',
    "import huggingface_hub\nfrom huggingface_hub import hf_hub_download as hf_download\n",
]


@pytest.mark.parametrize("source", ALLOWED)
def test_ordinary_plugin_sources_are_published(tmp_path, monkeypatch, source):
    for user in ("root", "train", "data", "model"):
        _machine(monkeypatch, user=user, home="/root" if user == "root" else f"/home/{user}")
        _bundle(tmp_path, _plugin_run(tmp_path, source))


def _secret(prefix: str, length: int = 30) -> str:
    return prefix + "a1B2" * (length // 4 + 1)


REFUSED = {
    "home path": 'X = "/home/bob/data"\n',
    "home in a comment": "# copied from /home/bob/notes\n",
    "file url": 'X = "file:///home/bob/data"\n',
    "scp target": 'X = "gpu:/home/bob/data"\n',
    "mac home": 'X = "/Users/bob/data"\n',
    "root home": 'X = "/root/data"\n',
    "windows home": 'X = r"C:\\Users\\bob\\data"\n',
    "escaped windows home": 'X = "C:\\\\Users\\\\bob\\\\data"\n',
    "machine home": 'X = "/srv/people/quill/data"\n',
    "user at host": 'X = "quill@10.0.0.4"\n',
    "tilde user": 'X = "~quill/data"\n',
    "host name": "# runs on gpu-7.lab\n",
    "assignment": 'api_key = "abcdefgh1234"\n',
    "attribute": 'self.client_secret = "abcdefgh1234"\n',
    "item": 'import os\nos.environ["WANDB_API_KEY"] = "abcdefgh1234"\n',
    "dict entry": 'X = {"password": "abcdefgh1234"}\n',
    "keyword": 'login(hf_token="abcdefgh1234")\n',
    "default": 'def f(apikey="abcdefgh1234"):\n    pass\n',
    "hf token": f'X = "{_secret("hf_")}"\n',
    "ghp token": f"# {_secret('ghp_')}\n",
    "gho token": f'X = "{_secret("gho_")}"\n',
    "github pat": f'X = "{_secret("github_pat_")}"\n',
    "sk key": f'X = "{_secret("sk-")}"\n',
    "slack": f'X = "{_secret("xoxb-")}"\n',
    "aws": 'X = "' + "AKIA" + "ABCD1234" * 2 + '"\n',
    "wandb login": f'import wandb\nwandb.login(\n    "{HEX40}"\n)\n',
    "key argument": f'login(key="{HEX40}")\n',
}


@pytest.mark.parametrize("kind", REFUSED)
def test_private_text_in_plugin_sources_is_refused(tmp_path, monkeypatch, kind):
    _machine(monkeypatch, user="quill", home="/srv/people/quill", host="gpu-7.lab")
    source = "import os\n" + REFUSED[kind]
    with pytest.raises(HubError) as caught:
        _bundle(tmp_path, _plugin_run(tmp_path, source))
    message = str(caught.value)
    assert "probe_plugin.py" in message and re.search(r"line \d+", message), message
    for value in ("abcdefgh1234", "a1B2a1B2", HEX40, "/home/bob", "quill", "gpu-7", "ABCD1234"):
        assert value not in message


def test_example_configs_pass_on_common_machine_names(tmp_path, monkeypatch):
    configs = [json.loads(path.read_text()) for path in sorted((ROOT / "examples").rglob("*.json"))]
    for page in sorted((ROOT / "docs" / "guide").glob("*.md")):
        for block in re.findall(r"```json\n(.*?)```", page.read_text(encoding="utf-8"), re.S):
            try:
                value = json.loads(block)
            except ValueError:
                continue
            if isinstance(value, dict) and {"train", "data"} <= value.keys():
                configs.append(value)
    assert len(configs) >= 13
    for user in ("root", "train", "data", "model"):
        _machine(monkeypatch, user=user, home="/root" if user == "root" else f"/home/{user}")
        for index, value in enumerate(configs):
            run = _plain_run(tmp_path / f"run-{index}", **{**value, "plugins": []})
            _bundle(tmp_path, run)


# 4. Config keys and values follow the same rules.


@pytest.mark.parametrize(("key", "value"), [
    ("wandb_api_key", "abcdefgh1234"),
    ("hf_token", "abcdefgh1234"),
    ("client_secret", "abcdefgh1234"),
    ("target", "bob@10.0.0.4:/home/bob/x"),
    ("note", _secret("hf_")),
    ("key", HEX40),
    (_secret("hf_"), "x"),
])
def test_secrets_in_config_fields_are_refused(tmp_path, monkeypatch, key, value):
    _machine(monkeypatch, user="bob", home="/home/bob", host="gpu-7.lab")
    run = _plain_run(tmp_path / "run", data={"type": "custom", key: value})
    with pytest.raises(HubError) as caught:
        _bundle(tmp_path, run)
    assert "data" in str(caught.value)
    assert value == "x" or value not in str(caught.value)
    assert _secret("hf_") not in str(caught.value)


# 7. Local paths in custom fields are replaced, and problems show before training.


def test_local_paths_in_custom_fields_are_replaced(tmp_path, monkeypatch):
    _machine(monkeypatch, user="quill", home="/srv/people/quill", host="gpu-7.lab")
    data = {
        "type": "custom", "root": "/mnt/disk/corpus", "separator": "/", "pattern": "\\d+\\s",
        "nested": {"paths": ["~/corpus/dev", "../up/keys.txt"], "/mnt/disk/map": 1},
        "home": "/home/quill", "who": "/mnt/quill@gpu-7.lab", "token_list": "/mnt/disk/tokens.txt",
    }
    ev = {"name": "e", "type": "custom", "cache": "/dev/shm", "extra": [{"dir": "file:///tmp/a"}]}
    run = _plain_run(tmp_path / "run", data=data, evals=[ev])
    config = json_object(_bundle(tmp_path, run) / "config.json")
    assert config["data"] == {
        "type": "custom", "root": "local-path/corpus", "separator": "/", "pattern": "\\d+\\s",
        "nested": {"paths": ["local-path/dev", "local-path/keys.txt"], "local-path/map": 1},
        "home": "local-path/removed", "who": "local-path/removed",
        "token_list": "local-path/removed",
    }
    assert config["evals"] == [{
        "name": "e", "type": "custom", "cache": "local-path/shm",
        "extra": [{"dir": "local-path/a"}],
    }]


def test_unpublishable_plugin_fails_check_and_run_before_training(tmp_path, fake):
    plugin = tmp_path / "private_plugin.py"
    plugin.write_text("DATA = '/home/somebody/data'\n")
    config = _run_config(tmp_path / "config.json")
    _write(config, {**json_object(config), "plugins": [str(plugin)]})
    for command in (
        ["check", config, "--smoke", "none", "--cpu"],
        ["check", config, "--cpu"],
        ["run", config, "--out", tmp_path / "runs", "--cpu"],
    ):
        result = _cmd(*command, code=2)
        assert "private_plugin.py line 1" in result.stderr, result.stderr
        assert "somebody" not in result.stderr
    assert not (tmp_path / "runs" / "tiny-run" / "checkpoints").exists()
    assert not _calls(fake)
    # Without run.hub nothing is uploaded, so nothing is refused.
    value = json_object(config)
    del value["run"]["hub"]
    _write(config, value)
    _cmd("check", config, "--smoke", "none", "--cpu")


# 8. Editing a plugin after a run started does not stop its uploads.


def test_push_uses_the_plugin_sources_of_the_attempt(tmp_path, fake):
    plugin = tmp_path / "edited_plugin.py"
    plugin.write_text("VALUE = 1\n")
    config = _run_config(tmp_path / "config.json")
    _write(config, {**json_object(config), "plugins": [str(plugin)]})
    _cmd("run", config, "--out", tmp_path / "runs", "--cpu")
    run = tmp_path / "runs" / "tiny-run"
    plugin.write_text("VALUE = 2\n")
    (run / "hub.json").unlink()
    (fake._repo(REPO)).rename(tmp_path / "old-repo")
    _cmd("push", run)
    bundled = next((_tree(fake) / STEP / "plugins").rglob("edited_plugin.py"))
    assert bundled.read_text() == "VALUE = 1\n"


# 9 and 10. A damaged ledger or an unknown user never ends training.


@pytest.mark.parametrize("ledger", [
    "not json", "[]", '{"repo_id": "%s"}' % REPO,
    '{"repo_id": "%s", "steps": [], "snapshots": {}}' % REPO,
    '{"repo_id": "%s", "steps": {"step_00000002": {}}, "snapshots": {"a.pt": []}}' % REPO,
    b"\xff\xfe", None,
])
def test_damaged_ledger_counts_as_empty(tmp_path, fake, ledger):
    run = _plain_run(tmp_path / "run")
    if ledger is None:
        (run / "hub.json").mkdir()
    elif isinstance(ledger, bytes):
        (run / "hub.json").write_bytes(ledger)
    else:
        (run / "hub.json").write_text(ledger)
    manager = HubUploads(run, HubConfig(repo_id=REPO))
    path = _checkpoint(run / "checkpoints" / "step_00000002.pt")
    assert manager.retain_pending([path]) == {path}
    assert manager.upload(path, 2, lambda: False) == (True, False)
    assert (_tree(fake) / STEP / "meta.json").is_file()


def test_incomplete_ledger_does_not_end_training(tmp_path, fake):
    config = _run_config(tmp_path / "config.json")
    run = tmp_path / "runs" / "tiny-run"
    run.mkdir(parents=True)
    _write(run / "hub.json", {"repo_id": REPO})
    _cmd("run", config, "--out", tmp_path / "runs", "--cpu")
    steps = json_object(run / "hub.json")["steps"]
    assert {row["state"] for row in steps.values()} == {"completed"}


@pytest.mark.parametrize("error", [KeyError, OSError])
def test_unknown_user_name_is_left_out(tmp_path, monkeypatch, error):
    def getuser():
        raise error("no passwd entry")

    monkeypatch.setattr(getpass, "getuser", getuser)
    _bundle(tmp_path, _plugin_run(tmp_path, "VALUE = 1\n"))


# 5. Uploads during training have a time limit and one attempt after it; push has none.


@pytest.mark.parametrize("value", [0, -1, "60", True])
def test_hub_timeout_must_be_a_positive_number(tmp_path, value):
    config = _run_config(tmp_path / "config.json")
    raw = json_object(config)
    raw["run"]["hub"]["timeout_seconds"] = value
    _write(config, raw)
    assert "hub.timeout_seconds" in _cmd("show", config, code=2).stderr


def test_timed_out_upload_is_not_retried_and_push_has_no_limit(tmp_path, fake):
    config = _run_config(tmp_path / "config.json")
    raw = json_object(config)
    assert json.loads(_cmd("show", config).stdout)["run"]["hub"]["timeout_seconds"] == 300
    raw["run"]["hub"]["timeout_seconds"] = 8
    _write(config, raw)
    blocks = [fake.root / f"block-step_0000000{step}" for step in (1, 2)]
    for block in blocks:
        block.touch()
    _cmd("run", config, "--out", tmp_path / "runs", "--cpu")
    run = tmp_path / "runs" / "tiny-run"
    steps = json_object(run / "hub.json")["steps"]
    assert [(row["state"], row["attempts"]) for _, row in sorted(steps.items())] == [
        ("failed", 1), ("failed", 1),
    ]
    log = (run / "stdout.log").read_text()
    lines = [line for line in log.splitlines() if f"realssl push {run}" in line]
    assert len(lines) == 2 and "8 seconds" in lines[0], log

    # The fake upload now takes longer than the limit that training has.
    raw = json_object(run / "config.json")
    raw["run"]["hub"]["timeout_seconds"] = 0.05
    _write(run / "config.json", raw)
    timer = threading.Timer(6, lambda: [block.unlink() for block in blocks])
    timer.start()
    try:
        output = _cmd("push", run).stdout
    finally:
        timer.join()
    assert "uploading step_00000001" in output and "uploading step_00000002" in output


def test_a_failed_step_is_not_tried_again_through_another_file(tmp_path, fake):
    run = _plain_run(tmp_path / "run")
    manager = HubUploads(run, HubConfig(repo_id=REPO))
    (fake.root / f"fail-{STEP}").touch()
    first = _checkpoint(run / "checkpoints" / "step_00000002.pt")
    last = _checkpoint(run / "checkpoints" / "last.pt")
    assert manager.upload(first, 2, lambda: False) == (False, False)
    assert manager.upload(last, 2, lambda: False) == (False, False)
    assert json_object(run / "hub.json")["steps"][STEP]["attempts"] == 2


# 6. The run folder follows the run's current Hub settings.


def _worker(config: Path, run: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.worker", str(config), str(run), "--device", "cpu"],
        capture_output=True, text=True, timeout=TIMEOUT, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_rerun_brings_hub_settings_up_to_date(tmp_path, fake):
    config = write_config(tmp_path / "config.json", max_steps=2, save_every=1)
    plugin = tmp_path / "eval_free_plugin.py"
    plugin.write_text("VALUE = 1\n")
    raw = json_object(config)
    raw["plugins"] = [str(plugin)]
    _write(config, raw)
    out = tmp_path / "runs"
    run = out / "tiny-run"
    _cmd("run", config, "--out", out, "--cpu")
    before = json_object(run / "config.json")

    def stored(hub, launch=lambda: _cmd("run", config, "--out", out, "--cpu")):
        value = json_object(config)
        value["run"].pop("hub", None)
        value["run"]["log_every_n_steps"] = 2  # Not brought up to date.
        if hub is not None:
            value["run"]["hub"] = hub
        _write(config, value)
        launch()
        after = json_object(run / "config.json")
        assert after["run"] == {**before["run"], "hub": after["run"]["hub"]}
        assert {**after, "run": None} == {**before, "run": None}
        return after["run"]["hub"]

    public = {"repo_id": REPO, "private": False}
    assert stored(public)["private"] is False
    assert stored({"repo_id": REPO})["private"] is True
    assert stored(None) is None
    assert stored(public, lambda: _worker(config, run))["private"] is False
    assert not _calls(fake)

    # A stale run stays as it is.
    plugin.write_text("VALUE = 2\n")
    text = (run / "config.json").read_bytes()
    value = json_object(config)
    value["run"]["hub"] = {"repo_id": "other/name"}
    _write(config, value)
    _cmd("run", config, "--out", out, "--cpu", code=1)
    assert (run / "config.json").read_bytes() == text
