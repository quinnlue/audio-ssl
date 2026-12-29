"""Black-box regressions for background Hub uploads (issue #32).

Hub traffic stays in the local FakeHub. Training is observed through run files,
checkpoint tensors, and FakeHub event files rather than upload internals.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from audiotrainer.hub.format import json_object
from tests.runs.fake_hub import FakeHub, prohibit_network
from tests.runs.test_run_recovery import write_config

REPO = "research/background-uploads"
WAIT = 300.0
POLL = 0.05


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
        text = str(item)
        if text not in ordered:
            ordered.append(text)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(ordered))
    yield FakeHub(root)
    assert not (root / "network-attempt").exists()


def _write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _step(number: int) -> str:
    return f"step_{number:08d}"


def _hub_config(
    path: Path, *, name: str, max_steps: int, save_every: int = 1, keep_last_n: int = 1,
    repo_id: str = REPO, **hub
) -> Path:
    config = write_config(path, name=name, max_steps=max_steps, save_every=save_every)
    value = json_object(config)
    value["run"]["hub"] = {"repo_id": repo_id, "timeout_seconds": 900, **hub}
    value["run"]["checkpoint"]["keep_last_n"] = keep_last_n
    return _write(config, value)


def _plain_config(path: Path, *, name: str, max_steps: int, save_every: int = 1) -> Path:
    config = write_config(path, name=name, max_steps=max_steps, save_every=save_every)
    value = json_object(config)
    value["run"]["checkpoint"]["keep_last_n"] = 1
    return _write(config, value)


def _cli(*args, timeout=WAIT, code=0):
    result = subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)],
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
    return result


def _popen_cli(*args) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _wait(predicate, *, timeout=WAIT, message="condition", process=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        if process is not None and process.poll() is not None:
            stdout, stderr = process.communicate(timeout=5)
            raise AssertionError(
                f"{message}: process exited {process.returncode}\n{stdout}\n{stderr}"
            )
        time.sleep(POLL)
    raise TimeoutError(message)


def _block(hub: FakeHub, *steps: int) -> None:
    for step in steps:
        (hub.root / f"block-{_step(step)}").touch()


def _unblock(hub: FakeHub) -> None:
    for path in hub.root.glob("block-*"):
        path.unlink()


def _metrics_step(run: Path) -> int:
    path = run / "metrics.jsonl"
    if not path.is_file():
        return 0
    latest = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "validation":
            continue
        latest = max(latest, int(row.get("optimizer_step") or 0))
    return latest


def _last_payload(run: Path) -> dict:
    return torch.load(run / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)


def _assert_same_training(left: Path, right: Path) -> None:
    a = _last_payload(left)
    b = _last_payload(right)
    assert a["optimizer_step"] == b["optimizer_step"]
    assert a["config_fingerprint"] == b["config_fingerprint"]
    assert a["data_fingerprint"] == b["data_fingerprint"]
    assert a["objective_state"].keys() == b["objective_state"].keys()
    for key, tensor in a["objective_state"].items():
        assert torch.equal(tensor, b["objective_state"][key]), key
    left_result = _read(left / "result.json")
    right_result = _read(right / "result.json")
    assert left_result["optimizer_steps"] == right_result["optimizer_steps"]
    assert left_result["config_fingerprint"] == right_result["config_fingerprint"]
    assert left_result["data_fingerprint"] == right_result["data_fingerprint"]
    assert _read(left / "status.json")["state"] == "completed"
    assert _read(right / "status.json")["state"] == "completed"


def _published(hub: FakeHub, repo: str = REPO) -> set[str]:
    revision = hub.revision(repo)
    if revision is None:
        return set()
    tree = hub._commit(repo, revision.commit)
    return {path.name for path in tree.iterdir() if path.is_dir() and path.name.startswith("step_")}


def _ledger(run: Path) -> dict:
    return json_object(run / "hub.json")


def _finish(process: subprocess.Popen, *, timeout=WAIT) -> tuple[str, str]:
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate(timeout=10)
        raise TimeoutError(f"run did not exit\n{stdout}\n{stderr}")
    return stdout, stderr


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_blocked_uploads_keep_training_weights_and_fingerprints(tmp_path, fake):
    steps = 6
    baseline = tmp_path / "baseline"
    _cli("run", _plain_config(tmp_path / "plain.json", name="plain", max_steps=steps),
         "--out", baseline, "--cpu")
    plain_run = baseline / "plain"

    blocked = tmp_path / "blocked"
    config = _hub_config(tmp_path / "hub.json", name="blocked", max_steps=steps)
    _block(fake, *range(1, steps + 1))
    process = _popen_cli("run", config, "--out", blocked, "--cpu")
    run = blocked / "blocked"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="upload started", process=process)
        _wait(lambda: _metrics_step(run) >= 3, message="training continued past the first save",
              process=process)
        _wait(lambda: (run / "result.json").is_file(), message="training result written while blocked",
              process=process)
        assert process.poll() is None
        assert _metrics_step(run) == steps
        _unblock(fake)
        stdout, stderr = _finish(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        _stop_process(process)

    _assert_same_training(plain_run, run)
    assert _step(steps) in _published(fake)
    ledger = _ledger(run)
    assert ledger["steps"][_step(steps)]["state"] == "completed"


def test_unblocked_hub_matches_training_without_hub(tmp_path, fake):
    steps = 4
    _cli("run", _plain_config(tmp_path / "plain.json", name="plain", max_steps=steps),
         "--out", tmp_path / "plain-out", "--cpu")
    _cli("run", _hub_config(tmp_path / "hub.json", name="hubbed", max_steps=steps),
         "--out", tmp_path / "hub-out", "--cpu")
    _assert_same_training(tmp_path / "plain-out" / "plain", tmp_path / "hub-out" / "hubbed")
    assert _published(fake) >= {_step(steps)}


def test_rotation_keeps_upload_source_and_records_skips(tmp_path, fake):
    steps = 7
    config = _hub_config(
        tmp_path / "hub.json", name="rotate", max_steps=steps, max_waiting=2, when_behind="skip",
    )
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "rotate"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="first upload blocked",
              process=process)
        _wait(lambda: (run / "hub.json").is_file() and _ledger(run).get("uploader", {}).get("step"),
              message="uploader named the in-flight step", process=process)
        inflight = _ledger(run)["uploader"]["step"]
        _wait(lambda: (run / "result.json").is_file(), message="skip mode finished training",
              process=process)
        snapshots = sorted((run / "checkpoints").glob("step_*.pt"))
        assert len(snapshots) <= 3
        assert any(
            not (run / "checkpoints" / f"{_step(step)}.pt").exists()
            for step in range(1, steps)
        )
        ledger = _ledger(run)
        skipped = {row["step"] for row in ledger.get("skipped", [])}
        assert skipped
        assert _step(steps) not in skipped
        waiting = set(ledger.get("waiting") or [])
        final_state = ledger["steps"].get(_step(steps), {}).get("state")
        assert _step(steps) in waiting or final_state in {"pending", "uploading", "completed"}
        _unblock(fake)
        stdout, stderr = _finish(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        _stop_process(process)

    published = _published(fake)
    assert _step(steps) in published
    assert inflight in published
    ledger = _ledger(run)
    skipped = {row["step"] for row in ledger.get("skipped", [])}
    assert skipped
    for step in skipped:
        assert step != _step(steps)
        assert ledger["steps"][step]["state"] == "skipped"


def test_final_checkpoint_is_attempted_after_result_and_wait_is_bounded(tmp_path, fake):
    steps = 4
    config = _hub_config(
        tmp_path / "hub.json", name="final-limit", max_steps=steps,
        timeout_seconds=30, final_timeout_seconds=3,
    )
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "final-limit"
    try:
        _wait(lambda: (run / "result.json").is_file(), message="result before final wait",
              process=process)
        assert _read(run / "result.json")["state"] in {"evaluating", "completed"}
        assert process.poll() is None
        waited_from = time.monotonic()
        stdout, stderr = _finish(process, timeout=25)
        assert process.returncode == 0, (stdout, stderr)
        assert time.monotonic() - waited_from < 20
    finally:
        _unblock(fake)
        _stop_process(process)

    status = _read(run / "status.json")
    result = _read(run / "result.json")
    assert status["state"] == "completed"
    assert result["state"] == "completed"
    assert result["optimizer_steps"] == steps
    log = (run / "stdout.log").read_text(encoding="utf-8") + stdout + stderr
    assert "realssl push" in log
    ledger = _ledger(run)
    missing = [label for label, row in ledger["steps"].items() if row["state"] != "completed"]
    assert missing
    assert _step(steps) in missing or _step(steps) not in _published(fake)


def test_final_checkpoint_publishes_when_hub_allows_it(tmp_path, fake):
    steps = 5
    config = _hub_config(
        tmp_path / "hub.json", name="final-ok", max_steps=steps, max_waiting=1, when_behind="skip",
    )
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "final-ok"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="early upload blocked",
              process=process)
        _wait(lambda: (run / "result.json").is_file(), message="training finished", process=process)
        skipped = {row["step"] for row in _ledger(run).get("skipped", [])}
        assert skipped
        assert _step(steps) not in skipped
        _unblock(fake)
        stdout, stderr = _finish(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        _stop_process(process)
    assert _step(steps) in _published(fake)
    assert _ledger(run)["steps"][_step(steps)]["state"] == "completed"


def test_push_during_training_hands_over_to_the_live_uploader(tmp_path, fake):
    steps = 4
    config = _hub_config(tmp_path / "hub.json", name="live-push", max_steps=steps)
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "live-push"
    pusher = None
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="upload blocked", process=process)
        _wait(lambda: (run / "checkpoints" / "last.pt").is_file(), message="checkpoint saved",
              process=process)
        pusher = _popen_cli("push", run)

        def push_handed_over() -> bool:
            if pusher.poll() is not None:
                return True
            folder = run / "uploads"
            return folder.is_dir() and any(folder.glob("push-*.json"))

        _wait(push_handed_over, timeout=30, message="push handed to the live uploader")
        if pusher.poll() is not None:
            stdout, stderr = pusher.communicate(timeout=5)
            assert "run lock held" not in (stdout + stderr)
            raise AssertionError(
                f"push exited while training still held the run: {pusher.returncode}\n{stdout}\n{stderr}"
            )
        _unblock(fake)
        push_out, push_err = pusher.communicate(timeout=WAIT)
        assert pusher.returncode == 0, (push_out, push_err)
        assert "run lock held" not in (push_out + push_err)
        stdout, stderr = _finish(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        if pusher is not None and pusher.poll() is None:
            pusher.kill()
            pusher.wait(timeout=5)
        _stop_process(process)
    assert _step(steps) in _published(fake)


def test_wait_mode_applies_backpressure_until_the_hub_catches_up(tmp_path, fake):
    steps = 6
    baseline_started = time.monotonic()
    _cli("run", _plain_config(tmp_path / "plain.json", name="plain", max_steps=steps),
         "--out", tmp_path / "plain-out", "--cpu")
    baseline = time.monotonic() - baseline_started

    config = _hub_config(
        tmp_path / "hub.json", name="wait-behind", max_steps=steps,
        max_waiting=1, when_behind="wait",
    )
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "wait-behind"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="upload blocked", process=process)

        def queue_full() -> bool:
            if not (run / "hub.json").is_file():
                return False
            ledger = _ledger(run)
            return len(ledger.get("waiting") or []) >= 1 and _metrics_step(run) >= 2

        _wait(queue_full, message="waiting queue filled", process=process)
        held = _metrics_step(run)
        try:
            _wait(
                lambda: (run / "result.json").is_file(),
                timeout=max(3 * baseline, baseline + 8),
                message="wait-mode pause",
                process=process,
            )
        except TimeoutError:
            pass
        else:
            raise AssertionError("when_behind=wait finished training while uploads were blocked")
        assert process.poll() is None
        assert _metrics_step(run) <= held + 1
        assert _metrics_step(run) < steps
        _unblock(fake)
        stdout, stderr = _finish(process)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        _stop_process(process)
    assert _metrics_step(run) == steps
    assert _step(steps) in _published(fake)
    assert float(_ledger(run).get("training_waited_seconds") or 0) > 0
    _assert_same_training(tmp_path / "plain-out" / "plain", run)


def test_stop_during_upload_keeps_checkpoint_and_resume_publishes(tmp_path, fake):
    steps = 6
    config = _hub_config(tmp_path / "hub.json", name="stop-upload", max_steps=steps)
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "stop-upload"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="upload blocked", process=process)
        _wait(lambda: _metrics_step(run) >= 2, message="saved before stop", process=process)
        _cli("stop", run)
        stdout, stderr = _finish(process, timeout=30)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _stop_process(process)
    assert (run / "checkpoints" / "last.pt").is_file()
    assert _read(run / "status.json")["state"] == "stopped"
    _unblock(fake)
    _cli("run", config, "--out", out, "--cpu", "--resume-stopped")
    assert _read(run / "status.json")["state"] == "completed"
    assert _last_payload(run)["optimizer_step"] == steps
    assert _step(steps) in _published(fake)


def test_kill_during_upload_then_resume_matches_uninterrupted(tmp_path, fake):
    steps = 6
    _cli("run", _plain_config(tmp_path / "full.json", name="full", max_steps=steps),
         "--out", tmp_path / "full-out", "--cpu")

    config = _hub_config(tmp_path / "hub.json", name="kill-upload", max_steps=steps)
    _block(fake, *range(1, steps + 1))
    out = tmp_path / "runs"
    process = _popen_cli("run", config, "--out", out, "--cpu")
    run = out / "kill-upload"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="upload blocked", process=process)
        _wait(lambda: (run / "checkpoints" / "last.pt").is_file(), message="checkpoint before kill",
              process=process)
        pid = int(_read(run / "status.json")["pid"])
        os.kill(pid, signal.SIGKILL)
        process.wait(timeout=20)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    assert (run / "checkpoints" / "last.pt").is_file()
    _unblock(fake)
    resume = ["run", config, "--out", out, "--cpu"]
    if _read(run / "status.json").get("state") == "failed":
        resume.append("--retry-failed")
    _cli(*resume)
    assert _read(run / "status.json")["state"] == "completed"
    killed = _last_payload(run)
    full = _last_payload(tmp_path / "full-out" / "full")
    assert killed["optimizer_step"] == full["optimizer_step"] == steps
    assert killed["config_fingerprint"] == full["config_fingerprint"]
    assert killed["data_fingerprint"] == full["data_fingerprint"]
    for key, tensor in full["objective_state"].items():
        assert torch.equal(tensor, killed["objective_state"][key]), key
    assert _step(steps) in _published(fake)


def test_two_rank_gloo_matches_training_without_hub(tmp_path, fake):
    steps = 4
    plain = json_object(_plain_config(tmp_path / "plain.json", name="ddp-plain", max_steps=steps))
    plain["devices"] = 2
    _write(tmp_path / "plain.json", plain)
    hubbed = json_object(_hub_config(tmp_path / "hub.json", name="ddp-hub", max_steps=steps))
    hubbed["devices"] = 2
    _write(tmp_path / "hub.json", hubbed)

    _cli("run", tmp_path / "plain.json", "--out", tmp_path / "plain-out", "--cpu", timeout=300)
    _block(fake, *range(1, steps + 1))
    process = _popen_cli("run", tmp_path / "hub.json", "--out", tmp_path / "hub-out", "--cpu")
    run = tmp_path / "hub-out" / "ddp-hub"
    try:
        _wait(lambda: (fake.root / "uploading").exists(), message="rank0 upload blocked",
              process=process, timeout=240)
        _wait(lambda: _metrics_step(run) >= 2, message="ddp training continued", process=process,
              timeout=240)
        _wait(lambda: (run / "result.json").is_file(), message="ddp result while blocked",
              process=process, timeout=240)
        _unblock(fake)
        stdout, stderr = _finish(process, timeout=300)
        assert process.returncode == 0, (stdout, stderr)
    finally:
        _unblock(fake)
        _stop_process(process)

    _assert_same_training(tmp_path / "plain-out" / "ddp-plain", run)
    published = _published(fake)
    assert _step(steps) in published
    calls = fake.root / "calls.jsonl"
    publishes = [
        json.loads(line) for line in calls.read_text().splitlines()
        if json.loads(line)[0] == "publish"
    ]
    steps_published = [row[2] for row in publishes]
    assert len(steps_published) == len(set(steps_published))
