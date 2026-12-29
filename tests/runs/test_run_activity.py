"""Activity files, stack dumps, loader timeouts, and skipped-step metrics (issue #33)."""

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
from safetensors.torch import load_file

from audiossl.config.run import LoaderConfig, RunConfig
from audiotrainer.runs.activity import RunActivity, process_start_time
from audiotrainer.runs.spec import load_run_spec, run_identity
from tests.runs.test_single_run import write_config

DEVICE = "cpu"
TIMEOUT = 180.0

PLUGIN = r'''
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset

from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig
from audiotrainer.collate_fn import collate_fn
from audiotrainer.data import DataSource, make_loader
from audiotrainer.plugins import register_data


class _Clips(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict:
        mode = os.environ.get("AUDIO_SSL_TEST_MODE", "")
        marker = os.environ.get("AUDIO_SSL_TEST_MARKER")
        if marker:
            Path(marker).write_text(str(os.getpid()), encoding="utf-8")
        if mode == "hang":
            time.sleep(3600)
        # Shuffle means the first sample is often not index 0, so block every item.
        if mode == "block":
            time.sleep(float(os.environ.get("AUDIO_SSL_BLOCK_SEC", "3")))
        t = torch.arange(640, dtype=torch.float32) / 16000.0
        return {"x": torch.sin(2.0 * math.pi * 440.0 * t)}


@register_data("activity_synth")
class ActivitySynth(DataSource):
    def fingerprint(self) -> str:
        return "activity_synth"

    def make_train_loader(
        self, batch: BatchConfig, loader: LoaderConfig, *, generator, rank=0, world_size=1
    ):
        return make_loader(
            _Clips(),
            batch,
            loader,
            generator=generator,
            collate_fn=lambda items: collate_fn({"x": [item["x"] for item in items]}),
            rank=rank,
            world_size=world_size,
        )

    def make_val_loader(self, batch: BatchConfig, loader: LoaderConfig, *, generator):
        return None
'''


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1", **extra}


def _worker(config: Path, run_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "audiotrainer.runs.worker",
        str(config),
        str(run_dir),
        "--device",
        DEVICE,
    ]


def _cli_status(out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", "status", str(out)],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _write_plugin_config(path: Path, plugin: Path, **kwargs) -> Path:
    write_config(path, **kwargs)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["plugins"] = [str(plugin)]
    payload["data"] = {"type": "activity_synth"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _wait(predicate, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        if proc.poll() is not None:
            raise AssertionError(f"process exited {proc.returncode} before condition")
        time.sleep(0.05)
    raise AssertionError("timed out waiting for condition")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _kill_workers(run_dir: Path) -> None:
    workers = run_dir / "workers"
    if not workers.is_dir():
        return
    for path in workers.glob("*.json"):
        try:
            os.kill(_read(path)["pid"], signal.SIGKILL)
        except OSError:
            pass


def test_process_start_time_matches_proc_stat() -> None:
    pid = os.getpid()
    raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    fields = raw[raw.rfind(")") + 2 :].split()
    assert process_start_time(pid) == int(fields[19])


def test_new_run_fields_do_not_change_identity(tmp_path: Path) -> None:
    base = write_config(tmp_path / "a.json", max_steps=2)
    changed = tmp_path / "b.json"
    payload = json.loads(base.read_text(encoding="utf-8"))
    payload["run"]["loader"]["timeout_seconds"] = 12
    payload["run"]["loader"]["num_workers"] = 1
    payload["run"]["collective_timeout_minutes"] = 5
    changed.write_text(json.dumps(payload), encoding="utf-8")
    left, right = load_run_spec(base), load_run_spec(changed)
    assert run_identity(left) == run_identity(right)
    assert left.train == right.train


def test_loader_timeout_defaults_and_rejects_negative() -> None:
    from audiossl.config import validate_config

    assert LoaderConfig().timeout_seconds == 0.0
    assert RunConfig().collective_timeout_minutes == 60.0
    validate_config(LoaderConfig(timeout_seconds=0, num_workers=0))
    with pytest.raises((TypeError, ValueError)):
        validate_config(LoaderConfig(timeout_seconds=-1))
    with pytest.raises((TypeError, ValueError)):
        validate_config(RunConfig(collective_timeout_minutes=0))


def test_activity_writer_swallows_unwritable_folder(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    activity = RunActivity(blocker, {"optimizer_step": 0}, owns_status=True)
    activity.activity("train")
    activity.note_step(1, force=True)


def test_completed_run_writes_activity_ranks_stacks_and_skipped_steps(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4, save_every=2)
    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["data"]["num_val_examples"] = 4
    payload["run"]["evaluation"] = {"every_n_steps": 2, "at_train_end": True}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    run_dir = tmp_path / "run"
    proc = subprocess.run(_worker(cfg, run_dir), env=_env(), timeout=TIMEOUT, check=False)
    assert proc.returncode == 0
    status = _read(run_dir / "status.json")
    assert status["state"] == "completed"
    assert status["activity"] == "finish"
    assert status["stack_signal"] == "SIGUSR1"
    assert isinstance(status["start_time"], int)
    rank = _read(run_dir / "ranks" / "0.json")
    assert rank["rank"] == 0
    assert rank["pid"] == status["pid"]
    assert rank["start_time"] == status["start_time"]
    assert rank["stack_signal"] == "SIGUSR1"
    assert (run_dir / "stacks" / f"0-{status['pid']}.txt").is_file()
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "event" not in json.loads(line)
    ]
    assert rows and all(row["train/skipped_steps"] == 0 for row in rows)
    assert status["last_checkpoint"]["optimizer_step"] == 4
    shown = _cli_status(tmp_path)
    assert shown.returncode == 0
    assert "finish" in shown.stdout


def test_activity_changes_and_goes_stale_when_main_thread_blocks(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    cfg = _write_plugin_config(tmp_path / "cfg.json", plugin, max_steps=3, save_every=1)
    marker = tmp_path / "blocked.pid"
    run_dir = tmp_path / "run"
    proc = subprocess.Popen(
        _worker(cfg, run_dir),
        env=_env(
            AUDIO_SSL_TEST_MODE="block",
            AUDIO_SSL_BLOCK_SEC="3",
            AUDIO_SSL_TEST_MARKER=str(marker),
        ),
    )
    try:
        _wait(
            lambda: (run_dir / "status.json").is_file()
            and _read(run_dir / "status.json").get("activity") == "train",
            proc,
        )
        _wait(marker.is_file, proc)
        first = _read(run_dir / "status.json")
        time.sleep(1.2)
        second = _read(run_dir / "status.json")
        assert first["activity"] == "train"
        assert second["updated_at"] == first["updated_at"]
        assert second["activity_since"] == first["activity_since"]
        rank_first = _read(run_dir / "ranks" / "0.json")
        time.sleep(0.4)
        rank_second = _read(run_dir / "ranks" / "0.json")
        assert rank_second["updated_at"] == rank_first["updated_at"]
    finally:
        proc.wait(timeout=TIMEOUT)
    assert proc.returncode == 0
    assert _read(run_dir / "status.json")["activity"] == "finish"


def test_sigusr1_during_blocked_c_call_writes_stacks_and_keeps_weights(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    cfg_u = _write_plugin_config(tmp_path / "u.json", plugin, name="same", max_steps=3, save_every=3)
    cfg_i = _write_plugin_config(tmp_path / "i.json", plugin, name="same", max_steps=3, save_every=3)
    uninterrupted = tmp_path / "uninterrupted"
    blocked = tmp_path / "blocked"
    finished = subprocess.run(_worker(cfg_u, uninterrupted), env=_env(), timeout=TIMEOUT, check=False)
    assert finished.returncode == 0

    marker = tmp_path / "blocked.pid"
    proc = subprocess.Popen(
        _worker(cfg_i, blocked),
        env=_env(
            AUDIO_SSL_TEST_MODE="block",
            AUDIO_SSL_BLOCK_SEC="4",
            AUDIO_SSL_TEST_MARKER=str(marker),
        ),
    )
    try:
        _wait(
            lambda: (blocked / "status.json").is_file()
            and _read(blocked / "status.json").get("stack_signal") == "SIGUSR1",
            proc,
        )
        _wait(marker.is_file, proc)
        pid = int(_read(blocked / "status.json")["pid"])
        os.kill(pid, signal.SIGUSR1)
        stack = blocked / "stacks" / f"0-{pid}.txt"
        _wait(lambda: stack.is_file() and stack.stat().st_size > 0, proc, timeout=10)
        text = stack.read_text(encoding="utf-8")
        assert len(text) > 20
    finally:
        assert proc.wait(timeout=TIMEOUT) == 0
    left = torch.load(
        uninterrupted / "checkpoints" / "last.pt", map_location="cpu", weights_only=False
    )
    right = torch.load(blocked / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    for key, tensor in left["model_state"].items():
        assert torch.equal(tensor, right["model_state"][key])
    assert load_file(blocked / "checkpoints" / "model.safetensors")


def test_unwritable_status_files_do_not_end_training(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=3, save_every=3)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "ranks").write_text("not-a-dir", encoding="utf-8")
    (run_dir / "stacks").write_text("not-a-dir", encoding="utf-8")
    proc = subprocess.run(_worker(cfg, run_dir), env=_env(), timeout=TIMEOUT, check=False)
    assert proc.returncode == 0
    assert _read(run_dir / "status.json")["state"] == "completed"


def test_hanging_worker_without_timeout_stays_running(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    cfg = _write_plugin_config(tmp_path / "cfg.json", plugin, max_steps=2, save_every=2)
    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["run"]["loader"] = {"num_workers": 1, "timeout_seconds": 0}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    run_dir = tmp_path / "run"
    proc = subprocess.Popen(_worker(cfg, run_dir), env=_env(AUDIO_SSL_TEST_MODE="hang"))
    try:
        _wait(lambda: (run_dir / "ranks" / "0.json").is_file(), proc)

        def _ready_worker():
            folder = run_dir / "workers"
            if not folder.is_dir():
                return None
            for path in folder.glob("*.json"):
                payload = _read(path)
                if payload.get("stack_signal") == "SIGUSR1":
                    return payload
            return None

        _wait(lambda: _ready_worker() is not None, proc)
        worker = _ready_worker()
        assert worker is not None
        rank = _read(run_dir / "ranks" / "0.json")
        assert worker["start_time"] == process_start_time(worker["pid"])
        assert worker["stack_signal"] == "SIGUSR1"
        assert rank["start_time"] == process_start_time(rank["pid"])
        time.sleep(1.5)
        status = _read(run_dir / "status.json")
        assert status["state"] == "running"
        assert proc.poll() is None
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
        _kill_workers(run_dir)


def test_hanging_worker_with_timeout_fails_and_names_the_setting(tmp_path: Path) -> None:
    plugin = tmp_path / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    cfg = _write_plugin_config(tmp_path / "cfg.json", plugin, max_steps=2, save_every=2)
    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["run"]["loader"] = {"num_workers": 1, "timeout_seconds": 1}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    run_dir = tmp_path / "run"
    proc = subprocess.run(
        _worker(cfg, run_dir),
        env=_env(AUDIO_SSL_TEST_MODE="hang"),
        timeout=TIMEOUT,
        check=False,
    )
    assert proc.returncode != 0
    status = _read(run_dir / "status.json")
    assert status["state"] == "failed"
    message = status["error"]["message"]
    assert "run.loader.timeout_seconds" in message
    _kill_workers(run_dir)


def test_two_ranks_each_write_rank_file(tmp_path: Path) -> None:
    from tests.runs.test_ddp import write_config as write_ddp

    cfg = write_ddp(tmp_path / "ddp.json", name="activity-ddp", max_steps=2, devices=2)
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "audiotrainer.runs.cli",
            "run",
            str(cfg),
            "--out",
            str(out),
            "--cpu",
        ],
        env=_env(),
        timeout=TIMEOUT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    run_dir = out / "activity-ddp"
    status = _read(run_dir / "status.json")
    assert status["state"] == "completed"
    assert status["optimizer_step"] == 2
    ranks = sorted((run_dir / "ranks").glob("[0-9].json"))
    assert [path.name for path in ranks] == ["0.json", "1.json"]
    for path in ranks:
        payload = _read(path)
        assert payload["stack_signal"] == "SIGUSR1"
        assert isinstance(payload["start_time"], int)
        assert payload["start_time"] > 0
        assert payload["pid"] > 0

def test_adopt_status_keeps_rank0_progress(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    parent = RunActivity(
        run_dir,
        {"optimizer_step": 0, "pid": 1},
        rank="worker",
        owns_status=True,
    )
    parent.activity("startup")
    disk = {
        "optimizer_step": 7,
        "last_checkpoint": {"optimizer_step": 7, "path": "checkpoints/last.pt"},
        "activity": "finish",
        "pid": 1,
    }
    parent.adopt_status(disk)
    parent.owns_status = True
    parent.activity("eval")
    written = _read(run_dir / "status.json")
    assert written["optimizer_step"] == 7
    assert written["last_checkpoint"]["optimizer_step"] == 7
