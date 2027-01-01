"""Force-stop hung runs with ``realssl stop --kill-after`` (issue #33 section 3)."""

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

from audiotrainer.runs.cli import main
from audiotrainer.runs.files import write_json_atomic
from audiotrainer.runs.processes import (
    ProcessIdentity,
    collect_run_processes,
    linux_start_time,
    process_is_live,
    signal_if_same,
    stack_signal_targets,
)
from tests.runs.test_run_recovery import write_config

PYTHON = sys.executable
SRC = Path(__file__).resolve().parents[2] / "src"


def _env() -> dict[str, str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    pythonpath = str(SRC)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = pythonpath if not existing else pythonpath + os.pathsep + existing
    return env


def _read(path: Path):
    return json.loads(path.read_text())


def _cli(*args: str | Path, timeout: float = 180) -> subprocess.CompletedProcess:
    command = [PYTHON, "-m", "audiotrainer.runs.cli", *map(str, args)]
    with subprocess.Popen(
        command, env=_env(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=10)
            raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _spawn_cli(*args: str | Path) -> subprocess.Popen:
    command = [PYTHON, "-m", "audiotrainer.runs.cli", *map(str, args)]
    return subprocess.Popen(
        command, env=_env(), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _wait(predicate, timeout: float = 60.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("timed out waiting for condition")


def _alive(pid: int) -> bool:
    start = linux_start_time(pid)
    return start is not None and process_is_live(pid, start)


def _hang_plugin(path: Path, *, hang_rank: int | None = None) -> Path:
    rank_check = "True" if hang_rank is None else f"int(os.environ.get('RANK', '0')) == {hang_rank}"
    path.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from torch.utils.data import Dataset\n"
        "from audiossl.config import BatchConfig\n"
        "from audiossl.config.run import LoaderConfig\n"
        "from audiotrainer.data import DataSource, make_loader\n"
        "from audiotrainer.plugins import register_data\n"
        "from audiotrainer.synthetic_data import SyntheticDataSource, _SyntheticWaveformDataset\n"
        "\n"
        "class HangDataset(Dataset):\n"
        "    def __init__(self, inner, marker, pid_file, hang):\n"
        "        self.inner = inner\n"
        "        self.marker = Path(marker)\n"
        "        self.pid_file = Path(pid_file)\n"
        "        self.hang = hang\n"
        "    def __len__(self):\n"
        "        return len(self.inner)\n"
        "    def __getitem__(self, index):\n"
        "        if self.hang and self.marker.exists():\n"
        "            self.pid_file.write_text(str(os.getpid()))\n"
        "            while True:\n"
        "                time.sleep(0.05)\n"
        "        return self.inner[index]\n"
        "\n"
        "@register_data('issue33_hang')\n"
        "class HangSource(SyntheticDataSource):\n"
        "    marker: str = ''\n"
        "    pid_file: str = ''\n"
        "    hang_rank: int = -1\n"
        "    def make_train_loader(self, batch: BatchConfig, loader: LoaderConfig, *, generator, rank: int = 0, world_size: int = 1):\n"
        "        inner = _SyntheticWaveformDataset(\n"
        "            num_examples=self.num_examples, length=self.length,\n"
        "            num_classes=self.num_classes, seed=self.seed,\n"
        "        )\n"
        "        hang = self.hang_rank < 0 or rank == self.hang_rank\n"
        "        dataset = HangDataset(inner, self.marker, self.pid_file, hang)\n"
        "        return make_loader(dataset, batch, loader, generator=generator, collate_fn=self._collate, rank=rank, world_size=world_size)\n"
    )
    return path


def _hang_config(tmp_path: Path, *, name: str, devices: int = 1, num_workers: int = 0, hang_rank: int = -1, max_steps: int = 40) -> tuple[Path, Path, Path]:
    plugin = _hang_plugin(tmp_path / f"{name}_hang.py")
    cfg = write_config(tmp_path / f"{name}.json", name=name, max_steps=max_steps, save_every=1, num_workers=num_workers)
    payload = json.loads(cfg.read_text())
    marker = tmp_path / f"{name}.hang"
    pid_file = tmp_path / f"{name}.pid"
    payload["devices"] = devices
    payload["plugins"] = [plugin.name]
    payload["data"] = payload["data"] | {
        "type": "issue33_hang",
        "marker": str(marker),
        "pid_file": str(pid_file),
        "hang_rank": hang_rank,
    }
    payload["run"]["loader"] = {"num_workers": num_workers, "persistent_workers": num_workers > 0}
    cfg.write_text(json.dumps(payload, indent=2))
    return cfg, marker, pid_file


def test_linux_start_time_is_stat_field_22():
    start = linux_start_time(os.getpid())
    raw = Path(f"/proc/{os.getpid()}/stat").read_text()
    fields = raw[raw.rfind(")") + 2 :].split()
    assert start == int(fields[19])


def test_reused_pid_is_not_collected_or_signalled(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        start = linux_start_time(sleeper.pid)
        assert start is not None
        write_json_atomic(run_dir / "status.json", {
            "state": "running", "pid": sleeper.pid, "start_time": start + 1,
        })
        processes = run_dir / "processes"
        processes.mkdir()
        write_json_atomic(processes / "worker.json", {
            "pid": sleeper.pid, "start_time": start + 1, "role": "worker",
        })
        collected = collect_run_processes(run_dir)
        assert sleeper.pid not in {item.pid for item in collected}
        assert signal_if_same(ProcessIdentity(sleeper.pid, start + 1), signal.SIGTERM) is False
        assert _alive(sleeper.pid)
        assert stack_signal_targets(run_dir, collected) == []
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_missing_start_time_is_not_inferred_from_live_pid(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        write_json_atomic(run_dir / "status.json", {
            "state": "running", "pid": sleeper.pid,
        })
        workers = run_dir / "workers"
        workers.mkdir()
        write_json_atomic(workers / f"{sleeper.pid}.json", {"pid": sleeper.pid})
        collected = collect_run_processes(run_dir)
        assert sleeper.pid not in {item.pid for item in collected}
        assert _alive(sleeper.pid)
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_workers_sidecar_is_collected_when_start_time_matches(tmp_path):
    run_dir = tmp_path / "run"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        start = linux_start_time(sleeper.pid)
        workers = run_dir / "workers"
        workers.mkdir(parents=True)
        write_json_atomic(run_dir / "status.json", {"state": "running"})
        write_json_atomic(workers / f"{sleeper.pid}.json", {
            "pid": sleeper.pid, "start_time": start, "stack_signal": "SIGUSR1",
        })
        collected = collect_run_processes(run_dir)
        assert sleeper.pid in {item.pid for item in collected}
        targets = stack_signal_targets(run_dir, collected)
        assert {item.pid for item in targets} == {sleeper.pid}
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_data_worker_without_stack_signal_is_not_a_usr1_target(tmp_path):
    run_dir = tmp_path / "run"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        start = linux_start_time(sleeper.pid)
        workers = run_dir / "workers"
        workers.mkdir(parents=True)
        write_json_atomic(run_dir / "status.json", {"state": "running"})
        write_json_atomic(workers / f"{sleeper.pid}.json", {
            "pid": sleeper.pid, "start_time": start,
        })
        collected = collect_run_processes(run_dir)
        assert sleeper.pid in {item.pid for item in collected}
        assert stack_signal_targets(run_dir, collected) == []
        write_json_atomic(workers / f"{sleeper.pid}.json", {
            "pid": sleeper.pid, "start_time": start, "stack_signal": "SIGUSR1",
        })
        announced = stack_signal_targets(run_dir, collect_run_processes(run_dir))
        assert {item.pid for item in announced} == {sleeper.pid}
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_kill_after_healthy_run_saves_and_stops(tmp_path):
    cfg = write_config(tmp_path / "config.json", name="healthy", max_steps=400, save_every=1)
    out = tmp_path / "runs"
    run_dir = out / "healthy"
    queue = _spawn_cli("run", cfg, "--out", out, "--cpu")
    try:
        _wait(lambda: (run_dir / "metrics.jsonl").is_file() and (run_dir / "metrics.jsonl").stat().st_size > 0)
        stopped = _cli("stop", run_dir, "--reason", "enough", "--kill-after", "20")
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        status = _read(run_dir / "status.json")
        assert status["state"] == "stopped"
        assert status.get("ended") != "killed"
        assert (run_dir / "checkpoints" / "last.pt").is_file()
        queue.wait(timeout=30)
    finally:
        if queue.poll() is None:
            queue.send_signal(signal.SIGTERM)
            queue.wait(timeout=20)


def test_kill_after_finished_run_leaves_it_alone(tmp_path):
    cfg = write_config(tmp_path / "config.json", name="done", max_steps=2)
    out = tmp_path / "runs"
    finished = _cli("run", cfg, "--out", out, "--cpu")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    run_dir = out / "done"
    before = _read(run_dir / "status.json")
    stopped = _cli("stop", run_dir, "--kill-after", "1")
    assert stopped.returncode == 0, stopped.stdout + stopped.stderr
    after = _read(run_dir / "status.json")
    assert after["state"] == "completed"
    assert before["state"] == "completed"


@pytest.mark.parametrize("num_workers", [0, 1])
def test_kill_after_hung_data_worker_then_resume_matches(tmp_path, num_workers):
    cfg, marker, pid_file = _hang_config(
        tmp_path, name="hung", num_workers=num_workers, max_steps=8,
    )
    out = tmp_path / "runs"
    run_dir = out / "hung"
    queue = _spawn_cli("run", cfg, "--out", out, "--cpu")
    hung_pid = None
    try:
        _wait(lambda: (run_dir / "checkpoints" / "last.pt").is_file())
        marker.write_text("hang")
        _wait(pid_file.is_file)
        hung_pid = int(pid_file.read_text())
        stopped = _cli("stop", run_dir, "--reason", "stuck loader", "--kill-after", "2", timeout=60)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        status = _read(run_dir / "status.json")
        result = _read(run_dir / "result.json")
        assert status["state"] == "stopped"
        assert status["ended"] == "killed"
        assert result["ended"] == "killed"
        saved = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
        assert status["optimizer_step"] == saved["optimizer_step"]
        assert not _alive(hung_pid)
        queue.wait(timeout=30)
    finally:
        if queue.poll() is None:
            queue.send_signal(signal.SIGTERM)
            try:
                queue.wait(timeout=10)
            except subprocess.TimeoutExpired:
                queue.kill()
                queue.wait(timeout=5)
        if hung_pid is not None and _alive(hung_pid):
            os.kill(hung_pid, signal.SIGKILL)

    marker.unlink()
    resumed = _cli("run", cfg, "--out", out, "--cpu", "--resume-stopped")
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    baseline = tmp_path / "uninterrupted"
    full = _cli("run", cfg, "--out", baseline, "--cpu")
    assert full.returncode == 0, full.stdout + full.stderr
    actual = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    expected = torch.load(baseline / "hung/checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert actual["optimizer_step"] == expected["optimizer_step"] == 8
    for key, value in expected["model_state"].items():
        torch.testing.assert_close(actual["model_state"][key], value, rtol=0, atol=0)


def test_kill_after_one_stuck_rank(tmp_path):
    cfg, marker, pid_file = _hang_config(
        tmp_path, name="ddp-hang", devices=2, hang_rank=1, max_steps=8,
    )
    out = tmp_path / "runs"
    run_dir = out / "ddp-hang"
    queue = _spawn_cli("run", cfg, "--out", out, "--cpu")
    hung_pid = None
    try:
        _wait(lambda: (run_dir / "checkpoints" / "last.pt").is_file(), timeout=90)
        marker.write_text("hang")
        _wait(pid_file.is_file, timeout=90)
        hung_pid = int(pid_file.read_text())
        stopped = _cli("stop", run_dir, "--reason", "rank hung", "--kill-after", "2", timeout=60)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        status = _read(run_dir / "status.json")
        assert status["state"] == "stopped" and status["ended"] == "killed"
        assert not _alive(hung_pid)
        queue.wait(timeout=30)
    finally:
        if queue.poll() is None:
            queue.kill()
            queue.wait(timeout=10)
        if hung_pid is not None and _alive(hung_pid):
            os.kill(hung_pid, signal.SIGKILL)

    marker.unlink()
    resumed = _cli("run", cfg, "--out", out, "--cpu", "--resume-stopped", timeout=180)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _read(run_dir / "status.json")["state"] == "completed"


def test_kill_after_one_of_two_queue_runs(tmp_path):
    hang_cfg, marker, pid_file = _hang_config(tmp_path, name="hang-one", max_steps=20)
    healthy = write_config(tmp_path / "healthy.json", name="keep-going", max_steps=12, save_every=2)
    folder = tmp_path / "configs"
    folder.mkdir()
    hang_copy = folder / "hang-one.json"
    healthy_copy = folder / "keep-going.json"
    hang_copy.write_text(hang_cfg.read_text())
    healthy_copy.write_text(healthy.read_text())
    plugin_src = tmp_path / "hang-one_hang.py"
    (folder / plugin_src.name).write_text(plugin_src.read_text())
    payload = json.loads(hang_copy.read_text())
    payload["plugins"] = [plugin_src.name]
    hang_copy.write_text(json.dumps(payload, indent=2))

    out = tmp_path / "runs"
    queue = _spawn_cli("run", folder, "--out", out, "--cpu", "--cpu-slots", "2")
    hung_pid = None
    try:
        _wait(lambda: (out / "hang-one" / "checkpoints" / "last.pt").is_file())
        _wait(lambda: (out / "keep-going" / "status.json").is_file())
        marker.write_text("hang")
        _wait(pid_file.is_file)
        hung_pid = int(pid_file.read_text())
        stopped = _cli("stop", out / "hang-one", "--reason", "one hung", "--kill-after", "2", timeout=60)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        assert _read(out / "hang-one" / "status.json")["state"] == "stopped"
        _wait(lambda: _read(out / "keep-going" / "status.json").get("state") == "completed", timeout=90)
        queue.wait(timeout=30)
        assert _read(out / "keep-going" / "status.json")["state"] == "completed"
        assert not _alive(hung_pid)
    finally:
        if queue.poll() is None:
            queue.send_signal(signal.SIGTERM)
            queue.wait(timeout=20)
        if hung_pid is not None and _alive(hung_pid):
            os.kill(hung_pid, signal.SIGKILL)


def test_kill_after_without_queue_writes_stopped(tmp_path):
    cfg, marker, pid_file = _hang_config(tmp_path, name="orphan", max_steps=8)
    run_dir = tmp_path / "orphan-run"
    worker = subprocess.Popen(
        [PYTHON, "-m", "audiotrainer.runs.worker", str(cfg), str(run_dir), "--device", "cpu"],
        env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    hung_pid = None
    try:
        _wait(lambda: (run_dir / "checkpoints" / "last.pt").is_file())
        marker.write_text("hang")
        _wait(pid_file.is_file)
        hung_pid = int(pid_file.read_text())
        stopped = _cli("stop", run_dir, "--reason", "no queue", "--kill-after", "2", timeout=60)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        status = _read(run_dir / "status.json")
        assert status["state"] == "stopped" and status["ended"] == "killed"
        worker.wait(timeout=15)
        assert not _alive(hung_pid)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        if hung_pid is not None and _alive(hung_pid):
            os.kill(hung_pid, signal.SIGKILL)


def test_kill_after_leaves_unrelated_process_with_stale_record(tmp_path):
    cfg, marker, pid_file = _hang_config(tmp_path, name="safe", max_steps=8)
    out = tmp_path / "runs"
    run_dir = out / "safe"
    queue = _spawn_cli("run", cfg, "--out", out, "--cpu")
    sleeper = subprocess.Popen(["sleep", "60"])
    hung_pid = None
    try:
        _wait(lambda: (run_dir / "checkpoints" / "last.pt").is_file())
        marker.write_text("hang")
        _wait(pid_file.is_file)
        hung_pid = int(pid_file.read_text())
        start = linux_start_time(sleeper.pid)
        processes = run_dir / "processes"
        processes.mkdir(exist_ok=True)
        write_json_atomic(processes / "data-stale.json", {
            "pid": sleeper.pid, "start_time": int(start) + 99, "role": "data",
        })
        ranks = run_dir / "ranks"
        ranks.mkdir(exist_ok=True)
        write_json_atomic(ranks / "9.json", {
            "rank": 9, "pid": sleeper.pid, "start_time": int(start) + 99,
        })
        stopped = _cli("stop", run_dir, "--kill-after", "2", timeout=60)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        assert _alive(sleeper.pid)
        assert not _alive(hung_pid)
        queue.wait(timeout=30)
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)
        if queue.poll() is None:
            queue.kill()
            queue.wait(timeout=5)
        if hung_pid is not None and _alive(hung_pid):
            os.kill(hung_pid, signal.SIGKILL)


def test_ranks_sidecar_readiness_requires_stack_signal(tmp_path):
    run_dir = tmp_path / "run"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        start = linux_start_time(sleeper.pid)
        ranks = run_dir / "ranks"
        ranks.mkdir(parents=True)
        write_json_atomic(run_dir / "status.json", {"state": "running"})
        write_json_atomic(ranks / "1.json", {
            "rank": 1, "pid": sleeper.pid, "start_time": start,
        })
        collected = collect_run_processes(run_dir)
        assert sleeper.pid in {item.pid for item in collected}
        assert stack_signal_targets(run_dir, collected) == []
        write_json_atomic(ranks / "1.json", {
            "rank": 1, "pid": sleeper.pid, "start_time": start, "stack_signal": "SIGUSR1",
        })
        announced = stack_signal_targets(run_dir, collect_run_processes(run_dir))
        assert {item.pid for item in announced} == {sleeper.pid}
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_unkillable_process_is_not_marked_stopped(tmp_path, monkeypatch):
    from audiotrainer.runs import force_stop

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        start = linux_start_time(sleeper.pid)
        write_json_atomic(run_dir / "status.json", {
            "state": "running", "pid": sleeper.pid, "start_time": start, "name": "stuck",
        })
        monkeypatch.setattr(force_stop, "KILL_WAIT_SECONDS", 0.4)
        monkeypatch.setattr(force_stop, "STACK_WAIT_SECONDS", 0.0)
        monkeypatch.setattr(force_stop, "signal_if_same", lambda ident, signum: True)
        code = force_stop.force_stop_run(run_dir, kill_after=0.1, reason="d-state")
        assert code == 1
        status = _read(run_dir / "status.json")
        assert status["state"] == "running"
        assert status.get("ended") != "killed"
        assert _alive(sleeper.pid)
        assert (run_dir / "stop_requested.json").is_file()
    finally:
        sleeper.kill()
        sleeper.wait(timeout=5)


def test_cli_stop_without_kill_after_still_returns_at_once(tmp_path, capsys):
    cfg = write_config(tmp_path / "config.json", name="plain", max_steps=2)
    run_dir = tmp_path / "plain"
    run_dir.mkdir()
    (run_dir / "status.json").write_text("{}")
    assert main(["stop", str(run_dir), "--reason", "later"]) == 0
    assert "stop requested" in capsys.readouterr().out
    assert (run_dir / "stop_requested.json").is_file()
