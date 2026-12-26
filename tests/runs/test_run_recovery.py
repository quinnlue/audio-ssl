"""Regression tests for crash recovery blockers on issue #3."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.execute import Action, plan_run
from audiotrainer.runs.files import RunLock
from audiotrainer.runs.spec import load_run_spec
from testkit import configs as c

DEVICE = "cpu"
SUBPROCESS_TIMEOUT = 180.0


def _tiny_train(objective, *, max_steps: int | None = 10, max_epochs: int | None = None) -> dict:
    train = c.training(objective)
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch,
                per_device_batch_size=2,
                gradient_accumulation_steps=1,
            ),
            loop=replace(
                train.trainer.loop,
                max_steps=max_steps,
                max_epochs=max_epochs,
            ),
        ),
    )
    return experiment_payload(train)


def write_config(
    path: Path,
    *,
    name: str = "tiny-run",
    max_steps: int | None = 10,
    max_epochs: int | None = None,
    save_every: int = 2,
    num_workers: int = 0,
    persistent_workers: bool = False,
) -> Path:
    payload: dict = {
        "name": name,
        "train": _tiny_train(c.mae_objective(), max_steps=max_steps, max_epochs=max_epochs),
        "data": {
            "type": "synthetic",
            "num_examples": 12,
            "num_val_examples": 0,
            "length": 640,
            "num_classes": 0,
            "seed": 3,
        },
        "run": {
            "checkpoint": {"save_every_n_steps": save_every},
            "loader": {
                "num_workers": num_workers,
                "persistent_workers": persistent_workers,
            },
            "stdout_logging": False,
        },
        "devices": 1,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _env_base() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1"}


def _worker_cmd(config: Path, run_dir: Path, *, retry: bool = False) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.worker",
        str(config),
        str(run_dir),
        "--device",
        DEVICE,
    ]
    if retry:
        cmd.append("--retry-failed")
    return cmd


def _signal_worker_cmd(config: Path, run_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tests.runs.signal_worker",
        str(config),
        str(run_dir),
        "--device",
        DEVICE,
    ]


def _run_worker(config: Path, run_dir: Path, *, retry: bool = False) -> int:
    return subprocess.run(
        _worker_cmd(config, run_dir, retry=retry),
        env=_env_base(),
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    ).returncode


def _wait_for_marker(marker: Path, proc: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not marker.is_file():
        code = proc.poll()
        if code is not None:
            raise AssertionError(f"worker exited {code} before rendezvous marker")
        if time.monotonic() > deadline:
            proc.kill()
            raise TimeoutError(f"timed out waiting for marker {marker}")
        time.sleep(0.02)


def _child_pids(ppid: int) -> list[int]:
    found: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return found
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8").split()
            if int(stat[3]) == ppid:
                found.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return found


def _kill_pids(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _wait_until(predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def test_sigkill_with_dataloader_workers_releases_lock(tmp_path: Path) -> None:
    cfg = write_config(
        tmp_path / "cfg.json",
        name="worker-lock",
        max_steps=20,
        num_workers=2,
        persistent_workers=True,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "rendezvous.marker"
    release = run_dir / "rendezvous.release"
    env = _env_base()
    env.update(
        {
            "RENDEZVOUS_MARKER": str(marker),
            "RENDEZVOUS_RELEASE": str(release),
            "RENDEZVOUS_STEP": "3",
            "RENDEZVOUS_TIMEOUT": str(SUBPROCESS_TIMEOUT),
        }
    )
    proc = subprocess.Popen(_signal_worker_cmd(cfg, run_dir), env=env)
    children: list[int] = []
    try:
        _wait_for_marker(marker, proc, SUBPROCESS_TIMEOUT)
        children = _child_pids(proc.pid)
        assert children, "expected DataLoader workers to be alive at the pause"
        proc.kill()
        assert proc.wait(timeout=30) != 0
        assert _wait_until(lambda: not RunLock.is_held(run_dir), timeout=5.0), (
            "run.lock stayed held after SIGKILL while loader workers may still be alive"
        )
        status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "running"
        assert plan_run(load_run_spec(cfg), run_dir) == Action.RESUME
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        _kill_pids(children)

    assert _run_worker(cfg, run_dir) == 0
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["attempt"] == 2
    assert not RunLock.is_held(run_dir)


def test_epoch_run_recovers_after_export_failure(tmp_path: Path) -> None:
    cfg = write_config(
        tmp_path / "cfg.json",
        name="epoch-recover",
        max_steps=None,
        max_epochs=2,
        save_every=2,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "rendezvous.marker"
    release = run_dir / "rendezvous.release"
    env = _env_base()
    env.update(
        {
            "RENDEZVOUS_MARKER": str(marker),
            "RENDEZVOUS_RELEASE": str(release),
            "RENDEZVOUS_STEP": "12",
            "RENDEZVOUS_TIMEOUT": str(SUBPROCESS_TIMEOUT),
        }
    )
    proc = subprocess.Popen(_signal_worker_cmd(cfg, run_dir), env=env)
    _wait_for_marker(marker, proc, SUBPROCESS_TIMEOUT)
    proc.send_signal(signal.SIGTERM)
    release.write_text("go", encoding="utf-8")
    assert proc.wait(timeout=SUBPROCESS_TIMEOUT) == 4

    last_path = run_dir / "checkpoints" / "last.pt"
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    assert int(payload["epoch"]) == 1
    assert int(payload["optimizer_step"]) == 12

    export_path = run_dir / "checkpoints" / "model.safetensors"
    if export_path.exists():
        if export_path.is_dir():
            shutil.rmtree(export_path)
        else:
            export_path.unlink()
    export_path.mkdir()

    assert _run_worker(cfg, run_dir) == 1
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    assert int(payload["epoch"]) == 1
    assert int(payload["optimizer_step"]) == 12
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"

    shutil.rmtree(export_path)
    assert _run_worker(cfg, run_dir, retry=True) == 0
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert export_path.is_file()
    payload = torch.load(last_path, map_location="cpu", weights_only=False)
    assert int(payload["optimizer_step"]) == 12


def test_evals_only_recovery_keeps_optimizer_step(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=6)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    status["state"] = "evaluating"
    status["optimizer_step"] = 0
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
    assert plan_run(load_run_spec(cfg), run_dir) == Action.EVALS_ONLY
    assert _run_worker(cfg, run_dir) == 0
    recovered = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert recovered["state"] == "completed"
    assert recovered["optimizer_step"] == result["optimizer_steps"]
    assert recovered["optimizer_step"] == 6


def test_train_log_includes_package_logs_outside_fit(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=3)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    text = (run_dir / "train.log").read_text(encoding="utf-8")
    assert "run fingerprint=" in text
