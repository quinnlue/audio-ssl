"""CPU single-run worker tests (issue #3)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import pytest
import torch
from safetensors.torch import load_file

from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.execute import Action, IdentityMismatchError, execute_run, plan_run
from audiotrainer.runs.files import RunLock
from audiotrainer.runs.spec import load_run_spec, run_identity
from testkit import configs as c

DEVICE = "cpu"
SUBPROCESS_TIMEOUT = 180.0


def _tiny_train(objective, *, max_steps: int = 10, grad_accum: int = 1) -> dict:
    train = c.training(objective)
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch,
                per_device_batch_size=2,
                gradient_accumulation_steps=grad_accum,
            ),
            loop=replace(
                train.trainer.loop,
                max_steps=max_steps,
                max_epochs=None,
            ),
        ),
    )
    return experiment_payload(train)


def write_config(
    path: Path,
    *,
    name: str = "tiny-run",
    objective=None,
    max_steps: int = 10,
    grad_accum: int = 1,
    save_every: int = 2,
    data_overrides: dict | None = None,
) -> Path:
    objective = objective or c.mae_objective()
    data = {
        "type": "synthetic",
        "num_examples": 12,
        "num_val_examples": 0,
        "length": 640,
        "num_classes": 0,
        "seed": 3,
    }
    if data_overrides:
        data.update(data_overrides)
    payload: dict = {
        "name": name,
        "train": _tiny_train(objective, max_steps=max_steps, grad_accum=grad_accum),
        "data": data,
        "run": {
            "checkpoint": {"save_every_n_steps": save_every},
            "loader": {"num_workers": 0},
            "stdout_logging": False,
        },
        "devices": 1,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _signal_worker_cmd(config: Path, run_dir: Path, *, retry: bool = False) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "tests.runs.signal_worker",
        str(config),
        str(run_dir),
        "--device",
        DEVICE,
    ]
    if retry:
        cmd.append("--retry-failed")
    return cmd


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


def _env_base(run_dir: Path) -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1"}


_HARNESS_CHECKPOINT_CALLBACKS = frozenset({"PauseAtOptimizerStep"})


def _drop_harness_callback_state(run_dir: Path) -> None:
    """Remove test-only callback blobs so production worker can resume ``last.pt``."""

    path = run_dir / "checkpoints" / "last.pt"
    if not path.exists():
        return
    payload = torch.load(path, map_location="cpu", weights_only=False)
    callbacks = dict(payload.get("callbacks") or {})
    for name in _HARNESS_CHECKPOINT_CALLBACKS:
        callbacks.pop(name, None)
    payload["callbacks"] = callbacks
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _run_worker(config: Path, run_dir: Path) -> int:
    return subprocess.run(
        _worker_cmd(config, run_dir),
        env=_env_base(run_dir),
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    ).returncode


def _state_dict_from_last(run_dir: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    return ckpt["model_state"]


def assert_state_dicts_equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(left[key], right[key]), key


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


def _run_with_rendezvous(
    config: Path,
    run_dir: Path,
    *,
    pause_step: int,
    on_marker: Callable[[subprocess.Popen[bytes]], None],
) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "rendezvous.marker"
    release = run_dir / "rendezvous.release"
    env = _env_base(run_dir)
    env.update(
        {
            "RENDEZVOUS_MARKER": str(marker),
            "RENDEZVOUS_RELEASE": str(release),
            "RENDEZVOUS_STEP": str(pause_step),
            "RENDEZVOUS_TIMEOUT": str(SUBPROCESS_TIMEOUT),
        }
    )
    proc = subprocess.Popen(_signal_worker_cmd(config, run_dir), env=env)
    _wait_for_marker(marker, proc, SUBPROCESS_TIMEOUT)
    on_marker(proc)
    release.write_text("go", encoding="utf-8")
    try:
        return proc.wait(timeout=SUBPROCESS_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise


def test_run_completes_layout_and_weights_match(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=6)
    run_dir = tmp_path / "out"
    spec = load_run_spec(cfg)
    assert _run_worker(cfg, run_dir) == 0
    for rel in (
        "config.json",
        "status.json",
        "result.json",
        "metrics.jsonl",
        "stdout.log",
        "train.log",
        "provenance.json",
        "attempts/0001.json",
        "checkpoints/last.pt",
        "checkpoints/model.safetensors",
    ):
        assert (run_dir / rel).exists(), rel
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["state"] == "completed"
    assert result["identity"] == run_identity(spec)
    assert_state_dicts_equal(_state_dict_from_last(run_dir), load_file(run_dir / "checkpoints" / "model.safetensors"))


def test_resume_matches_uninterrupted_after_sigterm(tmp_path: Path) -> None:
    cfg_u = write_config(tmp_path / "uninterrupted.json", name="sig-run", max_steps=14)
    cfg_i = write_config(tmp_path / "interrupt.json", name="sig-run", max_steps=14)
    run_u, run_i = tmp_path / "uninterrupted", tmp_path / "interrupted"
    assert _run_worker(cfg_u, run_u) == 0

    def term(proc: subprocess.Popen[bytes]) -> None:
        proc.send_signal(signal.SIGTERM)

    assert _run_with_rendezvous(cfg_i, run_i, pause_step=4, on_marker=term) == 4
    assert json.loads((run_i / "status.json").read_text(encoding="utf-8"))["state"] == "interrupted"
    _drop_harness_callback_state(run_i)
    assert _run_worker(cfg_i, run_i) == 0
    assert_state_dicts_equal(_state_dict_from_last(run_u), _state_dict_from_last(run_i))


def test_resume_grad_accum_mae_matches_uninterrupted(tmp_path: Path) -> None:
    cfg_u = write_config(tmp_path / "u.json", name="accum-run", max_steps=10, grad_accum=2)
    cfg_i = write_config(tmp_path / "i.json", name="accum-run", max_steps=10, grad_accum=2)
    run_u, run_i = tmp_path / "uninterrupted", tmp_path / "interrupted"
    assert _run_worker(cfg_u, run_u) == 0

    def term(proc: subprocess.Popen[bytes]) -> None:
        proc.send_signal(signal.SIGTERM)

    assert _run_with_rendezvous(cfg_i, run_i, pause_step=3, on_marker=term) == 4
    _drop_harness_callback_state(run_i)
    assert _run_worker(cfg_i, run_i) == 0
    assert_state_dicts_equal(_state_dict_from_last(run_u), _state_dict_from_last(run_i))


def test_metrics_monotonic_and_two_attempts_after_resume(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=12)
    run_dir = tmp_path / "run"

    def term(proc: subprocess.Popen[bytes]) -> None:
        proc.send_signal(signal.SIGTERM)

    assert _run_with_rendezvous(cfg, run_dir, pause_step=3, on_marker=term) == 4
    _drop_harness_callback_state(run_dir)
    assert _run_worker(cfg, run_dir) == 0
    steps = [
        int(json.loads(line)["optimizer_step"])
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "optimizer_step" in line and "event" not in line
    ]
    assert steps == sorted(steps)
    assert (run_dir / "attempts/0001.json").exists()
    assert (run_dir / "attempts/0002.json").exists()


def test_sigkill_then_resume(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=20)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "rendezvous.marker"
    release = run_dir / "rendezvous.release"
    env = _env_base(run_dir)
    env.update({"RENDEZVOUS_MARKER": str(marker), "RENDEZVOUS_RELEASE": str(release), "RENDEZVOUS_STEP": "3"})
    proc = subprocess.Popen(_signal_worker_cmd(cfg, run_dir), env=env)
    _wait_for_marker(marker, proc, SUBPROCESS_TIMEOUT)
    proc.kill()
    assert proc.wait(timeout=30) != 0
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "running"
    assert not RunLock.is_held(run_dir)
    _drop_harness_callback_state(run_dir)
    assert _run_worker(cfg, run_dir) == 0


def test_completed_run_is_skipped(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    mtime = (run_dir / "result.json").stat().st_mtime
    time.sleep(0.05)
    assert plan_run(load_run_spec(cfg), run_dir) == Action.SKIP
    assert _run_worker(cfg, run_dir) == 0
    assert (run_dir / "result.json").stat().st_mtime == mtime


def test_failed_run_exit_one(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["init_from"] = {"checkpoint": str(tmp_path / "missing.pt")}
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert _run_worker(cfg, run_dir) == 1
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["error"] and status["error"]["message"]


def test_identity_mismatch_refused(tmp_path: Path) -> None:
    cfg1 = write_config(tmp_path / "a.json", name="same", max_steps=4)
    run_dir = tmp_path / "same"
    assert _run_worker(cfg1, run_dir) == 0
    cfg2 = write_config(tmp_path / "b.json", name="same", max_steps=4)
    train = json.loads(cfg2.read_text(encoding="utf-8"))
    train["train"]["trainer"]["optimizer"]["lr"] = 2e-3
    cfg2.write_text(json.dumps(train, indent=2), encoding="utf-8")
    spec = load_run_spec(cfg2)
    with pytest.raises(IdentityMismatchError):
        plan_run(spec, run_dir)
    assert _run_worker(cfg2, run_dir) == 2
    assert json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["identity"] == run_identity(
        load_run_spec(cfg1)
    )


def test_final_last_checkpoint_step(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=5, save_every=2)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    ckpt = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    assert int(ckpt["optimizer_step"]) == 5


def test_train_log_on_second_inprocess_run(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=3)
    run_a, run_b = tmp_path / "a", tmp_path / "b"
    spec_a = load_run_spec(cfg)
    spec_b = load_run_spec(write_config(tmp_path / "b.json", name="b-run", max_steps=3))
    assert execute_run(spec_a, run_a, device=DEVICE)[1] == 0
    assert execute_run(spec_b, run_b, device=DEVICE)[1] == 0
    assert (run_b / "train.log").exists()


def test_evaluating_crash_finalizes_without_retraining(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=6)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    metrics_before = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    last_mtime = (run_dir / "checkpoints" / "last.pt").stat().st_mtime
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    status["state"] = "evaluating"
    (run_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
    assert plan_run(load_run_spec(cfg), run_dir) == Action.EVALS_ONLY
    assert _run_worker(cfg, run_dir) == 0
    assert (run_dir / "checkpoints" / "last.pt").stat().st_mtime == last_mtime
    assert (run_dir / "metrics.jsonl").read_text(encoding="utf-8") == metrics_before


def test_invalid_config_skips_completed_run(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "good.json", max_steps=4)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    status_before = (run_dir / "status.json").read_text(encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    code = subprocess.run(
        _worker_cmd(bad, run_dir),
        env=_env_base(run_dir),
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    ).returncode
    assert code == 2
    assert (run_dir / "status.json").read_text(encoding="utf-8") == status_before


def test_early_failure_writes_result_json(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["init_from"] = {"checkpoint": str(tmp_path / "nope.pt")}
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert _run_worker(cfg, run_dir) == 1
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["state"] == "failed"
    assert result["error"]

def _optimizer_steps_in_metrics(run_dir: Path) -> list[int]:
    steps: list[int] = []
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return steps
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "validation":
            continue
        step = row.get("optimizer_step")
        if step is not None:
            steps.append(int(step))
    return steps


def test_run_interrupt_callback_is_observe_phase() -> None:
    from audiotrainer.runs.execute import _InterruptCallback, _StopController

    assert _InterruptCallback(_StopController()).phase == "observe"


def test_invalid_config_preserves_failed_run_attempt(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["init_from"] = {"checkpoint": str(tmp_path / "missing.pt")}
    cfg.write_text(json.dumps(data), encoding="utf-8")
    assert _run_worker(cfg, run_dir) == 1
    status_before = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status_before["state"] == "failed"
    assert status_before["attempt"] >= 1
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    code = subprocess.run(
        _worker_cmd(bad, run_dir),
        env=_env_base(run_dir),
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    ).returncode
    assert code == 2
    status_after = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status_after["attempt"] == status_before["attempt"]
    assert status_after["state"] == status_before["state"]


def test_fresh_start_clears_stale_metrics(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    stale_rows = [
        json.dumps({"event": "validation", "optimizer_step": 0, "val/loss": 9.0}),
        *[json.dumps({"optimizer_step": step, "global_step": step}) for step in (1, 2, 3)],
    ]
    stale = "\n".join(stale_rows) + "\n"
    (run_dir / "metrics.jsonl").write_text(stale, encoding="utf-8")
    assert _run_worker(cfg, run_dir) == 0
    steps = _optimizer_steps_in_metrics(run_dir)
    assert steps.count(1) == 1
    assert steps.count(2) == 1
    assert steps.count(3) == 1
    assert max(steps) <= 4
    contents = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    assert '"val/loss": 9.0' not in contents


def test_interrupt_writes_metrics_for_stopped_step(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", name="metrics-sig", max_steps=12)
    run_dir = tmp_path / "run"
    pause_step = 4

    def term(proc: subprocess.Popen[bytes]) -> None:
        proc.send_signal(signal.SIGTERM)

    assert _run_with_rendezvous(cfg, run_dir, pause_step=pause_step, on_marker=term) == 4
    steps = _optimizer_steps_in_metrics(run_dir)
    assert pause_step in steps


def test_skip_does_not_touch_stdout_log_mtime(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", max_steps=4)
    run_dir = tmp_path / "run"
    assert _run_worker(cfg, run_dir) == 0
    assert (run_dir / "stdout.log").exists()
    mtime = (run_dir / "stdout.log").stat().st_mtime
    time.sleep(0.05)
    assert _run_worker(cfg, run_dir) == 0
    assert (run_dir / "stdout.log").stat().st_mtime == mtime


def test_identity_mismatch_does_not_touch_stdout_log_mtime(tmp_path: Path) -> None:
    cfg1 = write_config(tmp_path / "a.json", name="same", max_steps=4)
    run_dir = tmp_path / "same"
    assert _run_worker(cfg1, run_dir) == 0
    mtime = (run_dir / "stdout.log").stat().st_mtime
    time.sleep(0.05)
    cfg2 = write_config(tmp_path / "b.json", name="same", max_steps=4)
    train = json.loads(cfg2.read_text(encoding="utf-8"))
    train["train"]["trainer"]["optimizer"]["lr"] = 2e-3
    cfg2.write_text(json.dumps(train, indent=2), encoding="utf-8")
    assert _run_worker(cfg2, run_dir) == 2
    assert (run_dir / "stdout.log").stat().st_mtime == mtime
