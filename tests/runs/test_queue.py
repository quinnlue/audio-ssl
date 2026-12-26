"""CPU queue, check, and status tests (issue #5)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.files import RunLock
from audiotrainer.runs.queue import (
    QueueInputError,
    resolve_gpu_slots,
    visible_cuda_devices,
)
from testkit import configs as c

DEVICE_TIMEOUT = 180.0


def _tiny_train(objective, *, max_steps: int = 8, scheduler: dict | None = None) -> dict:
    train = c.training(objective)
    trainer = replace(
        train.trainer,
        augmentor=None,
        batch=replace(
            train.trainer.batch,
            per_device_batch_size=2,
            gradient_accumulation_steps=1,
        ),
        loop=replace(train.trainer.loop, max_steps=max_steps, max_epochs=None),
    )
    train = replace(train, trainer=trainer)
    payload = experiment_payload(train)
    if scheduler is not None:
        payload["trainer"]["scheduler"] = scheduler
    return payload


def write_config(
    path: Path,
    *,
    name: str,
    max_steps: int = 8,
    devices: int = 1,
    scheduler: dict | None = None,
    extra: dict | None = None,
) -> Path:
    payload: dict = {
        "name": name,
        "train": _tiny_train(c.mae_objective(), max_steps=max_steps, scheduler=scheduler),
        "data": {
            "type": "synthetic",
            "num_examples": 12,
            "num_val_examples": 0,
            "length": 640,
            "num_classes": 0,
            "seed": 3,
        },
        "run": {
            "checkpoint": {"save_every_n_steps": 2},
            "loader": {"num_workers": 0},
            "stdout_logging": False,
        },
        "devices": devices,
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _env() -> dict[str, str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(Path(__file__).resolve().parents[2] / "src"),
            str(Path(__file__).resolve().parents[2] / "tests"),
            str(Path(__file__).resolve().parents[2]),
            env.get("PYTHONPATH", ""),
        ]
    )
    return env


def _cli(args: list[str], *, timeout: float = DEVICE_TIMEOUT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", *args],
        env=_env(),
        timeout=timeout,
        check=False,
        capture_output=True,
        text=True,
    )


def _popen_cli(args: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-m", "audiotrainer.runs.cli", *args],
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _wait_until(predicate, *, timeout: float, proc: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        if proc is not None and proc.poll() is not None and not predicate():
            raise AssertionError(f"process exited {proc.returncode} before condition")
        time.sleep(0.02)
    raise TimeoutError("timed out waiting for condition")


def _states(out: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not out.exists():
        return found
    for child in out.iterdir():
        status = child / "status.json"
        if status.exists():
            found[child.name] = json.loads(status.read_text(encoding="utf-8")).get("state")
    return found


def _running_count(out: Path) -> int:
    return sum(1 for state in _states(out).values() if state in {"running", "evaluating"})


def _state_dict(run_dir: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    return ckpt["model_state"]


def _new_smoke_logs(before: set[Path]) -> list[Path]:
    now = set(Path(tempfile.gettempdir()).glob("realssl-check-*")) - before
    return [path for folder in now for path in folder.glob("*/stdout.log")]


def test_five_configs_two_cpu_slots_never_exceed_two(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    for index in range(5):
        write_config(cfg_dir / f"r{index}.json", name=f"run-{index}", max_steps=10)
    out = tmp_path / "out"
    proc = _popen_cli(["run", str(cfg_dir), "--out", str(out), "--cpu-slots", "2"])
    peak = 0
    deadline = time.monotonic() + DEVICE_TIMEOUT
    while proc.poll() is None:
        peak = max(peak, _running_count(out))
        assert peak <= 2
        if time.monotonic() > deadline:
            proc.kill()
            raise TimeoutError("queue did not finish")
        time.sleep(0.02)
    stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, stdout + stderr
    states = _states(out)
    assert set(states) == {f"run-{index}" for index in range(5)}
    assert all(state == "completed" for state in states.values())
    assert peak <= 2
    assert peak >= 1


def test_one_failing_config_others_complete(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "ok1.json", name="ok-1", max_steps=4)
    bad = write_config(cfg_dir / "bad.json", name="bad-run", max_steps=4)
    data = json.loads(bad.read_text(encoding="utf-8"))
    data["init_from"] = {"checkpoint": str(tmp_path / "missing.pt")}
    bad.write_text(json.dumps(data), encoding="utf-8")
    write_config(cfg_dir / "ok2.json", name="ok-2", max_steps=4)
    out = tmp_path / "out"
    result = _cli(["run", str(cfg_dir), "--out", str(out), "--cpu-slots", "2"])
    assert result.returncode == 1, result.stdout + result.stderr
    states = _states(out)
    assert states["ok-1"] == "completed"
    assert states["ok-2"] == "completed"
    assert states["bad-run"] == "failed"


def test_invalid_config_starts_nothing(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "ok.json", name="ok-run", max_steps=4)
    bad = cfg_dir / "bad.json"
    bad.write_text(json.dumps({"name": "bad-run", "train": {}, "data": {"type": "nope"}}), encoding="utf-8")
    out = tmp_path / "out"
    result = _cli(["run", str(cfg_dir), "--out", str(out), "--cpu"])
    assert result.returncode == 2, result.stdout + result.stderr
    combined = result.stdout + result.stderr
    assert "bad.json" in combined or "bad-run" in combined or "nope" in combined
    assert not (out / "ok-run").exists()
    assert not (out / "bad-run").exists()


def test_rerun_finished_queue_starts_no_workers(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", name="done-run", max_steps=4)
    out = tmp_path / "out"
    first = _cli(["run", str(cfg), "--out", str(out), "--cpu"])
    assert first.returncode == 0, first.stdout + first.stderr
    mtime = (out / "done-run" / "result.json").stat().st_mtime
    log_mtime = (out / "done-run" / "stdout.log").stat().st_mtime
    time.sleep(0.05)
    second = _cli(["run", str(cfg), "--out", str(out), "--cpu"])
    assert second.returncode == 0, second.stdout + second.stderr
    assert "starting" not in second.stdout
    assert (out / "done-run" / "result.json").stat().st_mtime == mtime
    assert (out / "done-run" / "stdout.log").stat().st_mtime == log_mtime


def test_sigterm_queue_interrupts_then_rerun_matches(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    for index in range(3):
        cfg = write_config(cfg_dir / f"r{index}.json", name=f"sig-{index}", max_steps=16)
        payload = json.loads(cfg.read_text())
        payload["run"]["loader"] = {"num_workers": 2, "persistent_workers": True}
        cfg.write_text(json.dumps(payload), encoding="utf-8")
    uninterrupted = tmp_path / "full"
    full = _cli(["run", str(cfg_dir), "--out", str(uninterrupted), "--cpu-slots", "2"])
    assert full.returncode == 0, full.stdout + full.stderr

    out = tmp_path / "stopped"
    proc = _popen_cli(
        ["run", str(cfg_dir), "--out", str(out), "--cpu-slots", "1", "--grace", "30"]
    )
    _wait_until(lambda: _running_count(out) >= 1, timeout=DEVICE_TIMEOUT, proc=proc)
    proc.send_signal(signal.SIGTERM)
    try:
        stdout, stderr = proc.communicate(timeout=DEVICE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert proc.returncode == 143, stdout + stderr
    states = _states(out)
    assert any(state == "interrupted" for state in states.values())
    assert any(state == "pending" for state in states.values()) or any(
        state == "interrupted" for state in states.values()
    )
    resumed = _cli(["run", str(cfg_dir), "--out", str(out), "--cpu-slots", "1"])
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    for index in range(3):
        name = f"sig-{index}"
        assert json.loads((out / name / "status.json").read_text())["state"] == "completed"
        left = _state_dict(uninterrupted / name)
        right = _state_dict(out / name)
        assert set(left) == set(right)
        for key in left:
            assert torch.equal(left[key], right[key]), key


def test_sigkill_one_worker_marks_failed(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "a.json", name="kill-a", max_steps=20)
    write_config(cfg_dir / "b.json", name="kill-b", max_steps=8)
    out = tmp_path / "out"
    proc = _popen_cli(["run", str(cfg_dir), "--out", str(out), "--cpu-slots", "2"])
    _wait_until(
        lambda: (out / "kill-a" / "status.json").exists()
        and json.loads((out / "kill-a" / "status.json").read_text()).get("state") == "running"
        and json.loads((out / "kill-a" / "status.json").read_text()).get("pid"),
        timeout=DEVICE_TIMEOUT,
        proc=proc,
    )
    pid = int(json.loads((out / "kill-a" / "status.json").read_text())["pid"])
    os.kill(pid, signal.SIGKILL)
    try:
        stdout, stderr = proc.communicate(timeout=DEVICE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert proc.returncode == 1, stdout + stderr
    status = json.loads((out / "kill-a" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    message = (status.get("error") or {}).get("message", "")
    assert "signal" in message or "9" in message or "SIGKILL" in message
    other = json.loads((out / "kill-b" / "status.json").read_text(encoding="utf-8"))
    assert other["state"] == "completed"


def test_second_queue_same_out_refuses(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", name="lock-run", max_steps=16)
    out = tmp_path / "out"
    proc = _popen_cli(["run", str(cfg), "--out", str(out), "--cpu"])
    _wait_until(lambda: (out / ".queue.lock").exists() and _running_count(out) >= 1, timeout=DEVICE_TIMEOUT, proc=proc)
    second = _cli(["run", str(cfg), "--out", str(out), "--cpu"])
    assert second.returncode == 2, second.stdout + second.stderr
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=DEVICE_TIMEOUT)


def test_gpu_selection_maps_visible_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb,3")
    visible = visible_cuda_devices(physical_count=8)
    assert visible == ["GPU-aaa", "GPU-bbb", "3"]
    assert resolve_gpu_slots([0, 2], visible) == ["GPU-aaa", "3"]
    with pytest.raises(QueueInputError):
        resolve_gpu_slots([0, 0], visible)
    with pytest.raises(QueueInputError):
        resolve_gpu_slots([3], visible)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    visible = visible_cuda_devices(physical_count=8)
    assert resolve_gpu_slots("0,1", visible) == ["1", "2"]


def test_mixed_devices_refused(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "a.json", name="dev-a", devices=1)
    write_config(cfg_dir / "b.json", name="dev-b", devices=2)
    out = tmp_path / "out"
    result = _cli(["run", str(cfg_dir), "--out", str(out), "--cpu"])
    assert result.returncode == 2, result.stdout + result.stderr
    combined = result.stdout + result.stderr
    assert "devices" in combined.lower() or "DDP" in combined or "swarm" in combined
    assert not (out / "dev-a" / "status.json").exists()


def test_check_catches_forward_failure_and_leaves_output(tmp_path: Path) -> None:
    plugin = tmp_path / "bad_forward.py"
    plugin.write_text(
        '''
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset
from audiotrainer.data import DataSource, make_loader
from audiotrainer.plugins import register_data
from audiossl.config import BatchConfig
from audiossl.config.run import LoaderConfig

class _Bad(Dataset):
    def __len__(self):
        return 8
    def __getitem__(self, index):
        return {"waveform": torch.zeros(0), "length": 0}

@dataclass(kw_only=True)
class BadForwardData(DataSource):
    type_name = "bad_forward"
    num_examples: int = 8
    def fingerprint(self) -> str:
        return "bad-forward"
    def train_loader(self, batch: BatchConfig, loader: LoaderConfig | None = None):
        return make_loader(_Bad(), batch=batch, loader=loader, collate_fn=lambda rows: {"waveform": torch.zeros(len(rows), 0)})

register_data(BadForwardData)
''',
        encoding="utf-8",
    )
    cfg = write_config(
        tmp_path / "cfg.json",
        name="fwd-fail",
        extra={"data": {"type": "bad_forward"}, "plugins": [str(plugin)]},
    )
    out = tmp_path / "untouched"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    result = _cli(["check", str(cfg), "--cpu", "--steps", "2"])
    assert result.returncode != 0, result.stdout + result.stderr
    assert marker.read_text(encoding="utf-8") == "keep"
    assert list(out.iterdir()) == [marker]


def test_check_preserves_learning_rate_schedule(tmp_path: Path) -> None:
    scheduler = {"type": "cosine_annealing", "min_lr_scale": 0.0}
    cfg = write_config(
        tmp_path / "cfg.json",
        name="lr-run",
        max_steps=20,
        scheduler=scheduler,
    )
    out = tmp_path / "full"
    trained = _cli(["run", str(cfg), "--out", str(out), "--cpu"])
    assert trained.returncode == 0, trained.stdout + trained.stderr
    full_lr = None
    for line in (out / "lr-run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("optimizer_step") == 1 and "train/lr" in row:
            full_lr = float(row["train/lr"])
            break
    assert full_lr is not None
    checked = _cli(["check", str(cfg), "--cpu", "--steps", "3", "--json"])
    assert checked.returncode == 0, checked.stdout + checked.stderr
    report = json.loads(checked.stdout.splitlines()[0])
    assert report["ok"] is True
    assert report["lr_step_1"] == pytest.approx(full_lr)


def test_status_reports_interrupted_without_writing(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", name="killed", max_steps=20)
    run_dir = tmp_path / "out" / "killed"
    run_dir.mkdir(parents=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "audiotrainer.runs.worker",
            str(cfg),
            str(run_dir),
            "--device",
            "cpu",
        ],
        env=_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _wait_until(
        lambda: (run_dir / "status.json").exists()
        and json.loads((run_dir / "status.json").read_text()).get("state") == "running",
        timeout=DEVICE_TIMEOUT,
        proc=proc,
    )
    proc.kill()
    proc.wait(timeout=30)
    out = tmp_path / "out"
    before = {
        path.relative_to(out): path.read_bytes()
        for path in out.rglob("*")
        if path.is_file()
    }
    result = _cli(["status", str(tmp_path / "out")])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "interrupted" in result.stdout
    after = {
        path.relative_to(tmp_path / "out"): path.read_bytes()
        for path in (tmp_path / "out").rglob("*")
        if path.is_file()
    }
    assert before == after
    assert not RunLock.is_held(run_dir)


def test_sigterm_during_check_does_not_exit_zero(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "a.json", name="chk-a", max_steps=20)
    write_config(cfg_dir / "b.json", name="chk-b", max_steps=20)
    before = set(Path(tempfile.gettempdir()).glob("realssl-check-*"))
    proc = _popen_cli(["check", str(cfg_dir), "--cpu", "--steps", "20"])
    _wait_until(lambda: bool(_new_smoke_logs(before)), timeout=DEVICE_TIMEOUT, proc=proc)
    proc.send_signal(signal.SIGTERM)
    try:
        stdout, stderr = proc.communicate(timeout=DEVICE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert proc.returncode != 0, stdout + stderr
    assert proc.returncode == 143, stdout + stderr


def test_unstarted_check_smoke_is_not_reported_ok(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    write_config(cfg_dir / "a.json", name="chk-a", max_steps=20)
    write_config(cfg_dir / "b.json", name="chk-b", max_steps=20)
    before = set(Path(tempfile.gettempdir()).glob("realssl-check-*"))
    proc = _popen_cli(["check", str(cfg_dir), "--cpu", "--steps", "20", "--json"])
    _wait_until(lambda: bool(_new_smoke_logs(before)), timeout=DEVICE_TIMEOUT, proc=proc)
    started = {path.parent.name for path in _new_smoke_logs(before)}
    proc.send_signal(signal.SIGTERM)
    try:
        stdout, stderr = proc.communicate(timeout=DEVICE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert proc.returncode != 0, stdout + stderr
    reports = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    by_name = {row["name"]: row for row in reports}
    assert "chk-b" in by_name
    unstarted = [name for name in ("chk-a", "chk-b") if name not in started]
    assert unstarted, stdout + stderr
    for name in unstarted:
        assert by_name[name]["ok"] is False, stdout + stderr
        assert by_name[name]["parameter_count"] is None


def test_realssl_eval_cpu_slots_limits_parallelism(tmp_path: Path) -> None:
    plugin = tmp_path / "score.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, EvalContext, register_eval\n"
        "@register_eval('slot_score')\n"
        "class SlotScore(Eval):\n"
        "    def run(self, model, ctx: EvalContext):\n"
        "        assert ctx.smoke is False\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    eval_file = tmp_path / "eval.json"
    eval_file.write_text(
        json.dumps({"type": "slot_score", "name": "score", "plugins": [str(plugin)]}),
        encoding="utf-8",
    )
    run_dirs: list[Path] = []
    for index in range(3):
        cfg = write_config(tmp_path / f"cfg{index}.json", name=f"run-{index}", max_steps=4)
        run_dir = tmp_path / "out" / str(index) / "same-run-name"
        code = subprocess.run(
            [
                sys.executable,
                "-m",
                "audiotrainer.runs.worker",
                str(cfg),
                str(run_dir),
                "--device",
                "cpu",
            ],
            env=_env(),
            timeout=DEVICE_TIMEOUT,
            check=False,
        ).returncode
        assert code == 0
        run_dirs.append(run_dir)

    proc = _popen_cli(
        [
            "eval",
            *(str(path) for path in run_dirs),
            "--eval",
            str(eval_file),
            "--cpu-slots",
            "2",
        ]
    )
    peak = 0

    def evaluating() -> int:
        total = 0
        for run_dir in run_dirs:
            status_path = run_dir / "status.json"
            if not status_path.exists():
                continue
            state = json.loads(status_path.read_text(encoding="utf-8")).get("state")
            if state == "evaluating" or RunLock.is_held(run_dir):
                total += 1
        return total

    _wait_until(lambda: evaluating() >= 1, timeout=DEVICE_TIMEOUT, proc=proc)
    deadline = time.monotonic() + DEVICE_TIMEOUT
    while proc.poll() is None and time.monotonic() < deadline:
        peak = max(peak, evaluating())
        if peak > 2:
            proc.kill()
            proc.wait(timeout=30)
            raise AssertionError(f"more than two eval workers at once (peak={peak})")
        time.sleep(0.02)
    stdout, stderr = proc.communicate(timeout=DEVICE_TIMEOUT)
    assert proc.returncode == 0, stdout + stderr
    assert peak <= 2
    for run_dir in run_dirs:
        assert (run_dir / "evals" / "score.json").is_file()


def test_check_smoke_runs_config_evals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = tmp_path / "smoke_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, EvalContext, register_eval\n"
        "@register_eval('smoke_score')\n"
        "class SmokeScore(Eval):\n"
        "    def run(self, model, ctx: EvalContext):\n"
        "        assert ctx.smoke is True\n"
        "        assert ctx.max_batches == 2\n"
        "        assert (ctx.run_dir / 'config.json').is_file()\n"
        "        return {'ok': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_config(
        tmp_path / "cfg.json",
        name="smoke-eval-run",
        max_steps=8,
        extra={
            "evals": [{"type": "smoke_score", "name": "probe"}],
            "plugins": [str(plugin)],
        },
    )
    temp_root = tmp_path / "check-tmp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    result = _cli(["check", str(cfg), "--smoke", "first", "--cpu", "--steps", "2"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert not list(temp_root.glob("realssl-check-*")), "smoke temp folder should be removed on success"
    assert "smoke-eval-run: ok" in result.stdout
