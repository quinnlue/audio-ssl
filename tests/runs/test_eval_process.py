"""Evals as separate processes: training evals, crashes, stops and resumes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch

from tests.runs.test_run_recovery import write_config

TIMEOUT = 150.0

# An eval that trains with the library's own trainer, as SFT does.
TRAINS = """
from dataclasses import replace

from audiotrainer.build import build_trainer
from audiotrainer.evals import Eval, register_eval
from audiotrainer.runs.spec import load_run_spec_from_run_folder


@register_eval("nested_trainer")
class NestedTrainer(Eval):
    def run(self, model, ctx):
        spec = load_run_spec_from_run_folder(ctx.run_dir)
        loop = replace(spec.train.trainer.loop, max_steps=2)
        train = replace(spec.train, model=model.config, trainer=replace(spec.train.trainer, loop=loop))
        state = build_trainer(train, spec.data, model=model).fit()
        return {"loss": state.last_loss, "steps": state.optimizer_step}
"""

# One line in calls.txt per call. It can wait, crash, or leave the process in a mess.
PROBE = """
import os
import signal
import time

import torch

from audiotrainer.evals import Eval, register_eval


@register_eval("probe_eval")
class ProbeEval(Eval):
    mode: str = "ok"
    scores: tuple = ()

    def run(self, model, ctx):
        step = ctx.optimizer_step
        with (ctx.run_dir / "calls.txt").open("a") as stream:
            stream.write(f"{self.mode} {step}\\n")
        print(f"output of {self.mode} at {step}", flush=True)
        partial = ctx.run_dir / f"started-{step}.tmp"
        partial.write_text(str(os.getpid()))
        partial.rename(ctx.run_dir / f"started-{step}")
        while (ctx.run_dir / f"block-{step}").exists():
            time.sleep(0.02)
        if self.mode == "raise":
            raise RuntimeError("broken on purpose")
        if self.mode == "exit":
            os._exit(7)
        if self.mode == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        if self.mode == "mess":
            torch.set_grad_enabled(False)
            torch.set_default_dtype(torch.float64)
            torch.set_num_threads(2)
        weight = next(iter(model.state_dict().values()))
        result = {
            "weight": weight.detach().double().sum(),
            "draw": torch.rand(1, dtype=torch.float32),
            "grad": float(torch.is_grad_enabled()),
            "size": torch.ones(1).element_size(),
            "threads": torch.get_num_threads(),
        }
        if self.scores:
            result["score"] = self.scores[step - 1]
        return result
"""


def _probe(name: str, every: int | None = None, **fields) -> dict:
    entry = {"type": "probe_eval", "name": name, **fields}
    return entry if every is None else {**entry, "every_n_steps": every}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _config(
    folder: Path, *, plugin: str | None = None, evals=(), devices: int = 1,
    data: dict | None = None, run: dict | None = None, name: str = "run", **options,
) -> Path:
    """A tiny run config beside its eval plugin."""
    folder.mkdir(parents=True, exist_ok=True)
    options.setdefault("max_steps", 4)
    options.setdefault("save_every", 100)
    path = write_config(folder / f"{name}.json", name=name, **options)
    payload = _read(path)
    payload["devices"] = devices
    payload["data"].update(data or {})
    for key, value in (run or {}).items():
        payload["run"][key] = {**payload["run"].get(key, {}), **value}
    payload["evals"] = list(evals)
    if plugin is not None:
        source = folder / f"{folder.name.replace('-', '_')}_{name}_plugin.py"
        source.write_text(plugin, encoding="utf-8")
        payload["plugins"] = [source.name]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1", **extra}


def _run(*args: str | Path, timeout: float = TIMEOUT, **env: str) -> subprocess.CompletedProcess:
    """Run ``realssl`` and stop the whole tree cleanly if it hangs."""
    command = [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)]
    process = subprocess.Popen(
        command, env=_env(**env), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        for signum in (signal.SIGTERM, signal.SIGTERM, signal.SIGKILL):
            process.send_signal(signum)  # A second SIGTERM kills the workers at once.
            try:
                process.communicate(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
        raise AssertionError(f"realssl {' '.join(map(str, args))} hung for {timeout}s") from None
    return subprocess.CompletedProcess(command, process.returncode, output, "")


def _log(run_dir: Path) -> str:
    return "\n".join(
        f"--- {path.name}\n{path.read_text(errors='replace')[-3000:]}"
        for path in (run_dir / "stdout.log", *sorted((run_dir / "evals").glob("*.log")))
        if path.exists()
    )


def _last(run_dir: Path) -> dict:
    return torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)


def _wait(condition, process: subprocess.Popen, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert process.poll() is None, f"the run exited with {process.returncode} too early"
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _gone(pid: int, timeout: float = 10.0) -> bool:
    """Whether ``pid`` ends in time. A zombie no longer runs."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def _worker(
    config: Path, run_dir: Path, module: str = "audiotrainer.runs.worker", *,
    retry: bool = False, **env: str,
):
    command = [sys.executable, "-m", module, str(config), str(run_dir), "--device", "cpu"]
    if retry:
        command.append("--retry-failed")
    return subprocess.Popen(
        command,
        env=_env(**env), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _finish(process: subprocess.Popen, timeout: float = 90.0) -> int:
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _calls(run_dir: Path) -> list[str]:
    return (run_dir / "calls.txt").read_text().splitlines()


def _steps(run_dir: Path, name: str) -> list[tuple[int, str]]:
    rows = _rows(run_dir / "evals" / f"{name}.steps.jsonl")
    return [(row["optimizer_step"], row["state"]) for row in rows]


def _logged(run_dir: Path, name: str) -> list[int]:
    """The steps at which ``metrics.jsonl`` has the eval's metrics."""
    return [
        row["optimizer_step"] for row in _rows(run_dir / "metrics.jsonl")
        if row.get("event") == "validation" and any(key.startswith(f"val/{name}/") for key in row)
    ]


def _assert_same(left, right, where: str = "") -> None:
    """Bitwise equality of nested checkpoint parts."""
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), where
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), where
        for key in left:
            _assert_same(left[key], right[key], f"{where}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), where
        for index, pair in enumerate(zip(left, right, strict=True)):
            _assert_same(*pair, f"{where}[{index}]")
    else:
        assert left == right, where


def _assert_same_training(left: Path, right: Path) -> None:
    left, right = _last(left), _last(right)
    parts = ["objective_state", "optimizer_state", "scheduler_state", "rng", "optimizer_step",
             "global_step", "epoch"]
    if "rng_by_rank" in left:
        parts.append("rng_by_rank")
    for part in parts:
        _assert_same(left[part], right[part], part)


@pytest.mark.parametrize("devices", [1, 2])
def test_an_eval_that_trains_runs_during_training(tmp_path: Path, devices: int) -> None:
    config = _config(
        tmp_path / f"nested{devices}", plugin=TRAINS, devices=devices,
        evals=[{"type": "nested_trainer", "name": "nested", "every_n_steps": 2}],
    )
    done = _run("run", config, "--out", tmp_path / "out", "--cpu", timeout=90)
    run_dir = tmp_path / "out" / "run"
    assert done.returncode == 0, done.stdout + _log(run_dir)
    rows = _rows(run_dir / "evals" / "nested.steps.jsonl")
    assert [(row["optimizer_step"], row["state"]) for row in rows] == [(2, "completed"), (4, "completed")]
    assert _read(run_dir / "result.json")["evals"]["nested"]["metrics"]["steps"] == 2


SFT = {
    "type": "sft", "name": "tune", "every_n_steps": 2,
    "data": {"type": "synthetic", "num_examples": 12, "num_val_examples": 6, "length": 640,
             "num_classes": 2},
    "trainer": {"optimizer": {"type": "adamw", "lr": 0.001}, "scheduler": {"type": "constant"},
                "batch": {"per_device_batch_size": 4}, "loop": {"max_steps": 3}},
}


@pytest.mark.parametrize("devices", [1, 2])
def test_sft_during_training_leaves_training_alone(tmp_path: Path, devices: int) -> None:
    folder = tmp_path / f"sft{devices}"
    probe = {"type": "linear_probe", "name": "probe", "data": SFT["data"]}
    config = _config(folder, devices=devices, evals=[SFT, probe], num_workers=1)
    bare = _config(folder, devices=devices, name="bare", num_workers=1)
    # The queue would run both at once; two calls keep the tests light.
    for path in (config, bare):
        done = _run("run", path, "--out", tmp_path / "out", "--cpu")
        assert done.returncode == 0, done.stdout + _log(tmp_path / "out" / path.stem)
    run_dir = tmp_path / "out" / "run"
    _assert_same_training(run_dir, tmp_path / "out" / "bare")

    result = _read(run_dir / "result.json")
    assert _steps(run_dir, "tune") == [(2, "completed"), (4, "completed")]
    assert _logged(run_dir, "tune") == [2, 4]
    final = _rows(run_dir / "evals" / "tune.steps.jsonl")[-1]["metrics"]
    assert result["evals"]["tune"]["metrics"] == final
    assert result["final_val_metrics"]["val/tune/accuracy"] == final["accuracy"]
    # Only its own folder has the fine-tuning's files.
    step = run_dir / "evals" / "tune" / "step_00000004"
    assert [row["optimizer_step"] for row in _rows(step / "fit" / "metrics.jsonl")] == [1, 2, 3]
    assert not any("train/sft/loss" in row for row in _rows(run_dir / "metrics.jsonl"))
    assert {path.name for path in (run_dir / "checkpoints").iterdir()} == {
        path.name for path in (tmp_path / "out" / "bare" / "checkpoints").iterdir()
    }
    for path in (step, run_dir / "evals" / "probe" / "step_00000004"):
        rows = pq.read_table(path / "predictions.parquet").to_pylist()
        assert [row["key"] for row in rows] == [str(index) for index in range(6)]
        assert {row["label"] for row in rows} == {0, 1}
    rows = pq.read_table(step / "predictions.parquet").to_pylist()
    assert sum(row["label"] == row["prediction"] for row in rows) / 6 == final["accuracy"]
    assert not list(run_dir.glob(".evals-*")) + list(run_dir.glob(".wait-*"))

    # Scoring the same weights later gives the same numbers.
    request = folder / "again.json"
    request.write_text(json.dumps(SFT), encoding="utf-8")
    (run_dir / "evals" / "tune.json").unlink()
    done = _run("eval", run_dir, "--eval", request, "--cpu")
    assert done.returncode == 0, done.stdout + _log(run_dir)
    assert _read(run_dir / "evals" / "tune.json")["metrics"] == final


def test_broken_evals_do_not_stop_training_or_each_other(tmp_path: Path) -> None:
    modes = ["raise", "exit", "kill", "mess", "ok"]
    config = _config(
        tmp_path / "broken", plugin=PROBE,
        evals=[_probe(mode, 2, mode=mode) for mode in modes] + [_probe("late", mode="exit")],
    )
    done = _run("run", config, "--out", tmp_path / "out", "--cpu")
    run_dir = tmp_path / "out" / "run"
    assert done.returncode == 1, done.stdout
    result = _read(run_dir / "result.json")
    assert (result["state"], result["optimizer_steps"]) == ("evals_failed", 4), _log(run_dir)
    # Once per due step, and once at the end.
    assert _calls(run_dir) == [f"{mode} {step}" for step in (2, 4) for mode in modes] + ["exit 4"]
    for mode in modes:
        state = "completed" if mode in {"mess", "ok"} else "failed"
        assert _steps(run_dir, mode) == [(2, state), (4, state)]
        assert result["evals"][mode]["state"] == state
    errors = {name: result["evals"][name]["error"] for name in ("raise", "exit", "kill", "late")}
    assert errors["raise"]["message"] == "broken on purpose"
    assert "RuntimeError: broken on purpose" in errors["raise"]["traceback_tail"]
    assert "exited with code 7" in errors["exit"]["message"]
    assert "SIGKILL" in errors["kill"]["message"]
    assert "output of exit at 4" in errors["exit"]["traceback_tail"]
    assert "output of exit at 2" not in errors["exit"]["traceback_tail"]
    row = _rows(run_dir / "evals" / "exit.steps.jsonl")[0]
    assert "output of exit at 2" in row["error"]["traceback_tail"]
    # An eval's global settings do not reach the next one.
    metrics = result["evals"]["ok"]["metrics"]
    assert (metrics["grad"], metrics["size"], metrics["threads"]) == (1.0, 4.0, 1.0)
    assert "output of" not in (run_dir / "stdout.log").read_text()


@pytest.mark.parametrize("devices", [1, 2])
def test_killed_during_evals_then_resumed(tmp_path: Path, devices: int) -> None:
    """Killed in the middle of an epoch, at the end of one, and at the last step."""
    batches = 6 // devices
    blocked = [batches - 1, batches, batches + 1]
    config = _config(
        tmp_path / f"killed{devices}", plugin=PROBE, devices=devices, max_steps=blocked[-1],
        evals=[_probe("one", 1), _probe("late")], run={"checkpoint": {"save_every_n_epochs": 1}},
    )
    bare = _config(tmp_path / f"killed{devices}", name="bare", devices=devices, max_steps=blocked[-1])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for step in blocked:
        (run_dir / f"block-{step}").touch()
    for step in blocked:
        process = _worker(config, run_dir)
        try:
            _wait((run_dir / f"started-{step}").exists, process)
            assert _last(run_dir)["optimizer_step"] == step
            assert _read(run_dir / "status.json")["current_eval"] == "one"
            process.kill()
            assert _gone(int((run_dir / f"started-{step}").read_text())), "the eval outlived the run"
        finally:
            _finish(process)
        (run_dir / f"block-{step}").unlink()
    assert _finish(_worker(config, run_dir)) == 0, _log(run_dir)
    every = list(range(1, blocked[-1] + 1))
    assert _steps(run_dir, "one") == [(step, "completed") for step in every]
    assert _logged(run_dir, "one") == every
    calls = sorted([*every, *blocked, blocked[-1]])  # Again where killed, and once for "late".
    assert sorted(int(call.split()[1]) for call in _calls(run_dir)) == calls
    train_steps = [row["optimizer_step"] for row in _rows(run_dir / "metrics.jsonl") if "event" not in row]
    assert sorted(set(train_steps)) == every
    assert not list(run_dir.glob(".evals-*")) + list(run_dir.glob(".wait-*"))

    assert _finish(_worker(bare, tmp_path / "bare")) == 0
    _assert_same_training(run_dir, tmp_path / "bare")


@pytest.mark.parametrize(
    ("devices", "by", "step"),
    [(1, "request", 2), (1, "signal", 4), (2, "request", 4), (2, "signal", 2), (1, "signal", None),
     (1, "request", None)],
)
def test_stopped_during_an_eval_then_resumed(tmp_path: Path, devices: int, by: str, step) -> None:
    """A stop ends the eval and the run within seconds. ``step`` None: after training."""
    config = _config(
        tmp_path / f"stopped_{devices}_{by}_{step}", plugin=PROBE, devices=devices,
        evals=[_probe("one", None if step is None else 2), _probe("two", None if step is None else 2)],
    )
    out, at = tmp_path / "out", step or 4
    run_dir = out / "run"
    run_dir.mkdir(parents=True)
    (run_dir / f"block-{at}").touch()
    process = subprocess.Popen(
        [sys.executable, "-m", "audiotrainer.runs.cli", "run", str(config), "--out", str(out), "--cpu"],
        env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        _wait((run_dir / f"started-{at}").exists, process)
        begin = time.monotonic()
        if by == "signal":
            process.send_signal(signal.SIGTERM)
        else:
            assert _run("stop", run_dir, "--reason", "enough").returncode == 0
        process.wait(timeout=40)
        assert time.monotonic() - begin < 30
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert _gone(int((run_dir / f"started-{at}").read_text()), 1.0)
    status = _read(run_dir / "status.json")
    assert status["state"] == {"signal": "interrupted", "request": "stopped"}[by], _log(run_dir)
    assert (status["optimizer_step"], status["current_eval"]) == (at, None)
    assert _steps(run_dir, "one") == [(earlier, "completed") for earlier in (2, 4) if step and earlier < at]
    assert _calls(run_dir)[-1] == f"ok {at}"

    (run_dir / f"block-{at}").unlink()
    flags = ["--resume-stopped"] if by == "request" else []
    done = _run("run", config, "--out", out, "--cpu", *flags)
    assert done.returncode == 0, done.stdout + _log(run_dir)
    assert len(_calls(run_dir)) == (3 if step is None else 5)  # One more than needed: the stopped one.
    if step is not None:
        for name in ("one", "two"):
            assert _steps(run_dir, name) == [(2, "completed"), (4, "completed")]
            assert _logged(run_dir, name) == [2, 4]
    assert {entry["state"] for entry in _read(run_dir / "result.json")["evals"].values()} == {"completed"}


def test_best_checkpoint_follows_an_eval_across_a_crash(tmp_path: Path) -> None:
    """The best step's result came after ``last.pt``, so a resume has to count it again."""
    scores = [0.0, 0.5, 0.0, 0.9, 0.0, 0.7]
    config = _config(
        tmp_path / "best", plugin=PROBE, max_steps=6, evals=[_probe("one", 2, scores=scores)],
        data={"num_val_examples": 2}, run={
            "evaluation": {"every_n_steps": 100, "at_train_end": False},
            "checkpoint": {"save_best": True, "monitor": "val/one/score", "mode": "max"},
        },
    )
    run_dir, marker = tmp_path / "run", tmp_path / "marker"
    process = _worker(
        config, run_dir, "tests.runs.signal_worker", RENDEZVOUS_MARKER=str(marker),
        RENDEZVOUS_RELEASE=str(tmp_path / "never"), RENDEZVOUS_STEP="5",
    )
    try:
        _wait(marker.exists, process)
        process.kill()
    finally:
        _finish(process)
    assert _last(run_dir)["optimizer_step"] == 4
    (run_dir / "checkpoints" / "best.pt").unlink()  # As if killed just before writing it.
    assert _finish(_worker(config, run_dir)) == 0, _log(run_dir)
    best = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert (best["optimizer_step"], best["best_metric"]) == (4, 0.9)
    assert _read(run_dir / "result.json")["best"] == {
        "metric": "val/one/score", "value": 0.9, "optimizer_step": 4,
    }
    assert _calls(run_dir) == ["ok 2", "ok 4", "ok 6"]
    assert _logged(run_dir, "one") == [2, 4, 6]
    weight = next(iter(best["model_state"].values())).double().sum().item()
    assert _rows(run_dir / "evals" / "one.steps.jsonl")[1]["metrics"]["weight"] == weight


def test_a_fingerprint_that_exits_only_kills_its_eval(tmp_path: Path) -> None:
    plugin = PROBE + """
@register_eval("bad_fingerprint")
class BadFingerprint(Eval):
    def fingerprint(self):
        print("fingerprint exit", flush=True)
        os._exit(23)

    def run(self, model, ctx):
        raise AssertionError("unreachable")
"""
    config = _config(
        tmp_path / "fingerprint", plugin=plugin, max_steps=2,
        evals=[{"type": "bad_fingerprint", "name": "crash", "every_n_steps": 1}, _probe("ok", 1)],
    )
    run_dir = tmp_path / "run"
    assert _finish(_worker(config, run_dir)) == 3, _log(run_dir)
    assert _last(run_dir)["optimizer_step"] == 2
    assert _steps(run_dir, "ok") == [(1, "completed"), (2, "completed")]
    record = _read(run_dir / "evals" / "crash.json")
    assert record["state"] == "failed"
    assert record["fingerprint"] is None
    assert "exited with code 23" in record["error"]["message"]
    assert "fingerprint exit" in record["error"]["traceback_tail"]
    assert "fingerprint exit" not in (run_dir / "stdout.log").read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="uses /proc to check the process group")
def test_a_blocked_eval_dataloader_dies_with_the_trainer(tmp_path: Path) -> None:
    plugin = """
import os
import time
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from audiotrainer.evals import Eval, register_eval


class Blocked(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        Path(__file__).with_suffix(".tmp").write_text(str(os.getpid()))
        Path(__file__).with_suffix(".tmp").rename(Path(__file__).with_suffix(".pid"))
        while True:
            time.sleep(0.05)


@register_eval("blocked_data")
class BlockedData(Eval):
    def run(self, model, ctx):
        next(iter(DataLoader(Blocked(), num_workers=1)))
"""
    config = _config(
        tmp_path / "blocked_data", plugin=plugin, max_steps=2,
        evals=[{"type": "blocked_data", "every_n_steps": 1}],
    )
    marker = next(config.parent.glob("*_plugin.py")).with_suffix(".pid")
    process = _worker(config, tmp_path / "run")
    worker_pid = None
    try:
        _wait(marker.exists, process)
        worker_pid = int(marker.read_text())
        process.kill()
        assert _gone(worker_pid, timeout=4), "the eval's DataLoader worker survived the trainer"
    finally:
        _finish(process)
        if worker_pid is not None and not _gone(worker_pid, timeout=0.1):
            os.kill(worker_pid, signal.SIGKILL)


def test_final_evals_run_once_in_config_order_even_when_retry_is_set(tmp_path: Path) -> None:
    plugin = PROBE + """
@register_eval("unfingerprinted_probe")
class UnfingerprintedProbe(ProbeEval):
    def fingerprint(self):
        raise NotImplementedError
"""
    config = _config(
        tmp_path / "final_order", plugin=plugin, max_steps=1,
        evals=[
            _probe("final_only", mode="final"),
            _probe("fails", 1, mode="raise"),
            {"type": "unfingerprinted_probe", "name": "uncached", "every_n_steps": 1,
             "mode": "uncached"},
        ],
    )
    out = tmp_path / "out"
    run_dir = out / "run"
    done = _run("run", config, "--out", out, "--cpu", "--retry-failed")
    assert done.returncode == 1, done.stdout + _log(run_dir)
    assert _calls(run_dir) == ["final 1", "raise 1", "uncached 1"]
    assert _steps(run_dir, "fails") == [(1, "failed")]
    assert _steps(run_dir, "uncached") == [(1, "completed")]
    assert not (run_dir / "evals" / "history").exists()


@pytest.mark.parametrize("crash", [False, True])
def test_retried_final_eval_repairs_validation_and_best(tmp_path: Path, crash: bool) -> None:
    plugin = PROBE.replace('if self.mode == "raise":', 'if (ctx.run_dir / "fail-eval").exists():')
    config = _config(
        tmp_path / "retried", plugin=plugin, max_steps=1,
        evals=[_probe("one", 1, scores=[0.9])],
        data={"num_val_examples": 2}, run={
            "evaluation": {"every_n_steps": 100, "at_train_end": False},
            "checkpoint": {"save_best": True, "monitor": "val/one/score", "mode": "max"},
        },
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    fail = run_dir / "fail-eval"
    fail.touch()
    assert _finish(_worker(config, run_dir)) == 3, _log(run_dir)
    assert _steps(run_dir, "one") == [(1, "failed")]
    fail.unlink()

    if crash:
        process = _worker(
            config, run_dir, "tests.runs.signal_worker",
            EXIT_AFTER_EVAL_RECORD="1", retry=True,
        )
        assert _finish(process) == 92
        assert _read(run_dir / "evals" / "one.json")["state"] == "completed"
        assert _steps(run_dir, "one") == [(1, "failed")]
    assert _finish(_worker(config, run_dir, retry=True)) == 0, _log(run_dir)
    assert _steps(run_dir, "one") == [(1, "completed")]
    assert _logged(run_dir, "one") == [1]
    result = _read(run_dir / "result.json")
    assert result["final_val_metrics"]["val/one/score"] == 0.9
    assert result["best"] == {"metric": "val/one/score", "value": 0.9, "optimizer_step": 1}
    best_path = run_dir / result["checkpoints"]["best"]
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    assert (best["optimizer_step"], best["best_metric"]) == (1, 0.9)
    _assert_same(best["model_state"], _last(run_dir)["model_state"])
    assert _calls(run_dir) == ["ok 1", "ok 1"]

    paths = [best_path, run_dir / "metrics.jsonl", run_dir / "evals" / "one.steps.jsonl"]
    before = [path.read_bytes() for path in paths]
    assert _finish(_worker(config, run_dir, retry=True)) == 0
    assert [path.read_bytes() for path in paths] == before
    assert _calls(run_dir) == ["ok 1", "ok 1"]


def test_resuming_the_final_eval_keeps_the_checkpoint_epoch(tmp_path: Path) -> None:
    config = _config(
        tmp_path / "final_epoch", plugin=PROBE, max_steps=None, max_epochs=1,
        evals=[_probe("one", 6, scores=[0, 0, 0, 0, 0, 0.9])],
        data={"num_val_examples": 2}, run={
            "evaluation": {"every_n_steps": 100, "at_train_end": False},
            "checkpoint": {"save_best": True, "monitor": "val/one/score", "mode": "max"},
        },
    )
    run_dir = tmp_path / "run"
    assert _finish(_worker(
        config, run_dir, "tests.runs.signal_worker", EXIT_AFTER_EVAL_RECORD="1",
    )) == 92
    assert _last(run_dir)["epoch"] == 0
    assert _steps(run_dir, "one") == []
    assert _finish(_worker(config, run_dir)) == 0, _log(run_dir)
    assert _calls(run_dir) == ["ok 6"]
    row, = [row for row in _rows(run_dir / "metrics.jsonl") if "val/one/score" in row]
    assert (row["optimizer_step"], row["epoch"]) == (6, 0)
    best = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert (best["optimizer_step"], best["epoch"]) == (6, 0)


# --- the monitor of save_best ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("monitor", "validate_every", "eval_every", "best_step"),
    [
        ("val/loss", 2, 1, None),  # The eval reports before the first validation.
        ("val/probe/score", 1, 2, 4),  # Validation reports before the first eval.
    ],
)
def test_valid_monitor_logs_nothing_with_validation_and_evals(
    tmp_path: Path, monitor, validate_every, eval_every, best_step,
) -> None:
    config = _config(
        tmp_path / "valid", plugin=PROBE,
        evals=[_probe("probe", eval_every, scores=[0.9, 0.5, 0.9, 0.1])],
        data={"num_val_examples": 4},
        run={
            "checkpoint": {"save_best": True, "monitor": monitor},
            "evaluation": {"every_n_steps": validate_every},
        },
    )
    run_dir = tmp_path / "run"
    assert _finish(_worker(config, run_dir)) == 0, _log(run_dir)

    log = (run_dir / "train.log").read_text()
    assert "effective batch size" in log  # The log is there, so the next line means something.
    assert "callbacks.checkpoint" not in log, log
    rows = [row for row in _rows(run_dir / "metrics.jsonl") if monitor in row]
    best = min(rows, key=lambda row: row[monitor])
    payload = torch.load(run_dir / "checkpoints" / "best.pt", weights_only=False)
    assert payload["best_metric"] == best[monitor]
    assert payload["best_optimizer_step"] == best["optimizer_step"]
    assert best_step in (None, best["optimizer_step"])


@pytest.mark.parametrize(
    ("monitor", "early"), [("val/probe/scor", True), ("val/prob/score", False)],
)
def test_misspelt_eval_monitor_warns_and_the_run_completes(tmp_path: Path, monitor, early) -> None:
    config = _config(
        tmp_path / "typo", plugin=PROBE, evals=[_probe("probe", 1, scores=[0.4, 0.3])],
        data={"num_val_examples": 4}, max_steps=2,
        run={
            "checkpoint": {"save_best": True, "monitor": monitor},
            "evaluation": {"every_n_steps": 1},
        },
    )
    run_dir = tmp_path / "run"
    assert _finish(_worker(config, run_dir)) == 0, _log(run_dir)

    log = (run_dir / "train.log").read_text()
    assert log.count(f"Checkpoint monitor {monitor!r} was missing. Available") == (2 if early else 0)
    ending = log.partition("best.pt was not written: ")[2]
    assert repr(monitor) in ending and "val/probe/score" in ending
    assert not (run_dir / "checkpoints" / "best.pt").exists()
