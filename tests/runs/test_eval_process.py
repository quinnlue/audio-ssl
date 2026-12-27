"""Evals as separate processes: training evals, crashes, stops and resumes."""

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


@pytest.mark.parametrize("devices", [1, 2])
def test_an_eval_that_trains_runs_during_training(tmp_path: Path, devices: int) -> None:
    config = _config(
        tmp_path / f"nested{devices}", plugin=TRAINS, devices=devices,
        evals=[{"type": "nested_trainer", "name": "nested", "every_n_steps": 2}],
    )
    done = _run("run", config, "--out", tmp_path / "out", "--cpu", timeout=45)
    run_dir = tmp_path / "out" / "run"
    assert done.returncode == 0, done.stdout + _log(run_dir)
    rows = _rows(run_dir / "evals" / "nested.steps.jsonl")
    assert [(row["optimizer_step"], row["state"]) for row in rows] == [(2, "completed"), (4, "completed")]
    assert _read(run_dir / "result.json")["evals"]["nested"]["metrics"]["steps"] == 2
