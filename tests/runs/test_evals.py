"""CPU eval tests for issue #4, using synthetic data only."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import weakref
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from audiossl.modelling.model import AudioModel
from audiotrainer.callbacks.checkpoint import Checkpoint
from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs import execute as execute_mod
from audiotrainer.runs.execute import execute_run
from audiotrainer.runs.spec import load_run_spec, load_run_spec_from_run_folder
from testkit import configs as c

from .test_single_run import _run_with_rendezvous

DEVICE = "cpu"
TIMEOUT = 180.0


def _env() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1"}


def _tiny_train(objective, *, max_steps: int = 4, model=None, augmentor="keep") -> dict:
    train = c.training(objective, model)
    trainer = train.trainer
    if augmentor is None:
        trainer = replace(trainer, augmentor=None)
    train = replace(
        train,
        trainer=replace(
            trainer,
            batch=replace(trainer.batch, per_device_batch_size=2),
            loop=replace(trainer.loop, max_steps=max_steps, max_epochs=None),
        ),
    )
    return experiment_payload(train)


def write_run_config(
    path: Path,
    *,
    name: str,
    objective=None,
    model=None,
    max_steps: int = 4,
    data: dict | None = None,
    evals: list | None = None,
    plugins: list | None = None,
    evaluation: dict | None = None,
    augmentor="keep",
    length: int = 640,
) -> Path:
    payload = {
        "name": name,
        "train": _tiny_train(
            objective or c.mae_objective(),
            max_steps=max_steps,
            model=model,
            augmentor=augmentor,
        ),
        "data": data
        or {
            "type": "synthetic",
            "num_examples": 12,
            "num_val_examples": 0,
            "length": length,
            "num_classes": 0,
            "seed": 3,
        },
        "run": {
            "checkpoint": {"save_every_n_steps": max(1, max_steps // 2 or 1)},
            "loader": {"num_workers": 0},
            "stdout_logging": False,
        },
        "devices": 1,
    }
    if evaluation is not None:
        payload["run"]["evaluation"] = evaluation
        payload["data"]["num_val_examples"] = max(payload["data"].get("num_val_examples", 0), 4)
    if evals is not None:
        payload["evals"] = evals
    if plugins is not None:
        payload["plugins"] = plugins
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _worker(config: Path, run_dir: Path, *, retry: bool = False) -> int:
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
    return subprocess.run(cmd, env=_env(), timeout=TIMEOUT, check=False).returncode


def _cli_eval(run_dir: Path, eval_file: Path) -> int:
    cmd = [
        sys.executable,
        "-m",
        "audiotrainer.runs.cli",
        "eval",
        str(run_dir),
        "--eval",
        str(eval_file),
        "--cpu",
    ]
    return subprocess.run(cmd, env=_env(), timeout=TIMEOUT, check=False).returncode


def _state_dict(run_dir: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    return ckpt["model_state"]


def _assert_equal(left, right) -> None:
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(left[key], right[key]), key


def test_plugin_eval_from_run_config_and_realssl_eval(tmp_path: Path) -> None:
    plugin = tmp_path / "outside_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, EvalContext, register_eval\n"
        "@register_eval('outside_score')\n"
        "class OutsideScore(Eval):\n"
        "    bias: float = 0.25\n"
        "    def run(self, model, ctx: EvalContext):\n"
        "        ctx.out_dir.joinpath('note.txt').write_text('ok', encoding='utf-8')\n"
        "        return {'score': self.bias}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="plugin-run",
        evals=[{"type": "outside_score", "name": "outside"}],
        plugins=[str(plugin)],
        augmentor=None,
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 0
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["evals"]["outside"]["metrics"]["score"] == 0.25
    assert (run_dir / "evals" / "outside" / "step_00000004" / "note.txt").read_text(encoding="utf-8") == "ok"

    eval_file = tmp_path / "eval.json"
    eval_file.write_text(
        json.dumps({"type": "outside_score", "name": "again", "bias": 0.5, "plugins": [str(plugin)]}),
        encoding="utf-8",
    )
    assert _cli_eval(run_dir, eval_file) == 0
    again = json.loads((run_dir / "evals" / "again.json").read_text(encoding="utf-8"))
    assert again["state"] == "completed"
    assert again["metrics"]["score"] == 0.5
    updated = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert updated["optimizer_steps"] == result["optimizer_steps"]
    assert "again" in updated["evals"]


def test_linear_probe_beats_chance(tmp_path: Path) -> None:
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="probe-run",
        max_steps=4,
        augmentor=None,
        data={
            "type": "synthetic",
            "num_examples": 48,
            "num_val_examples": 24,
            "length": 640,
            "num_classes": 4,
            "seed": 1,
        },
        evals=[{"type": "linear_probe", "name": "probe", "pooling": "mean", "l2": 0.1, "batch_size": 8}],
    )
    run_dir = tmp_path / "run"
    spec = load_run_spec(cfg)
    result, code = execute_run(spec, run_dir, device=DEVICE)
    assert code == 0
    accuracy = result.evals["probe"]["metrics"]["accuracy"]
    assert accuracy > 0.5  # chance is 0.25


def test_mutating_eval_does_not_affect_next_eval_or_checkpoint(tmp_path: Path) -> None:
    plugin = tmp_path / "mutate_eval.py"
    plugin.write_text(
        "import torch\n"
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('mutate_weights')\n"
        "class Mutate(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        with torch.no_grad():\n"
        "            for parameter in model.parameters():\n"
        "                parameter.add_(1.0)\n"
        "        value = model.encoder.blocks[0].norm1.weight.detach().reshape(-1)[0].item()\n"
        "        return {'first': float(value)}\n"
        "@register_eval('read_weights')\n"
        "class Read(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        value = model.encoder.blocks[0].norm1.weight.detach().reshape(-1)[0].item()\n"
        "        return {'first': float(value)}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="mutate-run",
        augmentor=None,
        plugins=[str(plugin)],
        evals=[
            {"type": "mutate_weights", "name": "mutate"},
            {"type": "read_weights", "name": "read"},
        ],
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 0
    mutate = json.loads((run_dir / "evals" / "mutate.json").read_text(encoding="utf-8"))
    read = json.loads((run_dir / "evals" / "read.json").read_text(encoding="utf-8"))
    assert mutate["metrics"]["first"] != read["metrics"]["first"]
    ckpt = _state_dict(run_dir)
    assert read["metrics"]["first"] == pytest.approx(
        ckpt["encoder.blocks.0.norm1.weight"].reshape(-1)[0].item()
    )


def test_failed_evals_are_recorded_and_later_evals_run(tmp_path: Path) -> None:
    plugin = tmp_path / "bad_evals.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('boom')\n"
        "class Boom(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        raise RuntimeError('boom')\n"
        "@register_eval('nan_score')\n"
        "class NanScore(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': float('nan')}\n"
        "@register_eval('empty_score')\n"
        "class Empty(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {}\n"
        "@register_eval('ok_score')\n"
        "class Ok(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="fail-run",
        augmentor=None,
        plugins=[str(plugin)],
        evals=[
            {"type": "boom", "name": "boom"},
            {"type": "nan_score", "name": "nan"},
            {"type": "empty_score", "name": "empty"},
            {"type": "ok_score", "name": "ok"},
        ],
    )
    run_dir = tmp_path / "run"
    code = _worker(cfg, run_dir)
    assert code == 3
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "evals_failed"
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["state"] == "evals_failed"
    assert result["evals"]["ok"]["state"] == "completed"
    for name in ("boom", "nan", "empty"):
        payload = json.loads((run_dir / "evals" / f"{name}.json").read_text(encoding="utf-8"))
        assert payload["state"] == "failed"
        assert payload["metrics"] == {}
    assert (run_dir / "checkpoints" / "last.pt").is_file()


@pytest.mark.parametrize(
    ("objective", "model", "augmentor", "length"),
    [
        (c.contrastive_objective(view_strategy="dropout"), c.dropout_model(), None, 640),
        (c.wav2vec2_objective(), c.wav2vec2_model(), None, 1600),
        (c.mae_objective(), None, None, 640),
    ],
    ids=["contrastive_dropout", "wav2vec2", "mae"],
)
def test_in_training_eval_rng_does_not_change_weights(
    tmp_path: Path, objective, model, augmentor, length
) -> None:
    plugin = tmp_path / "rand_eval.py"
    plugin.write_text(
        "import torch\n"
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('rand_draw')\n"
        "class RandDraw(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'draw': float(torch.randn(4).sum().item())}\n",
        encoding="utf-8",
    )
    bare = write_run_config(
        tmp_path / "bare.json",
        name="rng-run",
        objective=objective,
        model=model,
        augmentor=augmentor,
        length=length,
        max_steps=4,
    )
    with_eval = write_run_config(
        tmp_path / "eval.json",
        name="rng-run",
        objective=objective,
        model=model,
        augmentor=augmentor,
        length=length,
        max_steps=4,
        plugins=[str(plugin)],
        evals=[{"type": "rand_draw", "name": "draw", "every_n_steps": 1}],
    )
    run_a, run_b = tmp_path / "a", tmp_path / "b"
    assert _worker(bare, run_a) == 0
    assert _worker(with_eval, run_b) == 0
    _assert_equal(_state_dict(run_a), _state_dict(run_b))


def test_two_evals_and_validation_keep_metrics_without_duplicates(tmp_path: Path) -> None:
    plugin = tmp_path / "metric_evals.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('metric_a')\n"
        "class MetricA(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 0.1}\n"
        "@register_eval('metric_b')\n"
        "class MetricB(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 0.2}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="cadence-run",
        augmentor=None,
        max_steps=6,
        plugins=[str(plugin)],
        evaluation={"every_n_steps": 3, "at_train_end": True},
        evals=[
            {"type": "metric_a", "name": "alpha", "every_n_steps": 2},
            {"type": "metric_b", "name": "beta", "every_n_steps": 3},
        ],
    )
    run_dir = tmp_path / "run"
    spec = load_run_spec(cfg)
    result, code = execute_run(spec, run_dir, device=DEVICE)
    assert code == 0
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validation_rows = [row for row in rows if row.get("event") == "validation"]
    seen: dict[tuple[int, str], int] = {}
    for row in validation_rows:
        step = int(row["optimizer_step"])
        for key in row:
            if key in {"event", "epoch", "optimizer_step"}:
                continue
            seen[(step, key)] = seen.get((step, key), 0) + 1
    assert seen, "expected validation metric rows"
    assert all(count == 1 for count in seen.values())
    keys_by_step: dict[int, set[str]] = {}
    for step, key in seen:
        keys_by_step.setdefault(step, set()).add(key)
    assert "val/alpha/score" in keys_by_step[2]
    assert "val/beta/score" in keys_by_step[3]
    assert "val/loss" in keys_by_step[3]
    assert "val/alpha/score" in keys_by_step[6]
    assert result.final_val_metrics["val/alpha/score"] == 0.1
    assert result.final_val_metrics["val/beta/score"] == 0.2
    assert "val/loss" in result.final_val_metrics


def test_teacher_weights_load_for_ema_and_fail_for_mae(tmp_path: Path) -> None:
    plugin = tmp_path / "read_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('read_first')\n"
        "class ReadFirst(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        import torch\n"
        "        objective = ctx.load_objective()\n"
        "        teacher = objective.state_dict()['teacher_model.module.' + next(iter(model.state_dict()))]\n"
        "        assert torch.equal(next(iter(model.state_dict().values())), teacher)\n"
        "        value = next(model.parameters()).detach().reshape(-1)[0].item()\n"
        "        return {'first': float(value)}\n",
        encoding="utf-8",
    )
    dino = write_run_config(
        tmp_path / "dino.json",
        name="dino-run",
        objective=c.dino_objective(),
        plugins=[str(plugin)],
        evals=[{"type": "read_first", "name": "teacher", "weights": "teacher", "every_n_steps": 1}],
        max_steps=2,
    )
    dino_dir = tmp_path / "dino"
    spec = load_run_spec(dino)
    result, code = execute_run(spec, dino_dir, device=DEVICE)
    assert code == 0
    assert result.evals["teacher"]["state"] == "completed"
    rows = (dino_dir / "evals" / "teacher.steps.jsonl").read_text().splitlines()
    assert [json.loads(row)["state"] for row in rows] == ["completed", "completed"]

    mae = write_run_config(
        tmp_path / "mae.json",
        name="mae-run",
        augmentor=None,
        plugins=[str(plugin)],
        evals=[{"type": "read_first", "name": "teacher", "weights": "teacher", "every_n_steps": 1}],
        max_steps=2,
    )
    mae_dir = tmp_path / "mae"
    result, code = execute_run(load_run_spec(mae), mae_dir, device=DEVICE)
    assert code == 3
    payload = json.loads((mae_dir / "evals" / "teacher.json").read_text(encoding="utf-8"))
    assert payload["state"] == "failed"
    assert "no teacher" in payload["error"]["message"]


def test_rerun_skips_unchanged_eval_and_archives_on_source_change(tmp_path: Path) -> None:
    plugin = tmp_path / "skip_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('skip_score')\n"
        "class SkipScore(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="skip-run",
        augmentor=None,
        plugins=[str(plugin)],
        evals=[{"type": "skip_score", "name": "skip"}],
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 0
    first = (run_dir / "evals" / "skip.json").read_text(encoding="utf-8")
    mtime = (run_dir / "evals" / "skip.json").stat().st_mtime
    assert _worker(cfg, run_dir) == 0
    assert (run_dir / "evals" / "skip.json").read_text(encoding="utf-8") == first
    assert (run_dir / "evals" / "skip.json").stat().st_mtime == mtime

    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('skip_score')\n"
        "class SkipScore(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 2.0}\n",
        encoding="utf-8",
    )
    assert _worker(cfg, run_dir) == 0
    history = list((run_dir / "evals" / "history").glob("skip-*.json"))
    assert history
    archived = json.loads(history[0].read_text(encoding="utf-8"))
    assert archived["metrics"]["score"] == 1.0
    current = json.loads((run_dir / "evals" / "skip.json").read_text(encoding="utf-8"))
    assert current["metrics"]["score"] == 2.0


def test_adding_eval_to_completed_run_runs_only_that_eval(tmp_path: Path) -> None:
    plugin = tmp_path / "add_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('first_score')\n"
        "class First(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n"
        "@register_eval('second_score')\n"
        "class Second(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 2.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="add-run",
        augmentor=None,
        plugins=[str(plugin)],
        evals=[{"type": "first_score", "name": "first"}],
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 0
    last_mtime = (run_dir / "checkpoints" / "last.pt").stat().st_mtime
    first_mtime = (run_dir / "evals" / "first.json").stat().st_mtime
    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["evals"].append({"type": "second_score", "name": "second"})
    cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    assert _worker(cfg, run_dir) == 0
    assert (run_dir / "checkpoints" / "last.pt").stat().st_mtime == last_mtime
    assert (run_dir / "evals" / "first.json").stat().st_mtime == first_mtime
    second = json.loads((run_dir / "evals" / "second.json").read_text(encoding="utf-8"))
    assert second["metrics"]["score"] == 2.0


def test_trainer_and_optimizer_released_before_eval_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = tmp_path / "release_score.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('release_score')\n"
        "class Score(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="release-run",
        augmentor=None,
        max_steps=2,
        plugins=[str(plugin)],
        evals=[{"type": "release_score", "name": "score"}],
    )
    refs: dict[str, weakref.ReferenceType] = {}
    orig_build = execute_mod._build_trainer
    orig_stage = execute_mod.run_eval_stage

    def wrapped_build(*args, **kwargs):
        trainer = orig_build(*args, **kwargs)
        refs["trainer"] = weakref.ref(trainer)
        refs["optimizer"] = weakref.ref(trainer.optimizer)
        return trainer

    def wrapped_stage(*args, **kwargs):
        gc.collect()
        assert refs["trainer"]() is None
        assert refs["optimizer"]() is None
        return orig_stage(*args, **kwargs)

    monkeypatch.setattr(execute_mod, "_build_trainer", wrapped_build)
    monkeypatch.setattr(execute_mod, "run_eval_stage", wrapped_stage)
    result, code = execute_run(load_run_spec(cfg), tmp_path / "run", device=DEVICE)
    assert code == 0
    assert result is not None
    assert result.state == "completed"


def test_failed_in_training_eval_does_not_relog_old_validation_metrics(tmp_path: Path) -> None:
    plugin = tmp_path / "raise_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('raise_eval')\n"
        "class RaiseEval(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        raise RuntimeError('eval boom')\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="relog-run",
        augmentor=None,
        max_steps=4,
        plugins=[str(plugin)],
        evaluation={"every_n_steps": 2, "at_train_end": True},
        evals=[{"type": "raise_eval", "name": "boom", "every_n_steps": 3}],
    )
    run_dir = tmp_path / "run"
    spec = load_run_spec(cfg)
    _result, code = execute_run(spec, run_dir, device=DEVICE)
    assert code == 3
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_loss_steps = [
        int(row["optimizer_step"])
        for row in rows
        if row.get("event") == "validation" and "val/loss" in row
    ]
    assert val_loss_steps == [2, 4]


def test_realssl_eval_leaves_failed_training_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = tmp_path / "fail_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('fail_eval')\n"
        "class FailEval(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        raise RuntimeError('eval boom')\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="failed-train",
        augmentor=None,
        max_steps=4,
    )
    run_dir = tmp_path / "run"
    orig = Checkpoint.on_optimizer_step

    def fail_after_checkpoint(self, state, ctx):
        orig(self, state, ctx)
        if state.optimizer_step >= 2:
            raise RuntimeError("forced training failure")

    monkeypatch.setattr(Checkpoint, "on_optimizer_step", fail_after_checkpoint)
    _result, code = execute_run(load_run_spec(cfg), run_dir, device=DEVICE)
    monkeypatch.undo()
    assert code == 1
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert result["state"] == "failed"
    assert (run_dir / "checkpoints" / "last.pt").is_file()
    assert not (run_dir / "checkpoints" / "model.safetensors").is_file()

    eval_file = tmp_path / "eval.json"
    eval_file.write_text(
        json.dumps({"type": "fail_eval", "name": "probe", "plugins": [str(plugin)]}),
        encoding="utf-8",
    )
    assert _cli_eval(run_dir, eval_file) == 3
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert result["state"] == "failed"

    assert _worker(cfg, run_dir, retry=True) == 0
    recovered = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert recovered["state"] == "completed"
    assert recovered["optimizer_steps"] == 4
    assert (run_dir / "checkpoints" / "model.safetensors").is_file()


def test_rerun_completed_run_without_checkpoints_keeps_completed(tmp_path: Path) -> None:
    plugin = tmp_path / "keep_score.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('keep_score')\n"
        "class Score(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="keep-run",
        augmentor=None,
        max_steps=2,
        plugins=[str(plugin)],
        evals=[{"type": "keep_score", "name": "score"}],
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 0
    score_path = run_dir / "evals" / "score.json"
    old = json.loads(score_path.read_text(encoding="utf-8"))
    del old["checkpoint"]["sha256"]
    score_path.write_text(json.dumps(old), encoding="utf-8")
    shutil.rmtree(run_dir / "checkpoints")
    assert _worker(cfg, run_dir) == 0
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert result["state"] == "completed"
    stored = json.loads((run_dir / "evals" / "score.json").read_text(encoding="utf-8"))
    assert stored["state"] == "completed"
    assert stored["metrics"]["score"] == 1.0

    payload = json.loads(cfg.read_text(encoding="utf-8"))
    payload["evals"].append({"type": "keep_score", "name": "extra"})
    cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    assert _worker(cfg, run_dir) == 3
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert result["state"] == "completed"


def test_sys_exit_in_eval_fails_the_eval_not_training(tmp_path: Path) -> None:
    plugin = tmp_path / "exit_eval.py"
    plugin.write_text(
        "import sys\n"
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('exit_eval')\n"
        "class ExitEval(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        sys.exit(7)\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="exit-run",
        augmentor=None,
        max_steps=2,
        plugins=[str(plugin)],
        evals=[{"type": "exit_eval", "name": "exit", "every_n_steps": 1}],
    )
    run_dir = tmp_path / "run"
    assert _worker(cfg, run_dir) == 3
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert status["state"] == "evals_failed"
    assert result["state"] == "evals_failed"
    assert (run_dir / "checkpoints" / "model.safetensors").is_file()
    payload = json.loads((run_dir / "evals" / "exit.json").read_text(encoding="utf-8"))
    assert payload["state"] == "failed"
    assert payload["error"]["type"] == "SystemExit"


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_snapshot_resumes_and_evaluates_after_seed_is_gone(
    tmp_path: Path, legacy: bool
) -> None:
    # Registrations last for the whole process, so each case needs its own name.
    eval_name = f"legacy_score_{legacy}".lower()
    plugin = tmp_path / "legacy_eval.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        f"@register_eval('{eval_name}')\n"
        "class Score(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json", name="legacy-run", augmentor=None, max_steps=2,
        plugins=[str(plugin)],
    )
    payload = json.loads(cfg.read_text())
    payload["init_from"] = {"checkpoint": "seed.pt"}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    seed = tmp_path / "seed.pt"
    torch.save({"model_state": AudioModel(load_run_spec(cfg).train.model).state_dict()}, seed)
    run_dir = tmp_path / "run"

    assert _run_with_rendezvous(
        cfg, run_dir, pause_step=1, on_marker=lambda proc: proc.send_signal(signal.SIGTERM)
    ) == 4
    saved_path = run_dir / "config.json"
    saved = json.loads(saved_path.read_text())
    assert saved["init_from"]["resolved_checkpoint_from"] == "seed.pt"
    if legacy:
        del saved["init_from"]["resolved_checkpoint"]
        del saved["init_from"]["resolved_checkpoint_from"]
        saved_path.write_text(json.dumps(saved), encoding="utf-8")
    seed.unlink()
    (run_dir / "inputs.json").unlink()  # A folder that old recorded no inputs.

    spec = load_run_spec_from_run_folder(run_dir)
    result, code = execute_run(spec, run_dir, device=DEVICE)
    assert code == 0
    assert result is not None and result.optimizer_steps == 2

    eval_file = tmp_path / "eval.json"
    eval_payload = {"type": eval_name, "plugins": [str(plugin)]}
    eval_file.write_text(json.dumps(eval_payload), encoding="utf-8")
    assert _cli_eval(run_dir, eval_file) == 0

    saved["init_from"]["resolved_checkpoint"] = r"C:\old\seed.pt"
    saved_path.write_text(json.dumps(saved), encoding="utf-8")
    eval_payload["name"] = "moved"
    eval_file.write_text(json.dumps(eval_payload), encoding="utf-8")
    assert _cli_eval(run_dir, eval_file) == 0
    moved = json.loads((run_dir / "evals" / "moved.json").read_text())
    assert moved["state"] == "completed"


def test_resume_truncates_in_training_eval_step_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = tmp_path / "steps_score.py"
    plugin.write_text(
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('steps_score')\n"
        "class Score(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        return {'score': 1.0}\n",
        encoding="utf-8",
    )
    cfg = write_run_config(
        tmp_path / "cfg.json",
        name="steps-run",
        augmentor=None,
        max_steps=4,
        plugins=[str(plugin)],
        evals=[{"type": "steps_score", "name": "score", "every_n_steps": 1}],
    )
    run_dir = tmp_path / "run"
    orig = Checkpoint.on_optimizer_step

    def fail_after_checkpoint(self, state, ctx):
        orig(self, state, ctx)
        if state.optimizer_step >= 2:
            raise RuntimeError("forced training failure")

    monkeypatch.setattr(Checkpoint, "on_optimizer_step", fail_after_checkpoint)
    _result, code = execute_run(load_run_spec(cfg), run_dir, device=DEVICE)
    monkeypatch.undo()
    assert code == 1
    steps_path = run_dir / "evals" / "score.steps.jsonl"
    assert steps_path.is_file()
    with steps_path.open("a", encoding="utf-8") as fp:
        fp.write(
            json.dumps(
                {"optimizer_step": 99, "metrics": {"score": 0.0}, "state": "completed"}
            )
            + "\n"
        )
    assert _worker(cfg, run_dir, retry=True) == 0
    steps = [
        json.loads(line)["optimizer_step"]
        for line in steps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 99 not in steps
    assert max(steps) <= 4

