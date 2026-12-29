"""Two-process CPU DDP tests for issue #6."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from audiossl.config import EvaluationConfig
from audiossl.config.run import CheckpointConfig, LoaderConfig, RunConfig
from audiossl.distributed import (
    all_reduce_any,
    all_reduce_mean,
    all_reduce_sum,
    barrier,
    broadcast_object,
    gather_objects,
    is_main,
    rank,
    world_size,
)
from audiossl.modelling.model import AudioModel
from audiotrainer.build import build_trainer
from audiotrainer.callbacks import Callback
from audiotrainer.collate_fn import collate_labeled_fn
from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.spec import (
    InitFromCheckpoint,
    load_run_spec,
    load_run_spec_from_run_folder,
    run_identity,
)
from audiotrainer.synthetic_data import SyntheticDataSource
from testkit import cases as case_registry
from testkit import configs as c

from tests.runs.ddp_harness import run_ranks

DEVICE = "cpu"
SUBPROCESS_TIMEOUT = 180.0


def test_distributed_helpers_noop_without_process_group() -> None:
    assert rank() == 0
    assert world_size() == 1
    assert is_main() is True
    barrier()
    tensor = torch.tensor([1.0, 3.0])
    assert torch.equal(all_reduce_mean(tensor), torch.tensor([1.0, 3.0]))
    summed = torch.tensor([1.0, 3.0])
    assert torch.equal(all_reduce_sum(summed), torch.tensor([1.0, 3.0]))
    assert all_reduce_any(False) is False
    assert all_reduce_any(True) is True
    assert gather_objects("x") == ["x"]
    assert broadcast_object({"a": 1}) == {"a": 1}


def _tiny_train(objective, *, max_steps: int = 4, batch_size: int = 2, grad_accum: int = 1) -> dict:
    train = c.training(objective)
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch,
                per_device_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                drop_last=True,
                shuffle=False,
            ),
            loop=replace(train.trainer.loop, max_steps=max_steps, max_epochs=None),
        ),
    )
    return experiment_payload(train)


def write_config(
    path: Path,
    *,
    name: str,
    objective=None,
    max_steps: int = 4,
    devices: int = 2,
    batch_size: int = 2,
    grad_accum: int = 1,
    num_examples: int = 16,
    num_classes: int = 0,
    num_val_examples: int = 0,
    evaluation: dict | None = None,
    save_best: bool = False,
) -> Path:
    objective = objective or c.mae_objective()
    run: dict = {
        "checkpoint": {
            "save_every_n_steps": 1,
            "save_best": save_best,
            "monitor": "val/loss" if save_best else "train/loss",
        },
        "loader": {"num_workers": 0},
        "stdout_logging": False,
    }
    if evaluation is not None:
        run["evaluation"] = evaluation
    payload = {
        "name": name,
        "train": _tiny_train(
            objective, max_steps=max_steps, batch_size=batch_size, grad_accum=grad_accum
        ),
        "data": {
            "type": "synthetic",
            "num_examples": num_examples,
            "num_val_examples": num_val_examples,
            "length": 640,
            "num_classes": num_classes,
            "seed": 3,
        },
        "run": run,
        "devices": devices,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _cli_cmd(config: Path, out: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "audiotrainer.runs.cli",
        "run",
        str(config),
        "--out",
        str(out),
        "--cpu",
    ]


def _worker_cmd(config: Path, run_dir: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "audiotrainer.runs.worker",
        str(config),
        str(run_dir),
        "--device",
        DEVICE,
    ]


def _env() -> dict[str, str]:
    return {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": f"{os.getcwd()}/src:{os.getcwd()}/tests:{os.getcwd()}",
    }


def _run_cli(config: Path, out: Path, timeout: float = SUBPROCESS_TIMEOUT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _cli_cmd(config, out),
        env=_env(),
        timeout=timeout,
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("devices", [1, 2])
def test_relative_init_checkpoint_is_independent_of_working_directory(
    tmp_path: Path, devices: int
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    cfg = write_config(config_dir / "cfg.json", name="relative-init", devices=devices, max_steps=1)
    payload = json.loads(cfg.read_text())
    # Make the update too small to change the marker weight in float32.
    payload["train"]["trainer"]["optimizer"]["lr"] = 1e-15
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    spec = load_run_spec(cfg)
    model = AudioModel(spec.train.model)
    checkpoint = config_dir / "initial.pt"
    initial_state = model.state_dict()
    marker_name, _ = next(model.named_parameters())
    initial_state[marker_name].fill_(0.25)
    torch.save({"model_state": initial_state}, checkpoint)

    original = InitFromCheckpoint(checkpoint="./initial.pt")
    payload["init_from"] = {"checkpoint": original.checkpoint}
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    expected_id = run_identity(replace(spec, init_from=original))
    assert run_identity(load_run_spec(cfg)) == expected_id

    states = []
    for cwd in (config_dir, other_dir):
        out = cwd / "out"
        proc = subprocess.run(
            _cli_cmd(cfg, out),
            cwd=cwd,
            env=_env(),
            timeout=SUBPROCESS_TIMEOUT,
            check=False,
            capture_output=True,
            text=True,
        )
        run_dir = out / payload["name"]
        log = run_dir / "stdout.log"
        assert proc.returncode == 0, proc.stdout + proc.stderr + (log.read_text() if log.exists() else "")
        result = json.loads((run_dir / "result.json").read_text())
        assert result["state"] == "completed"
        assert result["identity"] == expected_id
        reloaded = load_run_spec_from_run_folder(run_dir)
        assert isinstance(reloaded.init_from, InitFromCheckpoint)
        assert reloaded.init_from.checkpoint == original.checkpoint
        assert reloaded.init_from.path == checkpoint
        assert run_identity(reloaded) == expected_id
        saved = torch.load(run_dir / "checkpoints/last.pt", map_location="cpu", weights_only=False)
        states.append(saved["model_state"])
        assert torch.equal(states[-1][marker_name], initial_state[marker_name])

    for name, tensor in states[0].items():
        assert torch.equal(tensor, states[1][name]), name


def test_devices_two_realssl_run_layout_and_metrics(tmp_path: Path) -> None:
    cfg = write_config(tmp_path / "cfg.json", name="ddp-layout", max_steps=3)
    plugin = tmp_path / "rank_process_eval.py"
    plugin.write_text(
        "import torch.distributed as dist\n"
        "from audiotrainer.evals import Eval, register_eval\n"
        "@register_eval('rank_process')\n"
        "class RankProcess(Eval):\n"
        "    def run(self, model, ctx):\n"
        "        if ctx.smoke:\n"
        "            assert ctx.max_batches == 2 and not dist.is_initialized()\n"
        "        return {'distributed': float(dist.is_initialized())}\n",
        encoding="utf-8",
    )
    payload = json.loads(cfg.read_text())
    payload["plugins"] = [str(plugin)]
    payload["evals"] = [{"type": "rank_process", "every_n_steps": 1}]
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out"
    proc = _run_cli(cfg, out)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    run_dir = out / "ddp-layout"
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
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and "event" not in json.loads(line)
    ]
    steps = [int(row["optimizer_step"]) for row in rows]
    assert steps == [1, 2, 3]
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["devices"] == 2
    eval_dir = run_dir / "evals"
    live = [json.loads(line) for line in (eval_dir / "rank_process.steps.jsonl").read_text().splitlines()]
    assert [(row["optimizer_step"], row["metrics"]["distributed"]) for row in live] == [
        (1, 0.0), (2, 0.0), (3, 0.0),
    ]
    final = json.loads((eval_dir / "rank_process.json").read_text())
    assert final["metrics"] == {"distributed": 0.0}

    spec = load_run_spec(cfg)
    assert spec.devices == 2
    smoke = subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", "check", str(cfg),
         "--cpu", "--steps", "2", "--json"],
        env=_env(), timeout=SUBPROCESS_TIMEOUT, capture_output=True, text=True,
    )
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    report = json.loads(smoke.stdout)
    assert report["ok"] and report["parameter_count"] > 0



def _clone_state(module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _sft_records(n: int = 8, length: int = 640, seed: int = 0) -> list[dict]:
    records = []
    for index in range(n):
        gen = torch.Generator().manual_seed(seed + index)
        records.append({"x": torch.randn(length, generator=gen), "y": index % 3})
    return records


class _SftModule:
    def __init__(self, records: list[dict], batch_size: int, rank: int = 0, world_size: int = 1):
        self.records = records
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size

    def fingerprint(self) -> str:
        return f"sft-fixed-{len(self.records)}"

    def make_train_loader(self, batch, loader, *, generator, rank=0, world_size=1):
        del batch, loader, generator, rank, world_size
        if self.world_size == 1:
            chosen = self.records
            batch_size = self.batch_size
        else:
            # Split each global batch of (batch_size * world_size) across ranks.
            global_batch = self.batch_size * self.world_size
            chosen = []
            for start in range(0, len(self.records) - global_batch + 1, global_batch):
                shard = self.records[start + self.rank * self.batch_size : start + (self.rank + 1) * self.batch_size]
                chosen.extend(shard)
            batch_size = self.batch_size

        def collate(items):
            return collate_labeled_fn({"x": [item["x"] for item in items], "y": [item["y"] for item in items]})

        return DataLoader(chosen, batch_size=batch_size, shuffle=False, drop_last=True, collate_fn=collate)

    def make_val_loader(self, batch, loader, *, generator):
        del batch, loader, generator
        return None


def _train_sft(rank: int, world_size: int, batch_size: int, accum: int, steps: int, seed: int):
    torch.manual_seed(seed)
    records = _sft_records()
    data = _SftModule(records, batch_size=batch_size, rank=rank, world_size=world_size)
    train = c.training(c.sft_objective(), c.model())
    train = replace(
        train,
        model=replace(train.model, runtime=replace(train.model.runtime, seed=seed, device="cpu")),
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch,
                per_device_batch_size=batch_size,
                gradient_accumulation_steps=accum,
                drop_last=True,
                shuffle=False,
            ),
            loop=replace(train.trainer.loop, max_steps=steps, max_epochs=None),
        ),
    )
    trainer = build_trainer(
        train,
        data,
        run_config=RunConfig(stdout_logging=False),
    )
    trainer.fit()
    return _clone_state(trainer.objective)


def _rank_sft_equal(rank: int, world_size: int, batch_size: int, accum: int, steps: int):
    return _train_sft(rank, world_size, batch_size, accum, steps, seed=0)


def test_sft_two_ranks_match_one_large_batch(tmp_path: Path) -> None:
    records = _sft_records()
    data = _SftModule(records, batch_size=4, rank=0, world_size=1)
    train = c.training(c.sft_objective(), c.model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch,
                per_device_batch_size=4,
                gradient_accumulation_steps=1,
                drop_last=True,
                shuffle=False,
            ),
            loop=replace(train.trainer.loop, max_steps=3, max_epochs=None),
        ),
    )
    single = build_trainer(train, data, run_config=RunConfig(stdout_logging=False))
    single.fit()
    expected = _clone_state(single.objective)
    results = run_ranks(
        _rank_sft_equal,
        args=(2, 1, 3),
        out_dir=tmp_path / "sft-equal",
        timeout=90,
    )
    for key, tensor in expected.items():
        assert torch.allclose(results[0][key], tensor, atol=1e-5, rtol=1e-4), key
        assert torch.equal(results[0][key], results[1][key]), key


def test_sft_accum_matches_double_batch(tmp_path: Path) -> None:
    accum = run_ranks(
        _rank_sft_equal,
        args=(2, 2, 2),
        out_dir=tmp_path / "accum2",
        timeout=90,
    )
    wide = run_ranks(
        _rank_sft_equal,
        args=(4, 1, 2),
        out_dir=tmp_path / "batch4",
        timeout=90,
    )
    for key in accum[0]:
        assert torch.allclose(accum[0][key], wide[0][key], atol=1e-5, rtol=1e-4), key
        assert torch.equal(accum[0][key], accum[1][key]), key


def _build_case_objective(case, seed: int = 0):
    model = AudioModel(case.model())
    objective = case.build(seed=seed, model=model)
    return model, objective


def _rank_objective_agreement(rank: int, world_size: int, case_id: str):
    from audiossl.runtime import derive_seed
    from audiossl.rng import new_manual_seed_generator
    from audiotrainer import Trainer
    from audiotrainer.augment import AugmentationPipeline

    case = case_registry.objective_case(case_id)
    train = c.training(case.objective(), case.model())
    augmentor_cfg = None
    if case.uses_augmentor:
        augmentor_cfg = train.trainer.augmentor
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=augmentor_cfg,
            batch=replace(train.trainer.batch, per_device_batch_size=2, drop_last=True),
            loop=replace(train.trainer.loop, max_steps=2, max_epochs=None),
        ),
    )
    model = AudioModel(train.model)
    seed = model.applied_runtime.seed
    mask_name = "objective/masking" if rank == 0 else f"objective/masking/rank{rank}"
    aug_name = "augment" if rank == 0 else f"augment/rank{rank}"
    generator = None
    if case.uses_generator:
        generator = new_manual_seed_generator(
            derive_seed(seed, mask_name), model.applied_runtime.device
        )
    augmentor = None
    if case.uses_augmentor and train.trainer.augmentor is not None:
        augmentor = AugmentationPipeline(
            train.trainer.augmentor,
            generator=new_manual_seed_generator(
                derive_seed(seed, aug_name), model.applied_runtime.device
            ),
        )
    objective = case.build(
        seed=seed,
        generator_seed=derive_seed(seed, mask_name),
        augmentor_seed=derive_seed(seed, aug_name),
        model=model,
    )
    initial = _clone_state(objective)
    data = SyntheticDataSource(
        num_examples=8,
        length=max(case.lengths) if hasattr(case, "lengths") else 1600,
        num_classes=3 if case_id == "sft" else 0,
        seed=1,
    )
    generator_loader = torch.Generator().manual_seed(derive_seed(seed, "data/train"))
    loader = data.make_train_loader(
        train.trainer.batch,
        LoaderConfig(),
        generator=generator_loader,
        rank=rank,
        world_size=world_size,
    )
    trainer = Trainer(
        model,
        objective,
        loader,
        train,
        run_config=RunConfig(stdout_logging=False),
        data_fingerprint=data.fingerprint(),
    )
    trainer.fit()
    return {
        "rank": rank,
        "initial": initial,
        "final": _clone_state(trainer.objective),
        "buffers": {
            name: buf.detach().cpu().clone()
            for name, buf in trainer.objective.named_buffers()
        },
    }


def _rank_conformer_agreement(rank: int, world_size: int):
    del world_size
    model_cfg = c.model(encoder=c.conformer())
    train = c.training(c.sft_objective(), model_cfg)
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(train.trainer.batch, per_device_batch_size=2),
            loop=replace(train.trainer.loop, max_steps=2, max_epochs=None),
        ),
    )
    model = AudioModel(train.model)
    data = SyntheticDataSource(num_examples=8, length=640, num_classes=3, seed=1)
    trainer = build_trainer(train, data, run_config=RunConfig(stdout_logging=False), model=model)
    trainer.fit()
    return {
        "rank": rank,
        "final": _clone_state(trainer.objective),
        "buffers": {
            name: buf.detach().cpu().clone()
            for name, buf in trainer.objective.named_buffers()
        },
    }


@pytest.mark.parametrize("case_id", [case.id for case in case_registry.OBJECTIVE_CASES])
def test_objective_params_and_buffers_agree_across_ranks(case_id: str, tmp_path: Path) -> None:
    results = run_ranks(
        _rank_objective_agreement,
        args=(case_id,),
        out_dir=tmp_path / case_id,
        timeout=90,
    )
    left, right = results
    assert left["initial"].keys() == right["initial"].keys()
    for key in left["initial"]:
        assert torch.equal(left["initial"][key], right["initial"][key]), key
    for key in left["final"]:
        assert torch.equal(left["final"][key], right["final"][key]), key
    for key in left["buffers"]:
        assert torch.equal(left["buffers"][key], right["buffers"][key]), key


def test_conformer_buffers_agree_across_ranks(tmp_path: Path) -> None:
    results = run_ranks(
        _rank_conformer_agreement,
        out_dir=tmp_path / "conformer",
        timeout=90,
    )
    left, right = results
    for key in left["final"]:
        assert torch.equal(left["final"][key], right["final"][key]), key
    for key in left["buffers"]:
        assert torch.equal(left["buffers"][key], right["buffers"][key]), key


def _rank_mae_masks(rank: int, world_size: int):
    del world_size
    train = c.training(c.mae_objective(), c.mae_model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(train.trainer.batch, per_device_batch_size=2),
            loop=replace(train.trainer.loop, max_steps=1, max_epochs=None),
        ),
    )
    data = SyntheticDataSource(num_examples=8, length=640, seed=1)
    trainer = build_trainer(train, data, run_config=RunConfig(stdout_logging=False))
    initial = _clone_state(trainer.objective)
    batch = next(iter(trainer.train_loader))
    trainer.objective.train()
    output = trainer.objective(batch.to(trainer._device))
    return {
        "rank": rank,
        "initial": initial,
        "mask": output.removal_mask.detach().cpu().clone(),
    }


def test_mae_ranks_share_init_but_not_masks(tmp_path: Path) -> None:
    results = run_ranks(_rank_mae_masks, out_dir=tmp_path / "mae-masks", timeout=90)
    left, right = results
    for key in left["initial"]:
        assert torch.equal(left["initial"][key], right["initial"][key]), key
    assert not torch.equal(left["mask"], right["mask"])


def _rank_nonfinite(rank: int, world_size: int, policy: str):
    del world_size
    train = c.training(c.mae_objective(), c.mae_model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(train.trainer.batch, per_device_batch_size=2),
            loop=replace(
                train.trainer.loop,
                nonfinite_policy=policy,
                max_steps=3,
                max_epochs=None,
            ),
        ),
    )
    data = SyntheticDataSource(num_examples=8, length=640, seed=1)
    trainer = build_trainer(train, data, run_config=RunConfig(stdout_logging=False))
    original = type(trainer.objective).forward
    seen = {"n": 0}

    def maybe_nan(batch):
        seen["n"] += 1
        out = original(trainer.objective, batch)
        if rank == 1 and seen["n"] == 1:
            out.loss = torch.tensor(float("nan"), requires_grad=True)
        return out

    trainer.objective.forward = maybe_nan  # type: ignore[method-assign]
    error = None
    try:
        trainer.fit()
    except RuntimeError as exc:
        error = str(exc)
    return {
        "rank": rank,
        "optimizer_step": trainer.state.optimizer_step,
        "skipped": trainer.state.skipped_optimizer_steps,
        "error": error,
    }


def test_nonfinite_on_rank1_skip_does_not_hang(tmp_path: Path) -> None:
    results = run_ranks(
        _rank_nonfinite,
        args=("skip",),
        out_dir=tmp_path / "nan-skip",
        timeout=60,
    )
    assert results[0]["optimizer_step"] == results[1]["optimizer_step"]
    assert results[0]["error"] is None
    assert results[1]["error"] is None


def test_nonfinite_on_rank1_raise_does_not_hang(tmp_path: Path) -> None:
    results = run_ranks(
        _rank_nonfinite,
        args=("raise",),
        out_dir=tmp_path / "nan-raise",
        timeout=60,
    )
    assert results[0]["optimizer_step"] == results[1]["optimizer_step"]
    assert results[0]["error"] is not None
    assert results[1]["error"] is not None


def _rank_validation(rank: int, world_size: int, save_dir: str, monitor: str = "val/loss"):
    del world_size

    class RankLocalMetric(Callback):
        phase = "evaluate"

        def on_train_epoch_end(self, state):
            if rank == 1:
                state.last_metrics.pop("train/grad_norm", None)

    train = c.training(c.sft_objective(), c.model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(train.trainer.batch, per_device_batch_size=2),
            loop=replace(train.trainer.loop, max_steps=2, max_epochs=None),
        ),
    )
    data = SyntheticDataSource(
        num_examples=8, num_val_examples=4, length=640, num_classes=3, seed=2
    )
    run_config = RunConfig(
        checkpoint=CheckpointConfig(
            save_dir=save_dir, save_every_n_steps=1, save_best=True, monitor=monitor
        ),
        evaluation=EvaluationConfig(every_n_steps=1, at_train_end=True),
        stdout_logging=False,
    )
    callbacks = [RankLocalMetric()] if monitor == "train/grad_norm" else []
    trainer = build_trainer(train, data, run_config=run_config, callbacks=callbacks)
    error = None
    try:
        trainer.fit()
    except ValueError as exc:
        error = str(exc)
    return {
        "val": dict(trainer.state.last_val_metrics),
        "best": trainer.state.best_metric,
        "step": trainer.state.optimizer_step,
        "error": error,
    }


def test_validation_save_best_completes(tmp_path: Path) -> None:
    save_dir = tmp_path / "ckpt"
    save_dir.mkdir()
    results = run_ranks(
        _rank_validation,
        args=(str(save_dir),),
        out_dir=tmp_path / "val",
        timeout=90,
    )
    assert results[0]["val"]
    assert results[0]["val"] == results[1]["val"]
    assert (save_dir / "best.pt").is_file()
    assert (save_dir / "last.pt").is_file()


def test_missing_monitors_take_the_same_path_on_both_ranks(tmp_path: Path) -> None:
    for monitor in ("val/los", "train/grad_norm"):
        save_dir = tmp_path / monitor.replace("/", "-")
        results = run_ranks(
            _rank_validation,
            args=(str(save_dir), monitor),
            out_dir=save_dir,
            timeout=60,
        )
        assert results[0] == results[1]
        assert results[0]["best"] is None
        assert not (save_dir / "best.pt").exists()
        if monitor == "val/los":
            assert results[0]["step"] == 1
            assert results[0]["error"] == (
                "Checkpoint monitor 'val/los' was missing. Available metrics: val/accuracy, val/loss"
            )
        else:
            assert results[0]["step"] == 2
            assert results[0]["error"] is None
            assert (save_dir / "last.pt").is_file()


def _rank_error(rank: int, world_size: int):
    del world_size
    if rank == 1:
        raise RuntimeError("rank 1 boom")
    train = c.training(c.mae_objective(), c.mae_model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            loop=replace(train.trainer.loop, max_steps=2, max_epochs=None),
        ),
    )
    data = SyntheticDataSource(num_examples=8, length=640, seed=1)
    trainer = build_trainer(train, data, run_config=RunConfig(stdout_logging=False))
    trainer.fit()
    return {"rank": rank}


def test_error_on_rank1_fails_quickly(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="DDP ranks exited"):
        run_ranks(_rank_error, out_dir=tmp_path / "boom", timeout=30)
    assert time.monotonic() - started < 30


def _rank_error_during_fit(rank: int, world_size: int):
    del world_size
    train = c.training(c.mae_objective(), c.mae_model())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            loop=replace(train.trainer.loop, max_steps=2, max_epochs=None),
        ),
    )
    data = SyntheticDataSource(num_examples=8, length=640, seed=1)
    trainer = build_trainer(train, data, run_config=RunConfig(stdout_logging=False))
    if rank == 1:
        def boom() -> None:
            raise RuntimeError("rank 1 boom during fit")

        trainer._train_epoch = boom  # type: ignore[method-assign]
    trainer.fit()
    return {"rank": rank}


def test_error_on_rank1_during_fit_fails_quickly(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="DDP ranks exited"):
        run_ranks(_rank_error_during_fit, out_dir=tmp_path / "boom-fit", timeout=30)
    assert time.monotonic() - started < 30


def test_interrupt_resume_two_ranks_matches_uninterrupted(tmp_path: Path) -> None:
    cfg_u = write_config(tmp_path / "u.json", name="ddp-resume", max_steps=6)
    cfg_i = write_config(tmp_path / "i.json", name="ddp-resume", max_steps=6)
    run_u = tmp_path / "uninterrupted"
    run_i = tmp_path / "interrupted"
    proc_u = subprocess.run(_worker_cmd(cfg_u, run_u), env=_env(), timeout=SUBPROCESS_TIMEOUT, check=False)
    assert proc_u.returncode == 0

    run_i.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(_worker_cmd(cfg_i, run_i), env=_env())
    deadline = time.monotonic() + SUBPROCESS_TIMEOUT
    metrics = run_i / "metrics.jsonl"
    while True:
        if proc.poll() is not None:
            raise AssertionError(f"interrupted worker exited early with {proc.returncode}")
        if metrics.is_file():
            lines = [line for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) >= 2:
                break
        if time.monotonic() > deadline:
            proc.kill()
            raise TimeoutError("timed out waiting for DDP metrics before interrupt")
        time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    try:
        code = proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    assert code == 4
    status = json.loads((run_i / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "interrupted"
    resumed = subprocess.run(
        _worker_cmd(cfg_i, run_i), env=_env(), timeout=SUBPROCESS_TIMEOUT, check=False
    )
    assert resumed.returncode == 0
    left = torch.load(run_u / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    right = torch.load(run_i / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    for key, tensor in left["model_state"].items():
        assert torch.allclose(tensor, right["model_state"][key], atol=1e-5, rtol=1e-4), key


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
def test_killing_parent_worker_does_not_leave_ddp_ranks(tmp_path: Path) -> None:
    from audiotrainer.runs.files import RunLock

    plugin = tmp_path / "rank_lifetime.py"
    plugin.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "from audiotrainer.plugins import register_data\n"
        "from audiotrainer.synthetic_data import SyntheticDataSource\n"
        "@register_data('rank_lifetime')\n"
        "class RankLifetime(SyntheticDataSource):\n"
        "    def fingerprint(self):\n"
        "        if 'RANK' in os.environ:\n"
        "            marker = Path(__file__).with_name('pid-' + os.environ['RANK'])\n"
        "            marker.write_text(str(os.getpid()))\n"
        "            deadline = time.monotonic() + 60\n"
        "            while time.monotonic() < deadline:\n"
        "                time.sleep(0.05)\n"
        "        return super().fingerprint()\n",
        encoding="utf-8",
    )
    config = write_config(tmp_path / "config.json", name="rank-lifetime")
    payload = json.loads(config.read_text())
    payload["data"]["type"] = "rank_lifetime"
    payload["plugins"] = [str(plugin)]
    config.write_text(json.dumps(payload), encoding="utf-8")
    run_dir = tmp_path / "run"
    markers = [tmp_path / f"pid-{rank}" for rank in range(2)]

    def is_live(pid: int) -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    pids = []
    with subprocess.Popen(_worker_cmd(config, run_dir), env=_env()) as worker:
        try:
            deadline = time.monotonic() + SUBPROCESS_TIMEOUT
            while not all(marker.is_file() and marker.read_text() for marker in markers):
                assert worker.poll() is None, "worker exited before its ranks were ready"
                assert time.monotonic() < deadline, "ranks did not become ready"
                time.sleep(0.02)
            pids = [int(marker.read_text()) for marker in markers]
            worker.kill()
            assert worker.wait(timeout=10) == -signal.SIGKILL
            deadline = time.monotonic() + 10
            while any(is_live(pid) for pid in pids):
                assert time.monotonic() < deadline, "a DDP rank survived its owner"
                time.sleep(0.02)
            assert not RunLock.is_held(run_dir)
        finally:
            if worker.poll() is None:
                worker.kill()
            for pid in pids:
                if is_live(pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
