"""What an eval author gets, when a stored result is reused, and the parts below them."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist

from audiossl.distributed import all_reduce_any
from audiossl.modelling.model import AudioModel
from audiossl.modelling.objectives.sft.sft import SFTObjective
from audiotrainer.evals.context import EvalContext
from audiotrainer.evals.filespec import load_eval_file
from audiotrainer.evals.launch import eval_environment
from audiotrainer.main_only import run_on_main
from audiotrainer.runs.execute import Action, execute_run, plan_run
from audiotrainer.runs.spec import RunSpecValidationError, load_run_spec
from tests.runs.ddp_harness import run_ranks
from tests.runs.test_evals import _worker
from tests.runs.test_run_recovery import write_config

TRAINER = {
    "optimizer": {"type": "adamw", "lr": 0.01}, "scheduler": {"type": "constant"},
    "batch": {"per_device_batch_size": 4}, "loop": {"max_steps": 3},
}
LABELED = {
    "type": "synthetic", "num_examples": 12, "num_val_examples": 4, "length": 640, "num_classes": 2,
}
OBJECTIVE = {"type": "sft", "num_classes": 2, "head": {"depth": 1, "hidden_dim": 1}}


# --- rank 0 works while the others wait ---------------------------------------------------


def _short_group() -> None:
    """Replace the harness's process group with one whose collectives give up after 3 s."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    store = dist.distributed_c10d._get_default_store()
    dist.destroy_process_group()
    dist.init_process_group(
        "gloo", store=dist.PrefixStore("short", store), rank=rank, world_size=world_size,
        timeout=timedelta(seconds=3),
    )


def _long_work(rank: int, world_size: int, folder: str) -> dict:
    _short_group()

    def work(should_stop):
        time.sleep(5)
        return {"by": rank}

    value = run_on_main(work, directory=folder)
    return {"value": value, "group_works": all_reduce_any(rank == 1), "left": os.listdir(folder)}


def _failing_work(rank: int, world_size: int, folder: str) -> str:
    def work(should_stop):
        raise ValueError("no space")

    try:
        run_on_main(work, directory=folder)
    except (ValueError, RuntimeError) as exc:
        all_reduce_any(False)  # Both ranks go on together.
        return f"{type(exc).__name__}: {exc}"
    return "no error"


def _stop_seen_by_one(rank: int, world_size: int, folder: str) -> bool:
    def work(should_stop):
        deadline = time.monotonic() + 20
        while not should_stop() and time.monotonic() < deadline:
            time.sleep(0.02)
        return should_stop()

    return run_on_main(work, directory=folder, stop_requested=lambda: rank == 1)


def _dead_main(rank: int, world_size: int, folder: str) -> None:
    def work(should_stop):
        os._exit(0)

    begin = time.monotonic()
    try:
        run_on_main(work, directory=folder)
    except RuntimeError as exc:
        Path(folder, "noticed").write_text(f"{exc} {time.monotonic() - begin < 5}")
        os._exit(0)


def test_ranks_wait_longer_than_a_collective_may_take(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    results = run_ranks(_long_work, args=(str(shared),), out_dir=tmp_path / "out", timeout=60)
    assert results == [{"value": {"by": 0}, "group_works": True, "left": []}] * 2


def test_ranks_agree_on_failure_and_stop(tmp_path: Path) -> None:
    results = run_ranks(_failing_work, args=(str(tmp_path),), out_dir=tmp_path / "a", timeout=60)
    assert results == ["ValueError: no space", "RuntimeError: rank 0 failed: ValueError: no space"]
    results = run_ranks(_stop_seen_by_one, args=(str(tmp_path),), out_dir=tmp_path / "b", timeout=60)
    assert results == [True, True]


def test_ranks_notice_that_rank_0_is_dead(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):  # Neither rank returns a result.
        run_ranks(_dead_main, args=(str(tmp_path),), out_dir=tmp_path / "out", timeout=60)
    assert (tmp_path / "noticed").read_text() == (
        "rank 0 exited while the other ranks waited for it True"
    )


# --- the process's environment ------------------------------------------------------------


@pytest.mark.parametrize(
    ("visible", "device", "expected"),
    [(None, "cuda:1", "1"), ("3", "cuda", "3"), ("5, 2,7", "cuda:1", "2"),
     ("GPU-aa,GPU-bb", "cuda:1", "GPU-bb"), ("3", "cpu", ""), (None, "cpu", "")],
)
def test_eval_sees_one_gpu_and_no_launcher(monkeypatch, visible, device, expected) -> None:
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    launcher = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK",
                "TORCHELASTIC_RUN_ID", "REALSSL_DDP_LAUNCHER_PID")
    for name in launcher:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("KEEP_ME", "yes")
    env = eval_environment(torch.device(device))
    assert env["CUDA_VISIBLE_DEVICES"] == expected
    assert env["KEEP_ME"] == "yes"
    assert not set(launcher) & set(env)


# --- ctx ----------------------------------------------------------------------------------


def _context(folder: Path, **options) -> tuple[AudioModel, EvalContext]:
    spec = load_run_spec(write_config(folder / "config.json"))
    context = EvalContext(
        device="cpu", seed=1, out_dir=folder / "out", run_dir=folder / "run", optimizer_step=5,
        train_config=spec.train, spec=spec, **options,
    )
    return AudioModel(spec.train.model), context


def test_fit_trains_the_model_and_writes_only_to_its_folder(tmp_path: Path) -> None:
    model, ctx = _context(tmp_path)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    objective = ctx.fit(model, objective=OBJECTIVE, trainer=TRAINER, data=LABELED)
    assert isinstance(objective, SFTObjective) and objective.model is model
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())

    frozen = {"freeze_backbone": True, **OBJECTIVE}
    before = {name: value.clone() for name, value in model.state_dict().items()}
    ctx.fit(model, objective=frozen, trainer=TRAINER, data=LABELED)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())

    assert {path.name for path in tmp_path.iterdir()} == {"config.json", "out"}
    assert {path.name for path in (tmp_path / "out").iterdir()} == {"fit", "fit-2"}
    lines = (tmp_path / "out" / "fit" / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3
    assert not list((tmp_path / "out").rglob("*.pt"))


@pytest.mark.parametrize("fail", [False, True])
def test_frozen_fit_preserves_the_backbone_and_restores_its_modes(tmp_path, monkeypatch, fail):
    model, ctx = _context(tmp_path)
    config = replace(model.config, processor=replace(model.config.processor, log_mel=True, batch_norm=True))
    model = AudioModel(config)
    model.eval()
    model.processor.train()
    next(model.parameters()).requires_grad_(False)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    modes = [module.training for module in model.modules()]
    flags = [parameter.requires_grad for parameter in model.parameters()]
    forward = SFTObjective.forward

    def run_or_raise(objective, batch):
        forward(objective, batch)
        raise RuntimeError("failed during fit")

    frozen = {"freeze_backbone": True, **OBJECTIVE}
    if fail:
        with monkeypatch.context() as patch:
            patch.setattr(SFTObjective, "forward", run_or_raise)
            with pytest.raises(RuntimeError, match="failed during fit"):
                ctx.fit(model, objective=frozen, trainer=TRAINER, data=LABELED)
    else:
        ctx.fit(model, objective=frozen, trainer=TRAINER, data=LABELED)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert [module.training for module in model.modules()] == modes
    assert [parameter.requires_grad for parameter in model.parameters()] == flags

    weights = {name: value.detach().clone() for name, value in model.named_parameters()}
    ctx.fit(model, objective=OBJECTIVE, trainer=TRAINER, data=LABELED)
    assert any(not torch.equal(value, weights[name]) for name, value in model.named_parameters())


def test_fit_is_short_under_check(tmp_path: Path) -> None:
    model, ctx = _context(tmp_path, smoke=True)
    trainer = {**TRAINER, "loop": {"max_steps": 1000}}
    ctx.fit(model, objective=OBJECTIVE, trainer=trainer, data=LABELED)
    assert len((tmp_path / "out" / "fit" / "metrics.jsonl").read_text().splitlines()) == 2


def test_fit_refuses_several_devices(tmp_path: Path, monkeypatch) -> None:
    model, ctx = _context(tmp_path)
    with pytest.raises(ValueError, match=r"trainer.devices=2, but an eval trains on one device"):
        ctx.fit(model, objective=OBJECTIVE, trainer={**TRAINER, "devices": 2}, data=LABELED)
    monkeypatch.setattr("audiotrainer.evals.fit.world_size", lambda: 2)
    with pytest.raises(RuntimeError, match="one of 2 ranks"):
        ctx.fit(model, objective=OBJECTIVE, trainer=TRAINER, data=LABELED)


def test_save_predictions(tmp_path: Path) -> None:
    _, ctx = _context(tmp_path)
    path = ctx.save_predictions(
        {"key": key, "score": torch.tensor(score), "vector": torch.ones(2)}
        for key, score in (("a", 0.5), ("b", 1.0))
    )
    assert path == ctx.out_dir / "predictions.parquet"
    assert pq.read_table(path).to_pylist() == [
        {"key": "a", "score": 0.5, "vector": [1.0, 1.0]}, {"key": "b", "score": 1.0, "vector": [1.0, 1.0]},
    ]
    for rows, message in (
        ([], "at least one row"),
        ([{"score": 1}], "row 0 has key=None"),
        ([{"key": 3}], "row 0 has key=3"),
        ([{"key": "a"}, {"key": "b", "score": 1}], "row 1 has columns"),
    ):
        with pytest.raises(ValueError, match=message):
            ctx.save_predictions(rows)
    assert pq.read_table(path).num_rows == 2  # A refused call leaves the file alone.


@pytest.mark.parametrize("rows, index, column", [
    ([{"key": "a", b"key": 0}], 0, "b'key'"),
    ([{"key": "a"}, {"key": "b", 3: 0}], 1, "3"),
])
def test_save_predictions_rejects_non_text_column_names(tmp_path, rows, index, column):
    _, ctx = _context(tmp_path)
    path = ctx.save_predictions([{"key": "original"}])
    with pytest.raises(ValueError, match=rf"row {index} has column {column!s}.*expected text"):
        ctx.save_predictions(rows)
    assert pq.read_table(path).to_pylist() == [{"key": "original"}]


@pytest.mark.parametrize(
    ("change", "message"),
    [({"trainer": {**TRAINER, "devices": 2}}, "an eval trains on one device"),
     ({"trainer": {**TRAINER, "epochs": 2}}, "sft.trainer.epochs"),
     ({"num_classes": 1}, "num_classes must be >= 2"),
     ({"head": {"depth": 2}}, "sft.head.hidden_dim must be set")],
)
def test_sft_rejects_bad_fields_before_training(tmp_path: Path, change: dict, message: str) -> None:
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"type": "sft", "data": LABELED, "trainer": TRAINER, **change}))
    with pytest.raises(RunSpecValidationError, match=message):
        load_eval_file(path)


# --- reuse of stored results --------------------------------------------------------------

READER = """
from pathlib import Path

from audiotrainer.evals import Eval, register_eval


@register_eval("reader_{name}")
class Reader(Eval):
    path: str

    def fingerprint(self):
        return Path(self.path).read_text()

    def run(self, model, ctx):
        from {name}_helper import SCALE

        return {{"value": SCALE * float(Path(self.path).read_text())}}
"""


def test_result_is_reused_only_for_the_same_code_and_data(tmp_path: Path) -> None:
    numbers = tmp_path / "numbers.txt"
    numbers.write_text("2")
    plugin, helper = tmp_path / "reuse_plugin.py", tmp_path / "reuse_helper.py"
    plugin.write_text(READER.format(name="reuse"))
    helper.write_text("SCALE = 1\n")
    config = write_config(tmp_path / "config.json", max_steps=1)
    payload = json.loads(config.read_text())
    payload["plugins"] = [plugin.name]
    payload["evals"] = [{"type": "reader_reuse", "name": "read", "path": str(numbers)}]
    config.write_text(json.dumps(payload))
    run_dir = tmp_path / "run"
    spec = load_run_spec(config)
    stored = run_dir / "evals" / "read.json"

    def value() -> float:
        result, code = execute_run(spec, run_dir, device="cpu")
        assert code == 0
        assert result.evals["read"]["metrics"] == json.loads(stored.read_text())["metrics"]
        return result.evals["read"]["metrics"]["value"]

    assert value() == 2.0
    assert plan_run(spec, run_dir) == Action.SKIP
    numbers.write_text("3")
    assert plan_run(spec, run_dir) == Action.EVALS_ONLY
    assert value() == 3.0
    helper.write_text("SCALE = 10\n")
    assert plan_run(spec, run_dir) == Action.EVALS_ONLY
    assert value() == 30.0
    assert len(list((run_dir / "evals" / "history").iterdir())) == 2

    # A legacy result cannot establish a match for data with a fingerprint.
    old = json.loads(stored.read_text())
    del old["fingerprint"], old["source"]["code"], old["log"], old["checkpoint"]["sha256"]
    stored.write_text(json.dumps(old))
    assert plan_run(spec, run_dir) == Action.EVALS_ONLY
    plugin.write_text(plugin.read_text() + "# edited\n")
    assert plan_run(spec, run_dir) == Action.EVALS_ONLY

    # Data that cannot be read never matches.
    assert value() == 30.0
    numbers.unlink()
    assert plan_run(spec, run_dir) == Action.EVALS_ONLY


def test_eval_data_without_a_fingerprint_still_works_but_is_never_reused(tmp_path: Path) -> None:
    (tmp_path / "bare_data.py").write_text("""
from audiotrainer.plugins import register_data
from audiotrainer.synthetic_data import SyntheticDataSource


@register_data("bare_data")
class BareData(SyntheticDataSource):
    def fingerprint(self):
        raise NotImplementedError
""")
    config = write_config(tmp_path / "config.json", max_steps=1)
    payload = json.loads(config.read_text())
    payload["plugins"] = ["bare_data.py"]
    data = {"type": "bare_data", "num_examples": 8, "num_val_examples": 4, "length": 640, "num_classes": 2}
    payload["evals"] = [{"type": "linear_probe", "name": "probe", "data": data}]
    config.write_text(json.dumps(payload))
    spec = load_run_spec(config)
    result, code = execute_run(spec, tmp_path / "run", device="cpu")
    assert (code, result.evals["probe"]["state"]) == (0, "completed")
    assert plan_run(spec, tmp_path / "run") == Action.EVALS_ONLY


# --- loggers in the training process ------------------------------------------------------


class _FakeWandB:
    """The parts of a W&B run that the logger uses. Like W&B, it drops passed steps."""

    def __init__(self, step: int = 0) -> None:
        self.id, self.step, self.rows = "fake", step, {}
        self.definitions = {}

    def define_metric(self, name: str, step_metric=None) -> None:
        self.definitions[name] = step_metric

    def log(self, values: dict, step: int | None = None) -> None:
        if step is None:
            self.rows.setdefault(self.step, {}).update(values)
            self.step += 1
        elif step >= self.step:
            self.step = step
            self.rows.setdefault(step, {}).update(values)

    def finish(self, exit_code: int) -> None:
        self.step += 1


def test_wandb_gets_eval_metrics_at_their_step(tmp_path: Path, monkeypatch) -> None:
    import wandb

    runs: list[_FakeWandB] = []

    def init(**options):
        runs.append(_FakeWandB())
        return runs[-1]

    monkeypatch.setattr(wandb, "init", init)
    config = write_config(tmp_path / "config.json", max_steps=5)
    payload = json.loads(config.read_text())
    payload["evals"] = [{"type": "linear_probe", "name": "probe", "every_n_steps": 2, "data": LABELED}]
    payload["run"]["loggers"] = [{"type": "wandb", "project": "none"}]
    config.write_text(json.dumps(payload))
    _, code = execute_run(load_run_spec(config), tmp_path / "run", device="cpu")
    assert code == 0
    assert len(runs) == 1  # The eval process does not start one.
    rows = runs[0].rows.values()
    assert [row["val/optimizer_step"] for row in rows if "val/probe/accuracy" in row] == [2, 4, 5]
    assert [row["train/optimizer_step"] for row in rows if "train/loss" in row] == [1, 2, 3, 4, 5]
    assert runs[0].definitions["val/*"] == "val/optimizer_step"


def test_wandb_keeps_an_eval_that_runs_after_a_resume(monkeypatch) -> None:
    import wandb

    from audiossl.config import WandBConfig
    from audiotrainer import WandBLogger
    from testkit import configs as c

    run = _FakeWandB(step=5)  # Step 4 was the last one before the stop.
    monkeypatch.setattr(wandb, "init", lambda **options: run)
    logger = WandBLogger(config=WandBConfig(project="none"), train_config=c.training(c.mae_objective()))
    state = SimpleNamespace(config_fingerprint="config", data_fingerprint="data")
    logger.on_train_start(state)
    state.optimizer_step = 4
    state.last_produced_val_metrics = {"val/probe/accuracy": 0.5}
    logger.on_validation_end(state)
    state.optimizer_step = 5
    state.last_metrics = {"train/loss": 1.0}
    logger.on_optimizer_step(state, None)
    state.last_produced_val_metrics = {"val/probe/accuracy": 1.0}
    logger.on_validation_end(state)
    assert [
        (row.get("val/optimizer_step"), row["val/probe/accuracy"])
        for row in run.rows.values() if "val/probe/accuracy" in row
    ] == [(4, 0.5), (5, 1.0)]
    assert [
        row["train/optimizer_step"] for row in run.rows.values() if "train/loss" in row
    ] == [5]


def test_eval_cache_checks_the_checkpoint_content_and_legacy_fingerprint(tmp_path: Path) -> None:
    plugin = tmp_path / "checkpoint_eval.py"
    plugin.write_text("""
from audiotrainer.evals import Eval, register_eval

@register_eval("weight_reader")
class WeightReader(Eval):
    def run(self, model, ctx):
        return {"first_weight": next(iter(model.state_dict().values())).flatten()[0]}

@register_eval("fingerprinted_weight_reader")
class FingerprintedWeightReader(WeightReader):
    def fingerprint(self):
        return "read-only-data"
""")
    config = write_config(tmp_path / "config.json", max_steps=1)
    payload = json.loads(config.read_text())
    payload["plugins"] = [plugin.name]
    payload["evals"] = [
        {"type": "weight_reader", "name": "latest"},
        {"type": "weight_reader", "name": "legacy_default"},
        {"type": "fingerprinted_weight_reader", "name": "legacy_fingerprinted"},
    ]
    config.write_text(json.dumps(payload))
    run_dir = tmp_path / "run"
    assert _worker(config, run_dir) == 0
    result_path = run_dir / "result.json"
    old_metrics = json.loads(result_path.read_text())["evals"]["latest"]["metrics"]
    for name in ("legacy_default", "legacy_fingerprinted"):
        stored = run_dir / "evals" / f"{name}.json"
        old = json.loads(stored.read_text())
        old["checkpoint"].pop("sha256", None)
        stored.write_text(json.dumps(old))

    last = run_dir / "checkpoints" / "last.pt"
    saved = torch.load(last, map_location="cpu", weights_only=False)
    next(iter(saved["model_state"].values())).flatten()[0] = 42.0
    torch.save(saved, last)
    assert saved["optimizer_step"] == 1

    assert _worker(config, run_dir) == 0
    evals = json.loads(result_path.read_text())["evals"]
    assert evals["latest"]["metrics"] == {"first_weight": 42.0}
    assert evals["legacy_default"]["metrics"] == old_metrics
    assert evals["legacy_fingerprinted"]["metrics"] == {"first_weight": 42.0}
    new = json.loads((run_dir / "evals" / "latest.json").read_text())
    assert new["checkpoint"]["optimizer_step"] == 1
    assert len(new["checkpoint"]["sha256"]) == 64
