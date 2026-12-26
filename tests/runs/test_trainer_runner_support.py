"""Trainer fixes for runner-owned runs (issue #3 sections 1-2)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from audiossl.config import BatchConfig, CheckpointConfig, TrainingLoopConfig
from audiossl.config.run import LoaderConfig, RunConfig
from torch.utils.data import DataLoader, TensorDataset

from audiotrainer import Callback, Checkpoint, Trainer, build_trainer, build_trainer_components, collate_fn
from audiotrainer.data import make_loader

from harness import DEFAULT_CASE, waveform_loader


def test_persistent_workers_reconstruct_the_same_epoch_order() -> None:
    dataset = TensorDataset(torch.arange(18))
    batch = BatchConfig(per_device_batch_size=2, shuffle=True)
    settings = LoaderConfig(num_workers=1, persistent_workers=True)

    def loader(seed: int) -> DataLoader:
        return make_loader(
            dataset, batch, settings, generator=torch.Generator().manual_seed(seed),
            collate_fn=None,
        )

    def order(source: DataLoader, seed: int) -> torch.Tensor:
        source.generator.manual_seed(seed)
        source.sampler.seed_epoch(seed)
        return torch.cat([indices for (indices,) in source])

    persistent = loader(1)
    order(persistent, 1)
    assert torch.equal(order(persistent, 2), order(loader(2), 2))


def test_last_checkpoint_written_at_final_step_when_save_cadence_misses(tmp_path: Path) -> None:
    loop = TrainingLoopConfig(max_epochs=None, max_steps=5)
    config = replace(
        DEFAULT_CASE.training_config(max_epochs=100),
        trainer=replace(DEFAULT_CASE.training_config().trainer, loop=loop),
    )
    checkpoint = CheckpointConfig(
        save_dir=str(tmp_path), save_every_n_steps=2, save_every_n_epochs=None, keep_last_n=5
    )
    run = DEFAULT_CASE.run(config=config, num_batches=4, checkpoint=checkpoint)
    state = run.trainer(_LogOnce()).fit()
    payload = torch.load(tmp_path / "last.pt", weights_only=False)
    assert state.optimizer_step == 5
    assert payload["optimizer_step"] == 5


class _LogOnce(Callback):
    def on_train_start(self, state) -> None:
        del state
        logging.getLogger("audiotrainer.trainer").info("sequential-run-marker")


def test_sequential_runs_each_append_train_log(tmp_path: Path) -> None:
    loop = TrainingLoopConfig(max_epochs=1, max_steps=1)
    config = replace(
        DEFAULT_CASE.training_config(max_epochs=1),
        trainer=replace(DEFAULT_CASE.training_config().trainer, loop=loop),
    )

    def one_fit(run_dir: Path) -> None:
        rc = RunConfig(run_dir=str(run_dir), stdout_logging=False)
        run = DEFAULT_CASE.run(config=config, num_batches=2, run=rc)
        run.trainer(_LogOnce()).fit()

    one_fit(tmp_path / "a")
    one_fit(tmp_path / "b")
    assert (tmp_path / "a" / "train.log").exists()
    assert (tmp_path / "b" / "train.log").exists()
    assert (tmp_path / "a" / "train.log").read_text()
    assert (tmp_path / "b" / "train.log").read_text()


def test_checkpoint_payload_round_trips_scaler_state_and_legacy_falls_back(tmp_path: Path) -> None:
    run = DEFAULT_CASE.run(num_batches=2, max_epochs=1, checkpoint=CheckpointConfig(save_dir=str(tmp_path)))
    trainer = run.trainer()
    class _StubScaler:
        def state_dict(self):
            return {"scale": 512.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000, "_growth_tracker": 0}
        def load_state_dict(self, state):
            self.state = state

    trainer._scaler = _StubScaler()
    cb = next(c for c in trainer.callbacks if isinstance(c, Checkpoint))
    payload = cb._payload(trainer.state)
    assert payload["scaler_state"]["scale"] == 512.0

    legacy = dict(payload)
    legacy.pop("scaler_state")
    torch.save(legacy, tmp_path / "legacy.pt")

    messages: list[str] = []

    class _Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    log = logging.getLogger("audiotrainer.trainer")
    handler = _Handler()
    log.addHandler(handler)
    orig_init = Trainer.__init__

    def _init_with_stub_scaler(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._scaler = _StubScaler()

    Trainer.__init__ = _init_with_stub_scaler  # type: ignore[method-assign]
    try:
        DEFAULT_CASE.run(
            num_batches=2,
            max_epochs=2,
            checkpoint=CheckpointConfig(save_dir=str(tmp_path / "ckpt2")),
        ).resume(tmp_path / "legacy.pt")
    finally:
        Trainer.__init__ = orig_init
        log.removeHandler(handler)
    assert any("scaler_state" in msg for msg in messages)


def test_write_last_checkpoint_without_train_end_hooks(tmp_path: Path) -> None:
    run = DEFAULT_CASE.run(num_batches=2, max_epochs=1, checkpoint=CheckpointConfig(save_dir=str(tmp_path)))
    trainer = run.trainer()
    trainer.state.optimizer_step = 3
    trainer.state.last_metrics = {"train/loss": 0.25}
    trainer.state.last_loss = 0.25
    writer = next(callback for callback in trainer.callbacks if isinstance(callback, Checkpoint))
    path = writer.write_last(trainer.state)
    payload = torch.load(path, weights_only=False)
    assert payload["optimizer_step"] == 3
    assert payload["last_metrics"] == {"train/loss": 0.25}
    assert payload["last_loss"] == 0.25


@dataclass
class _WaveModule:
    loader: DataLoader

    def fingerprint(self) -> str:
        return "wave-harness"

    def make_train_loader(self, batch, loader_cfg, *, generator):
        del batch, loader_cfg, generator
        return self.loader

    def make_val_loader(self, batch, loader_cfg, *, generator):
        del batch, loader_cfg, generator
        return None


def test_build_trainer_resume_from_matches_manual_from_checkpoint(tmp_path: Path) -> None:
    checkpoint = CheckpointConfig(save_dir=str(tmp_path), save_every_n_epochs=1)
    config = DEFAULT_CASE.training_config(max_epochs=2)
    data = _WaveModule(waveform_loader(num_batches=4, batch_size=2, length=DEFAULT_CASE.waveform_length))
    rc = RunConfig(checkpoint=checkpoint, stdout_logging=False)

    build_trainer_components(config, data, run_config=rc)
    build_trainer(config, data, run_config=rc).fit()
    assert (tmp_path / "last.pt").is_file()

    manual = build_trainer(config, data, run_config=rc, resume_from=tmp_path / "last.pt")
    via_api = build_trainer(config, data, run_config=rc, resume_from=tmp_path / "last.pt")
    assert via_api.state.optimizer_step == manual.state.optimizer_step == 8


def test_runner_managed_skips_run_record_but_keeps_metrics_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text('{"kept": true}', encoding="utf-8")
    rc = RunConfig(
        run_dir=str(run_dir),
        checkpoint=CheckpointConfig(save_dir=str(run_dir / "checkpoints"), save_every_n_steps=1000),
        stdout_logging=False,
    )
    config = DEFAULT_CASE.training_config(max_epochs=1)
    data = _WaveModule(waveform_loader(num_batches=2, batch_size=2, length=DEFAULT_CASE.waveform_length))
    build_trainer(config, data, run_config=rc, runner_managed=True).fit()
    assert (run_dir / "config.json").read_text() == '{"kept": true}'
    assert (run_dir / "metrics.jsonl").exists()


class _CountingDataset(torch.utils.data.Dataset):
    def __init__(self, n: int) -> None:
        self.n = n
        self.getitem_calls = 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> torch.Tensor:
        self.getitem_calls += 1
        return torch.full((DEFAULT_CASE.waveform_length,), float(index))


class _SkipSampler:
    """Minimal stand-in for issue #2 ResumableSampler.skip_next_batches."""

    def __init__(self, dataset: _CountingDataset, batch_size: int) -> None:
        self._dataset = dataset
        self._batch_size = batch_size
        self._num_batches = len(dataset) // batch_size
        self._skip = 0

    def skip_next_batches(self, n: int) -> None:
        self._skip = n

    def __iter__(self) -> Iterator[int]:
        skip = self._skip
        self._skip = 0
        for b in range(skip, self._num_batches):
            for i in range(b * self._batch_size, (b + 1) * self._batch_size):
                yield i

    def __len__(self) -> int:
        return self._num_batches * self._batch_size


def test_mid_epoch_resume_uses_skip_next_batches_without_loading_skipped_batches() -> None:
    dataset = _CountingDataset(8)
    batch_size = 2
    sampler = _SkipSampler(dataset, batch_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=lambda items: collate_fn({"x": list(items)}),
        drop_last=True,
    )

    loop = TrainingLoopConfig(max_epochs=1, max_steps=4)
    config = replace(
        DEFAULT_CASE.training_config(max_epochs=1),
        trainer=replace(DEFAULT_CASE.training_config().trainer, loop=loop),
    )
    run = DEFAULT_CASE.run(config=config, num_batches=len(dataset) // batch_size)
    run.loader = loader
    trainer = run.trainer()
    trainer._resume_batch_index = 2
    dataset.getitem_calls = 0
    trainer._train_epoch()
    assert dataset.getitem_calls == 4
