"""Filtered ``audio`` and ``mixture`` data in run configs: identity, training and resume."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from audiossl.config import BatchConfig
from audiossl.data import write_dataset
from audiossl.config.run import CheckpointConfig, LoaderConfig, RunConfig
from audiotrainer.build import build_trainer
from audiotrainer.callbacks import Callback
from audiotrainer.data import run_positions
from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.spec import (
    RunSpecValidationError,
    _data_identity_slice,
    load_run_spec,
    load_run_spec_from_run_folder,
    run_identity,
)
from testkit import configs as c
from testkit.audio import tone_rows, write_tones

from tests.runs.ddp_harness import run_ranks

TIMEOUT = 180.0
A_KEPT = [f"a/{i:03d}" for i in range(20) if i % 4]
B_KEPT = [f"b/{i:03d}" for i in range(12) if i not in (0, 5)]


def _filter(path: Path, source: str, count: int, drop) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({"key": f"{source}/{i:03d}", "keep": int(i not in drop)}) + "\n"
            for i in range(count)
        ),
        encoding="utf-8",
    )


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """``configs/`` next to ``data/{a,b,val}`` and ``filters/``."""
    write_tones(tmp_path / "data" / "a", count=20, source="a")
    write_tones(tmp_path / "data" / "b", count=12, source="b", frames=900)
    write_tones(tmp_path / "data" / "val", count=6, source="held")
    _filter(tmp_path / "filters" / "a.jsonl", "a", 20, range(0, 20, 4))
    _filter(tmp_path / "filters" / "b.jsonl", "b", 14, (0, 5))
    return tmp_path


def _mixture(**changes) -> dict:
    return {
        "type": "mixture",
        "weight_unit": "seconds",
        "sample_rate": 16_000,
        "crop_seconds": 0.1,
        "sources": [
            {"path": "../data/a", "weight": 0.7, "filters": ["../filters/a.jsonl"]},
            {"path": "../data/b", "weight": 0.3, "filters": ["../filters/b.jsonl"]},
        ],
        "val": "../data/val",
        **changes,
    }


def _audio(**changes) -> dict:
    return {
        "type": "audio", "train": "../data/a", "val": "../data/val",
        "sample_rate": 16_000, "crop_seconds": 0.1, **changes,
    }


def _write(path: Path, data: dict, *, max_steps: int | None = 6, batch_size: int = 2,
           accum: int = 1, drop_last: bool = True, workers: int = 0, objective=None,
           evals=(), devices: int = 1,
           **loop) -> Path:
    train = c.training(objective or c.mae_objective())
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(
                train.trainer.batch, per_device_batch_size=batch_size,
                gradient_accumulation_steps=accum, drop_last=drop_last,
            ),
            loop=replace(
                train.trainer.loop, max_steps=max_steps,
                max_epochs=None if max_steps else 1, **loop,
            ),
        ),
    )
    payload = {
        "name": "mix",
        "train": experiment_payload(train),
        "data": data,
        "evals": list(evals),
        "devices": devices,
        "run": {
            "checkpoint": {"save_every_n_steps": 2},
            "loader": {"num_workers": workers, "persistent_workers": workers > 0},
            "stdout_logging": False,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _env() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1"}


def _realssl(*args: object, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)],
        cwd=cwd, env=_env(), timeout=TIMEOUT, capture_output=True, text=True, check=False,
    )


def _batches(loader) -> list[tuple[str, ...]]:
    return [batch.keys for batch in loader]


def _loaders(data, *, batch: BatchConfig | None = None, seed: int = 0, **kwargs):
    batch = batch or BatchConfig(per_device_batch_size=2, shuffle=False, drop_last=False)
    return data.make_train_loader(
        batch, LoaderConfig(num_workers=0), generator=torch.Generator().manual_seed(seed), **kwargs
    )


# -- config, identity and fingerprint -----------------------------------------


def test_runs_without_filters_keep_their_identity_and_fingerprint(root: Path) -> None:
    spec = load_run_spec(_write(root / "configs" / "run.json", _audio()))
    assert set(_data_identity_slice(spec.data)) == {
        "type", "train", "val", "sample_rate", "crop_seconds",
    }
    fields = {"sample_rate": 16_000, "crop_seconds": 0.1}
    for split in ("train", "val"):
        manifest = json.loads(
            (root / "data" / ("a" if split == "train" else "val") / "audiodata.json").read_text()
        )
        fields[split] = ["soundfile", None, manifest["content_sha256"]]
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    assert spec.data.fingerprint() == "audio:v1:" + hashlib.sha256(encoded).hexdigest()
    empty = load_run_spec(_write(root / "configs" / "run.json", _audio(filters=[])))
    assert run_identity(empty) == run_identity(spec)
    assert empty.data.fingerprint() == spec.data.fingerprint()
    assert not (root / "run" / "data").exists()
    spec.data.prepare_run(root / "run", num_positions=12)
    assert not (root / "run").exists()


@pytest.mark.parametrize("data", [_mixture(), _audio(filters=["../filters/a.jsonl"])],
                         ids=["mixture", "filtered"])
def test_a_changed_filter_file_changes_the_fingerprint_not_the_identity(root, data) -> None:
    config = _write(root / "configs" / "run.json", data)
    before = load_run_spec(config)
    fingerprint = before.data.fingerprint()
    _filter(root / "filters" / "a.jsonl", "a", 20, range(0, 20, 5))
    after = load_run_spec(config)
    assert after.data.fingerprint() != fingerprint
    assert run_identity(after) == run_identity(before)


def test_mixture_fingerprint_leaves_out_length_devices_and_paths(root: Path, monkeypatch) -> None:
    monkeypatch.chdir(root.parent)
    spec = load_run_spec(_write(root / "configs" / "run.json", _mixture()))
    fingerprint = spec.data.fingerprint()
    assert fingerprint.startswith("mixture:v1:")
    for changes in ({"max_steps": 600}, {"devices": 2}, {"batch_size": 4}):
        other = load_run_spec(_write(root / "configs" / "other.json", _mixture(), **changes))
        assert other.data.fingerprint() == fingerprint
    for changes in ({"seed": 1}, {"weight_unit": "examples"}, {"crop_seconds": 0.05}):
        other = load_run_spec(_write(root / "configs" / "other.json", _mixture(**changes)))
        assert other.data.fingerprint() != fingerprint
    data = _mixture()
    data["sources"][0]["weight"] = 0.5
    other = load_run_spec(_write(root / "configs" / "other.json", data))
    assert other.data.fingerprint() != fingerprint

    moved = root.parent / f"{root.name}-moved"
    shutil.copytree(root, moved)
    other = load_run_spec(moved / "configs" / "run.json")
    assert other.data.fingerprint() == fingerprint
    assert run_identity(other) == run_identity(spec)

    # config.json in a run folder elsewhere loads to the same data.
    run_dir = root / "elsewhere" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(spec.to_json()), encoding="utf-8")
    again = load_run_spec_from_run_folder(run_dir)
    assert again.data.fingerprint() == fingerprint
    assert again.data.resolved_sources == spec.data.resolved_sources
    saved = spec.to_json()
    saved["data"]["sources"][1]["path"] = "../data/val"
    (run_dir / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(RunSpecValidationError, match="delete data.resolved_sources"):
        load_run_spec_from_run_folder(run_dir)


def _source(**changes) -> dict:
    data = _mixture()
    data["sources"][0].update(changes)
    return data


@pytest.mark.parametrize(
    "data, message",
    [
        (
            {k: v for k, v in _mixture().items() if k != "weight_unit"},
            "data.weight_unit=None, expected one of examples, seconds",
        ),
        (_mixture(weight_unit="hours"), "data.weight_unit='hours', expected one of examples"),
        (_mixture(sources=[]), r"data.sources=\[\]"),
        (_source(weight=0), r"data.sources\[0\].weight=0.0, expected a positive number"),
        (_source(path="../data/none"), r"data.sources\[0\].path='../data/none'.*audiodata.json"),
        (_source(filters=["../filters/none.jsonl"]), r"data.sources\[0\].filters.*does not exist"),
        (_source(filters=[""]), r"data.sources\[0\].filters\[0\]='', expected the path of a filter"),
        (_source(wieght=1), r"data.sources\[0\].wieght"),
        (_mixture(val="../data/none"), "data.val='../data/none'"),
        (_mixture(sample_rate=8_000), "data.sample_rate=8000, expected"),
        (_audio(filters=["../filters/a.csv"]), "data.filters.*expected one of .parquet, .jsonl"),
    ],
)
def test_bad_data_config_is_refused_before_training(root: Path, data: dict, message: str) -> None:
    with pytest.raises(RunSpecValidationError, match=message):
        load_run_spec(_write(root / "configs" / "run.json", data))


@pytest.mark.parametrize("data", [_audio(), _mixture()])
def test_sft_rejects_swapped_validation_labels(root: Path, data: dict) -> None:
    rows = ({**row, "label": 1 - row["label"]} for row in tone_rows(4, source="swapped"))
    write_dataset(rows, root / "data" / "swapped", label_names=["high", "low"])
    config = _write(
        root / "configs" / "run.json", {**data, "val": "../data/swapped"},
        objective=c.sft_objective(num_classes=2),
    )

    with pytest.raises(RunSpecValidationError) as error:
        load_run_spec(config)
    for part in ("data/a", "data/swapped", "index 0", "'low'", "'high'", "Rewrite"):
        assert part in str(error.value)


@pytest.mark.parametrize("data", [_audio(), _mixture()])
@pytest.mark.parametrize("names", [["low"], ["low", "high", "other"], [], None])
def test_config_accepts_compatible_validation_labels(root: Path, data: dict, names) -> None:
    rows = list(tone_rows(4, source="compatible"))
    if names == ["low"]:
        rows = [row for row in rows if row["label"] == 0]
    if names is None:
        for row in rows:
            del row["label"]
    write_dataset(rows, root / "data" / "compatible", label_names=names or ())
    load_run_spec(_write(
        root / "configs" / "run.json", {**data, "val": "../data/compatible"},
        objective=c.sft_objective(num_classes=2),
    ))


def test_check_rejects_swapped_eval_labels_without_smoke(root: Path) -> None:
    rows = ({**row, "label": 1 - row["label"]} for row in tone_rows(4, source="swapped"))
    write_dataset(rows, root / "data" / "swapped", label_names=["high", "low"])
    evals = [{"type": "linear_probe", "data": _mixture(val="../data/swapped")}]
    config = _write(root / "configs" / "run.json", _audio(), evals=evals)
    result = _realssl("check", config, "--cpu", "--smoke", "none", cwd=root)
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    for part in ("evals[0].data", "data/a", "data/swapped", "index 0", "'low'", "'high'"):
        assert part in output


@pytest.mark.parametrize("data", [_audio(), _mixture()])
def test_ssl_check_allows_independent_label_names(root: Path, data: dict) -> None:
    write_dataset(tone_rows(4, source="unrelated"), root / "data" / "unrelated",
                  label_names=["rain", "dog"])
    if data["type"] == "audio":
        data = {**data, "val": "../data/unrelated"}
    else:
        data = {**data, "sources": [
            data["sources"][0], {"path": "../data/unrelated", "weight": 0.3},
        ]}
    config = _write(root / "configs" / "run.json", data)
    load_run_spec(config)
    result = _realssl("check", config, "--cpu", "--smoke", "none", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("evaluation", [
    {"type": "linear_probe"},
    {"type": "sft", "trainer": {
        "optimizer": {"type": "adamw", "lr": 0.001},
        "scheduler": {"type": "constant"},
        "batch": {"per_device_batch_size": 2},
        "loop": {"max_steps": 1},
    }},
])
def test_check_rejects_conflicting_labels_in_inherited_eval_data(root: Path, evaluation) -> None:
    write_dataset(tone_rows(4, source="unrelated"), root / "data" / "unrelated",
                  label_names=["rain", "dog"])
    config = _write(root / "configs" / "run.json", _audio(val="../data/unrelated"),
                    evals=[evaluation])
    result = _realssl("check", config, "--cpu", "--smoke", "none", cwd=root)
    assert result.returncode == 2, result.stdout + result.stderr
    for part in ("evals[0]", "data/a", "data/unrelated", "index 0", "'low'", "'rain'"):
        assert part in result.stdout + result.stderr


def test_a_mixture_needs_max_steps(root: Path) -> None:
    config = _write(root / "configs" / "run.json", _mixture(), max_steps=None)
    with pytest.raises(RunSpecValidationError, match="max_steps=None, but data.type='mixture'"):
        load_run_spec(config)


def test_sft_needs_the_same_classes_in_every_source(root: Path) -> None:
    sft = c.sft_objective(num_classes=2)
    load_run_spec(_write(root / "configs" / "run.json", _mixture(), objective=sft))
    manifest = root / "data" / "b" / "audiodata.json"
    payload = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**payload, "label_names": ["rain", "dog"]}))
    with pytest.raises(RunSpecValidationError, match="different label_names"):
        load_run_spec(_write(root / "configs" / "run.json", _mixture(), objective=sft))
    spec = load_run_spec(_write(root / "configs" / "run.json", _mixture()))
    assert all(batch.labels is None for batch in _loaders(spec.data))


def test_sources_must_not_share_keys(root: Path) -> None:
    shutil.copytree(root / "data" / "a", root / "data" / "copy")
    data = _mixture(sources=[{"path": "../data/a", "weight": 1}, {"path": "../data/copy", "weight": 1}])
    spec = load_run_spec(_write(root / "configs" / "run.json", data))
    with pytest.raises(ValueError, match=r"copy: 20 key\(s\) are also in .*a, .*'a/000', 'a/001'"):
        spec.data.prepare_run(root / "run", num_positions=12)


# -- loaders without the hook ------------------------------------------------


def test_without_the_hook_a_loader_makes_one_pass_over_the_kept_rows(root: Path) -> None:
    mixture = load_run_spec(_write(root / "configs" / "run.json", _mixture())).data
    seen = [key for keys in _batches(_loaders(mixture)) for key in keys]
    assert seen == A_KEPT + B_KEPT
    batch = next(iter(_loaders(mixture)))
    assert batch.labels.tolist() == [1, 0]  # a/001 and a/002
    drop_last = BatchConfig(per_device_batch_size=2, shuffle=False, drop_last=True)
    assert [key for keys in _batches(_loaders(mixture, batch=drop_last)) for key in keys] == seen[:-1]

    audio = load_run_spec(
        _write(root / "configs" / "run.json", _audio(filters=["../filters/a.jsonl"]))
    ).data
    loader = _loaders(audio, batch=BatchConfig(per_device_batch_size=2, drop_last=False))
    seen = [key for keys in _batches(loader) for key in keys]
    assert sorted(seen) == A_KEPT and seen != A_KEPT


def test_a_filter_does_not_move_a_rows_crop(root: Path) -> None:
    def waves(data):
        spec = load_run_spec(_write(root / "configs" / "run.json", data))
        return {
            key: wave[mask.bool()].clone()
            for batch in _loaders(spec.data)
            for key, wave, mask in zip(batch.keys, batch.x, batch.mask)
        }

    whole = waves(_audio(crop_seconds=0.05))
    kept = waves(_audio(crop_seconds=0.05, filters=["../filters/a.jsonl"]))
    assert set(kept) == set(A_KEPT)
    for key, wave in kept.items():
        assert torch.equal(wave, whole[key]), key


# -- the summary and the index -----------------------------------------------


def test_prepare_run_writes_the_index_and_summary(root: Path) -> None:
    spec = load_run_spec(_write(root / "configs" / "run.json", _mixture(), max_steps=50, accum=2))
    positions = run_positions(spec.train, spec.devices)
    assert positions == 200
    run_dir = root / "run"
    spec.data.prepare_run(run_dir, num_positions=positions)
    index = np.load(run_dir / "data" / "index.npy")
    assert len(index) == 200 and index.dtype.itemsize == 12
    summary = json.loads((run_dir / "data" / "summary.json").read_text())
    assert summary["data_fingerprint"] == spec.data.fingerprint()
    assert (summary["positions"], summary["weight_unit"], summary["labels"]) == (200, "seconds", True)
    a, b = summary["sources"]
    assert (a["kept"], a["filtered"], b["kept"], b["filtered"]) == (15, 5, 10, 2)
    assert b["filters"][0]["extra_keys"] == 2 and a["filters"][0]["extra_keys"] == 0
    # Clips of a are longer than the crop, clips of b are not.
    assert a["share_seconds"] == pytest.approx(0.7, abs=0.02)
    assert a["share_examples"] < 0.6
    assert a["share_seconds"] + b["share_seconds"] == pytest.approx(1)
    assert a["positions"] == (index["source"] == 0).sum()
    assert a["passes"] == a["positions"] / 15
    assert b["seconds"] == pytest.approx(b["positions"] * 900 / 16_000)

    examples = load_run_spec(
        _write(root / "configs" / "run.json", _mixture(weight_unit="examples"), max_steps=50)
    )
    summary = examples.data.summary(1000)
    assert summary["sources"][0]["share_examples"] == 0.7


def test_data_mix_prints_the_summary_without_training(root: Path) -> None:
    _write(root / "configs" / "run.json", _mixture(), max_steps=50)
    result = _realssl("data", "mix", "configs/run.json", "--json", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    spec = load_run_spec(root / "configs" / "run.json")
    spec.data.prepare_run(root / "run", num_positions=100)
    assert json.loads(result.stdout) == json.loads((root / "run" / "data" / "summary.json").read_text())

    result = _realssl("data", "mix", "configs/run.json", cwd=root)
    assert result.returncode == 0 and "15 kept, 5 filtered, weight 0.7" in result.stdout
    assert "100 planned positions" in result.stdout
    assert json.loads((root / "run" / "data" / "summary.json").read_text())["counts"] == "planned"
    (root / "filters" / "a.jsonl").write_text('{"key": "a/000", "keep": 1}\n')
    result = _realssl("data", "mix", "configs/run.json", cwd=root)
    assert result.returncode == 2
    assert "19 key(s) of" in result.stderr and "first keys: 'a/001'" in result.stderr


# -- training -----------------------------------------------------------------


class _Keys(Callback):
    phase = "observe"
    name = "Keys"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, ...]] = []

    def on_train_batch_start(self, state, batch=None, **kwargs) -> None:
        self.seen.append(batch.keys)


def _train(config: Path, run_dir: Path, *, prepare: bool = True, resume: bool = False,
           nan_at=()):
    """Train in this process as the runner does, recording each batch's keys."""
    spec = load_run_spec(config)
    positions = run_positions(spec.train, spec.devices)
    if prepare:
        spec.data.prepare_training_run(run_dir, spec.train, spec.devices, resume=resume)
    else:
        spec.data.use_run(run_dir, num_positions=positions)
    keys = _Keys()
    trainer = build_trainer(
        spec.train,
        spec.data,
        run_config=RunConfig(
            checkpoint=CheckpointConfig(save_dir=str(run_dir / "checkpoints")),
            loader=spec.run_config(str(run_dir)).loader,
            stdout_logging=False,
        ),
        callbacks=[keys],
        resume_from=run_dir / "checkpoints" / "last.pt" if resume else None,
    )
    calls = {"n": 0}
    forward = trainer.objective.forward

    def maybe_nan(batch):
        calls["n"] += 1
        out = forward(batch)
        if calls["n"] in nan_at:
            out.loss = out.loss * float("nan")
        return out

    trainer.objective.forward = maybe_nan
    trainer.fit()
    return trainer, keys.seen


def _schedule_keys(run_dir: Path, start: int, stop: int) -> list[str]:
    index = np.load(run_dir / "data" / "index.npy")
    keys = [[f"a/{i:03d}" for i in range(20)], [f"b/{i:03d}" for i in range(12)]]
    return [keys[source][row] for source, row in index[start:stop].tolist()]


@pytest.mark.parametrize("accum, workers", [(1, 0), (2, 0), (1, 2)])
def test_skipped_steps_go_on_to_later_positions(root: Path, accum: int, workers: int) -> None:
    """The index runs out before max_steps and the next epoch must not restart it."""
    nan_at = (2, 5)
    config = _write(
        root / "configs" / "run.json", _mixture(), max_steps=4, accum=accum, workers=workers,
        nonfinite_policy="skip",
    )
    run_dir = root / "run"
    trainer, seen = _train(config, run_dir, nan_at=nan_at)
    assert trainer.state.optimizer_step == 4
    assert trainer.state.skipped_optimizer_steps == 2
    consumed = trainer.state.global_step
    assert consumed > 4 * accum  # past the end of the index
    expected = _keys_from(root, 0, consumed * 2, accum=accum)
    batches = [tuple(expected[i : i + 2]) for i in range(0, len(expected), 2)]
    # With accumulation, the second failure also drops the rest of its window.
    assert seen == [batch for i, batch in enumerate(batches) if accum == 1 or i != 5]


def test_resume_after_the_index_ran_out(root: Path) -> None:
    """Stop past the end of the index, then resume with a larger max_steps."""
    config = _write(root / "configs" / "run.json", _mixture(), max_steps=3, nonfinite_policy="skip")
    first, _ = _train(config, root / "run", nan_at=(1, 2))
    assert first.state.global_step == 5
    config = _write(root / "configs" / "run.json", _mixture(), max_steps=7, nonfinite_policy="skip")
    second, seen = _train(config, root / "run", resume=True)
    assert second.state.optimizer_step == 7 and second.state.global_step == 9
    got = [key for batch in seen for key in batch]
    assert got == _schedule_keys(root / "run", 5 * 2, 7 * 2) + _keys_from(root, 14, 18)


def _keys_from(root: Path, start: int, stop: int, *, accum: int = 1) -> list[str]:
    """Keys of a schedule indexed far enough in one go."""
    spec = load_run_spec(
        _write(root / "configs" / "long.json", _mixture(), max_steps=40, accum=accum)
    )
    spec.data.prepare_run(root / "longer", num_positions=run_positions(spec.train, 1))
    return _schedule_keys(root / "longer", start, stop)


def test_resume_is_refused_when_a_filter_changed(root: Path) -> None:
    config = _write(root / "configs" / "run.json", _mixture(), max_steps=2)
    _train(config, root / "run")
    index = (root / "run" / "data" / "index.npy").read_bytes()
    summary = (root / "run" / "data" / "summary.json").read_bytes()
    _filter(root / "filters" / "a.jsonl", "a", 20, (1, 2))
    with pytest.raises(ValueError, match="cannot be resumed on other data"):
        _train(config, root / "run", resume=True)
    assert (root / "run" / "data" / "index.npy").read_bytes() == index
    assert (root / "run" / "data" / "summary.json").read_bytes() == summary


def _rank_train(rank: int, world_size: int, config: str, run_dir: str, resume: bool):
    del rank, world_size
    trainer, seen = _train(Path(config), Path(run_dir), prepare=False, resume=resume)
    return {"keys": seen, "step": trainer.state.global_step}


def test_two_ranks_read_disjoint_positions_in_step(root: Path) -> None:
    short = _write(root / "configs" / "short.json", _mixture(), max_steps=3, devices=2)
    long = _write(root / "configs" / "long.json", _mixture(), max_steps=8, devices=2)
    run_dir = root / "run"

    def prepare(config: Path) -> None:
        spec = load_run_spec(config)
        spec.data.prepare_run(run_dir, num_positions=run_positions(spec.train, 2))

    prepare(short)
    first = run_ranks(_rank_train, args=(str(short), str(run_dir), False),
                      out_dir=root / "first", timeout=120)
    prepare(long)
    second = run_ranks(_rank_train, args=(str(long), str(run_dir), True),
                       out_dir=root / "second", timeout=120)
    expected = _schedule_keys(run_dir, 0, 8 * 2 * 2)
    for rank in range(2):
        batches = first[rank]["keys"] + second[rank]["keys"]
        mine = expected[rank::2]
        assert [key for batch in batches for key in batch] == mine
        assert [len(first[rank]["keys"]), len(second[rank]["keys"])] == [3, 5]


def _state(run_dir: Path) -> dict[str, torch.Tensor]:
    path = run_dir / "checkpoints" / "last.pt"
    return torch.load(path, map_location="cpu", weights_only=False)["model_state"]


def _wait_for(marker: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not marker.is_file():
        assert process.poll() is None, f"worker exited {process.returncode} before the marker"
        assert time.monotonic() < deadline, "timed out waiting for the worker"
        time.sleep(0.02)


@pytest.mark.parametrize("data", [_mixture(), _audio(filters=["../filters/a.jsonl"])],
                         ids=["mixture", "filtered"])
def test_interrupted_and_resumed_equals_uninterrupted(root: Path, data: dict) -> None:
    """For a mixture the resumed run also has a larger max_steps than the stopped one."""
    mixture = data["type"] == "mixture"
    full = _write(root / "configs" / "full.json", data, max_steps=13, workers=2)
    # The filtered run shuffles whole epochs: 7 batches each.
    first = _write(root / "configs" / "first.json", data, max_steps=9 if mixture else 13, workers=2)

    def command(module: str, config: Path, run_dir: Path) -> list[str]:
        return [sys.executable, "-m", module, str(config), str(run_dir), "--device", "cpu"]

    straight, resumed = root / "straight", root / "resumed"
    worker = "audiotrainer.runs.worker"
    subprocess.run(command(worker, full, straight), env=_env(), timeout=TIMEOUT, check=True)

    marker, release = root / "marker", root / "release"
    resumed.mkdir()
    env = {**_env(), "RENDEZVOUS_MARKER": str(marker), "RENDEZVOUS_RELEASE": str(release),
           "RENDEZVOUS_STEP": "5"}
    process = subprocess.Popen(command("tests.runs.signal_worker", first, resumed), env=env)
    try:
        _wait_for(marker, process)
        process.send_signal(signal.SIGTERM)
        release.write_text("go", encoding="utf-8")
        assert process.wait(timeout=TIMEOUT) == 4
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert json.loads((resumed / "status.json").read_text())["optimizer_step"] == 5
    if mixture:
        # max_steps is part of the run identity; without config.json the runner takes the new one.
        (resumed / "config.json").unlink()

    subprocess.run(command(worker, full, resumed), env=_env(), timeout=TIMEOUT, check=True)
    left, right = _state(straight), _state(resumed)
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key
    if mixture:
        for name in ("index.npy", "summary.json"):
            assert (straight / "data" / name).read_bytes() == (resumed / "data" / name).read_bytes()


def test_two_cpu_ranks_train_a_mixture_and_check_smokes_it(root: Path) -> None:
    probe = {"type": "linear_probe", "name": "probe", "batch_size": 4}
    # Its own mixture, with paths read from the eval's folder.
    own = {"type": "linear_probe", "name": "own", "batch_size": 4, "data": _mixture()}
    _write(root / "configs" / "run.json", _mixture(), max_steps=4, devices=2, evals=[probe, own])
    result = _realssl("check", "configs/run.json", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    result = _realssl("run", "configs/run.json", "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    run_dir = root / "runs" / "mix"
    report = json.loads((run_dir / "result.json").read_text())
    assert report["state"] == "completed" and report["optimizer_steps"] == 4
    assert {name: result["state"] for name, result in report["evals"].items()} == {
        "probe": "completed", "own": "completed",
    }
    assert json.loads((run_dir / "data" / "summary.json").read_text())["positions"] == 16


def test_a_filter_error_fails_the_run_before_any_rank_starts(root: Path) -> None:
    _write(root / "configs" / "run.json", _mixture(), devices=2)
    (root / "filters" / "a.jsonl").write_text('{"key": "a/000", "keep": 1}\n')
    result = _realssl("run", "configs/run.json", "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 1, result.stdout + result.stderr
    error = json.loads((root / "runs" / "mix" / "result.json").read_text())["error"]
    assert "a.jsonl: 19 key(s) of" in error["message"] and "'a/001'" in error["message"]
    assert not (root / "runs" / "mix" / "data" / "index.npy").exists()


@pytest.mark.parametrize("change", ["filter", "index"])
def test_use_run_refuses_an_index_of_another_recipe(root: Path, change: str) -> None:
    config = _write(root / "configs" / "run.json", _mixture(weight_unit="examples"))
    run_dir = root / "run"
    load_run_spec(config).data.prepare_run(run_dir, num_positions=12)
    if change == "filter":
        _filter(root / "filters" / "a.jsonl", "a", 20, (1, 2))
    else:
        # Simulate a crash after writing a new index but before replacing the summary.
        other = load_run_spec(_write(root / "configs" / "other.json", _mixture(seed=1))).data
        other.prepare_run(root / "other", num_positions=12)
        shutil.copyfile(root / "other/data/index.npy", run_dir / "data/index.npy")

    with pytest.raises(ValueError, match=r"index.npy: data_fingerprint=.*expected"):
        load_run_spec(config).data.use_run(run_dir, num_positions=12)


def test_mixture_fingerprint_covers_source_label_names(root: Path) -> None:
    mixture = load_run_spec(_write(root / "configs" / "mix.json", _mixture())).data
    audio = load_run_spec(_write(root / "configs" / "audio.json", _audio(train="../data/b"))).data
    mix_before, audio_before = mixture.fingerprint(), audio.fingerprint()

    manifest = root / "data" / "b" / "audiodata.json"
    payload = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**payload, "label_names": ["rain", "dog"]}))

    assert audio.fingerprint() == audio_before
    assert mixture.fingerprint() != mix_before


def test_sft_eval_infers_the_shared_mixture_classes(root: Path) -> None:
    evaluation = {
        "type": "sft", "name": "tune", "data": _mixture(),
        "trainer": {
            "optimizer": {"type": "adamw", "lr": 0.001},
            "scheduler": {"type": "constant"},
            "batch": {"per_device_batch_size": 4},
            "loop": {"max_steps": 1},
        },
    }
    _write(root / "configs" / "run.json", _audio(), evals=[evaluation])
    result = _realssl("check", "configs/run.json", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr



@pytest.mark.parametrize(
    "max_steps, accum, drop_last, positions",
    [(8, 1, False, 30), (5, 2, True, 32), (None, 1, False, 15)],
)
def test_filtered_audio_plan_matches_the_batches_read(
    root: Path, max_steps: int | None, accum: int, drop_last: bool, positions: int,
) -> None:
    frames = [960 + 32 * i for i in range(20)]
    rows = [
        {**next(tone_rows(1, frames=n)), "key": f"a/{i:03d}", "label": i % 2}
        for i, n in enumerate(frames)
    ]
    write_dataset(rows, root / "data" / "varied", label_names=["low", "high"])
    config = _write(
        root / "configs" / "run.json",
        _audio(train="../data/varied", filters=["../filters/a.jsonl"]),
        max_steps=max_steps, batch_size=4, accum=accum, drop_last=drop_last,
    )
    _, batches = _train(config, root / "run")
    seen = [key for batch in batches for key in batch]
    assert len(seen) == positions
    summary = json.loads((root / "run/data/summary.json").read_text())
    assert summary["positions"] == positions
    source = summary["sources"][0]
    assert source["positions"] == positions
    assert source["seconds"] == pytest.approx(sum(frames[int(key[2:])] for key in seen) / 16_000)
    assert source["passes"] == positions / len(A_KEPT)
    result = _realssl("data", "mix", config, "--json", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == summary


def test_filtered_run_with_fewer_rows_than_one_batch_fails(root: Path) -> None:
    _filter(root / "filters/a.jsonl", "a", 20, range(1, 20))
    config = _write(
        root / "configs/run.json", _audio(filters=["../filters/a.jsonl"]),
        max_steps=3, batch_size=2, drop_last=True,
    )
    result = _realssl("run", config, "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads((root / "runs/mix/result.json").read_text())
    assert report["state"] == "failed"
    assert "train_loader has zero batches" in report["error"]["message"]
