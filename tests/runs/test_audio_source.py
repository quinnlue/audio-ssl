"""The ``audio`` data source in run configs: paths, identity, training and resume."""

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

import pytest
import torch

from audiossl.config.run import LoaderConfig
from audiossl.data import write_dataset
from audiotrainer.fingerprint import experiment_payload
from audiotrainer.runs.execute import Action, plan_run
from audiotrainer.runs.spec import (
    RunSpecValidationError,
    load_run_spec,
    load_run_spec_from_run_folder,
    run_identity,
)
from testkit import configs as c
from testkit.audio import tone_rows, write_tones

TIMEOUT = 180.0


def _train(objective, *, max_steps: int = 6, model=None, batch_size: int = 4) -> dict:
    train = c.training(objective, model)
    train = replace(
        train,
        trainer=replace(
            train.trainer,
            augmentor=None,
            batch=replace(train.trainer.batch, per_device_batch_size=batch_size),
            loop=replace(train.trainer.loop, max_steps=max_steps, max_epochs=None),
        ),
    )
    return experiment_payload(train)


def _write(path: Path, *, objective=None, data: dict | None = None, evals=(), workers: int = 0,
           name: str = "audio-run", **train) -> Path:
    payload = {
        "name": name,
        "train": _train(objective or c.mae_objective(), **train),
        "data": {
            "type": "audio",
            "train": "../data/train",
            "val": "../data/val",
            "sample_rate": 16_000,
            "crop_seconds": 0.05,
            **(data or {}),
        },
        "evals": list(evals),
        "run": {
            "checkpoint": {"save_every_n_steps": 2},
            "loader": {"num_workers": workers, "persistent_workers": workers > 0},
            "stdout_logging": False,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """A project folder: ``configs/`` next to ``data/{train,val}``."""
    write_tones(tmp_path / "data" / "train", count=20)
    write_tones(tmp_path / "data" / "val", count=6, source="held")
    return tmp_path


def _env() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "1"}


def _realssl(*args: object, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.cli", *map(str, args)],
        cwd=cwd, env=_env(), timeout=TIMEOUT, capture_output=True, text=True, check=False,
    )


def _state(run_dir: Path) -> dict[str, torch.Tensor]:
    path = run_dir / "checkpoints" / "last.pt"
    return torch.load(path, map_location="cpu", weights_only=False)["model_state"]


def test_paths_follow_the_config_and_identity_keeps_them_as_written(root: Path, monkeypatch) -> None:
    monkeypatch.chdir(root.parent)
    spec = load_run_spec(_write(root / "configs" / "run.json"))
    assert spec.data.train == "../data/train"
    assert spec.data.resolved_train == str(root / "configs" / "../data/train")

    moved = root.parent / f"{root.name}-moved"
    shutil.copytree(root, moved)
    other = load_run_spec(moved / "configs" / "run.json")
    assert run_identity(other) == run_identity(spec)
    assert other.data.fingerprint() == spec.data.fingerprint()

    # config.json in a run folder, somewhere else entirely, loads to the same data.
    run_dir = root / "elsewhere" / "deep" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(spec.to_json()), encoding="utf-8")
    again = load_run_spec_from_run_folder(run_dir)
    assert again.data.resolved_train == spec.data.resolved_train
    assert run_identity(again) == run_identity(spec)

    saved = spec.to_json()
    saved["data"]["train"] = "../data/other"
    (run_dir / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(RunSpecValidationError, match="delete data.resolved_train"):
        load_run_spec_from_run_folder(run_dir)


def test_scoring_a_run_after_its_data_moved(root: Path) -> None:
    """The steps in docs/guide/data.md, under "When data moves", as written."""
    config = _write(root / "configs" / "run.json", max_steps=2)
    run_dir = root / "runs" / "audio-run"
    subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.worker", str(config), str(run_dir),
         "--device", "cpu"],
        env=_env(), timeout=TIMEOUT, check=True,
    )
    # Neither new path ends in the path as written.
    moved = root / "disk2"
    moved.mkdir()
    (root / "data" / "train").rename(moved / "tr")
    (root / "data" / "val").rename(moved / "va")

    def score(name: str, **probe: object) -> tuple[int, dict]:
        path = root / f"{name}.json"
        path.write_text(
            json.dumps({"type": "linear_probe", "name": name, "batch_size": 4, **probe}),
            encoding="utf-8",
        )
        done = _realssl("eval", run_dir, "--eval", path, "--cpu", cwd=root)
        record = run_dir / "evals" / f"{name}.json"
        return done.returncode, json.loads(record.read_text(encoding="utf-8"))

    # An eval that names its own data does not need the run's.
    code, record = score(
        "own",
        data={"type": "audio", "train": "disk2/va", "val": "disk2/va",
              "sample_rate": 16_000, "crop_seconds": 0.05},
    )
    assert code == 0, record

    # One that uses the run's data says what is wrong and how to fix it.
    code, record = score("probe")
    assert code == 3
    message = record["error"]["message"]
    assert "data.train='../data/train'" in message, message
    assert "set data.train to the new folder and delete data.resolved_train" in message

    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    # Changing only the written path must not fall back to the old resolved one.
    stale = json.loads(json.dumps(saved))
    stale["data"]["train"] = str(moved / "tr")
    (run_dir / "config.json").write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(RunSpecValidationError, match="delete data.resolved_train"):
        load_run_spec_from_run_folder(run_dir)

    for split, folder in (("train", "tr"), ("val", "va")):
        saved["data"][split] = str(moved / folder)
        del saved["data"][f"resolved_{split}"]
    (run_dir / "config.json").write_text(json.dumps(saved), encoding="utf-8")
    code, record = score("probe")
    assert code == 0, record
    assert 0.0 <= record["metrics"]["accuracy"] <= 1.0

    # Audio fingerprints omit label names. An old run must check them before reuse.
    manifest = moved / "va" / "audiodata.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["label_names"].reverse()
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    code, record = score("probe")
    assert code == 3, record
    assert "label_names differ at index 0" in record["error"]["message"]


def test_run_folder_loads_without_its_splits_but_a_config_does_not(root: Path) -> None:
    own = {"type": "linear_probe", "data": {"type": "audio", "train": "../data/val",
                                            "val": "../data/val", "sample_rate": 16_000,
                                            "crop_seconds": 0.05}}
    config = _write(root / "configs" / "run.json", evals=[own])
    run_dir = root / "runs" / "audio-run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(load_run_spec(config).to_json()), encoding="utf-8"
    )
    shutil.rmtree(root / "data")

    spec = load_run_spec_from_run_folder(run_dir)
    with pytest.raises(RunSpecValidationError, match="audiodata.json"):
        load_run_spec(config)
    for make, split in ((spec.data.make_train_loader, "train"), (spec.data.make_val_loader, "val")):
        with pytest.raises(ValueError, match=rf"data.{split}='../data/{split}'.*audiodata.json"):
            make(spec.train.trainer.batch, LoaderConfig(num_workers=0), generator=torch.Generator())


def test_home_paths_are_expanded_where_they_are_used(root: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(root))
    spec = load_run_spec(
        _write(root / "configs" / "run.json", data={"train": "~/data/train", "val": None})
    )
    assert spec.to_json()["data"]["resolved_train"] is None
    assert spec.data.fingerprint().startswith("audio:v1:")


def test_fingerprint_reads_manifests_not_audio(root: Path) -> None:
    config = _write(root / "configs" / "run.json")
    before = load_run_spec(config).data.fingerprint()
    for shard in (root / "data" / "train").glob("*.arrow"):
        shard.unlink()
    assert load_run_spec(config).data.fingerprint() == before

    shutil.rmtree(root / "data" / "train")
    write_tones(root / "data" / "train", count=20, source="renamed")
    assert load_run_spec(config).data.fingerprint() != before
    assert load_run_spec(_write(config, data={"crop_seconds": 0.04})).data.fingerprint() != before


@pytest.mark.parametrize(
    "data, train, message",
    [
        ({"sample_rate": 8_000}, {}, "data.sample_rate=8000, expected train.model.processor.sr=16000"),
        ({"train": "../data/none"}, {}, "data.train='../data/none'.*audiodata.json"),
        ({"train": ""}, {}, "data.train=''"),
        ({"crop_seconds": 0}, {}, "data.crop_seconds"),
        (
            {"crop_seconds": 1.0},
            {"model": c.model(processor=c.kaldi_fbank()), "objective": c.sft_objective(num_classes=2)},
            "data.crop_seconds=1.0 yields 98 Kaldi frames",
        ),
        (
            {"sample_rate": 8_000},
            {"model": c.wav2vec2_model(), "objective": c.hubert_objective()},
            "data.sample_rate=8000, expected train.model.processor.sr=16000",
        ),
        (
            {},
            {"model": c.wav2vec2_model(), "objective": c.hubert_objective(
                teacher=replace(c.hubert_objective().teacher, target_sample_rate=8_000)
            )},
            "data.sample_rate=16000, expected train.objective.teacher.target_sample_rate=8000",
        ),
    ],
)
def test_bad_data_config_is_refused_before_training(
    root: Path, data: dict, train: dict, message: str
) -> None:
    with pytest.raises(RunSpecValidationError, match=message):
        load_run_spec(_write(root / "configs" / "run.json", data=data, **train))


@pytest.mark.parametrize(
    "objective", [c.mae_objective(), c.sft_objective(num_classes=2)], ids=["mae", "sft"]
)
def test_realssl_run_trains_and_probes(root: Path, objective) -> None:
    probe = {"type": "linear_probe", "name": "probe", "batch_size": 4}
    own = {
        "type": "linear_probe",
        "name": "own",
        "data": {"type": "audio", "train": "../data/val", "val": "../data/val",
                 "sample_rate": 16_000, "crop_seconds": 0.05},
    }
    config = _write(root / "configs" / "run.json", objective=objective, evals=[probe, own], workers=2)
    result = _realssl("run", "configs/run.json", "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    run_dir = root / "runs" / "audio-run"
    report = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert report["state"] == "completed"
    assert report["data_fingerprint"] == load_run_spec(config).data.fingerprint()
    for name in ("probe", "own"):
        assert report["evals"][name]["state"] == "completed", report["evals"]
        assert 0.0 <= report["evals"][name]["metrics"]["accuracy"] <= 1.0

    assert plan_run(load_run_spec(config), run_dir) == Action.SKIP  # The results are up to date.

    # ``realssl eval`` reads the eval file's data paths from the eval file's folder.
    later = root / "evals" / "later.json"
    later.parent.mkdir()
    later.write_text(json.dumps({**own, "name": "later"}), encoding="utf-8")
    result = _realssl("eval", run_dir, "--eval", "evals/later.json", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr


def test_evals_run_again_when_their_data_was_rewritten(root: Path) -> None:
    """Same paths, same config, other labels: the stored results are stale."""
    data = {"type": "audio", "train": "../data/train", "val": "../data/val",
            "sample_rate": 16_000, "crop_seconds": 0.05}
    fit = _train(c.mae_objective(), max_steps=3)["trainer"]
    files = []
    for entry in (
        {"type": "linear_probe", "name": "probe_named", "data": data},
        {"type": "linear_probe", "name": "probe_run"},
        {"type": "sft", "name": "sft_named", "data": data, "trainer": fit},
        {"type": "sft", "name": "sft_run", "trainer": fit},
    ):
        path = root / "evals" / f"{entry['name']}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(entry), encoding="utf-8")
        files += ["--eval", path]
    _write(root / "configs" / "run.json", max_steps=1)
    result = _realssl("run", "configs/run.json", "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr
    run_dir = root / "runs" / "audio-run"

    def score() -> dict[str, dict]:
        done = _realssl("eval", run_dir, *files, "--cpu", cwd=root)
        assert done.returncode == 0, done.stdout + done.stderr
        records = [json.loads(path.read_text()) for path in (run_dir / "evals").glob("*.json")]
        return {record["name"]: record for record in records}

    first = score()
    assert len(first) == 4
    assert first["probe_named"]["metrics"]["accuracy"] == 1.0
    assert score() == first  # Nothing changed, so nothing ran.

    shutil.rmtree(root / "data" / "val")
    flipped = ({**row, "label": 1 - row["label"]} for row in tone_rows(6, source="held"))
    write_dataset(flipped, root / "data" / "val", label_names=["low", "high"])
    second = score()
    for name, record in first.items():
        assert second[name]["fingerprint"] != record["fingerprint"], name
        # The same model, scored on the opposite labels.
        accuracy = record["metrics"]["accuracy"]
        assert second[name]["metrics"]["accuracy"] == pytest.approx(1 - accuracy), name


def test_resume_in_the_middle_of_an_epoch_matches_uninterrupted(root: Path) -> None:
    """Five batches an epoch: stop inside the second one, with persistent workers."""
    config = _write(root / "configs" / "run.json", max_steps=13, workers=2)

    def command(module: str, run_dir: Path) -> list[str]:
        return [sys.executable, "-m", module, str(config), str(run_dir), "--device", "cpu"]

    straight, resumed = root / "straight", root / "resumed"
    subprocess.run(
        command("audiotrainer.runs.worker", straight), env=_env(), timeout=TIMEOUT, check=True
    )

    marker, release = root / "marker", root / "release"
    resumed.mkdir()
    env = {**_env(), "RENDEZVOUS_MARKER": str(marker), "RENDEZVOUS_RELEASE": str(release),
           "RENDEZVOUS_STEP": "7"}
    process = subprocess.Popen(command("tests.runs.signal_worker", resumed), env=env)
    try:
        _wait_for(marker, process)
        process.send_signal(signal.SIGTERM)
        release.write_text("go", encoding="utf-8")
        assert process.wait(timeout=TIMEOUT) == 4
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    status = json.loads((resumed / "status.json").read_text(encoding="utf-8"))
    assert status["optimizer_step"] == 7

    subprocess.run(
        command("audiotrainer.runs.worker", resumed), env=_env(), timeout=TIMEOUT, check=True
    )
    left, right = _state(straight), _state(resumed)
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def _wait_for(marker: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not marker.is_file():
        assert process.poll() is None, f"worker exited {process.returncode} before the marker"
        assert time.monotonic() < deadline, "timed out waiting for the worker"
        time.sleep(0.02)


def test_throughput_counts_seconds_at_the_datas_rate(root: Path) -> None:
    """A processor without a rate used to be read as 16 kHz."""
    model = c.model(processor=c.conv_processor(), tokenizer=c.noop_tokenizer())
    config = _write(
        root / "configs" / "run.json",
        data={"sample_rate": 8_000, "crop_seconds": 0.1},
        model=model,
        objective=c.sft_objective(num_classes=2),
        max_steps=2,
    )
    run_dir = root / "run"
    subprocess.run(
        [sys.executable, "-m", "audiotrainer.runs.worker", str(config), str(run_dir),
         "--device", "cpu"],
        env=_env(), timeout=TIMEOUT, check=True,
    )
    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    seconds = [row["train/input_seconds"] for row in map(json.loads, lines)
               if "train/input_seconds" in row]
    assert seconds == pytest.approx([0.4, 0.4])


def test_two_ranks_train_from_relative_paths(root: Path) -> None:
    """DDP ranks load a copy of the config from inside the run folder."""
    config = _write(root / "configs" / "run.json", max_steps=2, batch_size=2)
    payload = json.loads(config.read_text(encoding="utf-8"))
    config.write_text(json.dumps({**payload, "devices": 2}), encoding="utf-8")
    result = _realssl("run", "configs/run.json", "--out", "runs", "--cpu", cwd=root)
    assert result.returncode == 0, result.stdout + result.stderr


def test_audio_example_loads(tmp_path: Path) -> None:
    """``examples/audio``: the script writes the splits its config names."""
    example = Path(__file__).resolve().parents[2] / "examples" / "audio"
    for name in ("make_data.py", "mae.json"):
        shutil.copy(example / name, tmp_path / name)
    subprocess.run(
        [sys.executable, str(tmp_path / "make_data.py")], env=_env(), timeout=TIMEOUT, check=True
    )
    spec = load_run_spec(tmp_path / "mae.json")
    assert spec.data.resolved_train == str(tmp_path / "data" / "train")
