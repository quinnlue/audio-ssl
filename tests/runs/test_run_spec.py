"""RunSpec load/validate/identity tests (issue #2 §4–5)."""

from __future__ import annotations

import json
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from audiossl.config import RuntimeConfig, TrainingLoopConfig
from audiossl.config.json_loader import _build_value
from audiotrainer.data import DataSource
from audiotrainer.plugins import DATA_SOURCES, Eval, PluginRecord, register_data, register_eval
from audiotrainer.runs.spec import (
    EvalRequest,
    InitFromCheckpoint,
    RunSpecValidationError,
    load_run_spec,
    load_run_spec_from_mapping,
    load_run_specs,
    run_identity,
)
from testkit.configs import mae_model, mae_objective, training


@pytest.fixture()
def minimal_run_json(tmp_path: Path) -> Path:
    train = training(mae_objective(), mae_model())
    train = replace(
        train,
        model=replace(train.model, runtime=RuntimeConfig(seed=0, device="cpu", dtype="float32")),
        trainer=replace(train.trainer, loop=TrainingLoopConfig(max_steps=2, max_epochs=None)),
    )
    payload = {
        "name": "tiny-run",
        "train": json.loads(json.dumps(train, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o))),
    }
    # build train via to_json round-trip from a spec-like dict manually
    from audiotrainer.fingerprint import _to_plain
    from dataclasses import asdict

    payload = {
        "name": "tiny-run",
        "train": _to_plain(asdict(train)),
        "data": {"type": "synthetic", "num_examples": 8, "length": 512, "seed": 0},
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_examples_load_and_round_trip() -> None:
    for path in sorted(Path("examples").glob("*.json")):
        spec = load_run_spec(path)
        reloaded = load_run_spec_from_mapping(
            spec.to_json(), path.parent, source_label=path
        )
        assert reloaded == spec


def test_train_round_trip_preserves_runtime_device(tmp_path: Path, minimal_run_json: Path) -> None:
    spec = load_run_spec(minimal_run_json)
    reloaded = load_run_spec_from_mapping(spec.to_json(), tmp_path, source_label="config.json")
    assert reloaded.train.model.runtime.device == spec.train.model.runtime.device


def test_strict_scalar_rejects_wrong_data_field_type(tmp_path: Path, minimal_run_json: Path) -> None:
    data = json.loads(minimal_run_json.read_text())
    data["data"]["num_examples"] = "8"
    with pytest.raises(RunSpecValidationError, match="num_examples"):
        load_run_spec_from_mapping(data, tmp_path, source_label="bad.json")


def test_null_plugins_rejected(tmp_path: Path, minimal_run_json: Path) -> None:
    data = json.loads(minimal_run_json.read_text())
    data["plugins"] = None
    with pytest.raises(RunSpecValidationError, match="plugins"):
        load_run_spec_from_mapping(data, tmp_path, source_label="bad.json")


def test_omitted_plugins_defaults_empty(tmp_path: Path, minimal_run_json: Path) -> None:
    spec = load_run_spec(minimal_run_json)
    assert spec.plugin_entries == ()
    assert spec.to_json()["plugins"] == []


def test_identity_excludes_evals_and_operational_data_field(tmp_path: Path, minimal_run_json: Path) -> None:
    spec = load_run_spec(minimal_run_json)
    base = run_identity(spec)

    lr_changed = replace(
        spec,
        train=replace(
            spec.train,
            trainer=replace(
                spec.train.trainer,
                optimizer=replace(spec.train.trainer.optimizer, lr=spec.train.trainer.optimizer.lr * 2),
            ),
        ),
    )
    assert run_identity(lr_changed) != base

    extended = replace(spec.train.trainer.loop, max_steps=spec.train.trainer.loop.max_steps + 1)
    train = replace(spec.train, trainer=replace(spec.train.trainer, loop=extended))
    assert run_identity(replace(spec, train=train)) != base
    assert run_identity(replace(spec, devices=2)) != base

    model = replace(spec.train.model, runtime=replace(spec.train.model.runtime, device="cuda"))
    operational = replace(
        spec,
        train=replace(spec.train, model=model),
        run={"stdout_logging": False},
        evals=(EvalRequest(name="example", eval=Eval()),),
        plugins=(PluginRecord(path="/example.py", sha256=""),),
    )
    assert run_identity(operational) == base

    @register_data("tmp_data")
    class Tmp(DataSource):
        value: int = 1
        operational_fields = frozenset({"root"})
        root: str = "/data"

        def fingerprint(self) -> str:
            return "x"

        def make_train_loader(self, *a, **k):
            raise NotImplementedError

        def make_val_loader(self, *a, **k):
            return None

    base_spec = replace(spec, data=DATA_SOURCES["tmp_data"](value=1, root="/data"))
    base = run_identity(base_spec)
    other = replace(base_spec, data=DATA_SOURCES["tmp_data"](value=2, root="/data"))
    assert run_identity(other) != base
    same_path = replace(base_spec, data=DATA_SOURCES["tmp_data"](value=1, root="/else"))
    assert run_identity(same_path) == base


def test_two_invalid_files_reported_together(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text('{"name": "x", "train": {}, "data": {}}', encoding="utf-8")
    b.write_text('{"nme": "y", "train": {}, "data": {}}', encoding="utf-8")
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_specs([a, b])
    msg = "\n".join(exc.value.messages)
    assert "a.json" in msg and "b.json" in msg


def test_plugin_file_path_normalized_in_resolved_json(tmp_path: Path, minimal_run_json: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    plugin = plugin_dir / "extra_data.py"
    plugin.write_text(
        textwrap.dedent(
            """
            from audiotrainer.plugins import register_data
            from audiotrainer.data import DataSource

            @register_data("extra")
            class Extra(DataSource):
                tag: str = "a"

                def fingerprint(self) -> str:
                    return self.tag

                def make_train_loader(self, *args, **kwargs):
                    raise NotImplementedError

                def make_val_loader(self, *args, **kwargs):
                    return None
            """
        ),
        encoding="utf-8",
    )
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    config = json.loads(minimal_run_json.read_text())
    config["data"]["type"] = "synthetic"
    config["plugins"] = ["../plugins/extra_data.py"]
    cfg_path = cfg_dir / "run.json"
    cfg_path.write_text(json.dumps(config), encoding="utf-8")

    spec = load_run_spec(cfg_path)
    resolved = spec.to_json()
    assert resolved["plugins"] == [str(plugin.resolve())]
    assert spec.plugin_entries == (str(plugin.resolve()),)

    other_dir = tmp_path / "run-folder"
    other_dir.mkdir()
    reloaded = load_run_spec_from_mapping(resolved, other_dir, source_label="config.json")
    assert reloaded.plugin_entries == (str(plugin.resolve()),)
    assert reloaded == spec


def test_plugin_module_name_round_trips(tmp_path: Path, minimal_run_json: Path) -> None:
    # audiotrainer.synthetic_data is already an importable plugin module
    config = json.loads(minimal_run_json.read_text())
    config["plugins"] = ["audiotrainer.synthetic_data"]
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    spec = load_run_spec(path)
    assert spec.to_json()["plugins"] == ["audiotrainer.synthetic_data"]

    other = tmp_path / "else"
    other.mkdir()
    reloaded = load_run_spec_from_mapping(spec.to_json(), other, source_label="config.json")
    assert reloaded.plugin_entries == ("audiotrainer.synthetic_data",)


@pytest.mark.parametrize(
    "checkpoint", ["../weights/other.pt", "../../weights/start.pt", "../weights/./start.pt"]
)
def test_edited_checkpoint_rejects_stale_resolved_path(
    tmp_path: Path, minimal_run_json: Path, checkpoint: str
) -> None:
    payload = json.loads(minimal_run_json.read_text())
    payload["init_from"] = {"checkpoint": "../weights/start.pt"}
    original = load_run_spec_from_mapping(payload, tmp_path)
    edited = original.to_json()
    edited["init_from"]["checkpoint"] = checkpoint

    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec_from_mapping(edited, tmp_path, source_label="copied.json")
    message = str(exc.value)
    for expected in (
        "copied.json", "init_from.checkpoint", "init_from.resolved_checkpoint",
        checkpoint, "start.pt", "delete",
    ):
        assert expected in message

    del edited["init_from"]["resolved_checkpoint"]
    updated = load_run_spec_from_mapping(edited, tmp_path)
    assert updated.init_from.path == tmp_path / checkpoint
    assert updated.to_json()["init_from"]["resolved_checkpoint_from"] == checkpoint


def test_legacy_checkpoint_keeps_suffix_matching(tmp_path: Path, minimal_run_json: Path) -> None:
    payload = json.loads(minimal_run_json.read_text())
    resolved = str(tmp_path / "project" / "weights" / "start.pt")
    payload["init_from"] = {
        "checkpoint": "../../weights/start.pt",
        "resolved_checkpoint": resolved,
    }
    spec = load_run_spec_from_mapping(payload, tmp_path / "project" / "configs")
    assert spec.init_from.path == Path(resolved)
    assert spec.to_json()["init_from"] == payload["init_from"]


@pytest.mark.parametrize(
    ("checkpoint", "resolved"),
    [
        (r"..\..\weights\unused\..\start.pt", r"C:\old\weights\start.pt"),
        (r"..\..\weights\unused\..\start.pt", "old/weights/start.pt"),
        ("start.pt", "start.pt"),
    ],
)
def test_saved_checkpoint_location_round_trips_as_text(
    tmp_path: Path, minimal_run_json: Path, checkpoint: str, resolved: str
) -> None:
    payload = json.loads(minimal_run_json.read_text())
    payload["init_from"] = {
        "checkpoint": checkpoint,
        "resolved_checkpoint": resolved,
    }
    spec = load_run_spec_from_mapping(payload, tmp_path, source_label="config.json")
    assert spec.to_json()["init_from"] == payload["init_from"]
    assert isinstance(spec.init_from, InitFromCheckpoint)
    if not Path(resolved).is_absolute():
        with pytest.raises(ValueError, match=r"config.json.*init_from\.resolved_checkpoint"):
            _ = spec.init_from.path


def test_unknown_checkpoint_user_is_expanded_only_when_needed(
    tmp_path: Path, minimal_run_json: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = "~unknown_realssl_test_user/seed.pt"
    payload = json.loads(minimal_run_json.read_text())
    payload["init_from"] = {"checkpoint": checkpoint}

    def unknown_home(path):
        assert str(path) == checkpoint
        raise RuntimeError("unknown user")

    monkeypatch.setattr(Path, "expanduser", unknown_home)
    spec = load_run_spec_from_mapping(payload, tmp_path, source_label="config.json")
    assert spec.to_json()["init_from"] == payload["init_from"]
    assert isinstance(spec.init_from, InitFromCheckpoint)
    with pytest.raises(ValueError, match=rf"config.json.*init_from\.checkpoint.*{checkpoint}"):
        _ = spec.init_from.path


def test_tilde_checkpoint_checks_the_expanded_path_when_needed(
    tmp_path: Path, minimal_run_json: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    payload = json.loads(minimal_run_json.read_text())
    payload["init_from"] = {
        "checkpoint": "~/weights/seed.pt",
        "resolved_checkpoint": str(tmp_path / "other" / "weights" / "seed.pt"),
    }
    spec = load_run_spec_from_mapping(payload, tmp_path, source_label="config.json")
    assert isinstance(spec.init_from, InitFromCheckpoint)
    with pytest.raises(ValueError, match=r"config.json.*resolved_checkpoint.*delete"):
        _ = spec.init_from.path


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"init_from": {}}, "init_from must set exactly one"),
        (
            {"init_from": {"checkpoint": "seed.pt", "resolved_checkpoint": ""}},
            "init_from.resolved_checkpoint must be a non-empty string",
        ),
        (
            {"init_from": {"checkpoint": "seed.pt", "resolved_checkpoint": "/old/seed.pt",
                           "resolved_checkpoint_from": None}},
            "init_from.resolved_checkpoint_from must be str",
        ),
        ({"init_from": {"pretrained": "nope", "checkpoint": "/x"}}, "exactly one"),
        ({"evals": [{"type": "x", "name": []}]}, "evals\\[0\\].name must be str, got list"),
        ({"evals": [{"type": "x", "every_n_steps": 0}]}, "every_n_steps must be >= 1"),
        ({"run": {"checkpoint": {"monitor": "val/loss"}}}, None),
        ({"run": {"checkpoint": {"save_every_n_epochs": None, "save_every_n_steps": None}}}, "cannot disable"),
    ],
)
def test_validation_regressions(
    minimal_run_json: Path,
    tmp_path: Path,
    mutation: dict,
    match: str | None,
) -> None:
    data = json.loads(minimal_run_json.read_text())
    for key, value in mutation.items():
        data[key] = value
    if match is None:
        load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")
        return
    with pytest.raises(RunSpecValidationError, match=match):
        load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")


def test_train_typo_suggests_close_field(tmp_path: Path, minimal_run_json: Path) -> None:
    data = json.loads(minimal_run_json.read_text())
    data["train"]["modl"] = data["train"].pop("model")
    with pytest.raises(RunSpecValidationError, match="did you mean 'model'"):
        load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")


def test_load_run_specs_reports_missing_path_with_invalid_file(tmp_path: Path, minimal_run_json: Path) -> None:
    missing = tmp_path / "missing-dir"
    minimal_run_json.write_text("{}", encoding="utf-8")
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_specs([minimal_run_json, missing])
    msg = "\n".join(exc.value.messages)
    assert "missing-dir" in msg
    assert f"{minimal_run_json}: missing required field" in msg


def test_registered_eval_round_trips(minimal_run_json: Path, tmp_path: Path) -> None:
    @register_eval("noop_eval")
    class NoopEval(Eval):
        note: str = "probe"

    data = json.loads(minimal_run_json.read_text())
    data["evals"] = [{"type": "noop_eval", "name": "probe"}]
    spec = load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")
    reloaded = load_run_spec_from_mapping(spec.to_json(), tmp_path / "other", source_label="cfg.json")
    assert len(reloaded.evals) == 1
    assert reloaded.evals[0].name == "probe"
    assert reloaded.evals[0].eval == spec.evals[0].eval


def test_synthetic_registered_in_fresh_subprocess() -> None:
    import subprocess
    import sys

    code = (
        "import audiotrainer.runs.spec; "
        "from audiotrainer.plugins import DATA_SOURCES; "
        "assert 'synthetic' in DATA_SOURCES"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=".")


def test_train_must_be_object(tmp_path: Path, minimal_run_json: Path) -> None:
    data = json.loads(minimal_run_json.read_text())
    data["train"] = []
    with pytest.raises(RunSpecValidationError, match=r"train must be a mapping"):
        load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")


def test_run_config_accepts_path(tmp_path: Path, minimal_run_json: Path) -> None:
    spec = load_run_spec(minimal_run_json)
    run_dir = tmp_path / "run-a"
    cfg = spec.run_config(run_dir)
    assert cfg.run_dir == str(run_dir)


@pytest.mark.parametrize("annotation, value", [(Literal[1, 2], True), (Path, 3), (list, "abc")])
def test_strict_plugin_fields_reject_mismatched_types(annotation, value) -> None:
    with pytest.raises((TypeError, ValueError), match="data.field"):
        _build_value(annotation, value, "data.field", strict_scalars=True)


def test_float_normalization_is_opt_in() -> None:
    assert type(_build_value(float, 1, "data.field")) is int
    assert type(_build_value(float, 1, "data.field", strict_scalars=True)) is float


def test_plugin_missing_on_second_config_in_queue(tmp_path: Path, minimal_run_json: Path) -> None:
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    plugin = plugin_dir / "only_a_helper.py"
    plugin.write_text(
        textwrap.dedent(
            """
            from audiotrainer.plugins import register_data
            from audiotrainer.data import DataSource

            @register_data("only_a")
            class OnlyA(DataSource):
                def fingerprint(self):
                    return "a"
                def make_train_loader(self, *a, **k):
                    raise NotImplementedError
                def make_val_loader(self, *a, **k):
                    return None
            """
        ),
        encoding="utf-8",
    )
    entry = plugin_dir / "only_a_entry.py"
    entry.write_text("import only_a_helper\n", encoding="utf-8")
    base = json.loads(minimal_run_json.read_text())
    cfg_a = dict(base)
    cfg_a["name"] = "run-a"
    cfg_a["plugins"] = [str(entry)]
    cfg_a["data"] = {"type": "only_a"}
    cfg_b = dict(base)
    cfg_b["name"] = "run-b"
    cfg_b["data"] = {"type": "only_a"}
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    path_a.write_text(json.dumps(cfg_a))
    path_b.write_text(json.dumps(cfg_b))
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_specs([path_a, path_b])
    msg = "\n".join(exc.value.messages)
    assert f"{path_b}: data.type='only_a' requires {str(plugin)!r} in plugins" in msg

    cfg_b["plugins"] = [str(plugin)]
    path_b.write_text(json.dumps(cfg_b))
    assert [spec.name for spec in load_run_specs([path_a, path_b])] == ["run-a", "run-b"]


def test_reports_plugin_value_errors_with_other_fields(
    tmp_path: Path, minimal_run_json: Path
) -> None:
    data = json.loads(minimal_run_json.read_text())
    data["devices"] = 0
    data["data"]["num_examples"] = 0
    with pytest.raises(RunSpecValidationError) as error:
        load_run_spec_from_mapping(data, tmp_path, source_label="cfg.json")
    assert "devices must be >= 1" in str(error.value)
    assert "synthetic.num_examples must be >= 1" in str(error.value)
