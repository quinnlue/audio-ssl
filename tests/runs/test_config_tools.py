from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from audiossl.config.registry import CONFIG_CATEGORIES, config_types
from audiotrainer.fingerprint import config_fingerprint
from audiotrainer.plugins import DATA_SOURCES, EVALS
from audiotrainer.runs.cli import main
from audiotrainer.runs.config_tools import config_schema
from audiotrainer.runs.execute import _write_config
from audiotrainer.runs.spec import (
    RunSpecValidationError,
    load_run_spec,
    load_run_spec_from_run_folder,
    run_identity,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def payload():
    return json.loads((EXAMPLES / "synthetic_mae.json").read_text())


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    folder = tmp_path_factory.mktemp("schema_plugin")
    path = folder / "schema_example_plugin.py"
    path.write_text(
        '''from dataclasses import dataclass
from typing import Literal

from audiossl.config.registry import register_config
from audiotrainer.plugins import Eval, register_data, register_eval
from audiotrainer.synthetic_data import SyntheticDataSource


@register_config("processor")
@dataclass(kw_only=True, frozen=True)
class ExampleProcessorConfig:
    type: Literal["schema_processor"] = "schema_processor"


@register_data("schema_data")
class ExampleDataSource(SyntheticDataSource):
    added_field: tuple[int, ...] = (1, 2)
    marker: str


@register_eval("schema_eval")
class ExampleEval(Eval):
    added_field: int = 42
''',
        encoding="utf-8",
    )
    return path


def test_invalid_discriminator_lists_config_strings(payload, plugin, tmp_path, capsys):
    payload["plugins"] = [os.path.relpath(plugin, tmp_path)]
    payload["train"]["model"]["processor"]["type"] = "nope"
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(payload))

    assert main(["check", str(path), "--smoke", "none", "--cpu"]) == 2
    error = capsys.readouterr().err
    for expected in (
        str(path), "train.model.processor.type='nope'", "'melspec'", "'schema_processor'"
    ):
        assert expected in error
    assert "MelSpectrogramProcessorConfig" not in error


def test_empty_train_reports_all_required_sections(payload, tmp_path, capsys):
    payload["train"] = {}
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(payload))

    assert main(["check", str(path), "--smoke", "none", "--json"]) == 2
    errors = json.loads(capsys.readouterr().out)["errors"]
    assert len(errors) == 3
    for section in ("model", "objective", "trainer"):
        assert any(f"{path}: train.{section} is required, got <missing>" in item for item in errors)


def test_missing_fields_across_sections(payload, plugin, tmp_path):
    payload["plugins"] = [os.path.relpath(plugin, tmp_path)]
    payload["data"]["type"] = "schema_data"
    del payload["train"]["model"]["encoder"]["mha"]["num_heads"]
    del payload["train"]["objective"]["decoder"]["mlp"]["d_ff"]
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    for field, expected in (
        ("train.model.encoder.mha.num_heads", "int"),
        ("train.objective.decoder.mlp.d_ff", "int"),
        ("data.marker", "str"),
    ):
        assert f"{path}: {field} is required, got <missing>; expected {expected}" in exc.value.messages


@pytest.mark.parametrize("in_decoder", [False, True])
def test_value_error_uses_the_correct_path_for_reused_config(payload, tmp_path, in_decoder):
    path = tmp_path / "wrong.json"
    parent = "objective.decoder" if in_decoder else "model.encoder"
    section, encoder = parent.split(".")
    payload["train"][section][encoder]["mha"]["num_heads"] = 0
    path.write_text(json.dumps(payload))
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    assert f"{path}: train.{parent}.mha.num_heads=0:" in str(exc.value)
    assert "must be >= 1" in str(exc.value)


def test_show_loads_plugins_and_round_trips(payload, plugin, tmp_path, capsys):
    payload["plugins"] = [os.path.relpath(plugin, tmp_path)]
    payload["data"].update(type="schema_data", marker="sample")
    payload["evals"] = [{"type": "schema_eval"}]
    payload["run"] = {"checkpoint": {"save_every_n_steps": 2}}
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload))
    before = load_run_spec(path)

    assert main(["show", str(path)]) == 0
    shown = capsys.readouterr().out
    data = json.loads(shown)
    assert data["plugins"] == [str(plugin)]
    assert data["run"]["loader"]["num_workers"] == 0
    assert data["run"]["checkpoint"]["save_every_n_steps"] == 2
    assert "run_dir" not in data["run"]
    assert "save_dir" not in data["run"]["checkpoint"]
    assert data["evals"] == [{
        "type": "schema_eval", "name": "schema_eval", "added_field": 42,
        "every_n_steps": None, "weights": "student",
    }]
    other = tmp_path / "other"
    other.mkdir()
    resolved = other / "resolved.json"
    resolved.write_text(shown)
    after = load_run_spec(resolved)
    assert run_identity(after) == run_identity(before)
    assert before.run_config(other) == after.run_config(other)


def test_new_and_legacy_run_folder_configs_share_identity(tmp_path):
    spec = load_run_spec(EXAMPLES / "synthetic_mae.json")
    _write_config(spec, tmp_path)
    config_path = tmp_path / "config.json"
    stored = json.loads(config_path.read_text())
    assert stored["run"]["checkpoint"]["save_every_n_epochs"] == 1
    assert stored["identity"] == run_identity(load_run_spec_from_run_folder(tmp_path))
    stored["run"] = {}
    config_path.write_text(json.dumps(stored))
    legacy = load_run_spec_from_run_folder(tmp_path)
    assert stored["identity"] == run_identity(legacy)
    assert legacy.run_config(tmp_path) == spec.run_config(tmp_path)


def test_schema_describes_registered_types(plugin):
    categories = config_schema(plugins=[str(plugin)])["categories"]
    registries = {name: config_types(name) for name in CONFIG_CATEGORIES}
    registries.update(data=DATA_SOURCES, eval=EVALS)
    assert set(registries) <= set(categories)
    for category, registry in registries.items():
        assert config_schema(category)["types"] == sorted(registry)
        for name in registry:
            description = config_schema(category, name)
            assert description["fields"]["type"]["choices"] == [name]
            json.dumps(description)

    source = config_schema("data", "schema_data")["fields"]
    assert source["added_field"] == {
        "type": "tuple[int, ...]", "required": False, "default": [1, 2]
    }
    assert source["marker"] == {"type": "str", "required": True}
    request = config_schema("eval", "schema_eval")["fields"]
    assert request["added_field"]["default"] == 42
    assert request["name"]["default"] == "schema_eval"


def test_schema_cli_preset_is_the_fine_tune_model(capsys):
    assert main(["schema", "--preset", "dasheng-base"]) == 0
    preset = load_run_spec(EXAMPLES / "finetune_dasheng.json").to_json()
    assert json.loads(capsys.readouterr().out) == preset["train"]["model"]
    assert preset["init_from"]["pretrained"] == "dasheng-base"


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.json")), ids=lambda path: path.stem)
def test_example_validates_and_resolves(path, tmp_path):
    spec = load_run_spec(path)
    output = tmp_path / "resolved.json"
    output.write_text(json.dumps(spec.to_json(resolved=True)))
    resolved = load_run_spec(output)
    assert run_identity(resolved) == run_identity(spec)
    assert config_fingerprint(
        resolved.train, data_fingerprint=resolved.data.fingerprint()
    ) == config_fingerprint(spec.train, data_fingerprint=spec.data.fingerprint())
