from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from audiossl.config.registry import CONFIG_CATEGORIES, config_types
from audiossl.pretrained.registry import list_pretrained
from audiotrainer.fingerprint import config_fingerprint
from audiotrainer.plugins import DATA_SOURCES, EVALS
from audiotrainer.runs.cli import main
from audiotrainer.runs.config_tools import config_schema
from audiotrainer.runs.execute import _write_config
from audiotrainer.runs.queue import _write_pending_run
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
        '''from dataclasses import dataclass, field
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


@register_data("schema_scale")
class ScaleDataSource(SyntheticDataSource):
    scale: float = 1


@register_data("schema_derived")
class DerivedDataSource(SyntheticDataSource):
    derived: int = field(init=False, default=17)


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

    validation_only = path.stem in {"synthetic_hubert", "finetune_dasheng"}
    result = subprocess.run(
        [
            sys.executable, "-m", "audiotrainer.runs.cli", "check", str(path),
            "--cpu", "--smoke", "none" if validation_only else "all",
            "--steps", "3", "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "OMP_NUM_THREADS": "1", "TMPDIR": str(tmp_path)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"]
    if validation_only:
        assert report["parameter_count"] is None
    else:
        assert report["parameter_count"] > 0
        assert report["seconds_per_step"] > 0


@pytest.mark.parametrize(
    ("source_type", "input_fields", "expected_scale"),
    [("schema_scale", {}, None), ("schema_scale", {"scale": 1}, 1.0),
     ("schema_derived", {}, None)],
    ids=["implicit-float-default", "explicit-float", "non-init-field"],
)
def test_show_and_saved_config_preserve_plugin_identity(
    source_type, input_fields, expected_scale, payload, plugin, tmp_path, capsys
):
    payload["plugins"] = [str(plugin)]
    payload["data"].update(type=source_type, **input_fields)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload))
    original = load_run_spec(path)
    identity = run_identity(original)

    assert main(["show", str(path)]) == 0
    shown = tmp_path / "shown.json"
    shown.write_text(capsys.readouterr().out)
    assert run_identity(load_run_spec(shown)) == identity
    data = json.loads(shown.read_text())["data"]
    assert "derived" not in data
    assert data.get("scale") == expected_scale
    if expected_scale is not None:
        assert isinstance(data["scale"], float)

    _write_config(original, tmp_path)
    stored = json.loads((tmp_path / "config.json").read_text())
    assert stored["data"] == data
    assert stored["identity"] == run_identity(load_run_spec_from_run_folder(tmp_path)) == identity


def test_schema_requires_rope_type_in_optional_object():
    schema = config_schema("per_block_positional_encoding", "rope")
    assert schema["fields"]["type"]["required"]


def test_schema_requires_nested_decoder_type():
    schema = config_schema("objective", "mae")
    selected = schema["fields"]["decoder"]["variants"]["transformer"]
    assert schema["definitions"][selected]["fields"]["type"]["required"]


def test_schema_requires_hubert_teacher_revision(tmp_path):
    schema = config_schema("objective", "hubert")
    teacher = schema["definitions"]["HuBERTTeacherConfig"]["fields"]
    assert teacher["encoder_revision"] == {"type": "str", "required": True}

    payload = json.loads((EXAMPLES / "synthetic_hubert.json").read_text())
    payload["train"]["objective"]["teacher"]["encoder_revision"] = None
    path = tmp_path / "hubert.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(RunSpecValidationError, match="train.objective.teacher.encoder_revision=None"):
        load_run_spec(path)


def test_schema_lists_plugin_alternatives_inside_run_loggers(tmp_path, capsys):
    plugin = tmp_path / "config_tools_logger_plugin.py"
    plugin.write_text(
        """from dataclasses import dataclass
from typing import Literal

from audiossl.config.registry import register_config


@register_config("logger")
@dataclass(kw_only=True, frozen=True)
class MoreLoggerConfig:
    type: Literal["more"] = "more"
    verbose: bool = True
"""
    )
    assert main(["schema", "run", "run", "--plugin", str(plugin), "--json"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert "MoreLoggerConfig" in schema["fields"]["loggers"]["type"]
    assert schema["definitions"]["MoreLoggerConfig"]["fields"]["type"]["required"]
    assert not schema["definitions"]["WandBConfig"]["fields"]["type"]["required"]
    assert config_schema("logger", "more")["fields"]["type"]["required"]


def test_check_json_reports_empty_pretrained_name(payload, tmp_path, capsys):
    payload["init_from"] = {"pretrained": ""}
    path = tmp_path / "empty-pretrained.json"
    path.write_text(json.dumps(payload))
    assert main(["check", str(path), "--cpu", "--smoke", "none", "--json"]) == 2
    error, = json.loads(capsys.readouterr().out)["errors"]
    assert f"{path}: init_from.pretrained=''" in error
    assert all(name in error for name in list_pretrained())


def test_pending_run_writes_resolved_config(tmp_path):
    spec = load_run_spec(EXAMPLES / "synthetic_mae.json")
    _write_pending_run(spec, tmp_path)
    stored = json.loads((tmp_path / "config.json").read_text())
    assert stored == {**spec.to_json(resolved=True), "identity": run_identity(spec)}
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "pending"


_PROJECTION = {"depth": 1, "hidden_dim": 8, "output_dim": 8, "activation": "gelu",
               "final_l2_normalize": False}
_CGMLP = {"linear_units": 32, "conv_kernel_size": 3}
_LOUDNESS = {"type": "loudness", "p": 0.5, "min_gain_db": 3.0, "max_gain_db": -3.0}
_QUANTIZER = "train.objective.quantizer."
_DECAY = _QUANTIZER + "temperature_scheduler."
_MEL = "train.model.processor."

# id: (example, {dotted path: new value}, each "path=value" the error must name)
CROSS_FIELD_CASES = {
    "tokenizer-width": (
        "mae",
        {"train.model.tokenizer": {"type": "none", "_output_dim": 7}},
        ("train.model.tokenizer._output_dim=7", "train.model.processor.output_dim=8"),
    ),
    "wav2vec2-convolution-lengths": (
        "mae",
        {"train.model.processor": {"type": "wav2vec2_feature_extractor", "conv_dim": [8, 8],
                                   "conv_kernel": [10], "conv_stride": [5]}},
        (_MEL + "conv_dim=(8, 8)", _MEL + "conv_kernel=(10,)", _MEL + "conv_stride=(5,)"),
    ),
    "wav2vec2-group-norm": (
        "wav2vec2",
        {"train.model.processor.group_norm_num_groups": 3},
        (_MEL + "group_norm_num_groups=3", _MEL + "conv_dim=(16, 16"),
    ),
    "encoder-heads": (
        "mae",
        {"train.model.encoder.mha.num_heads": 3},
        ("train.model.d_model=16", "train.model.encoder.mha.num_heads=3"),
    ),
    "decoder-heads": (
        "mae",
        {"train.objective.decoder.mha.num_heads": 3},
        ("train.objective.decoder_d_model=16", "train.objective.decoder.mha.num_heads=3"),
    ),
    "melspec-f-min": (
        "mae", {_MEL + "f_min": 9000.0}, (_MEL + "f_min=9000.0", _MEL + "sr=16000"),
    ),
    "melspec-f-order": (
        "mae",
        {_MEL + "f_min": 100.0, _MEL + "f_max": 50.0},
        (_MEL + "f_max=50.0", _MEL + "f_min=100.0"),
    ),
    "melspec-f-max": (
        "mae", {_MEL + "f_max": 9000.0}, (_MEL + "f_max=9000.0", _MEL + "sr=16000"),
    ),
    "melspec-window": (
        "mae", {_MEL + "win_length": 128}, (_MEL + "win_length=128", _MEL + "n_fft=64"),
    ),
    "branchformer-mlp": (
        "mae",
        {"train.model.encoder": {"type": "ebranchformer", "mha": {"num_heads": 2},
                                 "cgmlp": _CGMLP, "merge": {"conv_kernel_size": 3},
                                 "use_ffn": True}},
        ("train.model.encoder.mlp=None", "train.model.encoder.use_ffn=True",
         "train.model.encoder.macaron_ffn="),
    ),
    "convolutional-position-groups": (
        "mae",
        {"train.model.embedding.positional_encoding":
         {"type": "conv1d", "kernel_size": 3, "groups": 3}},
        ("train.model.d_model=16", "train.model.embedding.positional_encoding.groups=3"),
    ),
    "byol-widths": (
        "mae",
        {"train.objective": {"type": "byol", "projector": _PROJECTION,
                             "predictor": {**_PROJECTION, "output_dim": 4}}},
        ("train.objective.predictor.output_dim=4", "train.objective.projector.output_dim=8"),
    ),
    "temporal-span": (
        "jepa",
        {"train.objective.masking": {"min_span_len": 4, "max_span_len": 2}},
        ("train.objective.masking.max_span_len=2", "train.objective.masking.min_span_len=4"),
    ),
    "scheduler-range": (
        "wav2vec2",
        {_QUANTIZER + "temperature_scheduler":
         {"type": "exponential_decay", "start": 0.5, "end": 2.0, "decay": 0.9}},
        (_DECAY + "end=2.0", _DECAY + "start=0.5"),
    ),
    "quantizer-groups": (
        "wav2vec2",
        {_QUANTIZER + "vq_dim": 15},
        (_QUANTIZER + "vq_dim=15", _QUANTIZER + "num_groups=2"),
    ),
    "wav2vec2-negatives": (
        "wav2vec2",
        {"train.objective.num_negatives": 0},
        ("train.objective.num_negatives=0", "train.objective.cross_sample_negatives=0"),
    ),
    "hubert-kmeans-download": (
        "hubert",
        {"train.objective.teacher.km_url": "https://example.invalid/km.bin"},
        ("train.objective.teacher.km_url='https", "train.objective.teacher.km_sha256=None"),
    ),
    "hubert-loss-weights": (
        "hubert",
        {"train.objective.masked_loss_weight": 0.0,
         "train.objective.unmasked_loss_weight": 0.0},
        ("train.objective.masked_loss_weight=0.0",
         "train.objective.unmasked_loss_weight=0.0"),
    ),
    "loudness-range": (
        "mae",
        {"train.trainer.augmentor": {"augmentations": [_LOUDNESS]}},
        ("train.trainer.augmentor.augmentations[0].min_gain_db=3.0",
         "train.trainer.augmentor.augmentations[0].max_gain_db=-3.0"),
    ),
    "loop-length": (
        "mae",
        {"train.trainer.loop": {"max_steps": None, "max_epochs": None}},
        ("train.trainer.loop.max_epochs=None", "train.trainer.loop.max_steps=None"),
    ),
    "mixed-precision": (
        "mae",
        {"train.trainer.mixed_precision": {"dtype": "bfloat16", "grad_scaler": True}},
        ("train.trainer.mixed_precision.dtype='bfloat16'",
         "train.trainer.mixed_precision.grad_scaler=True"),
    ),
    "objective-capabilities": (
        "wav2vec2",
        {"train.objective": {"type": "mae", "decoder_d_model": 16,
                             "decoder": {"type": "transformer", "mha": {"num_heads": 2},
                                         "mlp": {"d_ff": 32}},
                             "decoder_positional_encoding": {"type": "sinusoidal_2d",
                                                             "max_time_patches": 64,
                                                             "max_freq_patches": 2}}},
        ("train.objective.type='mae'", "train.model.tokenizer.type='none'"),
    ),
    "mae-position-time": (
        "mae",
        {"train.objective.decoder_positional_encoding.max_t": 64},
        ("train.objective.decoder_positional_encoding.max_t=64",
         "train.model.embedding.positional_encoding.max_t=128"),
    ),
    "mae-position-frequency": (
        "mae",
        {"train.objective.decoder_positional_encoding.max_f": 3},
        ("train.objective.decoder_positional_encoding.max_f=3",
         "train.model.embedding.positional_encoding.max_f=2"),
    ),
    "loader-workers": (
        "mae",
        {"run": {"loader": {"persistent_workers": True, "num_workers": 0}}},
        ("run.loader.persistent_workers=True", "run.loader.num_workers=0"),
    ),
    "evaluation-triggers": (
        "mae",
        {"run": {"evaluation": {"every_n_epochs": 1, "every_n_steps": 1}}},
        ("run.evaluation.every_n_epochs=1", "run.evaluation.every_n_steps=1"),
    ),
    "evaluation-disabled": (
        "mae",
        {"run": {"evaluation": {"every_n_epochs": None, "every_n_steps": None,
                                "before_train": False, "at_train_end": False}}},
        ("run.evaluation.every_n_epochs=None", "run.evaluation.before_train=False",
         "run.evaluation.at_train_end=False"),
    ),
    "best-checkpoint": (
        "mae",
        {"run": {"checkpoint": {"save_best": True, "monitor": "val/loss",
                                "save_every_n_steps": 1}}},
        ("run.evaluation=None", "run.checkpoint.save_best=True",
         "run.checkpoint.monitor='val/loss'"),
    ),
}


@pytest.mark.parametrize("case", CROSS_FIELD_CASES)
def test_cross_field_error_reports_each_path_and_value(tmp_path, case):
    example, changes, expected = CROSS_FIELD_CASES[case]
    payload = json.loads((EXAMPLES / f"synthetic_{example}.json").read_text())
    for dotted, value in changes.items():
        *parents, name = dotted.split(".")
        target = payload
        for part in parents:
            target = target[part]
        target[name] = value
    path = tmp_path / "bad-config.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    error = str(exc.value)
    assert error.startswith(f"{path}: ")
    assert all(item in error for item in expected), error
    assert "Config(" not in error, error


def test_missing_data_lists_types_from_loaded_plugins(payload, tmp_path):
    plugin = tmp_path / "data_registered_on_load.py"
    plugin.write_text(
        "from audiotrainer.plugins import register_data\n"
        "from audiotrainer.synthetic_data import SyntheticDataSource\n"
        "@register_data('new_data')\n"
        "class NewDataSource(SyntheticDataSource):\n"
        "    pass\n"
    )
    payload["plugins"] = [str(plugin)]
    del payload["data"]
    path = tmp_path / "missing-data.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    error = str(exc.value)
    assert f"{path}: missing required field 'data'" in error
    assert "'synthetic'" in error and "'new_data'" in error


def test_eval_typo_suggests_wrapper_field(payload, plugin, tmp_path):
    payload["plugins"] = [str(plugin)]
    payload["evals"] = [{"type": "schema_eval", "weigths": "student"}]
    path = tmp_path / "bad-eval.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    error = str(exc.value)
    assert "evals[0].weigths='student'" in error
    assert "did you mean 'weights'?" in error


@pytest.mark.parametrize(
    "checkpoint", ["weights/start.pt", "../weights/./start.pt", "~/weights/start.pt"]
)
def test_show_keeps_identity_and_location_of_a_relative_checkpoint(
    checkpoint, payload, tmp_path, capsys
):
    source = tmp_path / "configs"
    elsewhere = tmp_path / "elsewhere" / "deeper"
    source.mkdir()
    elsewhere.mkdir(parents=True)
    payload["init_from"] = {"checkpoint": checkpoint}
    path = source / "run.json"
    path.write_text(json.dumps(payload))
    original = load_run_spec(path)

    assert main(["show", str(path)]) == 0
    shown = elsewhere / "shown.json"
    shown.write_text(capsys.readouterr().out)
    reloaded = load_run_spec(shown)

    assert run_identity(reloaded) == run_identity(original)
    assert reloaded.init_from.path == original.init_from.path
    assert reloaded.to_json(resolved=True) == original.to_json(resolved=True)

    legacy = json.loads(shown.read_text())
    if "resolved_checkpoint" in legacy["init_from"]:
        assert legacy["init_from"].pop("resolved_checkpoint_from") == checkpoint
    else:
        assert "resolved_checkpoint_from" not in legacy["init_from"]
    shown.write_text(json.dumps(legacy))
    legacy_spec = load_run_spec(shown)
    assert legacy_spec.init_from == original.init_from
    assert run_identity(legacy_spec) == run_identity(original)
    assert config_fingerprint(legacy_spec.train, data_fingerprint=legacy_spec.data.fingerprint()) == (
        config_fingerprint(original.train, data_fingerprint=original.data.fingerprint())
    )


def test_schema_of_checkpoint_init_lists_only_json_fields():
    assert config_schema("init_from", "checkpoint")["fields"] == {
        "checkpoint": {"type": "str", "required": True},
        "resolved_checkpoint": {"type": "str", "required": False},
        "resolved_checkpoint_from": {"type": "str", "required": False},
    }


@pytest.mark.parametrize("eval_type", ["sft", "linear_probe"])
@pytest.mark.parametrize(
    ("data", "messages"),
    [
        ({"type": "audo"}, [".type='audo'", "available:", "'schema_data'"]),
        ({}, [".type must be one of", "got <missing>", "'schema_data'"]),
        ({"type": "schema_data"}, [".marker is required, got <missing>"]),
        ({"type": "schema_data", "marker": "example"}, []),
    ],
)
def test_check_validates_eval_data_types_and_fields(
    payload, plugin, tmp_path, capsys, eval_type, data, messages
):
    payload["plugins"] = [str(plugin)]
    entry = {"type": eval_type, "data": data}
    if eval_type == "sft":
        entry["trainer"] = payload["train"]["trainer"]
    payload["evals"] = [entry]
    path = tmp_path / "eval-data.json"
    path.write_text(json.dumps(payload))

    result = main(["check", str(path), "--cpu", "--smoke", "none", "--json"])
    report = json.loads(capsys.readouterr().out)
    if messages:
        assert result == 2
        error, = report["errors"]
        assert error.startswith(f"{path}: evals[0].data")
        assert all(message in error for message in messages), error
    else:
        assert result == 0


def test_check_reports_separate_errors_at_full_eval_paths(payload, tmp_path, capsys):
    trainer = payload["train"]["trainer"]
    incomplete = {**trainer, "batch": {}}
    del incomplete["loop"]
    payload["evals"] = [
        {"type": "sft", "trainer": {**trainer, "batch": {"per_device_batch_size": 0}}},
        {
            "type": "linear_probe",
            "data": {
                "type": "mixture", "sample_rate": 16000, "crop_seconds": 0.02,
                "sources": [{"path": "split", "weight": 1}], "weight_unit": "bad",
            },
        },
        {"type": "sft", "name": "incomplete", "trainer": incomplete},
    ]
    path = tmp_path / "eval-errors.json"
    path.write_text(json.dumps(payload))

    assert main(["check", str(path), "--cpu", "--smoke", "none", "--json"]) == 2
    errors = json.loads(capsys.readouterr().out)["errors"]
    for field in (
        "evals[0].trainer.batch.per_device_batch_size=0",
        "evals[1].data.weight_unit",
        "evals[2].trainer.batch.per_device_batch_size is required",
        "evals[2].trainer.loop is required",
    ):
        assert sum(error.startswith(f"{path}: {field}") for error in errors) == 1, errors
    assert len(errors) == 4
    assert any("'bad'" in error and "examples" in error and "seconds" in error for error in errors)


def test_schema_requires_mixture_weight_unit_with_choices(capsys):
    assert main(["schema", "data", "mixture", "--json"]) == 0
    field = json.loads(capsys.readouterr().out)["fields"]["weight_unit"]
    assert field == {"type": "str", "choices": ["examples", "seconds"], "required": True}


@pytest.mark.parametrize("data_type", ["audio", "mixture"])
def test_schema_hides_operational_data_fields(data_type):
    fields = config_schema("data", data_type)["fields"]
    assert "val" in fields
    assert not {"resolved_train", "resolved_val", "resolved_sources", "resolved_filters"} & fields.keys()


def test_show_resolves_nested_eval_defaults_and_preserves_reuse(payload, tmp_path, capsys):
    from audiotrainer.evals.records import (
        describe,
        eval_fingerprint,
        result_key,
        stored_record,
        write_result,
    )
    from testkit.audio import write_tones

    write_tones(tmp_path / "split", count=2)
    payload["evals"] = [
        {"type": "sft", "trainer": payload["train"]["trainer"]},
        {
            "type": "linear_probe",
            "data": {
                "type": "mixture", "sample_rate": 16000, "crop_seconds": 0.02,
                "sources": [{"path": "split", "weight": 1}], "weight_unit": "examples",
            },
        },
    ]
    path = tmp_path / "eval-defaults.json"
    path.write_text(json.dumps(payload))
    before = load_run_spec(path)

    assert main(["show", str(path)]) == 0
    shown = json.loads(capsys.readouterr().out)
    trainer = shown["evals"][0]["trainer"]
    assert trainer["batch"]["gradient_accumulation_steps"] == 1
    mixture = shown["evals"][1]["data"]
    assert mixture["seed"] == 0
    assert mixture["sources"][0]["filters"] is None
    assert mixture["resolved_sources"] == [str(tmp_path / "split")]

    other = tmp_path / "other"
    other.mkdir()
    copy = other / "config.json"
    copy.write_text(json.dumps(shown))
    after = load_run_spec(copy)
    assert run_identity(before) == run_identity(after)
    assert config_fingerprint(before.train, data_fingerprint=before.data.fingerprint()) == (
        config_fingerprint(after.train, data_fingerprint=after.data.fingerprint())
    )
    assert after.to_json(resolved=True) == shown

    checkpoint = {"optimizer_step": 2, "sha256": "0" * 64}
    for original, resolved in zip(before.evals, after.evals, strict=True):
        record = {
            **describe(original, eval_fingerprint(original.eval, before)),
            "name": original.name, "state": "completed", "checkpoint": checkpoint,
        }
        assert record["fingerprint"] is not None
        write_result(tmp_path, record)
        fingerprint = eval_fingerprint(resolved.eval, after)
        assert stored_record(tmp_path, resolved, checkpoint, lambda f=fingerprint: f) == record
        assert result_key(record) == result_key(describe(resolved, fingerprint))

    mixture["seed"] = 1
    copy.write_text(json.dumps(shown))
    changed = load_run_spec(copy)
    # The params alone decide this one: the fingerprint is the stored one.
    assert stored_record(tmp_path, changed.evals[1], checkpoint, lambda: fingerprint) is None


def test_check_reports_full_sft_objective_paths(payload, tmp_path):
    payload["evals"] = [
        {"type": "sft", "trainer": payload["train"]["trainer"], "num_classes": 1},
        {
            "type": "sft", "name": "bad-head", "trainer": payload["train"]["trainer"],
            "head": {"depth": 1, "dropout_p": 2.0},
        },
    ]
    path = tmp_path / "eval-objective-errors.json"
    path.write_text(json.dumps(payload))

    with pytest.raises(RunSpecValidationError) as exc:
        load_run_spec(path)
    classes, head = exc.value.messages
    assert classes.startswith(f"{path}: evals[0].num_classes=1")
    assert head.startswith(f"{path}: evals[1].head.dropout_p=2.0")
