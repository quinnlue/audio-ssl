"""Registered subclasses retain built-in validation and trainer behavior."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from dataclasses import fields, make_dataclass, replace
from pathlib import Path
from typing import Literal

import pytest

from audiossl.config import validate_config
from audiossl.config import registry
from testkit import configs as c

from .test_single_run import write_config


@pytest.mark.parametrize(
    ("category", "base_config", "field", "bad_value"),
    [
        ("objective", c.sft_objective(), "num_classes", 1),
        ("processor", c.melspec(), "n_fft", 0),
        ("tokenizer", c.patchify(), "patch_shape", (0, 1)),
        ("embedding", c.linear_embedding(), "dropout_p", -1),
        ("encoder", c.transformer(), "num_layers", 0),
        ("encoder", c.alt_transformer(pooling="masked_mean"), "num_layers", 0),
    ],
)
def test_registered_subclass_validates_builtin_fields_before_plugin(
    category, base_config, field, bad_value
):
    state = registry.snapshot()
    try:
        subclass = make_dataclass(
            "PluginConfig",
            [("type", Literal["test_subclass"], "test_subclass")],
            bases=(type(base_config),),
            kw_only=True,
            frozen=True,
        )
        registry.register_config(category)(subclass)
        values = {f.name: getattr(base_config, f.name) for f in fields(base_config) if f.name != "type"}
        config = subclass(**values)

        def parent(config):
            return config if category == "objective" else c.model(**{category: config})

        assert validate_config(parent(config))

        @registry.register_validator(subclass)
        def validate_plugin(config, **context):
            assert context == ({"d_model": c.model().d_model} if category == "encoder" else {})
            raise ValueError("plugin validation")

        with pytest.raises(ValueError, match=field):
            validate_config(parent(replace(config, **{field: bad_value})))
        with pytest.raises(ValueError, match="plugin validation"):
            validate_config(parent(config))
    finally:
        registry.restore(state)


@pytest.mark.parametrize(
    ("category", "base_config"),
    [
        ("objective", c.sft_objective()),
        ("processor", c.melspec()),
        ("tokenizer", c.patchify()),
        ("embedding", c.linear_embedding()),
        ("encoder", c.transformer()),
    ],
)
def test_registered_subclass_rejects_inherited_discriminator(category, base_config):
    state = registry.snapshot()
    try:
        subclass = make_dataclass(
            "PluginConfig",
            [("type", Literal["custom"])],
            bases=(type(base_config),),
            kw_only=True,
            frozen=True,
        )
        registry.register_config(category)(subclass)
        values = {f.name: getattr(base_config, f.name) for f in fields(base_config) if f.name != "type"}

        def parent(config):
            return config if category == "objective" else c.model(**{category: config})

        with pytest.raises(ValueError, match=rf"PluginConfig\.type.*{base_config.type!r}.*'custom'"):
            validate_config(parent(subclass(**values)))

        seen = []
        registry.register_validator(subclass, lambda config, **context: seen.append(config))
        config = subclass(**values, type="custom")
        assert validate_config(parent(config))
        assert seen == [config]
    finally:
        registry.restore(state)


@pytest.mark.parametrize(
    ("base", "module", "factory", "num_classes"),
    [("MAE", "mae", c.mae_objective, 0), ("SFT", "sft", c.sft_objective, 3)],
)
def test_realssl_trains_with_objective_subclass(tmp_path, base, module, factory, num_classes):
    (tmp_path / "objective_plugin.py").write_text(
        textwrap.dedent(
            f"""\
            from dataclasses import dataclass
            from typing import Literal

            from audiossl.config import {base}ObjectiveConfig
            from audiossl.config.registry import register_config, register_validator
            from audiossl.modelling.objectives.{module}.{module} import {base}Objective
            from audiossl.modelling.registry import OBJECTIVES
            from audiotrainer.evals import Eval, register_eval

            @register_config("objective")
            @dataclass(kw_only=True, frozen=True)
            class PluginConfig({base}ObjectiveConfig):
                type: Literal["test_objective"] = "test_objective"
                enabled: bool = False

            @register_validator(PluginConfig)
            def validate_plugin(config, **context):
                if not config.enabled:
                    raise ValueError("enabled must be True")

            @OBJECTIVES.register("test_objective")
            class PluginObjective({base}Objective):
                pass

            @register_eval("test_load_objective")
            class LoadObjectiveEval(Eval):
                def run(self, model, ctx):
                    assert isinstance(ctx.load_objective(), PluginObjective)
                    return {{"loaded": 1.0}}
            """
        ),
        encoding="utf-8",
    )
    config = write_config(
        tmp_path / "input.json",
        objective=factory(),
        max_steps=1,
        data_overrides={"num_val_examples": 2, "num_classes": num_classes},
    )
    payload = json.loads(config.read_text())
    payload["plugins"] = ["objective_plugin.py"]
    payload["train"]["objective"].update(type="test_objective", enabled=True)
    payload["run"]["evaluation"] = {"every_n_steps": 1}
    payload["evals"] = [{"type": "test_load_objective"}]
    config.write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "out"
    proc = subprocess.run(
        [str(Path(sys.executable).with_name("realssl")), "run", str(config), "--out", str(out), "--cpu"],
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    run_dir = out / payload["name"]
    log = run_dir / "stdout.log"
    assert proc.returncode == 0, proc.stdout + proc.stderr + (log.read_text() if log.exists() else "")
    result = json.loads((run_dir / "result.json").read_text())
    assert result["state"] == "completed"
    assert result["optimizer_steps"] == 1
    assert result["evals"]["test_load_objective"]["metrics"]["loaded"] == 1.0
    assert ("val/accuracy" in result["final_val_metrics"]) == (base == "SFT")
