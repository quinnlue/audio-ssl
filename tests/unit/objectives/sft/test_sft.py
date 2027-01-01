"""Tests for the SFT classification objective."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from audiossl.config import AdamWOptimizerConfig
from audiossl.modelling.model import AudioModel
from audiossl.modelling.objectives.sft import SFTObjective
from testkit import batches, configs


def test_sft_forward_computes_loss_and_logits() -> None:
    from dataclasses import replace

    model = AudioModel(configs.model())
    objective = SFTObjective(model, configs.sft_objective(num_classes=4))
    labels = torch.tensor([0, 1, 2], dtype=torch.long)
    batch = replace(batches.waveform_batch(configs.DEFAULT_LENGTHS, seed=0), labels=labels)

    output = objective(batch)

    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)
    assert output.logits.shape == (3, 4)
    assert output.accuracy is not None


def test_sft_missing_labels_raises() -> None:
    model = AudioModel(configs.model())
    objective = SFTObjective(model, configs.sft_objective())
    batch = batches.waveform_batch(configs.DEFAULT_LENGTHS)
    try:
        objective(batch)
    except ValueError as exc:
        assert "labels" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_sft_freeze_backbone_leaves_head_trainable() -> None:
    model = AudioModel(configs.model())
    objective = SFTObjective(model, configs.sft_objective(freeze_backbone=True))
    backbone_trainable = any(
        p.requires_grad for n, p in objective.named_parameters() if n.startswith("model.")
    )
    assert not backbone_trainable
    assert any(p.requires_grad for n, p in objective.named_parameters() if n.startswith("head."))


@pytest.mark.parametrize("scale", [1.0, 0.1])
@pytest.mark.parametrize("exempt_1d", [True, False])
def test_sft_param_groups_follow_rank_patterns_and_backbone_scale(scale, exempt_1d) -> None:
    objective = SFTObjective(
        AudioModel(configs.model()), configs.sft_objective(backbone_lr_scale=scale)
    )
    config = AdamWOptimizerConfig(
        lr=0.5,
        weight_decay=0.2,
        no_weight_decay_1d=exempt_1d,
        no_weight_decay_patterns=("head.",),
    )

    actual = {}
    for group in objective.param_groups(config):
        for param in group["params"]:
            assert id(param) not in actual
            actual[id(param)] = (group["weight_decay"], group.get("lr", config.lr))

    expected = {}
    for name, param in objective.named_parameters():
        is_head = name.startswith("head.")
        exempt = is_head or (exempt_1d and param.ndim <= 1)
        expected[id(param)] = (0.0 if exempt else 0.2, 0.5 if is_head else 0.5 * scale)
    assert actual == expected


@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_sft_param_groups_reject_unmatched_patterns_at_any_backbone_scale(scale) -> None:
    objective = SFTObjective(
        AudioModel(configs.model()), configs.sft_objective(backbone_lr_scale=scale)
    )
    config = AdamWOptimizerConfig(lr=0.5, no_weight_decay_patterns=("nrom",))
    with pytest.raises(ValueError, match="matched zero parameters"):
        objective.param_groups(config)


@pytest.mark.parametrize("scale", [1.0, 0.1])
def test_sft_param_groups_accept_a_config_without_the_1d_flag(scale) -> None:
    objective = SFTObjective(
        AudioModel(configs.model()), configs.sft_objective(backbone_lr_scale=scale)
    )
    config = SimpleNamespace(lr=0.5, weight_decay=0.2, no_weight_decay_patterns=())
    assert {group["weight_decay"] for group in objective.param_groups(config)} == {0.2}
