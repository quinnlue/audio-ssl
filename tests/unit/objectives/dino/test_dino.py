"""DINO-specific behaviour beyond the generic objective contract."""

from __future__ import annotations

import pytest
import torch

from audiossl.config.batch_dataclasses import ObjectiveOutput
from audiotrainer.step import StepContext
from testkit.cases import objective_case


def _ctx() -> StepContext:
    return StepContext(
        optimizer_step=0,
        total_optimizer_steps=1,
        epoch=0,
        global_step=0,
        step_was_skipped=False,
    )


@pytest.mark.parametrize("case_id", ["dino_ema", "dino_stop_grad"])
def test_on_after_forward_updates_center_by_ema_of_uncentered_teacher_logits(case_id):
    case = objective_case(case_id)
    objective = case.build().train()
    out = objective(case.batch())
    momentum = case.objective_config().center_momentum
    before = objective.center.detach().clone()

    objective.on_after_forward(out, _ctx())

    expected = momentum * before + (1.0 - momentum) * out.teacher_logits_uncentered.mean(dim=0)
    torch.testing.assert_close(objective.center, expected)
    assert out.teacher_logits_uncentered.shape[0] == 2 * case.batch().x.shape[0]


def test_on_after_forward_rejects_foreign_output():
    objective = objective_case("dino_ema").build()
    with pytest.raises(TypeError):
        objective.on_after_forward(ObjectiveOutput(loss=torch.tensor(0.0)), _ctx())


def test_teacher_head_prototype_rows_have_unit_norm_after_load():
    objective = objective_case("dino_ema").build()
    teacher_head = objective.teacher_head
    assert teacher_head is not None
    num_prototypes = objective.config.head.num_prototypes
    teacher_effective = (
        torch.nn.functional.normalize(teacher_head.prototypes.weight_v, dim=-1)
        * teacher_head.prototypes.weight_g
    )
    torch.testing.assert_close(teacher_effective.norm(dim=-1), torch.ones(num_prototypes))
    torch.testing.assert_close(
        teacher_head.prototypes.weight_g, objective.head.prototypes.weight_g
    )


def test_ema_update_keeps_teacher_prototype_norm_at_one():
    objective = objective_case("dino_ema").build().train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in objective.parameters() if parameter.requires_grad),
        lr=0.05,
        weight_decay=0.1,
    )
    case = objective_case("dino_ema")
    out = objective(case.batch())
    objective.on_after_forward(out, _ctx())
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    objective.update_teacher()

    teacher_head = objective.teacher_head
    assert teacher_head is not None
    num_prototypes = objective.config.head.num_prototypes
    torch.testing.assert_close(
        objective.head.prototypes.weight_g, torch.ones_like(objective.head.prototypes.weight_g)
    )
    torch.testing.assert_close(
        teacher_head.prototypes.weight_g, torch.ones_like(teacher_head.prototypes.weight_g)
    )
    teacher_effective = (
        torch.nn.functional.normalize(teacher_head.prototypes.weight_v, dim=-1)
        * teacher_head.prototypes.weight_g
    )
    torch.testing.assert_close(teacher_effective.norm(dim=-1), torch.ones(num_prototypes))
