"""Autocast and gradient scaling policy."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from audiossl.config import MixedPrecisionConfig, SGDOptimizerConfig

from harness import DEFAULT_CASE, assert_trees_equal, snapshot, with_device

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _record_autocast(run) -> list[tuple[bool, torch.dtype]]:
    device_type = run.model.applied_runtime.device.type
    observed: list[tuple[bool, torch.dtype]] = []
    forward = run.objective.forward

    def recording_forward(batch):
        observed.append(
            (
                torch.is_autocast_enabled(device_type),
                torch.get_autocast_dtype(device_type),
            )
        )
        return forward(batch)

    run.objective.forward = recording_forward
    return observed


def test_bfloat16_autocast_wraps_every_training_forward() -> None:
    run = DEFAULT_CASE.run(num_batches=2, mixed_precision=MixedPrecisionConfig(dtype="bfloat16"))
    observed = _record_autocast(run)

    run.trainer().fit()

    assert observed == [(True, torch.bfloat16)] * 2


def test_no_mixed_precision_means_no_autocast() -> None:
    run = DEFAULT_CASE.run(num_batches=2)
    observed = _record_autocast(run)

    run.trainer().fit()

    assert [enabled for enabled, _ in observed] == [False, False]


def test_bfloat16_training_is_deterministic_and_finite() -> None:
    def train():
        run = DEFAULT_CASE.run(
            num_batches=4, max_epochs=2, mixed_precision=MixedPrecisionConfig(dtype="bfloat16")
        )
        return run, run.fit()

    first, first_trace = train()
    second, second_trace = train()

    assert all(math.isfinite(loss) for loss in first_trace.losses.values())
    assert first_trace.losses == second_trace.losses
    assert_trees_equal(snapshot(second.objective), snapshot(first.objective))


@requires_cuda
def test_float16_grad_scaler_reports_unscaled_grad_norm() -> None:
    def first_step_grad_norm(mixed_precision) -> float:
        config = with_device(
            DEFAULT_CASE.training_config(
                optimizer=SGDOptimizerConfig(lr=1e-6), mixed_precision=mixed_precision
            ),
            "cuda",
        )
        run = DEFAULT_CASE.run(config=config, num_batches=1)
        return run.fit().grad_norms[1]

    fp32 = first_step_grad_norm(None)
    fp16 = first_step_grad_norm(MixedPrecisionConfig(dtype="float16", grad_scaler=True))

    assert fp16 == pytest.approx(fp32, rel=0.05)


def _with_cpu_scaler(trainer, *, init_scale: float) -> torch.amp.GradScaler:
    # The config allows a GradScaler on CUDA only; its overflow handling is the same on CPU.
    trainer._scaler = torch.amp.GradScaler("cpu", init_scale=init_scale)
    return trainer._scaler


def _first_trainable_parameter(run) -> torch.nn.Parameter:
    return next(p for p in run.objective.parameters() if p.requires_grad)


def test_scaler_overflow_backs_off_and_trains_under_the_raise_policy() -> None:
    run = DEFAULT_CASE.run(num_batches=6)
    trainer = run.trainer()
    assert run.config.trainer.loop.nonfinite_policy == "raise"
    scaler = _with_cpu_scaler(trainer, init_scale=2.0**12)
    # Stand-in for float16: gradients overflow until the scale has been halved twice.
    _first_trainable_parameter(run).register_hook(
        lambda grad: grad * math.inf if scaler.get_scale() > 2.0**10 else grad
    )
    before = snapshot(run.objective)

    trainer.fit()

    assert trainer.state.skipped_optimizer_steps == 2
    assert trainer.state.consecutive_skipped_steps == 0
    assert trainer.state.optimizer_step == 4
    assert scaler.get_scale() == 2.0**10
    after = snapshot(run.objective)
    assert all(torch.isfinite(value).all() for value in after.values())
    assert any(not torch.equal(before[name], after[name]) for name in before)


def test_gradients_that_stay_nonfinite_abort_despite_the_scaler() -> None:
    config = DEFAULT_CASE.training_config()
    loop = replace(config.trainer.loop, max_consecutive_skipped_steps=3)
    config = replace(config, trainer=replace(config.trainer, loop=loop))
    run = DEFAULT_CASE.run(config=config, num_batches=8)
    trainer = run.trainer()
    _with_cpu_scaler(trainer, init_scale=2.0)
    _first_trainable_parameter(run).register_hook(lambda grad: grad * math.nan)

    with pytest.raises(RuntimeError, match="max_consecutive_skipped_steps=3"):
        trainer.fit()

    assert trainer.state.optimizer_step == 0
    assert trainer.state.skipped_optimizer_steps == 4


def test_nonfinite_gradient_without_a_scaler_still_raises() -> None:
    run = DEFAULT_CASE.run(num_batches=2)
    trainer = run.trainer()
    _first_trainable_parameter(run).register_hook(lambda grad: grad * math.inf)

    with pytest.raises(RuntimeError, match="non-finite grad_norm at optimizer_step=0"):
        trainer.fit()


@requires_cuda
def test_float16_grad_scaler_trains_with_the_default_policy() -> None:
    config = with_device(
        DEFAULT_CASE.training_config(
            mixed_precision=MixedPrecisionConfig(dtype="float16", grad_scaler=True)
        ),
        "cuda",
    )
    run = DEFAULT_CASE.run(config=config, num_batches=24)
    trainer = run.trainer()

    trainer.fit()

    assert trainer.state.optimizer_step + trainer.state.skipped_optimizer_steps == 24
    assert trainer.state.optimizer_step > 0
    assert trainer.state.consecutive_skipped_steps == 0
