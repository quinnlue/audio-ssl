"""Single-process check for skip-policy leftover gradients across accumulation windows."""

from __future__ import annotations

from dataclasses import replace

import torch

from harness import DEFAULT_CASE


def test_skip_at_end_of_accumulation_window_drops_leftover_gradients() -> None:
    """A skipped last microbatch must not carry window gradients into the next window.

    Issue #6: with ``nonfinite_policy="skip"`` and accumulation above 1, a skip at
    the end of a window currently jumps over the optimizer step. Gradients from
    earlier microbatches in that window then leak into the next window.
    """

    run = DEFAULT_CASE.run(num_batches=4, max_epochs=1, grad_accum=2)
    run.config = replace(
        run.config,
        trainer=replace(
            run.config.trainer,
            loop=replace(run.config.trainer.loop, nonfinite_policy="skip"),
        ),
    )
    trainer = run.trainer()
    seen = {"forwards": 0}
    leftover_after_skip: list[bool] = []
    original_forward = type(trainer.objective).forward
    original_handle = trainer._handle_nonfinite

    def exploding_on_window_end(batch):
        seen["forwards"] += 1
        out = original_forward(trainer.objective, batch)
        if seen["forwards"] == 2:
            out.loss = torch.tensor(float("nan"), requires_grad=True)
        return out

    def record_grads_after_skip(*args, **kwargs):
        original_handle(*args, **kwargs)
        leftover_after_skip.append(
            any(
                param.grad is not None and torch.count_nonzero(param.grad).item() > 0
                for param in trainer.objective.parameters()
            )
        )

    trainer.objective.forward = exploding_on_window_end  # type: ignore[method-assign]
    trainer._handle_nonfinite = record_grads_after_skip  # type: ignore[method-assign]
    trainer.fit()

    assert leftover_after_skip, "expected the skip policy to handle a non-finite window-end loss"
    assert leftover_after_skip[0] is False, (
        "skip at the end of an accumulation window left gradients from earlier "
        "microbatches; the whole window should be dropped"
    )
    assert trainer.state.optimizer_step == 1
    assert trainer.state.skipped_optimizer_steps >= 1
