"""UFO on padded batches: only patches the encoder saw may reach the decoder."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from testkit.cases import objective_case


def _run(patch_counts, *, mask_ratio=0.8, perturb=False):
    """Run UFO with the first ``patch_counts[i]`` of clip ``i``'s 32 patches marked valid.

    ``perturb`` replaces what the encoder returned at every slot it was told to ignore.
    """
    case = objective_case("ufo_ema")
    objective = case.build().eval()
    config = objective.config
    objective.config = replace(config, masking=replace(config.masking, mask_ratio=mask_ratio))
    model = objective.model
    token_mask = torch.arange(32) < torch.tensor(patch_counts)[:, None]
    tokenize, encode, decode = model.tokenize, model.encode_embedded, objective.decoder.forward
    seen = {}

    def tokenize_with_mask(batch):
        return replace(tokenize(batch), mask=token_mask)

    def encode_and_perturb(batch, **kwargs):
        out = encode(batch, **kwargs)
        seen["encoder_mask"] = batch.mask[:, 1:]
        seen["ids_keep"] = batch.positions[:, 1:] - 1
        if not perturb:
            return out
        noise = 1e3 * torch.randn(out.z.shape, generator=torch.Generator().manual_seed(9))
        return replace(out, z=torch.where(batch.mask.unsqueeze(-1), out.z, noise))

    def decode_and_record(tokens, **kwargs):
        seen["decoder_input"] = tokens
        return decode(tokens, **kwargs)

    model.tokenize = objective.teacher_model.tokenize = tokenize_with_mask
    model.encode_embedded = encode_and_perturb
    objective.decoder.forward = decode_and_record
    out = objective(case.batch())
    return objective, out, token_mask.repeat_interleave(config.masking.num_masks, dim=0), seen


@pytest.mark.parametrize("mask_ratio", [0.5, 0.8])
def test_decoder_gets_the_mask_token_wherever_the_encoder_saw_nothing(mask_ratio):
    objective, out, valid, seen = _run([32, 16, 3], mask_ratio=mask_ratio)
    # Surplus slots exist, or this test checks nothing.
    assert not seen["encoder_mask"].all()
    encoded = torch.zeros_like(valid).scatter(1, seen["ids_keep"], seen["encoder_mask"])
    counts = valid.sum(dim=1)
    expected = [min(max(1, round(n * (1 - mask_ratio))), n - 1) for n in counts.tolist()]
    assert encoded.sum(dim=1).tolist() == expected
    assert not (encoded & ~valid).any()
    is_mask_token = (seen["decoder_input"] == objective.mask_token).all(dim=-1)
    assert torch.equal(is_mask_token, ~encoded)
    # The loss counts exactly the valid patches the encoder did not see.
    assert torch.equal(out.frame_mask, valid & ~encoded)
    expected_loss = F.mse_loss(out.prediction[valid & ~encoded], out.target[valid & ~encoded])
    torch.testing.assert_close(out.frame_loss, expected_loss)


def test_surplus_slots_do_not_change_predictions_or_loss():
    _, clean, _, _ = _run([32, 16, 1])
    _, noisy, _, seen = _run([32, 16, 1], perturb=True)
    assert not seen["encoder_mask"].all()
    assert torch.equal(clean.prediction, noisy.prediction)
    assert torch.equal(clean.loss, noisy.loss)


@pytest.mark.parametrize("patch_counts", [[32, 1, 2], [2, 2, 2], [1, 1, 1]])
def test_short_clips_have_finite_losses_and_gradients(patch_counts):
    objective, out, valid, _ = _run(patch_counts)
    # Every clip with two patches or more has something to predict.
    assert torch.equal(out.frame_mask.any(dim=1), valid.sum(dim=1) >= 2)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in objective.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
