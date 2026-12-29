import pytest
import torch

from audiossl.modelling.objectives.components import GradMultiply as _GradMultiply
from audiossl.modelling.objectives.wav2vec2.loss import (
    diversity_loss,
    feature_penalty,
    sample_negatives,
    wav2vec2_contrastive_loss,
)


def test_diversity_loss_matches_formula():
    loss = diversity_loss(torch.tensor(3.0), torch.tensor(6.0), 10)
    torch.testing.assert_close(loss, torch.tensor(0.4))


def test_feature_penalty_is_l2_mean():
    x = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    torch.testing.assert_close(feature_penalty(x), x.pow(2).mean())


def test_grad_multiply_scales_backward_only():
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    y = _GradMultiply.apply(x, 0.25)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.25))


def test_contrastive_loss_shapes_and_zero_targets():
    generator = torch.Generator().manual_seed(0)
    encoder = torch.randn(2, 4, 8, generator=generator)
    quantized = torch.randn(2, 4, 8, generator=generator)
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    loss, logits, targets = wav2vec2_contrastive_loss(
        encoder,
        quantized,
        mask,
        num_negatives=2,
        logit_temp=0.1,
        generator=torch.Generator().manual_seed(1),
    )
    assert loss.ndim == 0
    assert logits.shape == (4, 3)
    torch.testing.assert_close(targets, torch.zeros(4, dtype=torch.long))


def test_negatives_equal_to_the_positive_are_excluded():
    codes = torch.eye(8)[:2]
    quantized = codes[torch.arange(20) % 2][None]
    mask = torch.ones(1, 20, dtype=torch.bool)
    loss, logits, _ = wav2vec2_contrastive_loss(
        quantized, quantized, mask, num_negatives=10, logit_temp=0.1,
        generator=torch.Generator().manual_seed(0),
    )
    # The codes are orthogonal: the positive scores 1 / 0.1, a real negative 0.
    assert logits[:, 1:].isneginf().any()
    assert ((logits[:, 1:] == 0) | logits[:, 1:].isneginf()).all()
    assert loss < 0.001


@pytest.mark.parametrize("draws", [(5, 0), (0, 5), (5, 5)])
@pytest.mark.parametrize("num_masked", [1, 4])
def test_loss_is_finite_when_every_negative_equals_the_positive(draws, num_masked):
    encoder = torch.randn(1, 6, 8, generator=torch.Generator().manual_seed(0)).requires_grad_()
    quantized = torch.ones(1, 6, 8, requires_grad=True)
    mask = torch.arange(6)[None] < num_masked
    loss, logits, _ = wav2vec2_contrastive_loss(
        encoder, quantized, mask,
        num_negatives=draws[0], cross_sample_negatives=draws[1], logit_temp=0.1,
        generator=torch.Generator().manual_seed(1),
    )
    loss.backward()
    assert logits[:, 1:].isneginf().all()
    assert loss == 0
    assert torch.equal(encoder.grad, torch.zeros_like(encoder))
    assert torch.equal(quantized.grad, torch.zeros_like(quantized))


def test_negatives_come_from_other_masked_frames():
    quantized = torch.arange(100.0).view(2, 50, 1)
    mask = torch.zeros(2, 50, dtype=torch.bool)
    mask[0, 5:15] = mask[1, 2:6] = True
    negatives, indices = sample_negatives(
        quantized, mask, num_negatives=200, cross_sample_negatives=400,
        generator=torch.Generator().manual_seed(0),
    )
    # Values are flat positions, so both returns name the frame that was drawn.
    assert torch.equal(negatives.squeeze(-1), indices.float())
    masked = set(range(5, 15)) | set(range(52, 56))
    for position, row in zip(sorted(masked), indices.tolist(), strict=True):
        own_clip = {p for p in masked if p // 50 == position // 50}
        assert set(row[:200]) == own_clip - {position}
        assert set(row[200:]) == masked - {position}
