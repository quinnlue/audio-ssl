import pytest
import torch

from audiossl.config import (
    ConstantScalarSchedulerConfig,
    SpanMaskingConfig,
    Wav2Vec2QuantizerConfig,
)
from audiossl.modelling.masking.span import SpanMaskingStrategy
from audiossl.modelling.objectives.wav2vec2.quantizer import GumbelProductQuantizer
from audiossl.modelling.objectives.wav2vec2.scalar_scheduler import build_scalar_scheduler


def test_span_masking_is_deterministic_for_seed():
    strategy = SpanMaskingStrategy(config=SpanMaskingConfig(mask_prob=0.5, mask_length=2))
    valid = torch.ones(2, 12, dtype=torch.bool)
    m1 = strategy.compute_mask(
        shape=(2, 12),
        valid_mask=valid,
        generator=torch.Generator().manual_seed(4),
    )
    m2 = strategy.compute_mask(
        shape=(2, 12),
        valid_mask=valid,
        generator=torch.Generator().manual_seed(4),
    )
    torch.testing.assert_close(m1, m2)
    assert m1.dtype is torch.bool
    assert m1.any()


def test_quantizer_eval_is_deterministic_and_shapes():
    config = Wav2Vec2QuantizerConfig(
        temperature_scheduler=ConstantScalarSchedulerConfig(value=2.0),
        num_groups=2,
        num_vars=4,
        vq_dim=8,
    )
    quantizer = GumbelProductQuantizer(
        input_dim=6,
        config=config,
        temperature_scheduler=build_scalar_scheduler(config.temperature_scheduler),
    )
    quantizer.eval()
    x = torch.randn(2, 5, 6)
    with torch.inference_mode():
        out1 = quantizer(x)
        out2 = quantizer(x)
    torch.testing.assert_close(out1.quantized, out2.quantized)
    assert out1.quantized.shape == (2, 5, 8)
    assert out1.codebook_indices.shape == (2, 5, 2)


@pytest.mark.parametrize("training", [True, False])
def test_quantizer_perplexity_ignores_frames_outside_the_mask(training):
    config = Wav2Vec2QuantizerConfig(
        temperature_scheduler=ConstantScalarSchedulerConfig(value=2.0),
        num_groups=2,
        num_vars=4,
        vq_dim=8,
    )
    quantizer = GumbelProductQuantizer(
        input_dim=6,
        config=config,
        temperature_scheduler=build_scalar_scheduler(config.temperature_scheduler),
    ).train(training)
    x = torch.randn(1, 10, 6, generator=torch.Generator().manual_seed(0))
    padded = torch.cat([x, torch.zeros(1, 90, 6)], dim=1)
    mask = torch.arange(100)[None] < 10

    torch.manual_seed(1)
    out = quantizer(padded, mask)
    torch.manual_seed(1)
    unmasked = quantizer(padded)
    # The mask only selects what is averaged, never what is quantized.
    assert torch.equal(out.quantized, unmasked.quantized)
    codes = torch.nn.functional.one_hot(out.codebook_indices[0, :10], 4).float().mean(0)
    soft = quantizer.weight_proj(x[0]).view(10, 2, 4).softmax(-1).mean(0)
    for actual, probs in ((out.code_perplexity, codes), (out.prob_perplexity, soft)):
        expected = torch.exp(-torch.xlogy(probs, probs).sum(-1)).sum()
        torch.testing.assert_close(actual, expected)


def test_quantizer_rejects_unusable_masks():
    config = Wav2Vec2QuantizerConfig(
        temperature_scheduler=ConstantScalarSchedulerConfig(value=2.0),
        num_groups=2,
        num_vars=4,
        vq_dim=8,
    )
    quantizer = GumbelProductQuantizer(
        input_dim=6,
        config=config,
        temperature_scheduler=build_scalar_scheduler(config.temperature_scheduler),
    )
    x = torch.randn(2, 5, 6)
    with pytest.raises(ValueError, match="batch/time shape"):
        quantizer(x, torch.ones(5, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one"):
        quantizer(x, torch.zeros(2, 5, dtype=torch.bool))
