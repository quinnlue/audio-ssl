"""Offline training parity for the wav2vec 2.0 backbone and quantizer."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from audiossl.integrations.wav2vec2 import make_wav2vec2_base_config
from audiossl.integrations.wav2vec2.porter import port_wav2vec2_state_dict
from audiossl.modelling.model import AudioModel
from audiossl.modelling.objectives.wav2vec2.loss import (
    diversity_loss,
    sample_negatives,
    wav2vec2_contrastive_loss,
)

from testkit.cases import objective_case
from testkit.hf_backbone import compare_hf_backbone
from testkit.parity import assert_training_parity


def _our_config_from_hf(hf_config):
    return make_wav2vec2_base_config(
        d_model=hf_config.hidden_size,
        depth=hf_config.num_hidden_layers,
        num_heads=hf_config.num_attention_heads,
        ffn_dim=hf_config.intermediate_size,
        conv_dim=tuple(hf_config.conv_dim),
        conv_kernel=tuple(hf_config.conv_kernel),
        conv_stride=tuple(hf_config.conv_stride),
        conv_pos_kernel_size=hf_config.num_conv_pos_embeddings,
        conv_pos_groups=hf_config.num_conv_pos_embedding_groups,
        layer_norm_eps=hf_config.layer_norm_eps,
        feature_projection_dropout=hf_config.feat_proj_dropout,
        hidden_dropout=hf_config.hidden_dropout,
        attention_dropout=hf_config.attention_dropout,
    )


def test_backbone_training_matches_hf(
    hf_wav2vec2, hf_w2v2_base_config, parity_dtype, parity_precision,
):
    torch.manual_seed(8)
    hf_w2v2_base_config = deepcopy(hf_w2v2_base_config)
    hf_w2v2_base_config.layer_norm_eps = parity_precision.eps
    ref_model = hf_wav2vec2.modeling.Wav2Vec2Model(hf_w2v2_base_config).to(parity_dtype)
    our_model = AudioModel(_our_config_from_hf(hf_w2v2_base_config)).to(parity_dtype)
    port_wav2vec2_state_dict(ref_model.state_dict(), our_model)
    compare_hf_backbone(
        our_model, ref_model, hf_w2v2_base_config, samples=3000,
        dtype=parity_dtype, precision=parity_precision,
    )


def test_gumbel_quantizer_training_matches_hf(hf_wav2vec2, parity_precision):
    objective = objective_case("wav2vec2").build()
    actual = objective.quantizer.train()
    config = actual.config
    hf_config = hf_wav2vec2.config.Wav2Vec2Config(
        conv_dim=(actual.input_dim,),
        conv_stride=(1,),
        conv_kernel=(3,),
        num_codevector_groups=config.num_groups,
        num_codevectors_per_group=config.num_vars,
        codevector_dim=config.vq_dim,
    )
    reference = hf_wav2vec2.modeling.Wav2Vec2GumbelVectorQuantizer(hf_config).train()
    reference.load_state_dict({
        name: param.detach() for name, param in actual.named_parameters()
    }, strict=True)
    schedule = config.temperature_scheduler

    def actual_forward(step, x):
        torch.manual_seed(70 + step)
        out = actual(x)
        assert out.temperature == reference_temperature(step)
        return torch.cat((out.quantized.flatten(), out.prob_perplexity.view(1)))

    def reference_temperature(step):
        return max(schedule.start * schedule.decay**step, schedule.end)

    def reference_forward(step, x):
        torch.manual_seed(70 + step)
        reference.temperature = reference_temperature(step)
        values, perplexity = reference(x)
        return torch.cat((values.flatten(), perplexity.view(1)))

    assert_training_parity(
        actual, reference,
        actual_forward=actual_forward,
        reference_forward=reference_forward,
        inputs=lambda step: torch.randn(
            2, 5, actual.input_dim, generator=torch.Generator().manual_seed(step)
        ),
        precision=parity_precision,
        after_step=objective.on_after_optimizer_step,
    )


def _hf_pretraining(hf_wav2vec2, objective, logit_temp):
    """HF pretraining model around given encoder outputs, with our quantizer weights."""
    quantizer, project_q = objective.quantizer, objective.project_q
    config = hf_wav2vec2.config.Wav2Vec2Config(
        hidden_size=project_q.out_features,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=4,
        conv_dim=(quantizer.input_dim,),
        conv_stride=(1,),
        conv_kernel=(3,),
        num_feat_extract_layers=1,
        num_conv_pos_embeddings=2,
        num_conv_pos_embedding_groups=1,
        num_codevector_groups=quantizer.num_groups,
        num_codevectors_per_group=quantizer.num_vars,
        codevector_dim=quantizer.vq_dim,
        proj_codevector_dim=project_q.out_features,
        contrastive_logits_temperature=logit_temp,
        diversity_loss_weight=0.1,
        feat_quantizer_dropout=0.0,
    )
    model = hf_wav2vec2.modeling.Wav2Vec2ForPreTraining(config)
    model.quantizer.load_state_dict(dict(quantizer.named_parameters()), strict=True)
    model.project_q.load_state_dict(project_q.state_dict())
    model.project_hid = torch.nn.Identity()
    return model


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize(
    ("num_negatives", "cross_sample_negatives"), [(6, 0), (0, 6), (4, 3)]
)
def test_pretraining_loss_matches_hf(
    hf_wav2vec2, training, num_negatives, cross_sample_negatives,
):
    """Few codes in use, padding, and a clip whose only masked frame has no other target."""
    objective = objective_case("wav2vec2").build()
    quantizer = objective.quantizer.train(training)
    reference = _hf_pretraining(hf_wav2vec2, objective, logit_temp=0.1).train(training)
    reference.quantizer.temperature = quantizer.temperature_scheduler.current_value()

    generator = torch.Generator().manual_seed(3)
    vectors = 20 * torch.randn(2, quantizer.input_dim, generator=generator)
    x = vectors[torch.randint(2, (3, 12), generator=generator)]
    x[1:, 8:] = 0  # padding
    mask = torch.zeros(3, 12, dtype=torch.bool)
    mask[0, 1:9] = mask[1, 2:7] = mask[2, 4] = True
    hidden = torch.randn(3, 12, objective.project_q.out_features, generator=generator)
    ours, theirs = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()

    torch.manual_seed(5)
    quantized = quantizer(x, mask)
    targets = objective.project_q(quantized.quantized)
    draws = {
        "num_negatives": num_negatives, "cross_sample_negatives": cross_sample_negatives,
    }
    loss, logits, _ = wav2vec2_contrastive_loss(
        ours, targets, mask, logit_temp=0.1,
        generator=torch.Generator().manual_seed(9), **draws,
    )
    _, indices = sample_negatives(
        targets, mask, generator=torch.Generator().manual_seed(9), **draws
    )
    perplexity = quantized.prob_perplexity if training else quantized.code_perplexity
    diversity = diversity_loss(quantized.code_perplexity, perplexity, quantized.num_vars)
    (loss + 0.1 * diversity).backward()

    reference.wav2vec2.forward = lambda *_args, **_kwargs: SimpleNamespace(
        last_hidden_state=theirs, extract_features=x, hidden_states=None, attentions=None,
    )
    negative_indices = torch.zeros(3, 12, indices.shape[1], dtype=torch.long)
    negative_indices[mask] = indices
    torch.manual_seed(5)
    out = reference(
        input_values=x[..., 0], mask_time_indices=mask,
        sampled_negative_indices=negative_indices, return_dict=True,
    )
    (out.loss / mask.sum()).backward()

    assert logits[:, 1:].isneginf().any(), "fixture must draw negatives equal to the positive"
    torch.testing.assert_close(loss, out.contrastive_loss / mask.sum())
    torch.testing.assert_close(diversity, out.diversity_loss / mask.sum())
    torch.testing.assert_close(ours.grad, theirs.grad)
    for name, param in reference.quantizer.named_parameters():
        torch.testing.assert_close(
            quantizer.get_parameter(name).grad, param.grad, msg=lambda m, n=name: f"{n}: {m}"
        )
