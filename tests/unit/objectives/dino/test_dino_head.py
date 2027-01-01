from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from audiossl.config import DINOHeadConfig
from audiossl.modelling.core.initialization import initialize_linear
from audiossl.modelling.objectives.dino.head import DINOHead
from audiossl.modelling.registry import build_activation


def _config(**overrides) -> DINOHeadConfig:
    values = {
        "depth": 2,
        "hidden_dim": 16,
        "bottleneck_dim": 6,
        "num_prototypes": 13,
        "activation": "gelu",
    }
    values.update(overrides)
    return DINOHeadConfig(**values)


def _initialized_prototype_weight(
    *, input_dim: int, config: DINOHeadConfig, seed: int
) -> torch.Tensor:
    """Replay DINOHead construction up to the prototype Linear, without weight_norm."""
    torch.manual_seed(seed)
    if config.depth == 1:
        final_body = nn.Linear(input_dim, config.bottleneck_dim)
        initialize_linear(final_body, config.initialization)
    else:
        previous = input_dim
        for _ in range(config.depth - 1):
            hidden = nn.Linear(previous, config.hidden_dim)
            initialize_linear(hidden, config.initialization)
            build_activation(config.activation)
            nn.Dropout(config.dropout_p)
            previous = config.hidden_dim
        bottleneck = nn.Linear(previous, config.bottleneck_dim)
        initialize_linear(bottleneck, config.initialization)
    prototypes = nn.Linear(config.bottleneck_dim, config.num_prototypes, bias=False)
    initialize_linear(prototypes, config.initialization)
    return prototypes.weight.detach().clone()


class DINOHeadTests(unittest.TestCase):
    def test_shape_contract(self) -> None:
        torch.manual_seed(0)
        head = DINOHead(input_dim=8, config=_config())

        out = head(torch.randn(5, 8))

        self.assertEqual(out.shape, (5, 13))

    def test_pre_prototype_features_are_l2_normalized(self) -> None:
        torch.manual_seed(0)
        head = DINOHead(input_dim=8, config=_config())

        features = head.forward_features(torch.randn(5, 8))

        torch.testing.assert_close(features.norm(dim=-1), torch.ones(5))

    def test_weight_norm_scale_is_frozen(self) -> None:
        head = DINOHead(input_dim=8, config=_config())

        self.assertFalse(head.prototypes.weight_g.requires_grad)
        self.assertTrue(head.prototypes.weight_v.requires_grad)

    def test_prototype_rows_have_unit_norm_after_construction(self) -> None:
        for num_prototypes in (1, 13, 64, 256):
            with self.subTest(num_prototypes=num_prototypes):
                torch.manual_seed(0)
                head = DINOHead(
                    input_dim=8, config=_config(num_prototypes=num_prototypes)
                )
                effective = (
                    F.normalize(head.prototypes.weight_v, dim=-1) * head.prototypes.weight_g
                )
                torch.testing.assert_close(effective.norm(dim=-1), torch.ones(num_prototypes))
                torch.testing.assert_close(
                    head.prototypes.weight_g, torch.ones_like(head.prototypes.weight_g)
                )

    def test_logits_are_cosine_similarities(self) -> None:
        torch.manual_seed(0)
        head = DINOHead(input_dim=8, config=_config(num_prototypes=64))
        inputs = torch.randn(7, 8)
        logits = head(inputs)
        features = head.forward_features(inputs)
        cosine = features @ F.normalize(head.prototypes.weight_v, dim=-1).t()

        self.assertTrue(torch.all(logits <= 1.0 + 1e-6))
        self.assertTrue(torch.all(logits >= -1.0 - 1e-6))
        torch.testing.assert_close(logits, cosine)

    def test_weight_g_gets_no_gradient_and_survives_weight_decay(self) -> None:
        torch.manual_seed(0)
        head = DINOHead(input_dim=8, config=_config())
        before = head.prototypes.weight_g.detach().clone()
        optimizer = torch.optim.AdamW(
            (parameter for parameter in head.parameters() if parameter.requires_grad),
            lr=0.1,
            weight_decay=0.2,
        )

        loss = head(torch.randn(5, 8)).square().mean()
        loss.backward()
        self.assertIsNone(head.prototypes.weight_g.grad)
        optimizer.step()

        torch.testing.assert_close(head.prototypes.weight_g, before)
        effective = F.normalize(head.prototypes.weight_v, dim=-1) * head.prototypes.weight_g
        torch.testing.assert_close(
            effective.norm(dim=-1), torch.ones(head.config.num_prototypes)
        )

    def test_prototype_weight_v_matches_linear_initialization(self) -> None:
        torch.manual_seed(3)
        head = DINOHead(input_dim=8, config=_config())
        expected_v = _initialized_prototype_weight(input_dim=8, config=_config(), seed=3)

        torch.testing.assert_close(head.prototypes.weight_v, expected_v)

    def test_loaded_prototype_norms_are_restored_and_used(self) -> None:
        torch.manual_seed(0)
        source = DINOHead(input_dim=8, config=_config())
        other_norms = torch.linspace(0.25, 1.75, source.config.num_prototypes).unsqueeze(
            1
        )
        state = source.state_dict()
        state["prototypes.weight_g"] = other_norms.clone()

        loaded = DINOHead(input_dim=8, config=_config())
        loaded.load_state_dict(state)

        torch.testing.assert_close(loaded.prototypes.weight_g, other_norms)
        features_in = torch.randn(4, 8)
        features = loaded.forward_features(features_in)
        expected_weight = F.normalize(loaded.prototypes.weight_v, dim=-1) * other_norms
        torch.testing.assert_close(loaded(features_in), F.linear(features, expected_weight))
        loaded_effective = (
            F.normalize(loaded.prototypes.weight_v, dim=-1) * loaded.prototypes.weight_g
        )
        torch.testing.assert_close(
            loaded_effective.norm(dim=-1), other_norms.squeeze(1)
        )

    def test_invalid_input_rank_fails(self) -> None:
        head = DINOHead(input_dim=8, config=_config())

        with self.assertRaisesRegex(ValueError, "rank-2"):
            head(torch.randn(2, 3, 8))


if __name__ == "__main__":
    unittest.main()
