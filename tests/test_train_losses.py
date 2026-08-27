"""Unit tests for aviscan.train.losses."""

import pytest
import torch
import torch.nn.functional as F

from aviscan.models.attention import lesion_attention_loss
from aviscan.train.losses import (
    combined_referral_lesion_loss,
    pos_weight_from_counts,
    referral_loss,
)


class TestPosWeightFromCounts:
    def test_ratio(self):
        assert pos_weight_from_counts(265, 148) == pytest.approx(265 / 148)

    def test_no_positives(self):
        assert pos_weight_from_counts(10, 0) == 1.0

    def test_no_negatives(self):
        assert pos_weight_from_counts(0, 10) == 1.0


class TestReferralLoss:
    def test_matches_manual(self):
        logits = torch.tensor([[0.7], [-1.2], [0.1]])
        targets = torch.tensor([1, 0, 1])
        got = referral_loss(logits, targets)
        expected = F.binary_cross_entropy_with_logits(
            logits, targets.float().unsqueeze(1)
        )
        assert torch.allclose(got, expected, atol=1e-6)

    def test_pos_weight_matches_manual(self):
        logits = torch.tensor([[0.7], [-1.2]])
        targets = torch.tensor([1, 0])
        got = referral_loss(logits, targets, pos_weight=2.5)
        expected = F.binary_cross_entropy_with_logits(
            logits, targets.float().unsqueeze(1), pos_weight=torch.tensor(2.5)
        )
        assert torch.allclose(got, expected, atol=1e-6)

    def test_pos_weight_increases_positive_cost(self):
        logits = torch.tensor([[-2.0]])
        targets = torch.tensor([1])
        plain = referral_loss(logits, targets)
        weighted = referral_loss(logits, targets, pos_weight=5.0)
        assert weighted.item() > plain.item()

    def test_accepts_raw_logits(self):
        logits = torch.tensor([[5.0], [-5.0]])
        targets = torch.tensor([1, 0])
        assert torch.isfinite(referral_loss(logits, targets))


class TestLesionAvailabilitySemantics:
    def _inputs(self):
        torch.manual_seed(0)
        pred = torch.randn(2, 4, 2, 2)
        target = torch.zeros(2, 4, 2, 2)
        target[0, 0] = 1.0
        return pred, target

    def test_absent_channels_excluded_from_num_and_denom(self):
        pred, target = self._inputs()
        available = torch.tensor(
            [[True, False, False, False], [False, False, False, False]]
        )
        loss = lesion_attention_loss(pred, target, available)
        expected = F.binary_cross_entropy_with_logits(
            pred[0:1, 0:1], target[0:1, 0:1], reduction="mean"
        )
        assert torch.allclose(loss, expected, atol=1e-6)

    def test_present_zero_mask_is_valid_negative(self):
        pred, target = self._inputs()
        available = torch.tensor(
            [[False, False, False, False], [False, True, False, False]]
        )
        loss = lesion_attention_loss(pred, target, available)
        expected = F.binary_cross_entropy_with_logits(
            pred[1:2, 1:2], target[1:2, 1:2], reduction="mean"
        )
        assert torch.allclose(loss, expected, atol=1e-6)
        assert expected.item() > 0.0  # genuine negative supervision

    def test_all_unavailable_is_zero(self):
        pred, target = self._inputs()
        available = torch.zeros(2, 4, dtype=torch.bool)
        assert lesion_attention_loss(pred, target, available).item() == 0.0


class TestCombined:
    def test_combined_equation(self):
        torch.manual_seed(1)
        logits = torch.randn(2, 1)
        targets = torch.tensor([1, 0])
        local = torch.randn(2, 4, 2, 2)
        masks = torch.zeros(2, 4, 2, 2)
        available = torch.tensor(
            [[True, True, False, False], [False, False, False, False]]
        )
        lam = 0.25
        total, main, aux = combined_referral_lesion_loss(
            logits, targets, local, masks, available, pos_weight=2.0, lambda_aux=lam
        )
        expected_main = referral_loss(logits, targets, pos_weight=2.0)
        expected_aux = lesion_attention_loss(local, masks, available)
        assert torch.allclose(main, expected_main, atol=1e-6)
        assert torch.allclose(aux, expected_aux, atol=1e-6)
        assert torch.allclose(total, expected_main + lam * expected_aux, atol=1e-6)

    def test_lambda_zero_disables_aux(self):
        torch.manual_seed(1)
        logits = torch.randn(2, 1)
        targets = torch.tensor([1, 0])
        local = torch.randn(2, 4, 2, 2)
        masks = torch.zeros(2, 4, 2, 2)
        available = torch.ones(2, 4, dtype=torch.bool)
        total, main, aux = combined_referral_lesion_loss(
            logits, targets, local, masks, available, lambda_aux=0.0
        )
        assert torch.allclose(total, main, atol=1e-6)
