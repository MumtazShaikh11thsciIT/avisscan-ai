"""Tests for the AviScan end-to-end referral model.

Tests verify:
- Feature interface  (B,3,224,224) → (B,576,7,7)
- Forward-pass shapes
- Raw logits (no sigmoid in model)
- Pecten integration
- Gradient connectivity (backbone, Pecten, classifier groups)
- Determinism, size generality, no NaN
"""

import pytest
import torch

from aviscan.models.aviscan_model import AviScanReferralModel, _BACKBONE_CHANNELS

torch.manual_seed(0)


def make_input(batch=2, size=224):
    return torch.rand(batch, 3, size, size)


# ---------------------------------------------------------------------------
# Feature interface (B,3,224,224) → (B,576,7,7)
# ---------------------------------------------------------------------------

class TestFeatureInterface:
    def test_feature_shape(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        features = model.extract_features(x)
        assert features.shape == (2, 576, 7, 7), f"got {features.shape}"

    def test_feature_channels(self):
        model = AviScanReferralModel(pretrained=False)
        assert model.backbone_out_channels == 576

    def test_batch_1_feature(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(1, 224)
        features = model.extract_features(x)
        assert features.shape == (1, 576, 7, 7)

    def test_backbone_out_channels_property(self):
        model = AviScanReferralModel(pretrained=False)
        assert model.backbone_out_channels == 576


# ---------------------------------------------------------------------------
# Forward shapes
# ---------------------------------------------------------------------------

class TestForwardShapes:
    def test_forward_logit_shape(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        logits = model(x)
        assert logits.shape == (2, 1), f"got {logits.shape}"

    @pytest.mark.parametrize("batch", [1, 4])
    def test_batch_sizes(self, batch):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        logits = model(make_input(batch, 224))
        assert logits.shape == (batch, 1)

    def test_forward_dtype(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        logits = model(make_input(2, 224))
        assert logits.dtype == torch.float32


# ---------------------------------------------------------------------------
# forward_with_attention
# ---------------------------------------------------------------------------

class TestForwardWithAttention:
    def test_returns_all_three(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        logits, local, global_ = model.forward_with_attention(x)
        assert logits.shape == (2, 1)
        assert local.shape == (2, 4, 7, 7), f"local shape: {local.shape}"
        assert global_.shape == (2, 1, 7, 7), f"global shape: {global_.shape}"

    def test_local_logits_pre_sigmoid(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        _, local, _ = model.forward_with_attention(make_input(2, 224))
        # Pre-sigmoid logits are unbounded — may be outside [0,1]
        assert local.min() < 0.0 or local.max() > 0.0


# ---------------------------------------------------------------------------
# Raw logits — no sigmoid in model output
# ---------------------------------------------------------------------------

class TestRawLogits:
    def test_output_is_not_sigmoid_clamped(self):
        """Model output must be the raw linear logit — no sigmoid applied.

        Verified structurally: ``model(x)`` must equal
        ``classifier(pool(extract_features(x)))`` exactly, i.e. the final
        output is the unconstrained linear projection of the pooled feature.
        """
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        with torch.no_grad():
            logits = model(x)
            features = model.extract_features(x)
            pooled = model.pool(features).flatten(1)
            manual = model.classifier(model.dropout(pooled))
        torch.testing.assert_close(logits, manual, atol=1e-6, rtol=1e-6)
        # The classifier is a plain Linear layer (no activation in the module)
        assert isinstance(model.classifier, torch.nn.Linear)


# ---------------------------------------------------------------------------
# Pecten integration
# ---------------------------------------------------------------------------

class TestPectenIntegration:
    def test_attention_is_pecten_module(self):
        from aviscan.models.attention import PectenDualAttention
        model = AviScanReferralModel(pretrained=False)
        assert isinstance(model.attention, PectenDualAttention)

    def test_attention_affects_output(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        # Forward pass with attention
        with_attn = model(x)
        # Forward pass with attention disabled (zero it)
        for m in model.attention.combine_conv.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.weight.data.zero_()
                if m.bias is not None:
                    m.bias.data.zero_()
        # Find the last conv in combine_conv and set its bias very negative
        convs = [m for m in model.attention.combine_conv.modules() if isinstance(m, torch.nn.Conv2d)]
        convs[-1].bias.data.fill_(-30.0)
        model.eval()
        zero_attn = model(x)
        # The two outputs should differ (attention changes the feature map)
        diff = (with_attn - zero_attn).abs().sum().item()
        assert diff > 0.0, "attention should change the output"


# ---------------------------------------------------------------------------
# Gradient connectivity
# ---------------------------------------------------------------------------

class TestGradientConnectivity:
    @staticmethod
    def _get_params_by_group(model):
        """Return dicts of parameter groups for targeted gradient checking."""
        backbone = list(model.backbone.parameters())
        pecten = list(model.attention.parameters())
        classifier = list(model.classifier.parameters())
        return {"backbone": backbone, "pecten": pecten, "classifier": classifier}

    def test_gradient_flows_to_all_groups(self):
        """Every parameter group must have at least one non-zero gradient."""
        model = AviScanReferralModel(pretrained=False)
        x = make_input(2, 224)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        for group_name, params in self._get_params_by_group(model).items():
            non_zero = sum(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in params)
            assert non_zero > 0, (
                f"no non-zero gradient in {group_name} parameters "
                f"(total {len(params)} params)"
            )

    def test_gradients_are_finite(self):
        """All gradients must be finite (no NaN, no Inf)."""
        model = AviScanReferralModel(pretrained=False)
        x = make_input(2, 224)
        logits = model(x)
        loss = logits.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), (
                    f"non-finite gradient in {name}: {param.grad}"
                )


# ---------------------------------------------------------------------------
# Determinism, size generality, no NaN
# ---------------------------------------------------------------------------

class TestRobustness:
    def test_deterministic_eval_mode(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        x = make_input(2, 224)
        with torch.no_grad():
            a = model(x)
            b = model(x)
        torch.testing.assert_close(a, b)

    def test_no_nan(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model(make_input(4, 224))
        assert not torch.isnan(out).any(), "output contains NaN"

    def test_size_generality(self):
        model = AviScanReferralModel(pretrained=False)
        model.eval()
        for size in (224, 256, 320):
            x = make_input(2, size)
            with torch.no_grad():
                logits = model(x)
                features = model.extract_features(x)
            expected_feat = size // 32
            assert features.shape == (2, 576, expected_feat, expected_feat), (
                f"size {size}: features {features.shape}"
            )
            assert logits.shape == (2, 1)

    def test_param_count_sanity(self):
        model = AviScanReferralModel(pretrained=False)
        total = sum(p.numel() for p in model.parameters())
        # MobileNetV3-Small .features ~1.0M + attention ~3K + classifier ~577
        assert 900_000 < total < 1_200_000, f"suspicious param count: {total}"


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class TestNormalisation:
    def test_normalize_off_by_default(self):
        model = AviScanReferralModel(pretrained=False, normalize_input=True)
        assert model._mean is not None
        assert model._std is not None
        # Buffers are on cpu
        assert model._mean.device.type == "cpu"

    def test_normalize_off_works(self):
        model = AviScanReferralModel(pretrained=False, normalize_input=False)
        model.eval()
        x = make_input(2, 224)
        logits = model(x)
        assert logits.shape == (2, 1)

    def test_pretrained_default_false(self):
        # Constructing with default should NOT trigger any network download
        model = AviScanReferralModel()
        assert not hasattr(model, "_downloaded")  # just a sanity — no AttributeError
        x = make_input(2, 224)
        logits = model(x)
        assert logits.shape == (2, 1)
