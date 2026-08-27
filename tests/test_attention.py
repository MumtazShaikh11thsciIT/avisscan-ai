"""Tests for the Pecten dual spatial attention module and lesion-mask handling."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from aviscan.data.manifest import ManifestRecord
from aviscan.models.attention import (
    LESION_TYPES,
    LesionMasks,
    PectenDualAttention,
    lesion_attention_loss,
    load_lesion_masks,
)

torch.manual_seed(0)


def make_feature(batch=2, channels=576, size=7):
    return torch.randn(batch, channels, size, size)


def make_record_with_masks(mask_paths, source="idrid"):
    """Build a ManifestRecord with a lesion_masks metadata dict."""
    return ManifestRecord(
        image_path="images/IDRiD_001.jpg",
        referral_label=1,
        original_label=3,
        patient_id="IDRiD_001",
        source=source,
        metadata={
            "has_lesion_annotations": bool(mask_paths),
            "lesion_masks": {k: str(v) for k, v in mask_paths.items()},
        },
    )


def write_mask(path, size=(16, 16), fill=255, seed=0):
    """Write a binary TIFF mask; fill=0 means an all-zero (lesion-absent) mask."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full(size, fill, dtype=np.uint8)
    if fill == 0:
        pass
    else:
        rng = np.random.default_rng(seed)
        arr[rng.random(size) > 0.5] = 0  # some white, some black
    Image.fromarray(arr).save(path, format="TIFF")
    return path



# ---------------------------------------------------------------------------
# Forward pass: shapes / dtypes
# ---------------------------------------------------------------------------

class TestForwardShapes:
    @pytest.mark.parametrize("batch", [1, 4, 8])
    @pytest.mark.parametrize("channels", [128, 256, 576])
    @pytest.mark.parametrize("size", [3, 7, 14])
    def test_forward_shapes(self, batch, channels, size):
        module = PectenDualAttention(in_channels=channels)
        x = make_feature(batch, channels, size)
        out = module(x)
        assert out.shape == (batch, channels, size, size)

    @pytest.mark.parametrize("size", [3, 7, 14])
    def test_forward_with_attention_shapes(self, size):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, size)
        out, local_logits, global_map = module.forward_with_attention(x)
        assert out.shape == (2, 576, size, size)
        assert local_logits.shape == (2, 4, size, size)
        assert global_map.shape == (2, 1, size, size)

    def test_local_logits_pre_sigmoid(self):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, 7)
        _, local_logits, _ = module.forward_with_attention(x)
        # Pre-sigmoid logits are unbounded — they are NOT in [0,1]
        assert local_logits.min() < 0.0 or local_logits.max() > 1.0

    def test_attention_maps_in_range(self):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, 7)
        _, local_logits, global_map = module.forward_with_attention(x)
        local_sigmoid = torch.sigmoid(local_logits)
        assert local_sigmoid.min() >= 0.0 and local_sigmoid.max() <= 1.0
        assert global_map.min() >= 0.0 and global_map.max() <= 1.0

    def test_deterministic_same_input_same_output(self):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, 7)
        out1 = module(x)
        out2 = module(x)
        torch.testing.assert_close(out1, out2)

    def test_no_nan_on_random_input(self):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(4, 576, 7)
        out = module(x)
        assert not torch.isnan(out).any()

    def test_param_count_small(self):
        module = PectenDualAttention(in_channels=576)
        n_params = sum(p.numel() for p in module.parameters())
        assert n_params < 100_000


# ---------------------------------------------------------------------------
# Residual behavior
# ---------------------------------------------------------------------------

class TestResidual:
    def test_zero_attention_preserves_input(self):
        module = PectenDualAttention(in_channels=8)
        x = make_feature(1, 8, 7)
        # Force attention -> 0: zero all combine weights AND push the final
        # conv bias very negative so sigmoid(logits) -> ~0.
        convs = [m for m in module.combine_conv.modules() if isinstance(m, torch.nn.Conv2d)]
        for m in convs:
            m.weight.data.zero_()
            if m.bias is not None:
                m.bias.data.zero_()
        convs[-1].bias.data.fill_(-30.0)
        out = module(x)
        torch.testing.assert_close(out, x, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# load_lesion_masks: availability contract
# ---------------------------------------------------------------------------

class TestLoadLesionMasks:
    def test_all_keys_present_all_available(self, tmp_path):
        paths = {}
        for lt in LESION_TYPES:
            paths[lt] = write_mask(tmp_path / f"IDRiD_001_{lt}.tif", fill=255)
        rec = make_record_with_masks(paths)
        lm = load_lesion_masks(rec, size=8)
        assert lm.available.shape == (4,)
        assert lm.available.all()
        assert lm.masks.shape == (4, 8, 8)

    def test_all_zero_mask_is_available_true(self, tmp_path):
        # KEY SEMANTIC: an all-zero decoded mask is still a valid annotation.
        paths = {}
        for lt in LESION_TYPES:
            paths[lt] = write_mask(tmp_path / f"IDRiD_001_{lt}.tif", fill=0)
        rec = make_record_with_masks(paths)
        lm = load_lesion_masks(rec, size=8)
        assert lm.available.all(), "all-zero masks must still be available=True"
        assert lm.masks.sum() == 0.0

    def test_missing_key_is_unavailable(self, tmp_path):
        # Only MA present; HE, EX, SE absent.
        paths = {"MA": write_mask(tmp_path / "IDRiD_001_MA.tif", fill=255)}
        rec = make_record_with_masks(paths)
        lm = load_lesion_masks(rec, size=8)
        assert lm.available[0] == True   # noqa: E712
        assert not lm.available[1:].any()  # HE, EX, SE unavailable

    def test_no_masks_at_all(self, tmp_path):
        rec = ManifestRecord(
            image_path="x.jpg", referral_label=0, source="idrid",
            metadata={},  # no has_lesion_annotations, no lesion_masks
        )
        lm = load_lesion_masks(rec, size=8)
        assert not lm.available.any()
        assert lm.masks.sum() == 0.0

    def test_od_is_never_included(self, tmp_path):
        # OD present but must be ignored (not in LESION_TYPES)
        od_path = write_mask(tmp_path / "IDRiD_001_OD.tif", fill=255)
        rec = make_record_with_masks({"OD": od_path})
        lm = load_lesion_masks(rec, size=8)
        assert not lm.available.any(), "OD must not count as a supervised lesion"

    def test_binarization_threshold(self, tmp_path):
        # Masks with low-intensity pixels must binarize to 0/1
        path = tmp_path / "m.tif"
        arr = np.array([[0, 10, 200, 255]], dtype=np.uint8)
        Image.fromarray(arr).save(path, format="TIFF")
        rec = make_record_with_masks({"MA": path})
        lm = load_lesion_masks(rec, size=4)
        mask = lm.masks[0]
        assert mask.max() <= 1.0
        assert mask.min() >= 0.0

    def test_device_move(self, tmp_path):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        paths = {"MA": write_mask(tmp_path / "IDRiD_001_MA.tif", fill=255)}
        rec = make_record_with_masks(paths)
        lm = load_lesion_masks(rec, size=8, device=torch.device("cuda"))
        assert lm.masks.device.type == "cuda"
        assert lm.available.device.type == "cuda"

    def test_resize_shape(self, tmp_path):
        paths = {lt: write_mask(tmp_path / f"IDRiD_001_{lt}.tif", fill=255) for lt in LESION_TYPES}
        rec = make_record_with_masks(paths)
        for size in (7, 14, 32):
            lm = load_lesion_masks(rec, size=size)
            assert lm.masks.shape == (4, size, size)


# ---------------------------------------------------------------------------
# lesion_attention_loss
# ---------------------------------------------------------------------------

class TestLesionAttentionLoss:
    def test_loss_scalar_positive(self):
        pred = torch.randn(2, 4, 7, 7)
        target = torch.rand(2, 4, 7, 7)
        available = torch.ones(2, 4, dtype=torch.bool)
        loss = lesion_attention_loss(pred, target, available)
        assert loss.dim() == 0
        assert loss.item() >= 0.0

    def test_all_zero_target_negative_supervision(self):
        # KEY SEMANTIC: valid all-zero mask must contribute negative supervision
        pred = torch.ones(1, 1, 7, 7) * 5.0  # confident positive prediction
        target = torch.zeros(1, 1, 7, 7)     # lesion absent (valid annotation)
        available = torch.ones(1, 1, dtype=torch.bool)
        loss = lesion_attention_loss(pred, target, available)
        # BCE(pred=5, target=0) is a large positive value
        expected = F.binary_cross_entropy_with_logits(pred, target)
        torch.testing.assert_close(loss, expected)

    def test_unavailable_channel_excluded(self):
        # KEY SEMANTIC: unavailable channel contributes zero to numerator AND denominator
        pred = torch.randn(1, 4, 7, 7)
        target = torch.rand(1, 4, 7, 7)
        available = torch.tensor([[True, True, False, False]])
        loss_with = lesion_attention_loss(pred, target, available)
        # Recompute manually: only channels 0,1 contribute
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        manual = bce[0, :2].mean()
        torch.testing.assert_close(loss_with, manual)

    def test_missing_channel_has_zero_weight(self):
        # Same prediction, different target on unavailable channel -> identical loss
        pred = torch.randn(1, 1, 7, 7)
        available = torch.tensor([[False]])
        loss_a = lesion_attention_loss(pred, torch.zeros_like(pred), available)
        loss_b = lesion_attention_loss(pred, torch.ones_like(pred), available)
        assert loss_a.item() == 0.0
        assert loss_b.item() == 0.0

    def test_all_unavailable_returns_zero(self):
        pred = torch.randn(2, 4, 7, 7)
        target = torch.rand(2, 4, 7, 7)
        available = torch.zeros(2, 4, dtype=torch.bool)
        loss = lesion_attention_loss(pred, target, available)
        assert loss.item() == 0.0

    def test_mixed_batch_manual_comparison(self):
        pred = torch.randn(2, 4, 7, 7)
        target = torch.rand(2, 4, 7, 7)
        available = torch.tensor(
            [[True, True, False, True],
             [False, True, True, False]],
            dtype=torch.bool,
        )
        loss = lesion_attention_loss(pred, target, available)
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        # weight map
        w = available.view(2, 4, 1, 1).float().expand_as(bce)
        manual = (bce * w).sum() / w.sum()
        torch.testing.assert_close(loss, manual)

    def test_gradient_flows(self):
        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, 7)
        _, local_logits, _ = module.forward_with_attention(x)
        target = torch.rand(2, 4, 7, 7)
        available = torch.ones(2, 4, dtype=torch.bool)
        loss = lesion_attention_loss(local_logits, target, available)
        loss.backward()
        grads = [p.grad for p in module.local_conv.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(g.abs().sum() > 0 for g in grads)


# ---------------------------------------------------------------------------
# Integration: manifest record -> masks -> loss
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_end_to_end(self, tmp_path):
        paths = {
            lt: write_mask(tmp_path / f"IDRiD_001_{lt}.tif",
                           fill=255 if i < 2 else 0)
            for i, lt in enumerate(LESION_TYPES)
        }
        rec = make_record_with_masks(paths)
        lm = load_lesion_masks(rec, size=7)

        module = PectenDualAttention(in_channels=576)
        x = make_feature(2, 576, 7)
        _, local_logits, _ = module.forward_with_attention(x)

        # Expand single-record masks to batch of 2
        batch_masks = lm.masks.unsqueeze(0).expand(2, -1, -1, -1)
        batch_avail = lm.available.unsqueeze(0).expand(2, -1)
        loss = lesion_attention_loss(local_logits, batch_masks, batch_avail)
        assert loss.dim() == 0
        assert loss.item() >= 0.0

    def test_missing_masks_zero_supervision(self, tmp_path):
        # Record with NO lesion annotations -> loss must be 0.0
        rec = ManifestRecord(image_path="x.jpg", referral_label=0, source="idrid",
                             metadata={})
        lm = load_lesion_masks(rec, size=7)
        module = PectenDualAttention(in_channels=576)
        _, local_logits, _ = module.forward_with_attention(make_feature(1, 576, 7))
        loss = lesion_attention_loss(local_logits, lm.masks.unsqueeze(0),
                                     lm.available.unsqueeze(0))
        assert loss.item() == 0.0
