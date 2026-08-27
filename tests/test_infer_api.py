"""Phase 8 inference API tests (synthetic, no real data required)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from aviscan.data.fixtures import build_fixture_manifest
from aviscan.data.loading import preprocess_image
from aviscan.infer.api import InferenceModel, load_inference_model
from aviscan.models.aviscan_model import AviScanReferralModel
from aviscan.train.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from aviscan.train.config import TrainConfig


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A small checkpoint with a stored threshold built from a real model."""
    tmp = tmp_path_factory.mktemp("ckpt")
    cfg = TrainConfig(epochs=1, img_size=224, lesion_mask_size=7)
    model = AviScanReferralModel(**cfg.model_kwargs())
    model.eval()
    path = tmp / "best.pt"
    save_checkpoint(path, epoch=0, global_step=0, model=model, optimizer=None,
                    scheduler=None, config=cfg, threshold=0.6,
                    best_val_metrics={"roc_auc": 0.7})
    return path


@pytest.fixture(scope="module")
def fixture_image(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("img")
    m = build_fixture_manifest(tmp / "data", n_patients=1, images_per_patient=1, seed=3)
    return Path(m[0].image_path)


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("man")
    return build_fixture_manifest(tmp / "data", n_patients=4, images_per_patient=1, seed=4)


class TestLoadInferenceModel:
    def test_loads_from_checkpoint(self, checkpoint):
        m = load_inference_model(checkpoint)
        assert isinstance(m, InferenceModel)
        assert m.threshold == 0.6  # stored checkpoint threshold
        assert m.model.training is False  # eval mode

    def test_threshold_override(self, checkpoint):
        m = load_inference_model(checkpoint, threshold=0.3)
        assert m.threshold == 0.3

    def test_missing_checkpoint_raises(self, tmp_path):
        with pytest.raises(CheckpointError):
            load_inference_model(tmp_path / "nope.pt")


class TestPredictImage:
    def test_result_keys_and_range(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        r = m.predict_image(fixture_image)
        assert set(r.keys()) == {"logit", "probability", "referral", "threshold"}
        assert 0.0 <= r["probability"] <= 1.0
        assert r["referral"] == (r["probability"] >= r["threshold"])
        assert r["threshold"] == 0.6

    def test_pil_input(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        pil = Image.open(fixture_image)
        r = m.predict_image(pil)
        assert set(r.keys()) == {"logit", "probability", "referral", "threshold"}

    def test_ndarray_hwc_uint8(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        arr = np.array(Image.open(fixture_image))  # (H, W, 3) uint8
        r = m.predict_image(arr)
        assert 0.0 <= r["probability"] <= 1.0

    def test_ndarray_chw_float(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        arr = np.array(Image.open(fixture_image)).transpose(2, 0, 1).astype(np.float32) / 255.0
        r = m.predict_image(arr)
        assert 0.0 <= r["probability"] <= 1.0


class TestPredictBatch:
    def test_shapes_and_range(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        imgs = torch.stack(
            [preprocess_image(fixture_image, size=(224, 224), to_tensor=True) for _ in range(3)]
        )
        out = m.predict_batch(imgs)
        assert out["logits"].shape == (3,)
        assert out["probabilities"].shape == (3,)
        assert out["referrals"].shape == (3,)
        assert out["probabilities"].min() >= 0.0
        assert out["probabilities"].max() <= 1.0
        assert torch.equal(out["referrals"], out["probabilities"] >= m.threshold)

    def test_invalid_shape_raises(self, checkpoint):
        m = load_inference_model(checkpoint)
        with pytest.raises(ValueError):
            m.predict_batch(torch.randn(3, 224, 224))


class TestPredictManifest:
    def test_manifest_prediction(self, checkpoint, manifest):
        m = load_inference_model(checkpoint)
        results = m.predict_manifest(manifest, batch_size=2)
        assert len(results) == len(manifest)
        for r in results:
            assert "image_path" in r
            assert 0.0 <= r["probability"] <= 1.0
            assert r["referral"] == (r["probability"] >= r["threshold"])

    def test_batch_size_1(self, checkpoint, manifest):
        m = load_inference_model(checkpoint)
        results = m.predict_manifest(manifest, batch_size=1)
        assert len(results) == len(manifest)


class TestParityAndEvalMode:
    def test_inference_matches_direct_model(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        ck = load_checkpoint(checkpoint)
        cfg = TrainConfig.from_dict(ck["config"])
        model = AviScanReferralModel(**cfg.model_kwargs())
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        x = preprocess_image(fixture_image, size=(224, 224), to_tensor=True).unsqueeze(0)
        with torch.no_grad():
            direct = model(x)
        r = m.predict_image(fixture_image)
        assert abs(float(direct[0, 0]) - r["logit"]) < 1e-6

    def test_eval_mode_used(self, checkpoint):
        m = load_inference_model(checkpoint)
        assert m.model.training is False


class TestAttentionMap:
    def test_attention_map_shapes(self, checkpoint, fixture_image):
        m = load_inference_model(checkpoint)
        attn = m.attention_map(fixture_image)
        assert set(attn.keys()) == {"local_logits", "global_map"}
        assert attn["local_logits"].shape == (1, 4, 7, 7)
        assert attn["global_map"].shape == (1, 1, 7, 7)
