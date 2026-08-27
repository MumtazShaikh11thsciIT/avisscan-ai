"""Validation-loop tests on synthetic data."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from aviscan.data.fixtures import build_fixture_manifest
from aviscan.eval.metrics import binary_metrics, roc_auc
from aviscan.models.aviscan_model import AviScanReferralModel
from aviscan.train.config import TrainConfig
from aviscan.train.dataset import build_development, make_train_val_loaders
from aviscan.train.loop import validate_epoch


def _make():
    cfg = TrainConfig(epochs=1, batch_size=4, img_size=64, lesion_mask_size=2)
    td = Path(tempfile.mkdtemp(prefix="aviscan_val_"))
    m = build_fixture_manifest(td, n_patients=16, images_per_patient=1, seed=2)
    dd = build_development(m, source="fixture", val_frac=0.25, split_seed=2)
    return cfg, dd


class TestValidation:
    def test_metrics_keys_and_ranges(self):
        cfg, dd = _make()
        model = AviScanReferralModel(**cfg.model_kwargs())
        model.eval()
        _, vl = make_train_val_loaders(
            dd.train, dd.val, batch_size=cfg.batch_size, seed=cfg.seed,
            size=cfg.img_size, lesion_mask_size=cfg.lesion_mask_size,
        )
        v = validate_epoch(model, vl, cfg, pos_weight=dd.pos_weight,
                           lambda_aux=cfg.lambda_aux)
        assert v["steps"] > 0
        assert np.isfinite(v["loss"])
        assert v["probabilities"].shape == v["targets_np"].shape
        metrics = binary_metrics(v["targets_np"], v["probabilities"])
        cm = metrics["confusion_matrix"]
        assert cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1] == len(v["targets_np"])
        auc = roc_auc(v["targets_np"], v["probabilities"])
        if np.isnan(auc):
            pytest.skip("single-class validation split")
        assert 0.0 <= auc <= 1.0

    def test_validation_deterministic(self):
        cfg, dd = _make()
        model = AviScanReferralModel(**cfg.model_kwargs())
        model.eval()
        _, vl = make_train_val_loaders(
            dd.train, dd.val, batch_size=cfg.batch_size, seed=cfg.seed,
            size=cfg.img_size, lesion_mask_size=cfg.lesion_mask_size,
        )
        v1 = validate_epoch(model, vl, cfg, pos_weight=dd.pos_weight)
        v2 = validate_epoch(model, vl, cfg, pos_weight=dd.pos_weight)
        assert np.array_equal(v1["probabilities"], v2["probabilities"])
        assert v1["loss"] == v2["loss"]
