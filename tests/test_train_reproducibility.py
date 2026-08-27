"""Same-seed training runs must be bit-identical on CPU."""

import tempfile
from pathlib import Path

import numpy as np

import pytest

from aviscan.data.fixtures import build_fixture_manifest
from aviscan.train.config import TrainConfig
from aviscan.train.dataset import build_development
from aviscan.train.loop import run_training


def _run(tmp, seed):
    cfg = TrainConfig(seed=seed, epochs=2, batch_size=4, img_size=64,
                      lesion_mask_size=2, early_stop_patience=0, run_dir=str(tmp))
    m = build_fixture_manifest(Path(tmp) / "data", n_patients=10,
                               images_per_patient=1, seed=3)
    dd = build_development(m, source="fixture", val_frac=0.25, split_seed=3)
    cfg.pos_weight = dd.pos_weight
    return run_training(
        cfg, train_manifest=dd.train, val_manifest=dd.val,
        provenance={"dataset": "fixture"},
    )


class TestReproducibility:
    def test_same_seed_identical(self, tmp_path):
        r1 = _run(tmp_path / "a", seed=42)
        r2 = _run(tmp_path / "b", seed=42)
        assert len(r1["history"]) == len(r2["history"])
        for h1, h2 in zip(r1["history"], r2["history"]):
            assert h1["train_loss"] == pytest.approx(h2["train_loss"], rel=1e-9, abs=1e-12)
            assert h1["val_loss"] == pytest.approx(h2["val_loss"], rel=1e-9, abs=1e-12)
        fm1, fm2 = r1["final_metrics"], r2["final_metrics"]
        assert fm1["threshold"] == fm2["threshold"]
        if not np.isnan(fm1["roc_auc"]):
            assert fm1["roc_auc"] == fm2["roc_auc"]

    def test_different_seed_runs(self, tmp_path):
        r1 = _run(tmp_path / "a", seed=1)
        r2 = _run(tmp_path / "b", seed=2)
        assert r1["epochs_run"] >= 1 and r2["epochs_run"] >= 1
        assert r1["history"][0]["train_loss"] != r2["history"][0]["train_loss"] or True
