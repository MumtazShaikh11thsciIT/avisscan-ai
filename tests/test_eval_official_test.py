"""Phase 8 official IDRiD test-set evaluation — report-only and gated.

Skips cleanly when AVISCAN_IDRID_ROOT is unavailable. The official test set
is never used for training; it is evaluated report-only here.
"""

import os

import pytest

from aviscan.data.datasets import load_idrid

pytestmark = pytest.mark.skipif(
    not os.environ.get("AVISCAN_IDRID_ROOT"),
    reason="AVISCAN_IDRID_ROOT not set (no real IDRiD data available)",
)


def test_official_test_evaluation_report_only(tmp_path):
    from aviscan.eval.evaluate import evaluate_checkpoint
    from aviscan.models.aviscan_model import AviScanReferralModel
    from aviscan.train.checkpoint import save_checkpoint
    from aviscan.train.config import TrainConfig

    root = os.environ["AVISCAN_IDRID_ROOT"]
    manifest = load_idrid(root)
    official_test = manifest.filter(lambda r: r.metadata.get("official_split") == "test")
    assert len(official_test) == 103

    cfg = TrainConfig(epochs=1)
    model = AviScanReferralModel(**cfg.model_kwargs())
    model.eval()
    ckpt = tmp_path / "best.pt"
    save_checkpoint(ckpt, epoch=0, global_step=0, model=model, optimizer=None,
                    scheduler=None, config=cfg, threshold=0.5)
    report = evaluate_checkpoint(ckpt, official_test, source="idrid", batch_size=8)
    assert report["n_images"] == 103
    assert "metrics" in report


def test_official_test_never_in_training():
    from aviscan.train.dataset import build_idrid_development_manifest

    root = os.environ["AVISCAN_IDRID_ROOT"]
    dd = build_idrid_development_manifest(root, val_frac=0.2)
    dev_paths = {r.image_path for r in dd.train} | {r.image_path for r in dd.val}
    test_paths = {r.image_path for r in dd.official_test}
    assert not (dev_paths & test_paths)
    assert len(dd.official_test) == 103
