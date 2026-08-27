"""Real-IDRiD training tests — gated behind AVISCAN_IDRID_ROOT.

These tests are skipped unless real IDRiD data is configured. Nothing is
ever downloaded; if the dataset is absent the whole module skips.
"""

import os

import pytest

from aviscan.train.dataset import build_idrid_development_manifest

pytestmark = pytest.mark.skipif(
    not os.environ.get("AVISCAN_IDRID_ROOT"),
    reason="AVISCAN_IDRID_ROOT not set (no real IDRiD data available)",
)


def test_real_idrid_development_counts():
    root = os.environ["AVISCAN_IDRID_ROOT"]
    dd = build_idrid_development_manifest(root, val_frac=0.2)
    assert dd.stats["n_official_test"] == 103
    assert dd.stats["n_train"] + dd.stats["n_val"] == 413
    assert dd.stats["train_distribution"]["n_pos"] > 0
    assert dd.stats["train_distribution"]["n_neg"] > 0


def test_real_idrid_single_step():
    import torch

    from aviscan.models.aviscan_model import AviScanReferralModel
    from aviscan.train.config import TrainConfig
    from aviscan.train.dataset import make_train_val_loaders
    from aviscan.train.loop import train_epoch

    root = os.environ["AVISCAN_IDRID_ROOT"]
    dd = build_idrid_development_manifest(root, val_frac=0.2)
    cfg = TrainConfig(epochs=1, batch_size=8, img_size=224, lesion_mask_size=7,
                      early_stop_patience=0)
    model = AviScanReferralModel(**cfg.model_kwargs())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    tr, _ = make_train_val_loaders(
        dd.train, dd.val, batch_size=cfg.batch_size, seed=cfg.seed,
        size=cfg.img_size, lesion_mask_size=cfg.lesion_mask_size,
    )
    stats = train_epoch(model, tr, opt, cfg, pos_weight=dd.pos_weight,
                        lambda_aux=cfg.lambda_aux)
    assert stats["steps"] > 0
    assert stats["loss"] > 0
