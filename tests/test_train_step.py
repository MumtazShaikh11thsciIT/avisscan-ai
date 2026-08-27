"""One training step on synthetic data: gradients flow, loss is finite."""

import tempfile
from pathlib import Path

import torch

from aviscan.data.fixtures import build_fixture_manifest
from aviscan.models.attention import lesion_attention_loss
from aviscan.models.aviscan_model import AviScanReferralModel
from aviscan.train.config import TrainConfig
from aviscan.train.dataset import build_development, make_train_val_loaders
from aviscan.train.loop import train_epoch


def _make(n_patients=8):
    cfg = TrainConfig(epochs=1, batch_size=4, img_size=64, lesion_mask_size=2,
                      early_stop_patience=0)
    td = Path(tempfile.mkdtemp(prefix="aviscan_step_"))
    m = build_fixture_manifest(td, n_patients=n_patients, images_per_patient=1, seed=1)
    dd = build_development(m, source="fixture", val_frac=0.25, split_seed=1)
    return cfg, dd


class TestTrainStep:
    def test_step_updates_weights_and_gradients(self):
        cfg, dd = _make()
        model = AviScanReferralModel(**cfg.model_kwargs())
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        tr, _ = make_train_val_loaders(
            dd.train, dd.val, batch_size=cfg.batch_size, seed=cfg.seed,
            size=cfg.img_size, lesion_mask_size=cfg.lesion_mask_size,
        )
        before = {n: p.clone() for n, p in model.named_parameters()}
        stats = train_epoch(model, tr, opt, cfg, pos_weight=dd.pos_weight,
                            lambda_aux=cfg.lambda_aux)
        assert stats["steps"] > 0
        assert torch.isfinite(torch.tensor(stats["loss"]))
        changed = sum(
            not torch.equal(before[n], p) for n, p in model.named_parameters()
        )
        assert changed > 0, "no parameters updated by optimizer step"
        for group in (
            list(model.backbone.parameters()),
            list(model.attention.parameters()),
            list(model.classifier.parameters()),
        ):
            nz = sum(
                p.grad is not None and p.grad.abs().sum().item() > 0 for p in group
            )
            assert nz > 0, "a parameter group received no non-zero gradient"

    def test_aux_gradient_flows_when_available(self):
        torch.manual_seed(0)
        pred = torch.randn(1, 4, 2, 2, requires_grad=True)
        target = torch.zeros(1, 4, 2, 2)
        target[0, 0] = 1.0
        available = torch.tensor([[True, False, False, False]])
        loss = lesion_attention_loss(pred, target, available)
        loss.backward()
        assert pred.grad is not None and pred.grad.abs().sum().item() > 0
