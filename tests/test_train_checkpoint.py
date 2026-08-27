"""Checkpoint save/load/resume tests."""

import json
from pathlib import Path

import pytest
import torch

from aviscan.models.aviscan_model import AviScanReferralModel
from aviscan.train.checkpoint import (
    CheckpointError,
    checkpoint_paths,
    load_checkpoint,
    save_checkpoint,
)
from aviscan.train.config import TrainConfig


class TestCheckpoint:
    def _model_and_opt(self):
        cfg = TrainConfig(epochs=1)
        model = AviScanReferralModel(**cfg.model_kwargs())
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5)
        return cfg, model, opt, sch

    def test_roundtrip(self, tmp_path):
        cfg, model, opt, sch = self._model_and_opt()
        p = tmp_path / "best.pt"
        save_checkpoint(
            p, epoch=3, global_step=10, model=model, optimizer=opt, scheduler=sch,
            config=cfg, best_val_metrics={"roc_auc": 0.8},
            metrics_history=[{"epoch": 0, "train_loss": 1.0}],
            threshold=0.5, data_provenance={"dataset": "idrid"},
        )
        ck = load_checkpoint(p)
        assert ck["format_version"] == 1
        assert ck["epoch"] == 3 and ck["global_step"] == 10
        assert ck["threshold"] == 0.5
        assert ck["best_val_metrics"]["roc_auc"] == 0.8
        assert ck["data_provenance"]["dataset"] == "idrid"
        assert ck["config"]["epochs"] == 1
        model2 = AviScanReferralModel(**cfg.model_kwargs())
        opt2 = torch.optim.AdamW(model2.parameters(), lr=cfg.lr)
        model2.load_state_dict(ck["model_state_dict"])
        opt2.load_state_dict(ck["optimizer_state_dict"])
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            assert torch.equal(p1, p2), n1
        assert opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]

    def test_sidecar_json(self, tmp_path):
        cfg, model, opt, sch = self._model_and_opt()
        p = tmp_path / "last.pt"
        save_checkpoint(p, epoch=0, global_step=0, model=model, optimizer=opt,
                        scheduler=sch, config=cfg)
        side = json.loads((tmp_path / "last.json").read_text())
        assert side["format_version"] == 1
        assert side["config"]["seed"] == 42

    def test_missing_raises(self, tmp_path):
        with pytest.raises(CheckpointError):
            load_checkpoint(tmp_path / "nope.pt")

    def test_corrupt_raises(self, tmp_path):
        p = tmp_path / "bad.pt"
        p.write_bytes(b"garbage not a checkpoint")
        with pytest.raises(CheckpointError):
            load_checkpoint(p)

    def test_checkpoint_paths(self, tmp_path):
        paths = checkpoint_paths(tmp_path)
        assert paths["best"] == tmp_path / "best.pt"
        assert paths["last"] == tmp_path / "last.pt"


class TestResume:
    def test_resume_continues_from_epoch(self, tmp_path):
        import tempfile

        from aviscan.data.fixtures import build_fixture_manifest
        from aviscan.train.dataset import build_development
        from aviscan.train.loop import run_training

        data_dir = Path(tempfile.mkdtemp(prefix="aviscan_resume_data_"))
        manifest = build_fixture_manifest(data_dir, n_patients=10, images_per_patient=1, seed=5)
        dd = build_development(manifest, source="fixture", val_frac=0.25, split_seed=5)

        def _run(run_dir, resume_from=None, epochs=2):
            cfg = TrainConfig(seed=11, epochs=epochs, batch_size=4, img_size=64,
                              lesion_mask_size=2, early_stop_patience=0,
                              run_dir=str(run_dir), resume_from=resume_from)
            cfg.pos_weight = dd.pos_weight
            return run_training(cfg, train_manifest=dd.train, val_manifest=dd.val,
                                provenance={"dataset": "fixture"})

        first = _run(tmp_path / "r1", epochs=1)
        assert first["history"][0]["epoch"] == 0
        last_pt = tmp_path / "r1" / "last.pt"
        assert last_pt.is_file()

        resumed = _run(tmp_path / "r2", resume_from=str(last_pt), epochs=3)
        epochs_seen = [h["epoch"] for h in resumed["history"]]
        assert epochs_seen == [1, 2], f"resume should continue at epoch 1, got {epochs_seen}"
        assert (tmp_path / "r2" / "last.pt").is_file()
