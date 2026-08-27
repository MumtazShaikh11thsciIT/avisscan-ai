"""Phase 8 evaluation tests.

- Synthetic evaluation-runner tests always run (no real data required).
- Real Messidor-2 external-evaluation tests skip cleanly when
  AVISCAN_MESSIDOR2_ROOT is unavailable.
"""

import json
import os
from pathlib import Path

import pytest

from aviscan.data.datasets import assert_external_isolation
from aviscan.data.fixtures import build_fixture_manifest
from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.eval.evaluate import evaluate_checkpoint, write_report
from aviscan.models.aviscan_model import AviScanReferralModel
from aviscan.train.checkpoint import save_checkpoint
from aviscan.train.config import TrainConfig


def _mixed_manifest(root, n_patients=4, seed=5):
    """Fixture manifest with guaranteed mixed referral labels (both classes)."""
    base = build_fixture_manifest(root, n_patients=n_patients, images_per_patient=1, seed=seed)
    recs = []
    for i, rec in enumerate(base):
        recs.append(ManifestRecord(
            image_path=rec.image_path,
            original_label=2 if i % 2 else 0,
            referral_label=i % 2,
            patient_id=rec.patient_id,
            source=rec.source,
            metadata=rec.metadata,
        ))
    return DatasetManifest(recs)


def _make_checkpoint(tmp_path, threshold=0.5):
    cfg = TrainConfig(epochs=1)
    model = AviScanReferralModel(**cfg.model_kwargs())
    model.eval()
    path = tmp_path / "best.pt"
    save_checkpoint(path, epoch=0, global_step=0, model=model, optimizer=None,
                    scheduler=None, config=cfg, threshold=threshold)
    return path


class TestEvaluationRunnerSynthetic:
    """Evaluation runner mechanics on synthetic fixtures (always runs)."""

    def test_evaluate_with_labels(self, tmp_path):
        ckpt = _make_checkpoint(tmp_path)
        manifest = _mixed_manifest(tmp_path / "data", n_patients=4, seed=5)
        report = evaluate_checkpoint(ckpt, manifest, batch_size=2)
        assert report["n_images"] == len(manifest)
        assert "metrics" in report
        assert "roc_auc" in report["metrics"]
        assert 0.0 <= report["metrics"]["roc_auc"] <= 1.0
        assert report["threshold"] == 0.5

    def test_source_filter(self, tmp_path):
        ckpt = _make_checkpoint(tmp_path)
        manifest = _mixed_manifest(tmp_path / "data", n_patients=2, seed=6)
        report = evaluate_checkpoint(ckpt, manifest, source="fixture")
        assert report["n_images"] == len(manifest)
        with pytest.raises(ValueError):
            evaluate_checkpoint(ckpt, manifest, source="nonexistent")

    def test_json_output(self, tmp_path):
        ckpt = _make_checkpoint(tmp_path)
        manifest = _mixed_manifest(tmp_path / "data", n_patients=3, seed=7)
        out = tmp_path / "report.json"
        write_report(evaluate_checkpoint(ckpt, manifest), out)
        data = json.loads(out.read_text())
        assert data["n_images"] == 3
        assert "metrics" in data

    def test_csv_output(self, tmp_path):
        ckpt = _make_checkpoint(tmp_path)
        manifest = _mixed_manifest(tmp_path / "data", n_patients=3, seed=8)
        out = tmp_path / "report.csv"
        write_report(evaluate_checkpoint(ckpt, manifest), out)
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 4  # header + 3 rows
        assert lines[0].startswith("image_path,patient_id,original_label,referral_label")


class TestMessidor2ExternalEvaluation:
    """Real Messidor-2 external evaluation — gated on AVISCAN_MESSIDOR2_ROOT."""

    pytestmark = pytest.mark.skipif(
        not os.environ.get("AVISCAN_MESSIDOR2_ROOT"),
        reason="AVISCAN_MESSIDOR2_ROOT not set (no real Messidor-2 data available)",
    )

    def test_external_evaluation_and_isolation(self, tmp_path):
        from aviscan.data.datasets import load_messidor2
        from aviscan.data.manifest import DatasetManifest

        root = os.environ["AVISCAN_MESSIDOR2_ROOT"]
        ext = load_messidor2(root)
        assert len(ext) > 0
        # external manifest must be self-consistent and isolated
        for rec in ext:
            assert rec.split == "test"
            assert rec.metadata.get("external_validation") is True
        assert_external_isolation(DatasetManifest([]), ext)

        ckpt = _make_checkpoint(tmp_path)
        report = evaluate_checkpoint(ckpt, ext, source="messidor2", batch_size=8)
        assert report["n_images"] == len(ext)
        assert "metrics" in report
