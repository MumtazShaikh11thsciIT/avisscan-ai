"""Isolation and integrity guards for Phase 7 training."""

import pytest

from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.train.dataset import (
    TrainingDataError,
    assert_no_patient_leakage,
    assert_source_purity,
    build_development,
    guard_messidor2_excluded,
)


def _messidor2_style_manifest(tmp_path, n=2):
    return DatasetManifest([
        ManifestRecord(
            image_path=str(tmp_path / f"m2_{i}.png"),
            referral_label=i % 2,
            patient_id=f"M2_P{i}",
            source="messidor2",
            split="test",
            metadata={"external_validation": True},
        )
        for i in range(n)
    ])


class TestMessidor2Isolation:
    def test_disjoint_messidor2_passes_guard(self, tmp_path):
        dev = DatasetManifest([
            ManifestRecord(image_path=str(tmp_path / "dev_1.png"), referral_label=0,
                           patient_id="DEV1", source="idrid"),
        ])
        guard_messidor2_excluded(dev, _messidor2_style_manifest(tmp_path))

    def test_overlapping_messidor2_raises(self, tmp_path):
        shared = str(tmp_path / "shared.png")
        dev = DatasetManifest([
            ManifestRecord(image_path=shared, referral_label=0, patient_id="DEV1", source="idrid"),
        ])
        m2 = DatasetManifest(list(_messidor2_style_manifest(tmp_path)) + [
            ManifestRecord(image_path=shared, referral_label=1, patient_id="M2_P9",
                           source="messidor2", split="test",
                           metadata={"external_validation": True}),
        ])
        with pytest.raises(TrainingDataError):
            guard_messidor2_excluded(dev, m2)

    def test_messidor2_source_never_in_dev(self, tmp_path):
        with pytest.raises(TrainingDataError):
            build_development(_messidor2_style_manifest(tmp_path), source="idrid")

    def test_external_flag_rejected(self, tmp_path):
        spoofed = DatasetManifest([
            ManifestRecord(image_path=str(tmp_path / "x.png"), referral_label=0,
                           patient_id="P1", source="idrid",
                           metadata={"official_split": "train", "external_validation": True}),
        ])
        with pytest.raises(TrainingDataError):
            build_development(spoofed, source="idrid")


class TestOfficialTestIsolation:
    def test_official_test_excluded_from_dev(self, tmp_path):
        recs = [
            ManifestRecord(image_path=str(tmp_path / f"t_{i}.png"), referral_label=0,
                           patient_id=f"T{i}", source="idrid",
                           metadata={"official_split": "test"})
            for i in range(2)
        ]
        with pytest.raises(TrainingDataError):
            build_development(DatasetManifest(recs), source="idrid")


class TestTrainValContamination:
    def test_patient_overlap_raises(self, tmp_path):
        r1 = ManifestRecord(image_path=str(tmp_path / "1.png"), referral_label=0, patient_id="P1", source="f")
        r2 = ManifestRecord(image_path=str(tmp_path / "2.png"), referral_label=1, patient_id="P1", source="f")
        with pytest.raises(TrainingDataError):
            assert_no_patient_leakage(DatasetManifest([r1]), DatasetManifest([r2]))

    def test_empty_dev_raises(self, tmp_path):
        with pytest.raises(TrainingDataError):
            assert_source_purity(DatasetManifest([]), "idrid")
