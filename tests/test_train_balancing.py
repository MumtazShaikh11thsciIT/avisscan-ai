"""Tests for class-balancing helpers."""

import pytest

from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.train.dataset import lesion_coverage, report_class_distribution
from aviscan.train.losses import pos_weight_from_counts


class TestDistributionReport:
    def test_counts(self):
        recs = [
            ManifestRecord(image_path=f"/x/{i}.png", referral_label=i % 2, source="f")
            for i in range(10)
        ]
        d = report_class_distribution(DatasetManifest(recs))
        assert d[0] == 5 and d[1] == 5
        assert d["n_neg"] == 5 and d["n_pos"] == 5
        assert d["pos_frac"] == pytest.approx(0.5)

    def test_empty(self):
        d = report_class_distribution(DatasetManifest([]))
        assert d["total"] == 0
        assert d["pos_frac"] == 0.0

    def test_pos_weight_from_actual_counts(self):
        d = report_class_distribution(
            DatasetManifest(
                [ManifestRecord(image_path=f"/x/{i}.png", referral_label=1 if i < 3 else 0, source="f")
                 for i in range(10)]
            )
        )
        assert pos_weight_from_counts(d[0], d[1]) == pytest.approx(7 / 3)


class TestLesionCoverage:
    def test_fraction_by_key(self):
        recs = [
            ManifestRecord(image_path="/x/1.png", referral_label=0, source="f",
                           metadata={"lesion_masks": {"MA": "a", "HE": "b"}}),
            ManifestRecord(image_path="/x/2.png", referral_label=1, source="f",
                           metadata={"lesion_masks": {"MA": "c"}}),
            ManifestRecord(image_path="/x/3.png", referral_label=0, source="f"),
        ]
        cov = lesion_coverage(DatasetManifest(recs))
        assert cov["MA"] == pytest.approx(2 / 3)
        assert cov["HE"] == pytest.approx(1 / 3)
