"""Tests for the real-dataset adapters (IDRiD, Messidor-2) and isolation checks.

Synthetic fixtures only — no real data is downloaded or claimed to be present.
Real-data integration tests are gated behind environment variables.
"""

import csv
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aviscan.data.datasets import (
    IDRID_SOURCE,
    MESSIDOR2_SOURCE,
    check_external_isolation,
    assert_external_isolation,
    load_idrid,
    load_messidor2,
)
from aviscan.data.labels import map_grade_to_referral
from aviscan.data.manifest import DatasetManifest, ManifestRecord, patient_key, TEST_SPLIT
from aviscan.data.validation import validate_manifest, find_patient_leakage


# ---------------------------------------------------------------------------
# Helpers: build synthetic IDRiD / Messidor-2 directory trees
# ---------------------------------------------------------------------------

def _make_tiny_png(path, size=(4, 4)):
    """Create a tiny valid PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(0).uniform(0, 200, (*size, 3)).astype(np.uint8)
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _make_tiny_tif(path, size=(4, 4)):
    """Create a tiny valid TIFF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(0).integers(0, 2, (*size,), dtype=np.uint8)
    Image.fromarray(arr * 255).save(path, format="TIFF")
    return path


def _make_idrid_csv(path, rows):
    """Write an IDRiD-style CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Image name", "Retinopathy grade"])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path


def build_idrid_fixture(root, n_train=4, n_test=2, seed=42):
    """Build a synthetic IDRiD directory tree under ``root``."""
    root = Path(root)
    rng = np.random.default_rng(seed)

    images_dir = root / "1. Original Images" / "a. Training Set"
    images_dir_test = root / "1. Original Images" / "b. Testing Set"
    masks_dir = root / "2. Groundtruths" / "a. Training Set"

    train_rows = []
    for i in range(1, n_train + 1):
        stem = f"IDRiD_{i:03d}"
        grade = int(rng.integers(0, 5))
        _make_tiny_png(images_dir / f"{stem}.jpg")
        # Lesion masks for some images
        if i % 2 == 0:
            _make_tiny_tif(masks_dir / f"{stem}_MA.tif")
            _make_tiny_tif(masks_dir / f"{stem}_HE.tif")
            _make_tiny_tif(masks_dir / f"{stem}_EX.tif")
        train_rows.append({"Image name": stem, "Retinopathy grade": grade})

    test_rows = []
    for i in range(n_train + 1, n_train + n_test + 1):
        stem = f"IDRiD_{i:03d}"
        grade = int(rng.integers(0, 5))
        _make_tiny_png(images_dir_test / f"{stem}.jpg")
        test_rows.append({"Image name": stem, "Retinopathy grade": grade})

    _make_idrid_csv(root / "IDRiD_Disease_Grading_Training_Labels.csv", train_rows)
    _make_idrid_csv(root / "IDRiD_Disease_Grading_Testing_Labels.csv", test_rows)

    # DME CSV (optional)
    dme_path = root / "IDRiD_DME_Grading_Training_Labels.csv"
    with open(dme_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Image name", "Risk of macular edema"])
        w.writeheader()
        for row in train_rows[:3]:
            w.writerow({"Image name": row["Image name"], "Risk of macular edema": str(rng.integers(0, 3))})
    return root


def _make_xlsx(path, rows, columns):
    """Write an XLSX file with openpyxl."""
    import openpyxl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(list(columns))
    for row in rows:
        ws.append([row.get(c, "") for c in columns])
    wb.save(path)
    return path


def build_messidor2_fixture(root, n_images=6, seed=42):
    """Build a synthetic Messidor-2 directory tree under ``root``."""
    root = Path(root)
    rng = np.random.default_rng(seed)

    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(1, n_images + 1):
        name = f"Messidor-2_Patient_{i:04d}_1.png" if i % 2 == 1 else f"Messidor-2_Patient_{i-1:04d}_2.png"
        grade = int(rng.integers(0, 4))
        dme = int(rng.integers(0, 3))
        quality = int(rng.integers(0, 3))
        _make_tiny_png(images_dir / name)
        rows.append({"Image name": name, "Retinopathy grade": grade, "Risk of macular edema": dme, "Quality": quality})

    _make_xlsx(
        root / "Messidor-2_GT.xlsx",
        rows,
        columns=["Image name", "Retinopathy grade", "Risk of macular edema", "Quality"],
    )
    return root


# ===================================================================
# IDRiD adapter tests
# ===================================================================

class TestIDRiDAdapter:
    def test_load_idrid_basic(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=6, n_test=2)
        manifest = load_idrid(tmp_path, check_images=False)
        assert isinstance(manifest, DatasetManifest)
        assert len(manifest) == 8, f"expected 8 records, got {len(manifest)}"
        assert manifest.sources() == {IDRID_SOURCE}

    def test_load_idrid_labels(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=4, n_test=1)
        manifest = load_idrid(tmp_path, check_images=False)
        for rec in manifest:
            assert 0 <= rec.original_label <= 4
            assert rec.referral_label in (0, 1)
            assert rec.referral_label == map_grade_to_referral(rec.original_label)

    def test_load_idrid_official_split(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=5, n_test=2)
        manifest = load_idrid(tmp_path, check_images=False)
        train_count = sum(1 for r in manifest if r.metadata.get("official_split") == "train")
        test_count = sum(1 for r in manifest if r.metadata.get("official_split") == "test")
        assert train_count == 5
        assert test_count == 2

    def test_load_idrid_patient_id_is_stem(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=3, n_test=1)
        manifest = load_idrid(tmp_path, check_images=False)
        for rec in manifest:
            assert rec.patient_id.startswith("IDRiD_")
            assert rec.patient_id[:6] == "IDRiD_"
            assert len(rec.patient_id) >= 7
            assert patient_key(rec) == rec.patient_id

    def test_load_idrid_lesion_masks(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=6, n_test=0)
        manifest = load_idrid(tmp_path, check_images=False)
        records_with_masks = [r for r in manifest if r.metadata.get("has_lesion_annotations")]
        assert len(records_with_masks) == 3  # Every other image has masks
        for rec in records_with_masks:
            assert "lesion_masks" in rec.metadata
            masks = rec.metadata["lesion_masks"]
            assert isinstance(masks, dict)
            # At minimum MA and HE
            assert "MA" in masks
            assert "HE" in masks
            # Paths are strings
            for v in masks.values():
                assert isinstance(v, str)

    def test_load_idrid_provenance(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=3, n_test=1)
        manifest = load_idrid(tmp_path, check_images=False)
        for rec in manifest:
            prov = rec.metadata.get("provenance")
            assert prov is not None
            assert prov.get("dataset") == "IDRiD"
            assert "label_mapping" in prov

    def test_load_idrid_dme(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=5, n_test=0)
        manifest = load_idrid(tmp_path, check_images=False)
        records_with_dme = [r for r in manifest if r.metadata.get("dme_grade") is not None]
        # DME CSV only has 3 rows in our fixture
        assert len(records_with_dme) == 3
        for rec in records_with_dme:
            assert 0 <= rec.metadata["dme_grade"] <= 2

    def test_load_idrid_images_exist(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=4, n_test=2)
        manifest = load_idrid(tmp_path, check_images=True)
        # No validation issues
        report = validate_manifest(manifest, check_images=True)
        assert report.is_valid, report.summary()

    def test_load_idrid_missing_csv_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_idrid(tmp_path / "nonexistent")

    def test_load_idrid_deterministic(self, tmp_path):
        root = build_idrid_fixture(tmp_path, n_train=4, n_test=2)
        a = load_idrid(root, check_images=False)
        b = load_idrid(root, check_images=False)
        assert [r.to_dict() for r in a] == [r.to_dict() for r in b]

    def test_load_idrid_source_tag(self, tmp_path):
        build_idrid_fixture(tmp_path, n_train=2, n_test=1)
        manifest = load_idrid(tmp_path, check_images=False)
        for rec in manifest:
            assert rec.source == IDRID_SOURCE


# ===================================================================
# Messidor-2 adapter tests
# ===================================================================

class TestMessidor2Adapter:
    def test_load_messidor2_basic(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=6)
        manifest = load_messidor2(tmp_path, check_images=False)
        assert isinstance(manifest, DatasetManifest)
        assert len(manifest) == 6

    def test_load_messidor2_labels(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=4)
        manifest = load_messidor2(tmp_path, check_images=False)
        for rec in manifest:
            assert 0 <= rec.original_label <= 3
            assert rec.referral_label in (0, 1)
            assert rec.referral_label == map_grade_to_referral(rec.original_label)

    def test_load_messidor2_split_is_test(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=6)
        manifest = load_messidor2(tmp_path, check_images=False, mark_test=True)
        for rec in manifest:
            assert rec.split == TEST_SPLIT, f"expected test, got {rec.split}"

    def test_load_messidor2_external_flag(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=4)
        manifest = load_messidor2(tmp_path, check_images=False, mark_test=True)
        for rec in manifest:
            assert rec.metadata.get("external_validation") is True

    def test_load_messidor2_dme_quality(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=6)
        manifest = load_messidor2(tmp_path, check_images=False, mark_test=True)
        for rec in manifest:
            assert "dme_grade" in rec.metadata
            assert 0 <= rec.metadata["dme_grade"] <= 2
            assert "quality" in rec.metadata
            assert 0 <= rec.metadata["quality"] <= 2

    def test_load_messidor2_images_exist(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=4)
        manifest = load_messidor2(tmp_path, check_images=True)
        report = validate_manifest(manifest, check_images=True)
        assert report.is_valid, report.summary()

    def test_load_messidor2_deterministic(self, tmp_path):
        root = build_messidor2_fixture(tmp_path, n_images=4)
        a = load_messidor2(root, check_images=False)
        b = load_messidor2(root, check_images=False)
        assert [r.to_dict() for r in a] == [r.to_dict() for r in b]

    def test_load_messidor2_missing_xlsx_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_messidor2(tmp_path)

    def test_load_messidor2_patient_id_pattern(self, tmp_path):
        root = build_messidor2_fixture(tmp_path, n_images=6)
        # Our fixture names: "Messidor-2_Patient_0001_1.png", "Messidor-2_Patient_0001_2.png"
        manifest = load_messidor2(root, patient_id_pattern=r"^(.*)_\d+$", check_images=False)
        # Check that pairs share the same patient ID
        pids = [rec.patient_id for rec in manifest.records]
        # With 6 images and this pattern, we should have 3 patient groups
        unique_pids = set(pids)
        assert len(unique_pids) == 3, f"expected 3 patient groups, got {len(unique_pids)}: {unique_pids}"
        # Each patient ID should appear exactly twice
        for pid in unique_pids:
            assert pids.count(pid) == 2, f"pid {pid} appears {pids.count(pid)} times, expected 2"

    def test_load_messidor2_patient_id_function(self, tmp_path):
        root = build_messidor2_fixture(tmp_path, n_images=2)
        manifest = load_messidor2(root, patient_id_fn=lambda name: "fixed_patient", check_images=False)
        for rec in manifest:
            assert rec.patient_id == "fixed_patient"

    def test_load_messidor2_source_tag(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=2)
        manifest = load_messidor2(tmp_path, check_images=False)
        for rec in manifest:
            assert rec.source == MESSIDOR2_SOURCE

    def test_load_messidor2_provenance(self, tmp_path):
        build_messidor2_fixture(tmp_path, n_images=2)
        manifest = load_messidor2(tmp_path, check_images=False)
        for rec in manifest:
            prov = rec.metadata.get("provenance")
            assert prov is not None
            assert prov.get("dataset") == "Messidor-2"


# ===================================================================
# External validation isolation tests
# ===================================================================

class TestExternalIsolation:
    def test_isolation_passes_on_disjoint_manifests(self, tmp_path):
        idrid_root = build_idrid_fixture(tmp_path / "idrid", n_train=4, n_test=2)
        messidor_root = build_messidor2_fixture(tmp_path / "messidor", n_images=6)

        dev = load_idrid(idrid_root, check_images=False)
        ext = load_messidor2(messidor_root, check_images=False, mark_test=True)

        report = check_external_isolation(dev, ext)
        assert report.is_valid, report.summary()
        # assert variant also passes
        assert_external_isolation(dev, ext)

    def test_isolation_detects_patient_overlap(self, tmp_path):
        dev = DatasetManifest([
            ManifestRecord(image_path="a.png", referral_label=0, patient_id="P001", source="idrid"),
        ])
        ext = DatasetManifest([
            ManifestRecord(image_path="b.png", referral_label=0, patient_id="P001", source="messidor2", split=TEST_SPLIT),
        ])
        report = check_external_isolation(dev, ext)
        assert not report.is_valid
        assert report.count("external_patient_overlap") >= 1
        with pytest.raises(ValueError, match="External validation isolation violation"):
            assert_external_isolation(dev, ext)

    def test_isolation_detects_not_test_split(self, tmp_path):
        dev = DatasetManifest([])
        ext = DatasetManifest([
            ManifestRecord(image_path="x.png", referral_label=0, source="messidor2", split="train"),
        ])
        report = check_external_isolation(dev, ext)
        assert report.count("external_not_test") == 1

    def test_isolation_detects_missing_flag(self, tmp_path):
        dev = DatasetManifest([])
        ext = DatasetManifest([
            ManifestRecord(image_path="x.png", referral_label=0, source="messidor2", split=TEST_SPLIT),
        ])
        report = check_external_isolation(dev, ext)
        assert report.count("external_missing_flag") == 1

    def test_isolation_detects_path_overlap(self, tmp_path):
        dev = DatasetManifest([
            ManifestRecord(image_path="same.png", referral_label=0, source="idrid"),
        ])
        ext = DatasetManifest([
            ManifestRecord(image_path="same.png", referral_label=0, source="messidor2", split=TEST_SPLIT,
                           metadata={"external_validation": True}),
        ])
        report = check_external_isolation(dev, ext)
        assert report.count("external_path_overlap") >= 1


# ===================================================================
# Real-data integration tests (gated by environment variables)
# ===================================================================

@pytest.mark.skipif(
    not os.environ.get("AVISCAN_IDRID_ROOT"),
    reason="AVISCAN_IDRID_ROOT not set (no real IDRiD data available)",
)
class TestIDRiDRealData:
    def test_load_idrid_real(self):
        root = Path(os.environ["AVISCAN_IDRID_ROOT"])
        manifest = load_idrid(root, check_images=True)
        assert len(manifest) > 0
        report = validate_manifest(manifest, check_images=True)
        assert report.is_valid, report.summary()
        assert manifest.sources() == {IDRID_SOURCE}

    def test_idrid_real_patient_ids(self):
        root = Path(os.environ["AVISCAN_IDRID_ROOT"])
        manifest = load_idrid(root, check_images=False)
        for rec in manifest:
            assert rec.patient_id is not None
            assert isinstance(rec.patient_id, str)


@pytest.mark.skipif(
    not os.environ.get("AVISCAN_MESSIDOR2_ROOT"),
    reason="AVISCAN_MESSIDOR2_ROOT not set (no real Messidor-2 data available)",
)
class TestMessidor2RealData:
    def test_load_messidor2_real(self):
        root = Path(os.environ["AVISCAN_MESSIDOR2_ROOT"])
        manifest = load_messidor2(root, check_images=True, mark_test=True)
        assert len(manifest) > 0
        report = validate_manifest(manifest, check_images=True)
        assert report.is_valid, report.summary()
        assert manifest.sources() == {MESSIDOR2_SOURCE}

    def test_messidor2_real_all_test(self):
        root = Path(os.environ["AVISCAN_MESSIDOR2_ROOT"])
        manifest = load_messidor2(root, check_images=False, mark_test=True)
        for rec in manifest:
            assert rec.split == TEST_SPLIT
            assert rec.metadata.get("external_validation") is True
