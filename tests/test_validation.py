"""Tests for dataset validation: images, labels, duplicates, leakage."""

import pytest

from aviscan.data.fixtures import (
    build_fixture_manifest,
    make_fixture_image,
    write_corrupt_image,
)
from aviscan.data.manifest import (
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    DatasetManifest,
    ManifestRecord,
)
from aviscan.data.split import assign_splits

def _make_raw_record(**kwargs):
    """Create a ManifestRecord bypassing __post_init__ validation (for tests)."""
    import dataclasses
    rec = object.__new__(ManifestRecord)
    for attr, value in kwargs.items():
        object.__setattr__(rec, attr, value)
    object.__setattr__(rec, "metadata", {})
    return rec


from aviscan.data.validation import (
    check_patient_leakage,
    detect_duplicates,
    find_patient_leakage,
    validate_manifest,
)


def make_record(image_path="img.png", referral_label=1, original_label=None,
                patient_id=None, split=None):
    return ManifestRecord(
        image_path=image_path,
        referral_label=referral_label,
        original_label=original_label,
        patient_id=patient_id,
        split=split,
        source="fixture",
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_valid_manifest_has_no_issues(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=3, images_per_patient=2)
    report = validate_manifest(m, check_images=True)
    assert report.is_valid
    assert report.issues == []


def test_report_summary_passes():
    report = validate_manifest(DatasetManifest([]))
    assert "passed" in report.summary()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_missing_label_detected():
    m = DatasetManifest([make_record(referral_label=None)])
    report = validate_manifest(m)
    assert report.count("missing_label") == 1


def test_invalid_label_detected():
    rec = _make_raw_record(image_path="img.png", referral_label=5, source="fixture")
    report = validate_manifest(DatasetManifest([rec]))
    assert report.count("invalid_label") == 1


def test_invalid_original_label_detected():
    rec = _make_raw_record(image_path="img.png", referral_label=1, original_label=7, source="fixture")
    report = validate_manifest(DatasetManifest([rec]))
    assert report.count("invalid_original_label") == 1


def test_label_mismatch_detected():
    rec = _make_raw_record(image_path="img.png", referral_label=0, original_label=2, source="fixture")
    report = validate_manifest(DatasetManifest([rec]))
    assert report.count("label_mismatch") == 1


def test_consistent_labels_no_mismatch(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=2, images_per_patient=1)
    report = validate_manifest(m)
    assert report.count("label_mismatch") == 0
    assert report.count("invalid_original_label") == 0


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def test_missing_image_path_detected():
    m = DatasetManifest([make_record(image_path="")])
    report = validate_manifest(m)
    assert report.count("missing_image_path") == 1


def test_missing_image_file_detected(tmp_path):
    m = DatasetManifest([make_record(image_path=str(tmp_path / "ghost.png"))])
    report = validate_manifest(m)
    assert report.count("missing_image") == 1
    assert report.count("corrupt_image") == 0  # not checked when file missing


def test_corrupt_image_detected_when_checked(tmp_path):
    path = write_corrupt_image(tmp_path / "corrupt.png")
    m = DatasetManifest([make_record(image_path=str(path))])
    report = validate_manifest(m, check_images=True)
    assert report.count("corrupt_image") == 1


def test_corrupt_image_not_checked_by_default(tmp_path):
    path = write_corrupt_image(tmp_path / "corrupt.png")
    m = DatasetManifest([make_record(image_path=str(path))])
    report = validate_manifest(m, check_images=False)
    assert report.count("corrupt_image") == 0


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def test_duplicate_records_detected():
    m = DatasetManifest([
        make_record(image_path="same.png"),
        make_record(image_path="same.png"),
        make_record(image_path="other.png"),
    ])
    report = validate_manifest(m)
    assert report.count("duplicate_record") == 1
    dupes = detect_duplicates(m)
    assert len(dupes) == 1
    path, indices = dupes[0]
    assert indices == [0, 1]


def test_different_paths_not_duplicates():
    m = DatasetManifest([
        make_record(image_path="a.png"),
        make_record(image_path="b.png"),
    ])
    assert validate_manifest(m).count("duplicate_record") == 0
    assert detect_duplicates(m) == []


# ---------------------------------------------------------------------------
# Patient leakage
# ---------------------------------------------------------------------------

def test_leakage_detected():
    m = DatasetManifest([
        make_record(image_path="a.png", patient_id="P1", split=TRAIN_SPLIT),
        make_record(image_path="b.png", patient_id="P1", split=TEST_SPLIT),
        make_record(image_path="c.png", patient_id="P2", split=TRAIN_SPLIT),
    ])
    report = validate_manifest(m)
    assert report.count("patient_leakage") == 1
    assert report.issues_with_code("patient_leakage")[0].detail == "P1"
    leakage = find_patient_leakage(m)
    assert leakage == [("P1", {TRAIN_SPLIT, TEST_SPLIT})]


def test_no_leakage_after_patient_split(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=8, images_per_patient=3)
    assigned = assign_splits(m, seed=42)
    report = check_patient_leakage(assigned)
    assert report.is_valid
    assert find_patient_leakage(assigned) == []


def test_leakage_requires_split_assignment():
    m = DatasetManifest([
        make_record(image_path="a.png", patient_id="P1", split=None),
        make_record(image_path="b.png", patient_id="P1", split=None),
    ])
    assert find_patient_leakage(m) == []
