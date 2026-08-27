"""Tests for deterministic patient-level splitting."""

import pytest

from aviscan.data.manifest import (
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    DatasetManifest,
    ManifestRecord,
    patient_key,
)
from aviscan.data.split import assign_splits, split_manifest, validate_split_ratios


def make_record(image_path, patient_id, referral_label=1):
    return ManifestRecord(
        image_path=image_path,
        referral_label=referral_label,
        patient_id=patient_id,
        source="fixture",
    )


def make_manifest(n_patients=10, images_per_patient=2):
    records = []
    for p in range(n_patients):
        pid = f"P{p:03d}"
        for k in range(images_per_patient):
            records.append(make_record(f"images/{pid}_{k}.png", pid))
    return DatasetManifest(records)


# ---------------------------------------------------------------------------
# validate_split_ratios
# ---------------------------------------------------------------------------

def test_ratios_valid_defaults():
    validate_split_ratios(0.7, 0.15, 0.15)


def test_ratios_valid_edge_cases():
    validate_split_ratios(1.0, 0.0, 0.0)
    validate_split_ratios(0.5, 0.5, 0.0)
    validate_split_ratios(0.0, 0.0, 1.0)


def test_ratios_negative_raises():
    with pytest.raises(ValueError):
        validate_split_ratios(-0.1, 0.6, 0.5)


def test_ratios_sum_not_one_raises():
    with pytest.raises(ValueError):
        validate_split_ratios(0.8, 0.8, 0.8)
    with pytest.raises(ValueError):
        validate_split_ratios(0.5, 0.3, 0.1)
    with pytest.raises(ValueError):
        validate_split_ratios(0.0, 0.0, 0.0)


def test_ratios_non_numeric_raises():
    with pytest.raises(TypeError):
        validate_split_ratios("0.7", 0.15, 0.15)
    with pytest.raises(TypeError):
        validate_split_ratios(True, 0.15, 0.85)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_assign_splits_deterministic_same_seed():
    m = make_manifest(n_patients=20, images_per_patient=2)
    a = assign_splits(m, seed=42)
    b = assign_splits(m, seed=42)
    assert [r.split for r in a] == [r.split for r in b]
    # and the manifest is unchanged (records are immutable)
    assert all(r.split is None for r in m)


def test_assign_splits_different_seeds_differ():
    m = make_manifest(n_patients=20, images_per_patient=2)
    a = assign_splits(m, seed=42)
    b = assign_splits(m, seed=43)
    assert [r.split for r in a] != [r.split for r in b]


# ---------------------------------------------------------------------------
# Patient-level integrity (no leakage)
# ---------------------------------------------------------------------------

def test_no_patient_leakage():
    m = make_manifest(n_patients=10, images_per_patient=3)
    assigned = assign_splits(m, seed=42)
    split_by_patient = {}
    for rec in assigned:
        assert rec.split is not None
        split_by_patient.setdefault(rec.patient_id, set()).add(rec.split)
    for pid, splits in split_by_patient.items():
        assert len(splits) == 1, f"patient {pid} leaked across {splits}"


def test_all_records_of_patient_share_split():
    m = make_manifest(n_patients=5, images_per_patient=4)
    assigned = assign_splits(m, seed=7)
    by_patient = {}
    for rec in assigned:
        by_patient.setdefault(rec.patient_id, set()).add(rec.split)
    assert all(len(s) == 1 for s in by_patient.values())


def test_split_ratios_approximately_respected():
    # With enough patients, sizes should be close to the requested fractions.
    m = make_manifest(n_patients=100, images_per_patient=1)
    assigned = assign_splits(m, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=1)
    counts = {}
    for rec in assigned:
        counts[rec.split] = counts.get(rec.split, 0) + 1
    assert abs(counts[TRAIN_SPLIT] - 70) <= 2
    assert abs(counts[VAL_SPLIT] - 15) <= 2
    assert abs(counts[TEST_SPLIT] - 15) <= 2
    assert sum(counts.values()) == 100


def test_assign_splits_without_patient_ids_falls_back_to_image():
    # Each record is its own patient when no patient_id is available.
    records = [ManifestRecord(image_path=f"img{i}.png", referral_label=0) for i in range(12)]
    m = DatasetManifest(records)
    assigned = assign_splits(m, seed=42)
    assert all(r.split is not None for r in assigned)
    assert len({r.split for r in assigned}) == 3


def test_empty_manifest_splits():
    m = DatasetManifest()
    assigned = assign_splits(m)
    assert len(assigned) == 0
    splits = split_manifest(m)
    assert all(len(v) == 0 for v in splits.values())


def test_single_patient_goes_entirely_to_train():
    m = make_manifest(n_patients=1, images_per_patient=3)
    assigned = assign_splits(m, seed=42)
    assert all(r.split == TRAIN_SPLIT for r in assigned)


# ---------------------------------------------------------------------------
# split_manifest convenience
# ---------------------------------------------------------------------------

def test_split_manifest_returns_all_three_keys():
    m = make_manifest(n_patients=10, images_per_patient=2)
    splits = split_manifest(m, seed=42)
    assert set(splits.keys()) == {TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT}
    total = sum(len(v) for v in splits.values())
    assert total == len(m)


def test_split_manifest_partition_is_exhaustive():
    m = make_manifest(n_patients=10, images_per_patient=2)
    splits = split_manifest(m, seed=42)
    seen = set()
    for name in (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT):
        for rec in splits[name]:
            assert rec.split == name
            assert rec.image_path not in seen
            seen.add(rec.image_path)
    assert len(seen) == len(m)
