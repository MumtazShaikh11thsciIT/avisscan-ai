"""Tests for the dataset manifest abstraction."""

import pytest

from aviscan.data.labels import map_grade_to_referral
from aviscan.data.manifest import (
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    DatasetManifest,
    ManifestRecord,
    patient_key,
)


def make_record(**overrides):
    defaults = dict(
        image_path="images/a.png",
        referral_label=1,
        original_label=3,
        patient_id="P001",
        source="aptos",
    )
    defaults.update(overrides)
    return ManifestRecord(**defaults)


# ---------------------------------------------------------------------------
# ManifestRecord construction and validation
# ---------------------------------------------------------------------------

def test_record_stores_all_fields():
    rec = make_record()
    assert rec.image_path == "images/a.png"
    assert rec.referral_label == 1
    assert rec.original_label == 3
    assert rec.patient_id == "P001"
    assert rec.source == "aptos"
    assert rec.split is None
    assert rec.metadata == {}


def test_record_defaults():
    rec = ManifestRecord(image_path="x.png", referral_label=0)
    assert rec.original_label is None
    assert rec.patient_id is None
    assert rec.source == "unknown"
    assert rec.split is None


def test_record_rejects_invalid_referral_label():
    with pytest.raises(ValueError):
        make_record(referral_label=2)
    with pytest.raises(ValueError):
        make_record(referral_label=-1)


def test_record_accepts_none_referral_label():
    # None is allowed to represent incomplete data (validation catches it).
    rec = make_record(referral_label=None)
    assert rec.referral_label is None


def test_record_rejects_invalid_original_label():
    with pytest.raises(ValueError):
        make_record(original_label=7)
    with pytest.raises(ValueError):
        make_record(original_label=1.5)


def test_record_rejects_invalid_split():
    with pytest.raises(ValueError):
        make_record(split="validation")


def test_record_with_split_returns_new_record():
    rec = make_record()
    split_rec = rec.with_split(TRAIN_SPLIT)
    assert split_rec.split == TRAIN_SPLIT
    assert rec.split is None  # original unchanged (immutable)


def test_record_to_dict_roundtrip():
    rec = make_record(metadata={"eye": "right"})
    d = rec.to_dict()
    assert d["image_path"] == "images/a.png"
    assert d["metadata"] == {"eye": "right"}
    restored = ManifestRecord.from_dict(d)
    assert restored == rec


# ---------------------------------------------------------------------------
# Label mapping integration (uses aviscan.data.labels)
# ---------------------------------------------------------------------------

def test_label_mapping_integration_all_grades():
    # Grades 0/1 -> no referral (0); grades 2/3/4 -> referral (1).
    for grade in (0, 1):
        rec = ManifestRecord(image_path=f"g{grade}.png", original_label=grade,
                             referral_label=map_grade_to_referral(grade))
        assert rec.referral_label == 0
    for grade in (2, 3, 4):
        rec = ManifestRecord(image_path=f"g{grade}.png", original_label=grade,
                             referral_label=map_grade_to_referral(grade))
        assert rec.referral_label == 1


# ---------------------------------------------------------------------------
# DatasetManifest container behavior
# ---------------------------------------------------------------------------

def test_manifest_len_iter_getitem():
    m = DatasetManifest([make_record(), make_record(image_path="b.png"), make_record(image_path="c.png")])
    assert len(m) == 3
    assert [r.image_path for r in m] == ["images/a.png", "b.png", "c.png"]
    assert m[0].image_path == "images/a.png"
    assert len(m[1:]) == 2
    assert isinstance(m[1:], DatasetManifest)


def test_manifest_empty():
    m = DatasetManifest()
    assert len(m) == 0
    assert list(m) == []
    assert m.summary()["total"] == 0


def test_manifest_append_extend():
    m = DatasetManifest()
    m.append(make_record())
    m.extend([make_record(image_path="b.png")])
    assert len(m) == 2


def test_manifest_filter_by_split():
    records = [
        make_record(image_path="a.png").with_split(TRAIN_SPLIT),
        make_record(image_path="b.png").with_split(VAL_SPLIT),
        make_record(image_path="c.png").with_split(TRAIN_SPLIT),
    ]
    m = DatasetManifest(records)
    train = m.filter_by_split(TRAIN_SPLIT)
    val = m.filter_by_split(VAL_SPLIT)
    test = m.filter_by_split(TEST_SPLIT)
    assert len(train) == 2
    assert len(val) == 1
    assert len(test) == 0


def test_manifest_sources_and_patient_ids():
    m = DatasetManifest([
        make_record(image_path="a.png"),
        make_record(image_path="b.png", patient_id="P002", source="eyepacs"),
    ])
    assert m.sources() == {"aptos", "eyepacs"}
    assert m.patient_ids() == {"P001", "P002"}


def test_manifest_patient_key_fallback_to_image_path():
    with_id = make_record(patient_id="P001")
    without_id = make_record(patient_id=None)
    assert patient_key(with_id) == "P001"
    assert patient_key(without_id) == without_id.image_path


def test_manifest_summary():
    m = DatasetManifest([
        make_record(image_path="a.png", referral_label=1).with_split(TRAIN_SPLIT),
        make_record(image_path="b.png", referral_label=0).with_split(TRAIN_SPLIT),
    ])
    s = m.summary()
    assert s["total"] == 2
    assert s["by_split"] == {TRAIN_SPLIT: 2}
    assert s["by_referral_label"] == {1: 1, 0: 1}


def test_manifest_dicts_roundtrip():
    m = DatasetManifest([make_record(), make_record(image_path="b.png", patient_id="P002")])
    restored = DatasetManifest.from_dicts(m.to_dicts())
    assert len(restored) == len(m)
    assert [r.image_path for r in restored] == [r.image_path for r in m]
    assert restored[1].patient_id == "P002"
