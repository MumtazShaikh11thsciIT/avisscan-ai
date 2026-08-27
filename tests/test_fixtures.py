"""Tests for the synthetic fixture dataset builder."""

from PIL import Image

from aviscan.data.fixtures import (
    FIXTURE_SOURCE,
    build_fixture_manifest,
    make_fixture_image,
    write_corrupt_image,
)
from aviscan.data.labels import map_grade_to_referral
from aviscan.data.loading import ImageLoadError, load_image
from aviscan.data.manifest import DatasetManifest


def test_make_fixture_image_writes_valid_png(tmp_path):
    path = make_fixture_image(tmp_path / "img.png")
    assert path.is_file()
    img = load_image(path)  # raises if invalid
    assert img.mode == "RGB"
    assert img.size == (16, 12)


def test_fixture_image_deterministic(tmp_path):
    a = make_fixture_image(tmp_path / "a.png", seed=1)
    b = make_fixture_image(tmp_path / "b.png", seed=1)
    assert Image.open(a).tobytes() == Image.open(b).tobytes()


def test_build_fixture_manifest_counts(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=4, images_per_patient=2)
    assert isinstance(m, DatasetManifest)
    assert len(m) == 8
    assert m.sources() == {FIXTURE_SOURCE}
    assert len(m.patient_ids()) == 4


def test_build_fixture_manifest_deterministic(tmp_path):
    m1 = build_fixture_manifest(tmp_path / "r1", n_patients=3, images_per_patient=2, seed=42)
    m2 = build_fixture_manifest(tmp_path / "r2", n_patients=3, images_per_patient=2, seed=42)
    d1 = [r.to_dict() for r in m1]
    d2 = [r.to_dict() for r in m2]
    for a, b in zip(d1, d2):
        # image paths differ (different roots) but labels/patients match
        a.pop("image_path")
        b.pop("image_path")
        assert a == b


def test_fixture_labels_consistent(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=5, images_per_patient=2)
    for rec in m:
        assert rec.original_label is not None
        assert 0 <= rec.original_label <= 4
        assert rec.referral_label == map_grade_to_referral(rec.original_label)


def test_fixture_images_exist_and_load(tmp_path):
    m = build_fixture_manifest(tmp_path, n_patients=2, images_per_patient=2)
    for rec in m:
        img = load_image(rec.image_path)
        assert img.mode == "RGB"


def test_write_corrupt_image_is_unloadable(tmp_path):
    path = write_corrupt_image(tmp_path / "bad.png")
    try:
        load_image(path)
    except ImageLoadError:
        pass
    else:
        raise AssertionError("corrupt fixture image should not load")
