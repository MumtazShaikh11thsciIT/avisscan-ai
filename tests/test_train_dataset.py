"""Tests for aviscan.train.dataset (data layer + safety guards)."""

import csv
import os

import numpy as np
import pytest
import torch
from PIL import Image

from aviscan.data.datasets import load_idrid
from aviscan.data.fixtures import make_fixture_image
from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.models.attention import load_lesion_masks
from aviscan.train.dataset import (
    AviScanTrainingDataset,
    TrainingDataError,
    assert_no_patient_leakage,
    assert_source_purity,
    build_development,
    build_idrid_development_manifest,
    make_train_val_loaders,
)


def make_fake_idrid(root, n_train=6, n_test=2, seed=0):
    """Build a small IDRiD-layout dataset on disk (synthetic, non-medical)."""
    root = root / "idrid"
    train_dir = root / "1. Original Images" / "a. Training Set"
    test_dir = root / "1. Original Images" / "b. Testing Set"
    gt_dir = root / "2. Groundtruths" / "a. Training Set"
    for d in (train_dir, test_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_rows, test_rows = [], []
    for i in range(n_train):
        stem = f"IDRiD_{i + 1:03d}"
        make_fixture_image(train_dir / f"{stem}.jpg", size=(24, 24), seed=seed + i)
        train_rows.append({"Image name": stem, "Retinopathy grade": str(i % 5)})
        if i % 2 == 0:
            for t in ["MA", "HE", "EX", "SE", "OD"]:
                arr = np.zeros((24, 24), dtype=np.uint8)
                if t == "MA" and i % 4 == 0:
                    arr[:] = 255
                Image.fromarray(arr).save(gt_dir / f"{stem}_{t}.tif")
    for i in range(n_test):
        stem = f"IDRiD_{900 + i:03d}"
        make_fixture_image(test_dir / f"{stem}.jpg", size=(24, 24), seed=seed + 100 + i)
        test_rows.append({"Image name": stem, "Retinopathy grade": "3"})

    with open(root / "IDRiD_Disease_Grading_Training_Labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Image name", "Retinopathy grade"])
        w.writeheader()
        w.writerows(train_rows)
    with open(root / "IDRiD_Disease_Grading_Testing_Labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Image name", "Retinopathy grade"])
        w.writeheader()
        w.writerows(test_rows)
    return root


@pytest.fixture
def fake_idrid(tmp_path):
    return make_fake_idrid(tmp_path, n_train=6, n_test=2)


class TestBuildDevelopment:
    def test_official_splits_preserved(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        dd = build_development(manifest, source="idrid", val_frac=0.25, split_seed=7)
        assert len(dd.train) + len(dd.val) == 6
        assert len(dd.official_test) == 2
        dev_paths = {r.image_path for r in dd.train} | {r.image_path for r in dd.val}
        test_paths = {r.image_path for r in dd.official_test}
        assert not (dev_paths & test_paths)

    def test_build_idrid_development_manifest(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        assert len(dd.train) + len(dd.val) == 6
        assert dd.stats["n_official_test"] == 2
        assert dd.stats["source"] == "idrid"

    def test_duplicate_image_rejected(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        dup = ManifestRecord(
            image_path=manifest[0].image_path, referral_label=0, source="idrid",
            metadata={"official_split": "train"},
        )
        manifest.append(dup)
        with pytest.raises(TrainingDataError):
            build_development(manifest, source="idrid")

    def test_missing_image_rejected(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        os.remove(manifest[0].image_path)
        with pytest.raises(TrainingDataError):
            build_development(manifest, source="idrid")

    def test_spoofed_external_flag_rejected(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        spoofed = ManifestRecord(
            image_path=str(fake_idrid / "spoof.png"), referral_label=1, source="idrid",
            metadata={"official_split": "train", "external_validation": True},
        )
        manifest.append(spoofed)
        with pytest.raises(TrainingDataError):
            build_development(manifest, source="idrid")

    def test_all_foreign_source_rejected(self, tmp_path):
        m2 = DatasetManifest([
            ManifestRecord(image_path=str(tmp_path / "a.png"), referral_label=1, source="messidor2",
                           split="test", metadata={"external_validation": True}),
        ])
        with pytest.raises(TrainingDataError):
            build_development(m2, source="idrid")


class TestGuards:
    def test_patient_overlap_raises(self, tmp_path):
        r1 = ManifestRecord(image_path=str(tmp_path / "1.png"), referral_label=0, patient_id="P1", source="f")
        r2 = ManifestRecord(image_path=str(tmp_path / "2.png"), referral_label=1, patient_id="P1", source="f")
        with pytest.raises(TrainingDataError):
            assert_no_patient_leakage(DatasetManifest([r1]), DatasetManifest([r2]))

    def test_image_overlap_raises(self, tmp_path):
        r = ManifestRecord(image_path=str(tmp_path / "1.png"), referral_label=0, patient_id="P1", source="f")
        with pytest.raises(TrainingDataError):
            assert_no_patient_leakage(DatasetManifest([r]), DatasetManifest([r]))

    def test_source_purity_empty(self):
        with pytest.raises(TrainingDataError):
            assert_source_purity(DatasetManifest([]), "idrid")


class TestTrainingDataset:
    def test_sample_shapes_and_ranges(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        ds = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2)
        s = ds[0]
        assert s["image"].shape == (3, 64, 64)
        assert s["image"].dtype == torch.float32
        assert s["image"].min() >= 0.0
        assert s["image"].max() <= 1.0
        assert s["referral"].item() in (0, 1)
        assert s["masks"].shape == (4, 2, 2)
        assert s["masks"].dtype == torch.float32
        assert s["available"].shape == (4,)
        assert s["available"].dtype == torch.bool

    def test_mask_availability_key_presence(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        masked = [r for r in manifest if r.metadata.get("lesion_masks")]
        unmasked = [r for r in manifest if not r.metadata.get("lesion_masks")]
        assert masked and unmasked
        assert load_lesion_masks(masked[0], size=2).available.all()
        assert not load_lesion_masks(unmasked[0], size=2).available.any()

    def test_present_zero_mask_is_valid_negative(self, fake_idrid):
        manifest = load_idrid(fake_idrid)
        found = False
        for rec in manifest:
            if rec.metadata.get("lesion_masks"):
                lm = load_lesion_masks(rec, size=2)
                if lm.available[0] and lm.masks[0].sum() == 0.0:
                    found = True
                    break
        assert found, "expected a present-key all-zero MA mask in the fixture"

    def test_dataset_matches_load_lesion_masks(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        ds = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2)
        rec = ds.records[0]
        s = ds[0]
        lm = load_lesion_masks(rec, size=2)
        assert torch.equal(s["masks"], lm.masks)
        assert torch.equal(s["available"], lm.available)

    def test_augmentation_deterministic(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        aug = {"seed": 3, "vignette_enabled": True, "vignette_strength": 0.3}
        ds1 = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2, augment_config=aug)
        ds2 = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2, augment_config=aug)
        assert torch.equal(ds1[0]["image"], ds2[0]["image"])
        plain = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2)
        assert not torch.equal(ds1[0]["image"], plain[0]["image"])

    def test_cache(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        ds = AviScanTrainingDataset(dd.train, size=64, lesion_mask_size=2, cache_images=True)
        a = ds[0]["image"]
        assert len(ds._cache) == 1
        b = ds[0]["image"]
        assert a.data_ptr() == b.data_ptr()

    def test_loader_batch_shapes(self, fake_idrid):
        dd = build_idrid_development_manifest(fake_idrid, val_frac=0.25)
        tr, vl = make_train_val_loaders(dd.train, dd.val, batch_size=4, seed=1,
                                        size=64, lesion_mask_size=2)
        b = next(iter(tr))
        assert b["image"].shape == (4, 3, 64, 64)
        assert b["referral"].shape == (4,)
        assert b["masks"].shape == (4, 4, 2, 2)
        assert b["available"].shape == (4, 4)
        vb = next(iter(vl))
        assert vb["image"].shape[0] <= 4
