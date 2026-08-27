#!/usr/bin/env python
"""End-to-end synthetic smoke test for the Phase 2 dataset pipeline.

Builds a fixture manifest, validates it, splits it deterministically,
checks patient-level integrity, preprocesses images, and verifies that
corrupt/missing images are detected. Synthetic data only.
"""

import sys
import tempfile
from pathlib import Path

from aviscan.data.fixtures import build_fixture_manifest, write_corrupt_image
from aviscan.data.loading import preprocess_image
from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.data.split import split_manifest
from aviscan.data.validation import (
    check_patient_leakage,
    find_patient_leakage,
    validate_manifest,
)
from aviscan.logging import setup_logging

setup_logging(level="INFO")

PASS = 0
FAIL = 0


def check(description, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {description}")
    else:
        FAIL += 1
        print(f"  FAIL  {description}  -- {detail}")


def concat(splits):
    """Merge split manifests into one for leakage checking."""
    records = []
    for sub in splits.values():
        records.extend(sub.records)
    return DatasetManifest(records)


def main():
    global PASS, FAIL
    print("=" * 56)
    print("  AviScan Phase 2 — Dataset Pipeline Smoke Test")
    print("  Synthetic data only — no medical content")
    print("=" * 56)

    with tempfile.TemporaryDirectory(prefix="aviscan_smoke_") as tmpdir:
        root = Path(tmpdir)

        # [1] Build fixture manifest
        print("\n[1] Building fixture manifest (4 patients x 2 images)")
        manifest = build_fixture_manifest(root, n_patients=4, images_per_patient=2, seed=7)
        print(f"    summary: {manifest.summary()}")
        check("manifest has 8 records", len(manifest) == 8)
        check("patient count is 4", len(manifest.patient_ids()) == 4)

        # [2] Validate manifest (including image decoding)
        print("\n[2] Validating manifest (with image checks)")
        report = validate_manifest(manifest, check_images=True)
        check("manifest is valid", report.is_valid, report.summary())

        # [3] Deterministic split
        print("\n[3] Splitting manifest (70/15/15, seed=42)")
        splits = split_manifest(manifest, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
        total = sum(len(v) for v in splits.values())
        check("split sum equals manifest", total == len(manifest), f"{total} vs {len(manifest)}")
        sizes = {name: len(sub) for name, sub in splits.items()}
        print(f"    split sizes: {sizes}")
        check("all three splits present", set(sizes) == {"train", "val", "test"})

        # Reproducibility
        splits2 = split_manifest(manifest, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
        check(
            "splitting is deterministic (same seed)",
            [r.image_path + r.split for r in concat(splits)] ==
            [r.image_path + r.split for r in concat(splits2)],
        )

        # [4] Patient-level integrity
        print("\n[4] Checking patient leakage")
        combined = concat(splits)
        leakage = find_patient_leakage(combined)
        check("no patient leakage", len(leakage) == 0, str(leakage))
        leak_report = check_patient_leakage(combined)
        check("leakage report is valid", leak_report.is_valid)

        # [5] Image loading + preprocessing
        print("\n[5] Loading and preprocessing images")
        for rec in manifest.records[:3]:
            arr = preprocess_image(rec.image_path, size=(32, 32))
            check(f"  {rec.image_path} -> {arr.shape}", arr.shape == (3, 32, 32))
            check("  values in [0,1]", arr.min() >= 0.0 and arr.max() <= 1.0)

        # [6] Corrupt + missing image detection
        print("\n[6] Corrupt/missing image detection")
        bad_path = write_corrupt_image(root / "bad.png")
        ghost = root / "ghost.png"
        bad_manifest = DatasetManifest([
            ManifestRecord(image_path=str(bad_path), referral_label=0, source="fixture"),
            ManifestRecord(image_path=str(ghost), referral_label=1, source="fixture"),
        ])
        bad_report = validate_manifest(bad_manifest, check_images=True)
        check("corrupt image detected", bad_report.count("corrupt_image") == 1,
              str([i.code for i in bad_report.issues]))
        check("missing image detected", bad_report.count("missing_image") == 1)

    print("\n" + "=" * 56)
    print(f"  Smoke test results: {PASS} passed, {FAIL} failed")
    print("=" * 56)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
