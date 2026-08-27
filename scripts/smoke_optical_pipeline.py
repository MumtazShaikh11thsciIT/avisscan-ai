#!/usr/bin/env python
"""End-to-end smoke test: Phase 2 fixtures + Phase 3 optical pipeline.

Synthetic data only — no medical content. Verifies the deterministic
optical augmentation pipeline against images produced by the Phase 2
dataset pipeline.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

from aviscan.aug.optical import (
    OpticalAugmentationConfig,
    apply_optical_augmentation,
)
from aviscan.data.fixtures import build_fixture_manifest
from aviscan.data.loading import preprocess_image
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


def main():
    global PASS, FAIL
    print("=" * 60)
    print("  AviScan Phase 3 — Optical Pipeline Smoke Test (synthetic)")
    print("=" * 60)

    with tempfile.TemporaryDirectory(prefix="aviscan_optical_smoke_") as tmpdir:
        root = Path(tmpdir)

        # [1] Build synthetic fixture images via Phase 2 pipeline
        print("\n[1] Building fixture manifest + preprocessing")
        manifest = build_fixture_manifest(root, n_patients=2, images_per_patient=2, seed=11)
        images = [preprocess_image(rec.image_path, size=(48, 48)) for rec in manifest.records]
        print(f"    {len(images)} images, shape={images[0].shape}, dtype={images[0].dtype}")
        check("fixture images are CHW float32 [0,1]",
              images[0].shape == (3, 48, 48) and images[0].dtype == np.float32
              and images[0].min() >= 0.0 and images[0].max() <= 1.0)

        # [2] Identity config: no-op
        print("\n[2] Identity config (no-op)")
        identity = OpticalAugmentationConfig()
        for i, img in enumerate(images):
            out = apply_optical_augmentation(img, identity)
            check(f"  identity[{i}] unchanged", np.array_equal(out, img))

        # [3] Full pipeline, deterministic with seed
        print("\n[3] Full pipeline (all effects, seed=123)")
        cfg = OpticalAugmentationConfig(
            seed=123,
            vignette_enabled=True, vignette_strength=0.4, vignette_power=2.0,
            glare_enabled=True, glare_n_spots=2,
            radial_distortion_enabled=True, radial_k1=0.12, radial_k2=-0.02,
            chromatic_aberration_enabled=True, chromatic_strengths=(0.012, 0.0, -0.012),
        )
        outputs = [apply_optical_augmentation(img, cfg) for img in images]
        for i, (img, out) in enumerate(zip(images, outputs)):
            check(f"  augmented[{i}] shape/dtype preserved",
                  out.shape == img.shape and out.dtype == img.dtype)
            check(f"  augmented[{i}] values in [0,1]", out.min() >= 0.0 and out.max() <= 1.0)
            check(f"  augmented[{i}] actually changed", not np.array_equal(out, img))
        # determinism
        again = [apply_optical_augmentation(img, cfg) for img in images]
        check("  deterministic (same seed -> same output)",
              all(np.array_equal(a, b) for a, b in zip(outputs, again)))

        # [4] Geometric effect preserves structure of a synthetic grid
        print("\n[4] Radial distortion on a checkerboard grid")
        grid = np.zeros((3, 24, 24), dtype=np.float32)
        grid[:, :, ::2] = 1.0
        distorted = apply_optical_augmentation(
            grid,
            OpticalAugmentationConfig(radial_distortion_enabled=True, radial_k1=0.2),
        )
        check("  grid shape preserved", distorted.shape == grid.shape)
        check("  grid still binary-ish after clip", distorted.max() <= 1.0)

    print("\n" + "=" * 60)
    print(f"  Smoke test results: {PASS} passed, {FAIL} failed")
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
