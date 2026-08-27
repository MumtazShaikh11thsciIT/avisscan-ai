"""Train AviScan on a balanced synthetic dataset (MVP demo).

NOT medical data. NOT clinical validation.
Synthetic gradient images with class-distinct patterns for pipeline validation.
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from aviscan.data.labels import map_grade_to_referral
from aviscan.data.manifest import DatasetManifest, ManifestRecord
from aviscan.train.config import TrainConfig
from aviscan.train.dataset import build_development
from aviscan.train.loop import run_training

SYNTHETIC_SOURCE = "synthetic_mvp"
RUN_DIR = Path("runs/synthetic_mvp_v1")
DATA_DIR = RUN_DIR / "data"


def make_synthetic_image(path, size=(64, 64), seed=0, label=0):
    rng = np.random.default_rng(seed)
    w, h = size
    if label == 0:
        base = np.linspace(80, 180, h, dtype=np.float32)[:, None]
        arr = np.stack([
            np.clip(base + rng.uniform(-20, 20, (h, w)), 0, 255),
            np.clip(base * 0.5 + rng.uniform(-20, 20, (h, w)), 0, 255),
            np.clip(base * 0.4 + rng.uniform(-20, 20, (h, w)), 0, 255),
        ], axis=-1).astype(np.uint8)
    else:
        base = np.linspace(120, 220, h, dtype=np.float32)[:, None]
        arr = np.stack([
            np.clip(base + rng.uniform(-20, 20, (h, w)), 0, 255),
            np.clip(base * 0.9 + rng.uniform(-20, 20, (h, w)), 0, 255),
            np.clip(base * 0.5 + rng.uniform(-20, 20, (h, w)), 0, 255),
        ], axis=-1).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def build_synthetic_manifest(n_images=1000, seed=42):
    rng = random.Random(seed)
    records = []
    labels = [0] * (n_images // 2) + [1] * (n_images // 2)
    rng.shuffle(labels)

    images_dir = DATA_DIR / "images"
    for i, label in enumerate(labels):
        patient_id = f"P{i + 1:04d}"
        grade = 0 if label == 0 else 2
        path = images_dir / f"{patient_id}.png"
        make_synthetic_image(path, seed=i, label=label)
        records.append(ManifestRecord(
            image_path=str(path),
            original_label=grade,
            referral_label=label,
            patient_id=patient_id,
            source=SYNTHETIC_SOURCE,
        ))

    with open(DATA_DIR / "manifest_summary.json", "w") as f:
        json.dump({
            "n_images": len(records),
            "class_distribution": {0: labels.count(0), 1: labels.count(1)},
            "source": SYNTHETIC_SOURCE,
            "seed": seed,
        }, f, indent=2)

    return DatasetManifest(records)


def main():
    manifest = build_synthetic_manifest(n_images=1000, seed=42)

    dd = build_development(
        manifest,
        source=SYNTHETIC_SOURCE,
        val_frac=0.2,
        split_seed=42,
        check_images=True,
    )

    cfg = TrainConfig(
        run_dir=str(RUN_DIR),
        seed=42,
        epochs=30,
        batch_size=16,
        lr=1e-4,
        img_size=64,
        lesion_mask_size=2,
        early_stop_patience=10,
        device="cpu",
    )
    cfg.pos_weight = dd.pos_weight

    provenance = {
        "dataset": SYNTHETIC_SOURCE,
        "synthetic": True,
        "n_images": len(manifest),
        "balanced": True,
        "referral_mapping": "grade 0,1 -> referral 0; grade 2,3,4 -> referral 1",
    }

    report = run_training(
        cfg,
        train_manifest=dd.train,
        val_manifest=dd.val,
        provenance=provenance,
    )

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
