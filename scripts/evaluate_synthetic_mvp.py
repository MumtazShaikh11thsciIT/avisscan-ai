"""Evaluate the synthetic MVP checkpoint and generate report."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, r"C:\Users\HP\aviscan")

from aviscan.data.manifest import DatasetManifest
from aviscan.eval.evaluate import evaluate_checkpoint, write_report
from aviscan.train.checkpoint import load_checkpoint
from aviscan.train.dataset import build_development
from aviscan.data.fixtures import FIXTURE_SOURCE

RUN_DIR = Path(r"C:\Users\HP\aviscan\runs\synthetic_mvp_v1")
BEST_PT = RUN_DIR / "best.pt"

ck = load_checkpoint(BEST_PT)
config_dict = ck["config"]

# Rebuild the validation manifest from the data directory
from aviscan.data.fixtures import build_fixture_manifest
from aviscan.train.dataset import build_development
from aviscan.data.labels import map_grade_to_referral
from aviscan.data.manifest import ManifestRecord, DatasetManifest
import random
import numpy as np
from PIL import Image

DATA_DIR = RUN_DIR / "data"
SYNTHETIC_SOURCE = "synthetic_mvp"

# Rebuild the same manifest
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

rng = random.Random(42)
n_images = 1000
labels = [0] * (n_images // 2) + [1] * (n_images // 2)
rng.shuffle(labels)
images_dir = DATA_DIR / "images"
records = []
for i, label in enumerate(labels):
    patient_id = f"P{i + 1:04d}"
    grade = 0 if label == 0 else 2
    path = images_dir / f"{patient_id}.png"
    records.append(ManifestRecord(
        image_path=str(path),
        original_label=grade,
        referral_label=label,
        patient_id=patient_id,
        source=SYNTHETIC_SOURCE,
    ))
manifest = DatasetManifest(records)

dd = build_development(
    manifest,
    source=SYNTHETIC_SOURCE,
    val_frac=0.2,
    split_seed=42,
    check_images=True,
)

# Save val manifest as JSON for evaluation
val_manifest_path = RUN_DIR / "val_manifest.json"
with open(val_manifest_path, "w") as f:
    json.dump(dd.val.to_dicts(), f)

# Evaluate
report = evaluate_checkpoint(
    str(BEST_PT),
    dd.val,
    source=SYNTHETIC_SOURCE,
    batch_size=16,
    threshold=None,
    device="cpu",
)

write_report(report, str(RUN_DIR / "evaluation_report.json"))

# Also write the standard report.json
final_report = {
    "config": config_dict,
    "best_val_metrics": ck.get("best_val_metrics"),
    "threshold": report["metrics"]["threshold"] if report.get("metrics") else None,
    "final_metrics": report["metrics"] if report.get("metrics") else None,
    "data_provenance": ck.get("data_provenance"),
    "pos_weight": ck["config"].get("pos_weight"),
    "n_train": len(dd.train),
    "n_val": len(dd.val),
    "val_distribution": dd.stats.get("val_distribution"),
    "train_distribution": dd.stats.get("train_distribution"),
}
with open(RUN_DIR / "report.json", "w") as f:
    json.dump(final_report, f, indent=2, default=str)

print("EVALUATION COMPLETE")
print(f"  val images: {report['n_images']}")
if report.get("metrics"):
    m = report["metrics"]
    print(f"  accuracy: {m['accuracy']:.4f}")
    print(f"  precision: {m['precision']:.4f}")
    print(f"  recall: {m['recall']:.4f}")
    print(f"  specificity: {m['specificity']:.4f}")
    print(f"  f1: {m['f1']:.4f}")
    print(f"  roc_auc: {m['roc_auc']:.4f}")
    print(f"  pr_auc: {m['pr_auc']:.4f}")
    print(f"  threshold: {m['threshold']:.4f}")
    print(f"  confusion_matrix: {m['confusion_matrix']}")
