"""Phase 8 evaluation runner.

Evaluates a trained checkpoint against a supplied manifest using the Phase 8
inference path and the existing Phase 7 metrics. Output is machine-readable
(JSON or CSV). Outputs are engineering/model metrics only — no clinical
claims are made.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from ..data.manifest import DatasetManifest
from ..infer.api import load_inference_model
from .metrics import binary_metrics, pr_auc, roc_auc

PathLike = Union[str, Path]


def evaluate_checkpoint(
    checkpoint_path: PathLike,
    manifest: DatasetManifest,
    *,
    source: Optional[str] = None,
    batch_size: int = 16,
    threshold: Optional[float] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run inference over a manifest and compute metrics when labels exist.

    Args:
        checkpoint_path: Path to a Phase 7 checkpoint.
        manifest: Manifest of records to evaluate.
        source: Optional source filter applied to the manifest.
        batch_size: Inference batch size.
        threshold: Optional threshold override (defaults to checkpoint value).
        device: Torch device string.

    Returns:
        A report dict with per-image predictions and, when referral labels
        are present, binary metrics, ROC-AUC and PR-AUC at the active
        threshold.
    """
    if source is not None:
        manifest = manifest.filter(lambda r: r.source == source)
    if len(manifest) == 0:
        raise ValueError("manifest is empty after source filtering")

    model = load_inference_model(checkpoint_path, device=device, threshold=threshold)
    predictions = model.predict_manifest(manifest, batch_size=batch_size)

    report: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "source": source,
        "n_images": len(predictions),
        "threshold": model.threshold,
        "predictions": predictions,
    }

    labels = [p["referral_label"] for p in predictions]
    if labels and all(l is not None for l in labels):
        y_true = labels
        y_prob = [p["probability"] for p in predictions]
        metrics = binary_metrics(y_true, y_prob, threshold=model.threshold)
        metrics["roc_auc"] = roc_auc(y_true, y_prob)
        metrics["pr_auc"] = pr_auc(y_true, y_prob)
        report["metrics"] = metrics
    return report


def write_report(report: Dict[str, Any], out_path: PathLike) -> None:
    """Write an evaluation report to JSON (default) or CSV (``.csv`` suffix)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        rows = report.get("predictions", [])
        fieldnames = [
            "image_path", "patient_id", "original_label", "referral_label",
            "logit", "probability", "referral", "threshold",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=_json_default)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)!r}")
