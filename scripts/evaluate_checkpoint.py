"""CLI: evaluate a trained AviScan checkpoint against a manifest (Phase 8).

Usage:
  python scripts/evaluate_checkpoint.py --checkpoint runs/run1/best.pt \
      --manifest-json manifest.json --source messidor2 --out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aviscan.data.manifest import DatasetManifest  # noqa: E402
from aviscan.eval.evaluate import evaluate_checkpoint, write_report  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate an AviScan checkpoint against a manifest"
    )
    parser.add_argument("--checkpoint", required=True, help="path to a Phase 7 checkpoint (.pt)")
    parser.add_argument("--manifest-json", required=True,
                        help="path to a DatasetManifest JSON (DatasetManifest.to_dicts)")
    parser.add_argument("--source", default=None,
                        help="optional source filter (e.g. idrid, messidor2)")
    parser.add_argument("--out", default="evaluation_report.json",
                        help="output path (.json or .csv)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the checkpoint threshold")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    with open(args.manifest_json, encoding="utf-8") as f:
        manifest = DatasetManifest.from_dicts(json.load(f))

    report = evaluate_checkpoint(
        args.checkpoint,
        manifest,
        source=args.source,
        batch_size=args.batch_size,
        threshold=args.threshold,
        device=args.device,
    )
    write_report(report, args.out)

    metrics = report.get("metrics")
    print(f"evaluated {report['n_images']} images -> {args.out}")
    if metrics is not None:
        print(
            f"  threshold={metrics['threshold']:.4f} "
            f"roc_auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f} "
            f"sensitivity={metrics['sensitivity']:.4f} "
            f"specificity={metrics['specificity']:.4f} f1={metrics['f1']:.4f}"
        )
    else:
        print("  (no referral labels present — predictions only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
