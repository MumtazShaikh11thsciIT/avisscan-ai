"""Command-line entry point for Phase 7 training."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from ..data.fixtures import build_fixture_manifest
from .config import TrainConfig
from .dataset import build_development, build_idrid_development_manifest
from .loop import run_training


def _build_config(args) -> TrainConfig:
    cfg = TrainConfig()
    if args.config:
        cfg = TrainConfig.from_json(args.config)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lambda_aux": args.lambda_aux,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "threshold": args.threshold,
        "run_dir": args.run_dir,
        "resume_from": args.resume_from,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    if args.smoke:
        cfg.epochs = 2
        cfg.batch_size = 4
        cfg.img_size = 64
        cfg.lesion_mask_size = 2
        cfg.early_stop_patience = 0
        cfg.checkpoint_every = 1
        # deterministic fixture split with a mixed-class validation subset
        cfg.split_seed = 6
        if cfg.run_dir is None:
            cfg.run_dir = str(Path(tempfile.mkdtemp(prefix="aviscan_smoke_")))
    return cfg


def _print_summary(report, dd) -> None:
    bm = report.get("best_val_metrics") or {}
    fm = report.get("final_metrics") or {}
    print("=== AviScan Phase 7 training summary ===")
    print(f"  train={len(dd.train)}  val={len(dd.val)}  official_test_preserved={len(dd.official_test)}")
    print(f"  pos_weight={report.get('pos_weight')}")
    print(f"  epochs_run={report.get('epochs_run')}  best_epoch={report.get('best_epoch')}")
    print(f"  best val ROC-AUC={bm.get('roc_auc')}  PR-AUC={bm.get('pr_auc')}")
    print(f"  final threshold={report.get('threshold')}  "
          f"sens={fm.get('sensitivity')}  spec={fm.get('specificity')}  f1={fm.get('f1')}")
    print(f"  run_dir={report.get('run_dir')}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AviScan Phase 7 training")
    parser.add_argument("--idrid-root", default=None,
                        help="IDRiD root (falls back to env AVISCAN_IDRID_ROOT)")
    parser.add_argument("--config", default=None, help="path to a TrainConfig JSON")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lambda-aux", type=float)
    parser.add_argument("--val-frac", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--fixture", action="store_true",
                        help="train on synthetic fixture data (no real IDRiD required)")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny synthetic CPU end-to-end smoke run")
    args = parser.parse_args(argv)
    cfg = _build_config(args)

    if args.smoke or args.fixture:
        base = Path(cfg.run_dir) if cfg.run_dir else Path(tempfile.mkdtemp(prefix="aviscan_fixture_"))
        base.mkdir(parents=True, exist_ok=True)
        n_patients = 16 if args.smoke else 12
        manifest = build_fixture_manifest(
            base / "data", n_patients=n_patients, images_per_patient=1, seed=cfg.seed
        )
        dd = build_development(
            manifest, source="fixture", val_frac=cfg.val_frac, split_seed=cfg.split_seed
        )
        provenance = {"dataset": "fixture", "synthetic": True}
    else:
        idrid_root = args.idrid_root or os.environ.get("AVISCAN_IDRID_ROOT")
        if not idrid_root:
            print(
                "ERROR: --idrid-root (or AVISCAN_IDRID_ROOT) is required for real IDRiD "
                "training. Use --smoke/--fixture for synthetic runs.",
                file=sys.stderr,
            )
            return 2
        dd = build_idrid_development_manifest(
            idrid_root, val_frac=cfg.val_frac, split_seed=cfg.split_seed
        )
        provenance = {
            "dataset": "idrid",
            "idrid_root": os.path.abspath(idrid_root),
            "n_train": len(dd.train),
            "n_val": len(dd.val),
            "n_official_test": len(dd.official_test),
            "split_seed": cfg.split_seed,
            "messidor2_isolated": True,
            "official_test_excluded": True,
            "label_mapping": "ICDR 0,1 -> 0 (no referral); 2,3,4 -> 1 (referral)",
        }

    if cfg.run_dir is None:
        cfg.run_dir = str(Path("runs") / f"run_seed{cfg.seed}")
    cfg.pos_weight = dd.pos_weight
    report = run_training(
        cfg, train_manifest=dd.train, val_manifest=dd.val, provenance=provenance
    )
    _print_summary(report, dd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
