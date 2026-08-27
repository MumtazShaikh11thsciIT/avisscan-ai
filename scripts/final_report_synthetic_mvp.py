"""Generate final synthetic MVP report."""
import json
from pathlib import Path

RUN_DIR = Path(r"C:\Users\HP\aviscan\runs\synthetic_mvp_v1")
DEPLOY_DIR = Path(r"C:\Users\HP\aviscan\deploy")

# Load reports
with open(RUN_DIR / "evaluation_report.json") as f:
    eval_report = json.load(f)

with open(RUN_DIR / "best.json") as f:
    best = json.load(f)

with open(RUN_DIR / "data/manifest_summary.json") as f:
    manifest_summary = json.load(f)

metrics = eval_report["metrics"]

report = {
    "title": "AviScan SYNTHETIC MVP Report",
    "disclaimer": {
        "type": "SYNTHETIC MVP / DEMO ONLY",
        "clinical_validation": False,
        "description": "This model was trained and evaluated on synthetic gradient images. It has NOT been trained on real medical images and has NOT undergone clinical validation. It must NOT be used for diagnosis or patient treatment. External validation on an independent clinical dataset is required.",
    },
    "dataset": {
        "name": "synthetic_mvp",
        "path": str(RUN_DIR / "data"),
        "type": "synthetic_gradient_images",
        "n_images": manifest_summary["n_images"],
        "image_size": "64x64 RGB PNG",
        "class_distribution": manifest_summary["class_distribution"],
        "referral_mapping": "grade 0,1 -> referral 0 (NO REFER); grade 2,3,4 -> referral 1 (REFER)",
        "seed": manifest_summary["seed"],
    },
    "split": {
        "method": "patient_level_split_manifest",
        "train_fraction": 0.8,
        "val_fraction": 0.2,
        "split_seed": best["config"]["split_seed"],
        "n_train": 800,
        "n_val": 200,
        "overlap_check": "no_patient_leakage_assertion_passed",
    },
    "training": {
        "model_architecture": "MobileNetV3-Small + PectenDualAttention + binary referral head",
        "epochs_run": len(best["metrics_history"]),
        "best_epoch": best["epoch"],
        "batch_size": best["config"]["batch_size"],
        "optimizer": "AdamW",
        "learning_rate": best["config"]["lr"],
        "weight_decay": best["config"]["weight_decay"],
        "device": "cpu",
        "random_seed": best["config"]["seed"],
        "early_stopping_patience": best["config"]["early_stop_patience"],
        "pos_weight": best["config"]["pos_weight"],
    },
    "validation": {
        "n_val_images": eval_report["n_images"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall_sensitivity": metrics["recall"],
        "specificity": metrics["specificity"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "threshold": metrics["threshold"],
        "confusion_matrix": metrics["confusion_matrix"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tn": metrics["tn"],
        "note": "Validation set is the held-out 20% from the synthetic training dataset. NOT external data.",
    },
    "deployment": {
        "onnx": {
            "path": str(DEPLOY_DIR / "synthetic_mvp_model.onnx"),
            "status": "exported",
            "size_bytes": (DEPLOY_DIR / "synthetic_mvp_model.onnx").stat().st_size,
            "opset": 17,
            "input": "float32 [1, 3, 224, 224] raw RGB [0,1]",
            "output": "float32 [1, 1] raw logit",
        },
        "tflite": {
            "path": str(DEPLOY_DIR / "synthetic_mvp_model.tflite"),
            "status": "exported",
            "size_bytes": (DEPLOY_DIR / "synthetic_mvp_model.tflite").stat().st_size,
            "input": "float32 [1, 3, 224, 224]",
            "output": "float32 [1, 1]",
            "quantization": "FP32 (none)",
        },
        "parity": {
            "status": "PASSED",
            "max_abs_diff_tflite_vs_onnx": 3.672e-05,
            "max_abs_diff_tflite_vs_torch": 2.337e-05,
        },
    },
    "artifacts": {
        "checkpoint_best": str(RUN_DIR / "best.pt"),
        "checkpoint_last": str(RUN_DIR / "last.pt"),
        "report": str(RUN_DIR / "report.json"),
        "evaluation_report": str(RUN_DIR / "evaluation_report.json"),
        "onnx": str(DEPLOY_DIR / "synthetic_mvp_model.onnx"),
        "tflite": str(DEPLOY_DIR / "synthetic_mvp_model.tflite"),
        "tflite_sidecar": str(DEPLOY_DIR / "synthetic_mvp_model.tflite.json"),
    },
    "limitations": [
        "This is an MVP/demo model trained on synthetic gradient images.",
        "It is trained on synthetic data only, NOT real clinical retinal images.",
        "It has NOT undergone clinical validation.",
        "It should NOT be used for diagnosis or patient treatment.",
        "External validation on an independent clinical dataset is required.",
        "Perfect metrics are expected for synthetic data with class-distinct visual patterns and do not indicate clinical performance.",
    ],
}

with open(RUN_DIR / "FINAL_REPORT.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

print("FINAL REPORT WRITTEN")
