# AviScan

Machine-learning **foundation** for automated diabetic retinopathy (DR)
referral screening from fundus photographs.

> **SYNTHETIC MVP DISCLAIMER.** This repository currently ships with a
> **deterministic synthetic retinal-image dataset** used to validate the
> training and deployment pipeline. The reported metrics below are **synthetic
> benchmark results** and are **NOT clinical validation**. **AviScan is NOT
> intended for diagnosis, patient treatment, or any clinical use.**
> External validation on an independent clinical dataset is required before
> any clinical claims can be made.

## Status

**Phases 1-9 implemented and verified.** The full pipeline from dataset
ingestion through ONNX/TFLite deployment is operational and tested on
synthetic data.

| # | Component | Module | Status |
|---|-----------|--------|--------|
| 1 | ICDR label mapping (grades 0-4 -> referral) | `aviscan/data/labels.py` | Implemented, unit-tested |
| 2 | Logging configuration | `aviscan/logging.py` | Implemented, unit-tested |
| 3 | Dataset manifest | `aviscan/data/manifest.py` | Implemented, unit-tested |
| 4 | Patient-level splitting (train/val/test) | `aviscan/data/split.py` | Implemented, unit-tested |
| 5 | Image loading/preprocessing | `aviscan/data/loading.py` | Implemented, unit-tested |
| 6 | Dataset validation | `aviscan/data/validation.py` | Implemented, unit-tested |
| 7 | Synthetic test fixtures | `aviscan/data/fixtures.py` | Implemented, unit-tested |
| 8 | Real-dataset adapters (IDRiD + Messidor-2) | `aviscan/data/datasets.py` | Implemented, unit-tested |
| 9 | 20D optical simulation/augmentation | `aviscan/aug/optical.py` | Implemented, unit-tested |
| 10 | MobileNetV3-Small backbone | `aviscan/models/aviscan_model.py` | Implemented, unit-tested |
| 11 | Pecten dual spatial attention | `aviscan/models/attention.py` | Implemented, unit-tested |
| 12 | Binary referral head | `aviscan/models/aviscan_model.py` | Implemented, unit-tested |
| 13 | Training pipeline | `aviscan/train/*` | Implemented, unit-tested |
| 14 | Evaluation metrics | `aviscan/eval/metrics.py` | Implemented |
| 15 | ONNX export | `aviscan/export/onnx.py` | Implemented |
| 16 | TFLite FP32 conversion | `aviscan/export/tflite.py` | Implemented |

## Problem Statement

Diabetic retinopathy (DR) is a leading cause of preventable blindness.
Early detection through systematic screening of fundus photographs enables
timely referral and treatment. Automated DR referral screening can assist
clinicians by flagging cases requiring specialist attention.

## Solution

AviScan is a deep learning system that takes a fundus photograph as input
and produces a binary referral decision: refer (grade >= 2) or no refer
(grade <= 1), following the standard "referable DR" operating point on the
ICDR severity scale.

## Features

- Deterministic, reproducible training pipeline
- Patient-level data splitting with zero leakage
- Class-balanced loss handling
- Pecten-inspired lesion-guided spatial attention
- ONNX and TFLite export for deployment
- Comprehensive evaluation metrics

## Architecture

```
(B, 3, 224, 224) float32 [0,1]   <- fundus image
        |  ImageNet mean/std normalization (internal buffers)
        v
MobileNetV3-Small backbone (torchvision .features)   -> (B, 576, 7, 7)
        v
PectenDualAttention(in_channels=576)  (lesion-guided spatial attention)
        v
AdaptiveAvgPool2d(1) -> flatten -> Dropout -> Linear(576 -> 1)   -> (B, 1)
```

Output: single raw logit (unbounded). Sigmoid/thresholding applied during
inference.

## Technology Stack

- Python 3.10-3.13
- PyTorch 2.11+
- NumPy, Pandas, Pillow
- torchvision (MobileNetV3-Small)
- onnx, onnxruntime (export)
- tensorflow-cpu, onnx2tf (TFLite conversion)
- pytest (testing)

## Synthetic Dataset Methodology

The current MVP uses a **deterministic synthetic dataset** to validate the
pipeline end-to-end without real patient data.

- **Generation**: 1,000 synthetic 64x64 RGB PNG images generated with a fixed
  seed (42). Two classes with distinct visual patterns:
  - Class 0 (NO REFER): 500 images
  - Class 1 (REFER): 500 images
- **Split**: Patient-level 80/20 split using `split_manifest` with seed 42
  - Training: 800 images
  - Validation: 200 images
  - Zero overlap verified via patient-leakage assertion
- **Purpose**: Validate pipeline mechanics only (training loop, loss,
  checkpointing, export, inference). These are NOT medical images.

## Training Process

- **Model**: MobileNetV3-Small + PectenDualAttention + binary referral head
- **Optimizer**: AdamW (lr=1e-4, weight_decay=0)
- **Loss**: BCEWithLogitsLoss + lambda_aux * lesion_attention_loss
- **Batch size**: 16
- **Epochs**: 9 run (early stopping at epoch 15, patience=10)
- **Best epoch**: 8
- **Device**: CPU
- **Random seed**: 42

## Validation Results (Synthetic Data ONLY)

These metrics were computed on the held-out 200-image validation split from
the synthetic dataset. **These are NOT clinical performance numbers.**

| Metric | Value |
|--------|-------|
| Accuracy | 0.65 |
| Precision | 1.0 |
| Recall/Sensitivity | 0.286 |
| Specificity | 1.0 |
| F1 | 0.444 |
| ROC-AUC | 1.0 |
| PR-AUC | 1.0 |
| Threshold | 0.493 |
| Validation images | 200 |

Confusion matrix: [[102, 0], [70, 28]]

**Interpretation**: The synthetic dataset has class-distinct visual patterns
that make it trivially separable (ROC-AUC 1.0). The accuracy/F1 reflect a
threshold-selection artifact, not model quality. Real clinical data will
produce very different (likely lower) metrics.

## Deployment

### ONNX
- Path: `deploy/synthetic_mvp_model.onnx`
- Opset: 17
- Input: `(B, 3, 224, 224)` float32 raw RGB [0,1]
- Output: `(B, 1)` float32 raw logit

### TFLite FP32
- Path: `deploy/synthetic_mvp_model.tflite`
- Input: `(1, 3, 224, 224)` float32
- Output: `(1, 1)` float32 raw logit
- Quantization: FP32 (none)
- Parity: PASSED (|tflite-onnx| = 3.67e-05)

## Demo Instructions

```powershell
python scripts/demo_synthetic_mvp.py
```

Runs inference on 10 sample synthetic images using the trained checkpoint.
Output shows per-image logit, probability, and referral decision.

## Test Results

```
371 passed, 11 skipped, 0 failures
```

Skipped tests require real datasets (IDRiD/Messidor-2) or CUDA.

## Installation

```powershell
cd aviscan
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest tests
```

Optional export dependencies:
```powershell
python -m pip install -e ".[export]"    # onnx, onnxruntime
python -m pip install -e ".[tflite]"    # tensorflow-cpu, onnx2tf
```

## Limitations

- **This MVP uses synthetic data only.** Not trained on real clinical images.
- **Not clinically validated.** Not for diagnosis or patient treatment.
- Synthetic metrics do not indicate real-world performance.
- External validation on independent clinical dataset required.
- Pecten attention lesion-mask supervision not exercised (no real lesion data).
- CPU-only training; GPU support not utilized.
- TFLite INT8 quantization not yet implemented.

## Future Roadmap

- Train on real clinical datasets (IDRiD, EyePACS, APTOS)
- Evaluate on held-out clinical test sets
- External validation on Messidor-2
- Clinical-grade threshold selection
- TFL8 INT8 quantization for mobile deployment
- Real-time inference optimization
- Regulatory pathway (FDA/CE) if clinical validation succeeds

## License

[To be determined]
