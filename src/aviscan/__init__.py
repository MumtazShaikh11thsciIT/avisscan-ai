"""AviScan — ML foundation for automated diabetic retinopathy referral screening.

This package provides the *foundation* components of the AviScan pipeline:

- ``aviscan.data``     dataset loaders (APTOS 2019, EyePACS, IDRiD, Messidor-2),
                       patient-level splitting, ICDR label mapping
- ``aviscan.aug``      20D optical augmentation (aperture/vignetting, glare,
                       radial distortion, chromatic aberration)
- ``aviscan.models``   MobileNetV3-Small backbone, Pecten-inspired dual
                       spatial attention, binary referral head
- ``aviscan.train``    training configuration, focal loss, class-balanced
                       sampling, training loop
- ``aviscan.eval``     sensitivity/specificity/precision/recall/F1/ROC-AUC,
                       confusion matrices, threshold selection
- ``aviscan.export``   ONNX + TFLite (INT8) export pipeline

HONESTY NOTE: this is a code foundation. No model weights are shipped, no
datasets are bundled, and no clinical performance figures are claimed.
All metrics must be measured by the user on real, locally-provided data.
"""

__version__ = "0.1.0"
