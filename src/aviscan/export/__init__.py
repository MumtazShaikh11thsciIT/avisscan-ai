"""Export pipelines for the AviScan referral model.

Phase 8: ONNX export (opset 17, dynamic batch, fixed 224x224, internal
normalization) + ONNX Runtime parity.
Phase 9: FP32 TFLite conversion (static batch 1) + FP32 parity.

INT8 / dynamic-range / full-integer quantization, calibration, and mobile /
Flutter / serving deployment remain out of scope and are not implemented.
"""

from .onnx import OnnxExportError, export_onnx, verify_onnx_parity
from .tflite import (
    TFLiteConversionError,
    convert_onnx_to_tflite,
    export_static_onnx,
    verify_tflite_parity,
)

__all__ = [
    "OnnxExportError",
    "export_onnx",
    "verify_onnx_parity",
    "TFLiteConversionError",
    "convert_onnx_to_tflite",
    "export_static_onnx",
    "verify_tflite_parity",
]
