"""Export synthetic MVP checkpoint to ONNX and TFLite."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\HP\aviscan")

from aviscan.export.tflite import (
    TFLiteConversionError,
    convert_onnx_to_tflite,
    export_static_onnx,
    verify_tflite_parity,
)
from aviscan.infer.api import load_inference_model
from aviscan.infer.tflite import tflite_signature
from aviscan.train.checkpoint import CheckpointError, load_checkpoint

CKPT = Path(r"C:\Users\HP\aviscan\runs\synthetic_mvp_v1\best.pt")
DEPLOY_DIR = Path(r"C:\Users\HP\aviscan\deploy")
ONNX_OUT = DEPLOY_DIR / "synthetic_mvp_model.onnx"
TFLITE_OUT = DEPLOY_DIR / "synthetic_mvp_model.tflite"

ck = load_checkpoint(CKPT)
checkpoint_threshold = ck.get("threshold")
threshold = checkpoint_threshold if checkpoint_threshold is not None else 0.5

print(f"checkpoint: {CKPT}")
print(f"threshold: {threshold}")

export_static_onnx(CKPT, ONNX_OUT, opset=17)
print(f"[1/3] ONNX exported: {ONNX_OUT} ({ONNX_OUT.stat().st_size} bytes)")

convert_onnx_to_tflite(ONNX_OUT, TFLITE_OUT)
print(f"[2/3] TFLite produced: {TFLITE_OUT} ({TFLITE_OUT.stat().st_size} bytes)")

sig = tflite_signature(TFLITE_OUT)
ins = sig["inputs"][0]
outs = sig["outputs"][0]
print(f"  input: {ins['dtype']} {ins['shape']}")
print(f"  output: {outs['dtype']} {outs['shape']}")

sidecar = Path(str(TFLITE_OUT) + ".json")
sidecar.write_text(
    json.dumps(
        {
            "format_version": 1,
            "phase": 9,
            "threshold": threshold,
            "checkpoint_threshold": checkpoint_threshold,
            "input": ins,
            "output": outs,
            "dataset": "synthetic_mvp",
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"  sidecar: {sidecar}")

model = load_inference_model(CKPT).model
parity = verify_tflite_parity(model, ONNX_OUT, TFLITE_OUT)
print(f"[3/3] parity: {parity['parity_ok']}")
print(f"  ref logit: {parity['reference_logit']:.6e}")
print(f"  onnx logit: {parity['onnx_logit']:.6e}")
print(f"  tflite logit: {parity['tflite_logit']:.6e}")
print(f"  |tflite-onnx|: {parity['max_abs_diff_tflite_vs_onnx']:.3e}")
print(f"  |tflite-torch|: {parity['max_abs_diff_tflite_vs_torch']:.3e}")

if not parity["parity_ok"]:
    print("ERROR: parity FAILED")
    sys.exit(1)

print("EXPORT SUCCESS")
