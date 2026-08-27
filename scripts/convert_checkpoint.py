"""Phase 9 conversion CLI: checkpoint -> static ONNX -> FP32 TFLite.

Converts an already-validated Phase 7/8 checkpoint into a genuine FP32 TFLite
artifact (no INT8, no dynamic-range quantization, no calibration), preserves
the checkpoint-selected referral threshold in a sidecar JSON, and verifies
FP32 numerical parity against ONNX Runtime and PyTorch.

Example::

    python scripts/convert_checkpoint.py --checkpoint smoke_run/best.pt \
        --out deploy/model.tflite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from aviscan.export.tflite import (
    TFLiteConversionError,
    convert_onnx_to_tflite,
    export_static_onnx,
    verify_tflite_parity,
)
from aviscan.infer.api import load_inference_model
from aviscan.infer.tflite import tflite_signature
from aviscan.train.checkpoint import CheckpointError, load_checkpoint

_DEFAULT_THRESHOLD = 0.5


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="convert_checkpoint",
        description="AviScan Phase 9: convert a checkpoint to FP32 TFLite.",
    )
    ap.add_argument("--checkpoint", required=True, help="Phase 7 checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="output .tflite path")
    ap.add_argument(
        "--onnx-out",
        default=None,
        help="intermediate static-batch .onnx path (default: <out>.onnx)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    ckpt = Path(args.checkpoint)
    out = Path(args.out)
    onnx_out = Path(args.onnx_out) if args.onnx_out else out.with_suffix(".onnx")

    if not ckpt.is_file():
        print(f"ERROR: checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    try:
        ck = load_checkpoint(ckpt)
    except CheckpointError as exc:
        print(f"ERROR: could not load checkpoint: {exc}", file=sys.stderr)
        return 2

    checkpoint_threshold = ck.get("threshold")
    threshold = checkpoint_threshold if checkpoint_threshold is not None else _DEFAULT_THRESHOLD

    print(f"checkpoint   : {ckpt}")
    print(f"checkpoint threshold : {checkpoint_threshold}  (effective: {threshold})")
    print(f"onnx out     : {onnx_out}")
    print(f"tflite out   : {out}")

    try:
        # 1) static-batch ONNX (reuses Phase 8 exporter, dynamic_batch=False)
        export_static_onnx(ckpt, onnx_out, opset=17)
        print(f"[1/3] static ONNX exported : {onnx_out} ({onnx_out.stat().st_size} bytes)")

        # 2) FP32 TFLite conversion in the isolated environment
        convert_onnx_to_tflite(onnx_out, out)
        print(f"[2/3] FP32 TFLite produced : {out} ({out.stat().st_size} bytes)")

        sig = tflite_signature(out)
        ins = sig["inputs"][0]
        outs = sig["outputs"][0]
        print(f"      input  : {ins['dtype']} {ins['shape']}  (raw RGB in [0,1])")
        print(f"      output : {outs['dtype']} {outs['shape']}  (raw logit, no sigmoid)")

        # sidecar JSON (threshold preserved from checkpoint)
        sidecar = Path(str(out) + ".json")
        sidecar.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "phase": 9,
                    "threshold": threshold,
                    "checkpoint_threshold": checkpoint_threshold,
                    "input": ins,
                    "output": outs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"      sidecar: {sidecar}  (threshold={threshold})")

        # 3) parity verification
        model = load_inference_model(ckpt).model
        parity = verify_tflite_parity(model, onnx_out, out)
        print(f"[3/3] parity  : {parity['parity_ok']}")
        print(f"      reference logit        : {parity['reference_logit']:.6e}")
        print(f"      onnx logit             : {parity['onnx_logit']:.6e}")
        print(f"      tflite logit           : {parity['tflite_logit']:.6e}")
        print(f"      |tflite-onnx|          : {parity['max_abs_diff_tflite_vs_onnx']:.3e}  (atol {parity['atol']})")
        print(f"      |tflite-torch|         : {parity['max_abs_diff_tflite_vs_torch']:.3e}  (atol {parity['atol']})")

        if not parity["parity_ok"]:
            print("ERROR: FP32 TFLite parity FAILED.", file=sys.stderr)
            return 1
        print("conversion  : SUCCESS (FP32 TFLite, parity verified)")
        return 0
    except TFLiteConversionError as exc:
        print(f"ERROR: conversion failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - defensive
        print(f"ERROR: unexpected failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
