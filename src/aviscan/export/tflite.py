"""Phase 9 FP32 TFLite conversion for the AviScan referral model.

Converts the already-validated Phase 8 ONNX export to a genuine **FP32**
TensorFlow Lite artifact (no quantization). The deployment contract is:

- input:  ``(1, 3, 224, 224)`` float32, raw RGB in [0, 1]
- output: ``(1, 1)`` float32, raw referral logit (no sigmoid in the model)
- the graph contains the ImageNet normalization internally

Conversion runs through the isolated conversion environment
(``.venv_tflite``, or the python named by ``AVISCAN_TFLITE_PYTHON``) via a
subprocess call to ``onnx2tf``; onnx2tf is intentionally **not imported** into
the main AviScan process, because the conversion environment has a different
(deliberately pinned) onnx/onnxscript/numpy dependency set.

The static-batch ONNX export reuses the Phase 8 ``export_onnx`` exporter with
``dynamic_batch=False`` — the Phase 8 ONNX contract (opset 17, dynamic batch,
fixed 224x224, internal normalization) is unchanged.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from ..infer.tflite import (
    INPUT_SHAPE,
    OUTPUT_SHAPE,
    TFLiteRuntimeError,
    _resolve_tflite_python,
    run_tflite_raw,
    tflite_signature,
)
from .onnx import export_onnx

PathLike = Union[str, Path]


class TFLiteConversionError(Exception):
    """Raised when TFLite conversion or verification cannot complete."""


def export_static_onnx(
    checkpoint_or_model,
    path: PathLike,
    *,
    opset: int = 17,
) -> Path:
    """Export a static-batch (batch=1) ONNX model for TFLite conversion.

    This is a Phase 9-only convenience wrapper that reuses the Phase 8
    ``export_onnx`` exporter unchanged, with ``dynamic_batch=False``. The
    Phase 8 default (dynamic batch) behavior is not modified.
    """
    return export_onnx(checkpoint_or_model, path, opset=opset, dynamic_batch=False)


def _check_conversion_env() -> str:
    py = _resolve_tflite_python()
    if not py:
        raise TFLiteConversionError(
            "the isolated TFLite conversion environment was not found. "
            "Create/use .venv_tflite (tensorflow-cpu + onnx2tf) or set "
            "AVISCAN_TFLITE_PYTHON to a Python that has onnx2tf installed."
        )
    return py


def convert_onnx_to_tflite(
    onnx_path: PathLike,
    output_path: PathLike,
    *,
    workdir: Optional[PathLike] = None,
    timeout: int = 1800,
) -> Path:
    """Convert a static-batch ONNX model to an FP32 TFLite artifact.

    Args:
        onnx_path: Input static-batch ONNX file (from ``export_static_onnx``).
        output_path: Destination ``.tflite`` path.
        workdir: Optional working directory for onnx2tf (defaults to a
            temporary directory that is cleaned up).
        timeout: Subprocess timeout in seconds.

    Returns:
        The validated ``output_path``.

    Raises:
        TFLiteConversionError: if the input is missing, the conversion env is
            unavailable, onnx2tf fails, no artifact is produced, or the
            resulting TFLite does not match the FP32 contract.
    """
    onnx_path = Path(onnx_path)
    output_path = Path(output_path)
    if not onnx_path.is_file():
        raise TFLiteConversionError(f"input ONNX file not found: {onnx_path}")

    tflite_python = _check_conversion_env()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    own_tmp = workdir is None
    tmp = (
        Path(tempfile.mkdtemp(prefix="aviscan_onnx2tf_"))
        if own_tmp
        else Path(workdir)
    )
    tmp.mkdir(parents=True, exist_ok=True)

    try:
        # FP32-only: keep the NCHW input layout (1,3,224,224) via -k, copy the
        # ONNX input/output op names (-coion), default tf_converter backend.
        # NO quantization flags are passed (no -ett/-qt/-oiqt/-odrqt/...).
        cmd = [
            tflite_python,
            "-m",
            "onnx2tf",
            "-i",
            str(onnx_path),
            "-o",
            str(tmp),
            "-k",
            "input",
            "-coion",
            "-v",
            "info",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise TFLiteConversionError(
                f"onnx2tf conversion timed out after {timeout}s"
            ) from exc

        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "")[-3000:]
            raise TFLiteConversionError(
                f"onnx2tf conversion failed rc={r.returncode}:\n{tail}"
            )

        tflite_files = sorted(tmp.glob("*.tflite"))
        if not tflite_files:
            raise TFLiteConversionError(
                "onnx2tf completed but produced no .tflite artifact"
            )
        candidates = [f for f in tflite_files if "_float32" in f.name] or tflite_files
        src = candidates[0]
        shutil.copyfile(src, output_path)

        # Validate the resulting artifact against the FP32 contract.
        _validate_tflite(output_path)
        return output_path
    finally:
        if own_tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _validate_tflite(tflite_path: PathLike) -> Dict[str, Any]:
    """Validate a TFLite artifact against the FP32 deployment contract."""
    try:
        sig = tflite_signature(tflite_path)
    except TFLiteRuntimeError as exc:
        raise TFLiteConversionError(f"cannot inspect TFLite artifact: {exc}") from exc

    ins, outs = sig["inputs"], sig["outputs"]
    if len(ins) != 1:
        raise TFLiteConversionError(f"expected exactly 1 input, got {len(ins)}")
    if len(outs) != 1:
        raise TFLiteConversionError(f"expected exactly 1 output, got {len(outs)}")

    i, o = ins[0], outs[0]
    if i["dtype"] != "float32":
        raise TFLiteConversionError(f"input dtype must be float32, got {i['dtype']}")
    if o["dtype"] != "float32":
        raise TFLiteConversionError(f"output dtype must be float32, got {o['dtype']}")
    if list(i["shape"]) != list(INPUT_SHAPE):
        raise TFLiteConversionError(
            f"input shape must be {list(INPUT_SHAPE)}, got {i['shape']}"
        )
    if list(o["shape"]) != list(OUTPUT_SHAPE):
        raise TFLiteConversionError(
            f"output shape must be {list(OUTPUT_SHAPE)}, got {o['shape']}"
        )
    if i.get("quant_scales") or o.get("quant_scales"):
        raise TFLiteConversionError(
            "quantized input/output detected; Phase 9 is FP32 only"
        )
    return sig


def verify_tflite_parity(
    model: torch.nn.Module,
    onnx_path: PathLike,
    tflite_path: PathLike,
    *,
    x: Optional[np.ndarray] = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Compare raw referral logits across PyTorch, ONNX Runtime, and TFLite.

    Uses identical raw [0, 1] RGB inputs at batch=1 (the deployment batch).
    Reports max absolute differences and pass/fail within ``atol``/``rtol``.

    Returns:
        A dict with the reference (PyTorch), ONNX Runtime and TFLite logits,
        the max absolute differences, the tolerance, and pass/fail flags.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise TFLiteConversionError(
            "onnxruntime is required for TFLite parity verification"
        ) from exc

    model.eval()
    onnx_path = Path(onnx_path)
    tflite_path = Path(tflite_path)
    if not onnx_path.is_file():
        raise TFLiteConversionError(f"ONNX file not found: {onnx_path}")
    if not tflite_path.is_file():
        raise TFLiteConversionError(f"TFLite file not found: {tflite_path}")

    if x is None:
        x = np.random.RandomState(0).rand(1, 3, 224, 224).astype(np.float32)
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if x.shape != INPUT_SHAPE:
        raise TFLiteConversionError(
            f"parity input must be {INPUT_SHAPE}, got {tuple(x.shape)}"
        )

    with torch.no_grad():
        torch_logit = float(model(torch.from_numpy(x))[0, 0])

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logit = float(sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0])

    tfl_logits = run_tflite_raw(tflite_path, x, backend=backend)
    tflite_logit = float(np.asarray(tfl_logits).reshape(-1)[0])

    d_onnx = float(abs(tflite_logit - onnx_logit))
    d_torch = float(abs(tflite_logit - torch_logit))
    ok_onnx = bool(np.isclose(tflite_logit, onnx_logit, atol=atol, rtol=rtol))
    ok_torch = bool(np.isclose(tflite_logit, torch_logit, atol=atol, rtol=rtol))

    return {
        "atol": atol,
        "rtol": rtol,
        "input_shape": list(x.shape),
        "input_dtype": str(x.dtype),
        "reference_logit": torch_logit,
        "onnx_logit": onnx_logit,
        "tflite_logit": tflite_logit,
        "max_abs_diff_tflite_vs_onnx": d_onnx,
        "max_abs_diff_tflite_vs_torch": d_torch,
        "tflite_vs_onnx_ok": ok_onnx,
        "tflite_vs_torch_ok": ok_torch,
        "parity_ok": bool(ok_onnx and ok_torch),
    }


__all__ = [
    "TFLiteConversionError",
    "convert_onnx_to_tflite",
    "export_static_onnx",
    "verify_tflite_parity",
]
