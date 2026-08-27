"""Phase 8 ONNX export for the AviScan referral model.

Exports the complete inference graph (backbone + PectenDualAttention +
global pooling + classifier) including the internal ImageNet normalization
buffers. ONNX consumers must provide raw RGB values in **[0, 1]** — the
graph performs normalization internally; no separately normalized input
contract is exposed.

Requires the optional ``onnx`` package (declared in the pyproject ``export``
extra). This module never installs anything; tests skip when the dependency
is absent and the missing dependency is reported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch

from ..infer.api import load_inference_model

PathLike = Union[str, Path]

#: Fixed spatial size used for export (matches the Phase 7 training contract).
EXPORT_SIZE = 224


class OnnxExportError(Exception):
    """Raised when ONNX export or parity verification cannot run."""


def _ensure_onnx() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise OnnxExportError(
            "the 'onnx' package is required for ONNX export and is not installed. "
            "Phase 8 does not install packages automatically; install it with "
            "`pip install -e '.[export]'` (or `pip install onnx`)."
        ) from exc


def _resolve_model(checkpoint_or_model) -> torch.nn.Module:
    """Return an eval-mode model from a checkpoint path or an nn.Module."""
    if isinstance(checkpoint_or_model, (str, Path)):
        # Rebuild the exact architecture from the checkpoint config.
        return load_inference_model(checkpoint_or_model).model
    if isinstance(checkpoint_or_model, torch.nn.Module):
        return checkpoint_or_model
    raise TypeError("checkpoint_or_model must be a checkpoint path or an nn.Module")


def export_onnx(
    checkpoint_or_model,
    path: PathLike,
    *,
    opset: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Export an AviScan model (or a Phase 7 checkpoint) to ONNX float32.

    Args:
        checkpoint_or_model: Path to a Phase 7 checkpoint, or an
            ``AviScanReferralModel`` instance.
        path: Output ``.onnx`` path.
        opset: ONNX opset version (>= 14 required for HardSwish; default 17).
        dynamic_batch: If True, the batch axis is dynamic on input and output.

    Returns:
        The exported path.

    Notes:
        - ``model.eval()`` is enforced inside this helper (BatchNorm running
          stats; Dropout identity). Only inference behavior is exported.
        - Input contract: ``(B, 3, 224, 224)`` float32 raw RGB in [0, 1];
          normalization is part of the exported graph.
        - Fixed spatial dimensions 224x224; dynamic batch dimension.
    """
    _ensure_onnx()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model = _resolve_model(checkpoint_or_model)
    model.eval()  # enforced here — do not rely on the caller

    dummy = torch.randn(1, 3, EXPORT_SIZE, EXPORT_SIZE)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}

    try:
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            # Use the TorchScript exporter backend: torch 2.11's default
            # (dynamo) exporter clamps any requested opset < 18 to 18, which
            # would violate the Phase 8 spec (opset 17). The legacy backend
            # honors ``opset_version`` exactly.
            dynamo=False,
        )
    except Exception as exc:
        raise OnnxExportError(f"ONNX export failed: {exc}") from exc
    return path


def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: PathLike,
    *,
    batch_sizes: Tuple[int, ...] = (1, 4),
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> Dict[str, Any]:
    """Compare PyTorch and ONNX Runtime raw referral logits.

    Runs the same random inputs through both runtimes and reports per-batch
    maximum absolute differences and parity within ``atol``/``rtol``.

    Requires ``onnxruntime`` (already expected to be available).

    Returns:
        A dict with per-batch results and an overall ``parity_ok`` flag.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise OnnxExportError(
            "onnxruntime is required for parity verification and is not installed"
        ) from exc

    model.eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    batches: Dict[str, Dict[str, Any]] = {}
    for b in batch_sizes:
        x = torch.randn(int(b), 3, EXPORT_SIZE, EXPORT_SIZE)
        with torch.no_grad():
            torch_logits = model(x).detach().cpu().numpy()
        ort_logits = sess.run(None, {input_name: x.numpy()})[0]
        diff = float(np.max(np.abs(torch_logits - ort_logits)))
        batches[str(int(b))] = {
            "max_abs_diff": diff,
            "within_atol": bool(
                np.allclose(torch_logits, ort_logits, atol=atol, rtol=rtol)
            ),
        }
    return {
        "atol": atol,
        "rtol": rtol,
        "batch_sizes": [int(b) for b in batch_sizes],
        "batches": batches,
        "parity_ok": all(r["within_atol"] for r in batches.values()),
    }
