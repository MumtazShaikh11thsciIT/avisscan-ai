"""Phase 9 TFLite FP32 inference wrapper for the AviScan referral model.

Loads a converted FP32 ``.tflite`` artifact and provides a clean,
inference-only prediction interface (zero training behavior, no optimizer,
no gradients).

Input contract: ``(1, 3, 224, 224)`` float32 raw RGB with values in **[0, 1]**.
The converted graph contains the ImageNet normalization internally (it was
carried through from the Phase 8 ONNX export), so this wrapper performs **no
additional normalization**.

The TFLite model output is a single raw referral logit (shape ``(1, 1)``,
float32, **no sigmoid inside the model**). This wrapper applies exactly one
sigmoid to obtain the probability, then makes the referral decision as
``probability >= threshold``.

Interpreter backends are resolved automatically, in order:
``ai_edge_litert`` -> ``tflite_runtime`` -> ``tensorflow.lite``. If none of
these is importable in the current process (the main AviScan environment has
no TensorFlow stack), inference falls back to a subprocess bridge that runs
inside the isolated conversion environment (``.venv_tflite``, or the python
named by ``AVISCAN_TFLITE_PYTHON``). This keeps the wrapper usable in the main
environment without installing TensorFlow there.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image

from ..data.loading import preprocess_image

PathLike = Union[str, Path]

#: Fixed inference spatial size (matches the Phase 7 training contract).
_INPUT_SIZE = 224

#: Neutral fallback when no threshold is available. It is a neutral default,
#: not a clinical operating point (mirrors aviscan.infer.api).
_DEFAULT_THRESHOLD = 0.5

#: (batch, channels, height, width) deployment input contract.
INPUT_SHAPE = (1, 3, 224, 224)

#: (batch, logit) deployment output contract.
OUTPUT_SHAPE = (1, 1)

_INTERP_CACHE: Dict[str, Any] = {}


class TFLiteRuntimeError(Exception):
    """Raised when the TFLite runtime/artifact cannot be used."""


# --------------------------------------------------------------------------
# Environment / interpreter resolution
# --------------------------------------------------------------------------
def _resolve_tflite_python() -> Optional[str]:
    """Return a Python interpreter that has a TFLite runtime (e.g. TensorFlow).

    Resolution order: ``AVISCAN_TFLITE_PYTHON`` env var, then the sibling
    ``.venv_tflite`` conversion environment next to the checkout.
    """
    env = os.environ.get("AVISCAN_TFLITE_PYTHON")
    if env and os.path.isfile(env):
        return env
    root = Path(__file__).resolve().parents[3]  # src/aviscan/infer -> checkout root
    for cand in (
        root / ".venv_tflite" / "Scripts" / "python.exe",
        root / ".venv_tflite" / "bin" / "python",
    ):
        if os.path.isfile(cand):
            return str(cand)
    return None


def _inprocess_interpreter():
    """Return an importable module exposing ``Interpreter``, or None."""
    for modname in (
        "ai_edge_litert.interpreter",
        "tflite_runtime.interpreter",
        "tensorflow.lite",
    ):
        try:
            mod = __import__(modname, fromlist=["Interpreter"])
            if hasattr(mod, "Interpreter"):
                return mod
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------
# Embedded probe script (runs in the TFLite environment via subprocess)
# --------------------------------------------------------------------------
_PROBE_SCRIPT = r"""
import json, sys
import numpy as np
try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except Exception:
    try:
        from tflite_runtime import interpreter as tri
        Interpreter = tri.Interpreter
    except Exception:
        from ai_edge_litert import interpreter as aei
        Interpreter = aei.Interpreter

def _info(d):
    q = d.get("quantization_parameters") or {}
    scales = q.get("scales")
    quant = []
    if scales is not None:
        try:
            quant = [float(s) for s in np.asarray(scales).reshape(-1)]
        except Exception:
            quant = []
    return {
        "name": d["name"],
        "shape": [int(s) for s in d["shape"]],
        "dtype": getattr(d["dtype"], "__name__", str(d["dtype"])),
        "quant_scales": quant,
    }

mode = sys.argv[1]
tfl = sys.argv[2]
interp = Interpreter(model_path=tfl)
interp.allocate_tensors()
ii = interp.get_input_details()
oo = interp.get_output_details()
if mode == "info":
    print(json.dumps({"inputs": [_info(d) for d in ii],
                      "outputs": [_info(d) for d in oo]}))
elif mode == "run":
    xnp = sys.argv[3]
    onp = sys.argv[4]
    x = np.load(xnp).astype(np.float32)
    interp.set_tensor(ii[0]["index"], np.ascontiguousarray(x))
    interp.invoke()
    y = interp.get_tensor(oo[0]["index"])
    np.save(onp, y)
else:
    raise SystemExit("unknown mode: " + mode)
"""


def _run_probe(tflite_path: PathLike, mode: str, *args) -> str:
    """Run the embedded probe in the TFLite environment (subprocess)."""
    tflite_python = _resolve_tflite_python()
    if not tflite_python:
        raise TFLiteRuntimeError(
            "no TFLite runtime is importable in this process and no conversion "
            "environment was found. Set AVISCAN_TFLITE_PYTHON to a Python that "
            "has tensorflow/tflite installed, or use the .venv_tflite environment."
        )
    workdir = Path(tempfile.mkdtemp(prefix="aviscan_tflite_probe_"))
    script = workdir / "probe.py"
    script.write_text(_PROBE_SCRIPT, encoding="utf-8")
    cmd = [tflite_python, str(script), mode, str(tflite_path)] + list(args)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise TFLiteRuntimeError("TFLite probe timed out") from exc
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
    if r.returncode != 0:
        raise TFLiteRuntimeError(
            f"TFLite probe failed rc={r.returncode}: {(r.stderr or r.stdout)[-2000:]}"
        )
    return r.stdout


def _info(d: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an interpreter tensor-details dict into a JSON-safe dict."""
    q = d.get("quantization_parameters") or {}
    scales = q.get("scales")
    quant = []
    if scales is not None:
        try:
            quant = [float(s) for s in np.asarray(scales).reshape(-1)]
        except Exception:
            quant = []
    return {
        "name": d["name"],
        "shape": [int(s) for s in d["shape"]],
        "dtype": getattr(d["dtype"], "__name__", str(d["dtype"])),
        "quant_scales": quant,
    }


def tflite_signature(tflite_path: PathLike, backend: str = "auto") -> Dict[str, Any]:
    """Return the TFLite model's input/output signatures (JSON-safe).

    Uses an in-process interpreter when available, otherwise the subprocess
    bridge into the conversion environment.
    """
    tflite_path = Path(tflite_path)
    interp_mod = _inprocess_interpreter() if backend == "auto" else None
    if interp_mod is not None:
        interp = interp_mod.Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()
        return {
            "inputs": [_info(d) for d in interp.get_input_details()],
            "outputs": [_info(d) for d in interp.get_output_details()],
        }
    return json.loads(_run_probe(tflite_path, "info"))


def run_tflite_raw(
    tflite_path: PathLike,
    x: np.ndarray,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Run raw float32 input ``(1,3,224,224)`` through the TFLite model.

    Returns the raw output tensor (shape ``(1,1)`` float32, a referral logit;
    no sigmoid is applied here).
    """
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if x.shape != INPUT_SHAPE:
        raise TFLiteRuntimeError(
            f"expected input shape {INPUT_SHAPE}, got {tuple(x.shape)}"
        )
    interp_mod = _inprocess_interpreter() if backend == "auto" else None
    if interp_mod is not None:
        interp = _INTERP_CACHE.get(str(tflite_path))
        if interp is None:
            interp = interp_mod.Interpreter(model_path=str(tflite_path))
            interp.allocate_tensors()
            _INTERP_CACHE[str(tflite_path)] = interp
        ii = interp.get_input_details()
        oo = interp.get_output_details()
        interp.set_tensor(ii[0]["index"], x)
        interp.invoke()
        return np.asarray(interp.get_tensor(oo[0]["index"]), dtype=np.float32)

    workdir = Path(tempfile.mkdtemp(prefix="aviscan_tflite_run_"))
    try:
        xnp = workdir / "x.npy"
        onp = workdir / "out.npy"
        np.save(xnp, x)
        _run_probe(tflite_path, "run", str(xnp), str(onp))
        return np.load(onp)
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------------------------
# Threshold sidecar
# --------------------------------------------------------------------------
def _sidecar_path(tflite_path: Path) -> Path:
    """Sidecar JSON lives next to the artifact: ``<tflite>.json``."""
    return Path(str(tflite_path) + ".json")


def _threshold_from_sidecar(tflite_path: Path) -> float:
    try:
        with open(_sidecar_path(tflite_path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        thr = data.get("threshold")
        if thr is not None:
            return float(thr)
    except Exception:
        pass
    return _DEFAULT_THRESHOLD


# --------------------------------------------------------------------------
# Preprocessing helpers (mirror aviscan.infer.api without importing torch)
# --------------------------------------------------------------------------
def _to_pil_image(image) -> Image.Image:
    """Convert a PIL image or ndarray to a uint8 RGB PIL image."""
    if isinstance(image, Image.Image):
        return image
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    z = float(z)
    if z >= 0:
        return float(1.0 / (1.0 + np.exp(-z)))
    e = np.exp(z)
    return float(e / (1.0 + e))


# --------------------------------------------------------------------------
# Inference wrapper
# --------------------------------------------------------------------------
class TFLiteInferenceModel:
    """FP32 TFLite-backed inference wrapper (zero training behavior)."""

    def __init__(
        self,
        interpreter,
        threshold: float,
        *,
        tflite_path: Optional[str] = None,
        backend: str = "auto",
    ) -> None:
        self._interp = interpreter
        self.threshold = float(threshold)
        self._tflite_path = tflite_path
        self.backend = backend

    @classmethod
    def load(
        cls,
        path: PathLike,
        threshold: Optional[float] = None,
        backend: str = "auto",
    ) -> "TFLiteInferenceModel":
        """Load a TFLite model for FP32 inference.

        Args:
            path: Path to the ``.tflite`` artifact.
            threshold: Referral threshold override. When ``None`` the value
                stored in the sidecar JSON (``<path>.json``, written by the
                conversion CLI from the checkpoint) is used; if absent, the
                neutral default 0.5 is used.
            backend: ``"auto"`` resolves an in-process interpreter, falling
                back to the subprocess bridge; ``"subprocess"`` forces the
                bridge.
        """
        path = Path(path)
        if not path.is_file():
            raise TFLiteRuntimeError(f"tflite file not found: {path}")
        if threshold is None:
            threshold = _threshold_from_sidecar(path)

        interpreter = None
        interp_mod = _inprocess_interpreter() if backend == "auto" else None
        if interp_mod is not None:
            interpreter = interp_mod.Interpreter(model_path=str(path))
            interpreter.allocate_tensors()
        elif backend not in ("auto", "subprocess"):
            # backend explicitly named but not importable -> surface it.
            # "auto" falls through to the subprocess fallback (interpreter=None).
            raise TFLiteRuntimeError(
                f"no in-process TFLite runtime available for backend={backend!r}; "
                "set AVISCAN_TFLITE_PYTHON or use backend='subprocess'"
            )
        return cls(
            interpreter,
            threshold,
            tflite_path=str(path),
            backend="inprocess" if interpreter is not None else "subprocess",
        )

    # -- low level ----------------------------------------------------------
    def _run(self, tensor: np.ndarray) -> np.ndarray:
        if self._interp is not None:
            ii = self._interp.get_input_details()
            oo = self._interp.get_output_details()
            self._interp.set_tensor(ii[0]["index"], np.ascontiguousarray(tensor))
            self._interp.invoke()
            return np.asarray(self._interp.get_tensor(oo[0]["index"]), dtype=np.float32)
        if self._tflite_path is None:
            raise TFLiteRuntimeError("no interpreter available")
        return run_tflite_raw(self._tflite_path, tensor)

    # -- tensor --------------------------------------------------------------
    def predict_tensor(self, tensor: np.ndarray) -> Dict[str, Any]:
        """Predict on a preprocessed batch-1 tensor ``(1, 3, 224, 224)``.

        Enforces shape, float32 dtype, and the [0, 1] value contract. Applies
        exactly one sigmoid to the raw logit, then the threshold decision.

        Returns ``logit`` (raw), ``probability`` (sigmoid(logit), in [0, 1]),
        ``referral`` (``probability >= threshold``) and ``threshold``.
        """
        t = np.asarray(tensor)
        if t.shape != INPUT_SHAPE:
            raise ValueError(
                f"expected input shape {INPUT_SHAPE}, got {tuple(t.shape)}"
            )
        if t.dtype != np.float32:
            raise ValueError(
                f"input dtype must be float32, got {t.dtype}"
            )
        if float(t.min()) < -1e-6 or float(t.max()) > 1.0 + 1e-6:
            raise ValueError(
                "input values must be raw RGB in [0, 1]; the model normalizes internally"
            )
        t = np.clip(t, 0.0, 1.0).astype(np.float32)

        logits = self._run(t)
        logit = float(np.asarray(logits).reshape(-1)[0])
        if not np.isfinite(logit):
            raise TFLiteRuntimeError(f"TFLite produced a non-finite logit: {logit}")
        probability = _sigmoid(logit)
        referral = bool(probability >= self.threshold)
        return {
            "logit": logit,
            "probability": probability,
            "referral": referral,
            "threshold": self.threshold,
        }

    # -- image ----------------------------------------------------------------
    def predict_image(self, image) -> Dict[str, Any]:
        """Predict on a single image (path, PIL Image, or ndarray).

        Uses the Phase 2 ``preprocess_image`` pipeline (load -> RGB -> resize
        to 224x224 -> float32 CHW in [0, 1]) with **no additional
        normalization**, then delegates to :meth:`predict_tensor`.
        """
        if isinstance(image, (str, Path)):
            arr = preprocess_image(image, size=(_INPUT_SIZE, _INPUT_SIZE))
        else:
            pil = _to_pil_image(image)
            arr = preprocess_image(pil, size=(_INPUT_SIZE, _INPUT_SIZE))
        tensor = np.asarray(arr, dtype=np.float32)[np.newaxis]  # (1,3,224,224)
        return self.predict_tensor(tensor)


__all__ = [
    "TFLiteInferenceModel",
    "TFLiteRuntimeError",
    "run_tflite_raw",
    "tflite_signature",
    "INPUT_SHAPE",
    "OUTPUT_SHAPE",
]
