"""Phase 9 FP32 TFLite conversion + parity tests.

The full repository suite must NOT depend on TensorFlow. Conversion runs in
the isolated ``.venv_tflite`` environment via subprocess; these tests skip
cleanly when that environment (or onnx2tf) is unavailable.

Everything here is synthetic (a randomly initialized ``AviScanReferralModel``);
no real datasets are required or downloaded.
"""

import subprocess

import pytest

from aviscan.infer.tflite import _resolve_tflite_python, tflite_signature


def _tflite_env_ready() -> bool:
    """True when the isolated conversion environment + onnx2tf are usable."""
    py = _resolve_tflite_python()
    if not py:
        return False
    try:
        r = subprocess.run(
            [py, "-m", "onnx2tf", "-V"], capture_output=True, text=True, timeout=180
        )
        return r.returncode == 0
    except Exception:
        return False


if not _tflite_env_ready():
    pytest.skip(
        "TFLite conversion environment (.venv_tflite + onnx2tf) not available",
        allow_module_level=True,
    )

onnx = pytest.importorskip(
    "onnx", reason="onnx package not installed (Phase 8 does not auto-install)"
)
ort = pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

import numpy as np  # noqa: E402

from aviscan.export.onnx import export_onnx  # noqa: E402
from aviscan.export.tflite import (  # noqa: E402
    TFLiteConversionError,
    convert_onnx_to_tflite,
    export_static_onnx,
    verify_tflite_parity,
)
from aviscan.models.aviscan_model import AviScanReferralModel  # noqa: E402


@pytest.fixture(scope="module")
def model():
    m = AviScanReferralModel(pretrained=False)
    m.eval()
    return m


@pytest.fixture(scope="module")
def static_onnx(model, tmp_path_factory):
    out = tmp_path_factory.mktemp("tflite_exp") / "model_static.onnx"
    export_static_onnx(model, out, opset=17)
    assert out.is_file()
    return out


@pytest.fixture(scope="module")
def tflite_path(static_onnx, tmp_path_factory):
    out = tmp_path_factory.mktemp("tflite_out") / "model.tflite"
    convert_onnx_to_tflite(static_onnx, out)
    return out


def _signature(path):
    return tflite_signature(path)


class TestConversion:
    def test_conversion_succeeds_and_artifact_exists(self, tflite_path):
        assert tflite_path.is_file()
        assert tflite_path.stat().st_size > 0

    def test_artifact_is_valid_tflite(self, tflite_path):
        sig = _signature(tflite_path)
        assert len(sig["inputs"]) == 1
        assert len(sig["outputs"]) == 1

    def test_input_dtype_float32(self, tflite_path):
        assert _signature(tflite_path)["inputs"][0]["dtype"] == "float32"

    def test_input_shape_1_3_224_224(self, tflite_path):
        assert _signature(tflite_path)["inputs"][0]["shape"] == [1, 3, 224, 224]

    def test_output_dtype_float32(self, tflite_path):
        assert _signature(tflite_path)["outputs"][0]["dtype"] == "float32"

    def test_output_shape_1_1(self, tflite_path):
        assert _signature(tflite_path)["outputs"][0]["shape"] == [1, 1]

    def test_no_quantized_input_or_output(self, tflite_path):
        sig = _signature(tflite_path)
        for tensor in sig["inputs"] + sig["outputs"]:
            assert tensor["dtype"] == "float32"
            assert tensor["quant_scales"] == []

    def test_missing_onnx_raises(self, tmp_path):
        with pytest.raises(TFLiteConversionError):
            convert_onnx_to_tflite(tmp_path / "nope.onnx", tmp_path / "out.tflite")


class TestParity:
    def test_fp32_parity_vs_onnx_runtime(self, model, static_onnx, tflite_path):
        p = verify_tflite_parity(model, static_onnx, tflite_path)
        assert p["tflite_vs_onnx_ok"] is True
        assert p["max_abs_diff_tflite_vs_onnx"] <= 1e-5

    def test_fp32_parity_vs_pytorch(self, model, static_onnx, tflite_path):
        p = verify_tflite_parity(model, static_onnx, tflite_path)
        assert p["tflite_vs_torch_ok"] is True
        assert p["max_abs_diff_tflite_vs_torch"] <= 1e-5

    def test_parity_report_contains_required_fields(self, model, static_onnx, tflite_path):
        p = verify_tflite_parity(model, static_onnx, tflite_path)
        for key in (
            "reference_logit",
            "onnx_logit",
            "tflite_logit",
            "max_abs_diff_tflite_vs_onnx",
            "max_abs_diff_tflite_vs_torch",
            "atol",
            "parity_ok",
        ):
            assert key in p
        assert p["atol"] == 1e-5
        assert isinstance(p["parity_ok"], bool)

    def test_parity_fixed_input_matches(self, model, static_onnx, tflite_path):
        x = np.random.RandomState(7).rand(1, 3, 224, 224).astype(np.float32)
        p = verify_tflite_parity(model, static_onnx, tflite_path, x=x)
        assert p["parity_ok"] is True


class TestPhase8Unchanged:
    def test_conversion_does_not_alter_phase8_onnx_behavior(self, model, tmp_path):
        # Phase 8 default export: dynamic batch, opset 17
        out = tmp_path / "phase8_default.onnx"
        export_onnx(model, out, opset=17)
        om = onnx.load(str(out))
        assert om.opset_import[0].version == 17
        inp = om.graph.input[0]
        assert inp.name == "input"
        assert inp.type.tensor_type.shape.dim[0].dim_param == "batch"
        assert inp.type.tensor_type.shape.dim[1].dim_value == 3
        assert inp.type.tensor_type.shape.dim[2].dim_value == 224
        assert inp.type.tensor_type.shape.dim[3].dim_value == 224

        # Phase 9 static path: fixed batch 1, still opset 17
        out2 = tmp_path / "phase9_static.onnx"
        export_static_onnx(model, out2, opset=17)
        om2 = onnx.load(str(out2))
        assert om2.opset_import[0].version == 17
        d0 = om2.graph.input[0].type.tensor_type.shape.dim[0]
        assert d0.dim_value == 1
        assert d0.dim_param == ""
