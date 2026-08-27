"""Phase 9 TFLite FP32 inference wrapper tests.

Synthetic fixtures only; no real datasets required or downloaded. These tests
skip cleanly when the TFLite conversion environment (needed to produce the
artifact under test) is unavailable.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from aviscan.infer.tflite import (
    TFLiteInferenceModel,
    TFLiteRuntimeError,
    _resolve_tflite_python,
)


def _tflite_env_ready() -> bool:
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

ort = pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

from pathlib import Path  # noqa: E402

from aviscan.data.fixtures import build_fixture_manifest  # noqa: E402
from aviscan.data.loading import preprocess_image  # noqa: E402
from aviscan.export.tflite import (  # noqa: E402
    convert_onnx_to_tflite,
    export_static_onnx,
)
from aviscan.models.aviscan_model import AviScanReferralModel  # noqa: E402


@pytest.fixture(scope="module")
def model():
    m = AviScanReferralModel(pretrained=False)
    m.eval()
    return m


@pytest.fixture(scope="module")
def static_onnx(model, tmp_path_factory):
    out = tmp_path_factory.mktemp("tflite_inf_exp") / "model_static.onnx"
    export_static_onnx(model, out, opset=17)
    return out


@pytest.fixture(scope="module")
def tflite_path(static_onnx, tmp_path_factory):
    out = tmp_path_factory.mktemp("tflite_inf_out") / "model.tflite"
    convert_onnx_to_tflite(static_onnx, out)
    return out


@pytest.fixture(scope="module")
def fixture_image(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("img")
    m = build_fixture_manifest(tmp / "data", n_patients=1, images_per_patient=1, seed=3)
    return Path(m[0].image_path)


def _random_input(seed=0):
    rng = np.random.RandomState(seed)
    return rng.rand(1, 3, 224, 224).astype(np.float32)


class TestLoad:
    def test_load_and_predict_schema(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        r = m.predict_tensor(_random_input())
        assert set(r.keys()) == {"logit", "probability", "referral", "threshold"}
        assert r["threshold"] == 0.5

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(TFLiteRuntimeError):
            TFLiteInferenceModel.load(tmp_path / "nope.tflite", threshold=0.5)

    def test_sidecar_threshold(self, tflite_path):
        # copy so we don't pollute the shared artifact
        import pathlib
        tmp = pathlib.Path(tflite_path).parent / "with_sidecar.tflite"
        shutil.copyfile(tflite_path, tmp)
        sidecar = Path(str(tmp) + ".json")
        sidecar.write_text(json.dumps({"threshold": 0.7}), encoding="utf-8")
        m = TFLiteInferenceModel.load(tmp)
        assert m.threshold == 0.7
        assert m.predict_tensor(_random_input())["threshold"] == 0.7

    def test_default_threshold_without_sidecar(self, tflite_path):
        import pathlib
        tmp = pathlib.Path(tflite_path).parent / "no_sidecar.tflite"
        shutil.copyfile(tflite_path, tmp)
        m = TFLiteInferenceModel.load(tmp)
        assert m.threshold == 0.5  # neutral default


class TestInputContract:
    def test_shape_enforced(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        for bad in [(3, 224, 224), (1, 3, 223, 224), (2, 3, 224, 224), (1, 4, 224, 224)]:
            with pytest.raises(ValueError):
                m.predict_tensor(np.zeros(bad, dtype=np.float32))

    def test_dtype_enforced(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        with pytest.raises(ValueError):
            m.predict_tensor(_random_input().astype(np.float64))

    def test_range_enforced(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        with pytest.raises(ValueError):
            m.predict_tensor(np.full((1, 3, 224, 224), 1.5, dtype=np.float32))
        with pytest.raises(ValueError):
            m.predict_tensor(np.full((1, 3, 224, 224), -0.1, dtype=np.float32))


class TestPrediction:
    def test_probability_range(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        for seed in range(3):
            r = m.predict_tensor(_random_input(seed))
            assert 0.0 <= r["probability"] <= 1.0

    def test_threshold_preserved(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.6)
        r = m.predict_tensor(_random_input(1))
        assert r["threshold"] == 0.6
        assert r["referral"] == (r["probability"] >= 0.6)

    def test_threshold_override_changes_decision(self, tflite_path):
        x = _random_input(2)
        hi = TFLiteInferenceModel.load(tflite_path, threshold=0.0).predict_tensor(x)
        lo = TFLiteInferenceModel.load(tflite_path, threshold=1.0).predict_tensor(x)
        assert hi["logit"] == lo["logit"]
        # sigmoid(logit) is strictly in (0, 1): thr 0.0 -> always referral,
        # thr 1.0 -> never referral (decision must change with override).
        assert hi["referral"] is True
        assert lo["referral"] is False

    def test_referral_decision_consistent(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.4)
        r = m.predict_tensor(_random_input(3))
        assert r["referral"] == (r["probability"] >= 0.4)

    def test_outputs_finite(self, tflite_path):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        r = m.predict_tensor(_random_input(4))
        assert np.isfinite(r["logit"])
        assert np.isfinite(r["probability"])


class TestParityAndNormalization:
    def test_parity_against_onnx_runtime(self, static_onnx, tflite_path, fixture_image):
        x = preprocess_image(fixture_image, size=(224, 224))[np.newaxis]
        x = np.ascontiguousarray(x, dtype=np.float32)
        sess = ort.InferenceSession(str(static_onnx), providers=["CPUExecutionProvider"])
        onnx_logit = float(sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0])

        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        r = m.predict_tensor(x)
        assert abs(r["logit"] - onnx_logit) <= 1e-5

    def test_no_duplicate_normalization(self, static_onnx, tflite_path, fixture_image):
        # Same preprocessed [0,1] tensor must reach the graph whether it comes
        # through predict_image or predict_tensor (i.e. no extra normalization).
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        via_image = m.predict_image(fixture_image)
        x = preprocess_image(fixture_image, size=(224, 224))[np.newaxis]
        via_tensor = m.predict_tensor(np.ascontiguousarray(x, dtype=np.float32))
        assert abs(via_image["logit"] - via_tensor["logit"]) <= 1e-12

        # The wrapper's logit must match ONNX Runtime on the SAME raw [0,1]
        # tensor -> proves the wrapper applies no extra normalization.
        sess = ort.InferenceSession(str(static_onnx), providers=["CPUExecutionProvider"])
        onnx_logit = float(
            sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x, dtype=np.float32)})[0][0, 0]
        )
        assert abs(via_image["logit"] - onnx_logit) <= 1e-5

    def test_predict_image_pil_and_ndarray(self, tflite_path, fixture_image):
        m = TFLiteInferenceModel.load(tflite_path, threshold=0.5)
        r1 = m.predict_image(Image.open(fixture_image))
        assert set(r1.keys()) == {"logit", "probability", "referral", "threshold"}
        arr = np.array(Image.open(fixture_image))  # (H, W, 3) uint8
        r2 = m.predict_image(arr)
        assert set(r2.keys()) == {"logit", "probability", "referral", "threshold"}
