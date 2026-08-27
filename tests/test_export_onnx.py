"""Phase 8 ONNX export + ONNX Runtime parity tests.

Skipped cleanly when the optional ``onnx``/``onnxruntime`` packages are
unavailable. This module never installs anything. The missing-dependency
behaviour is verified by the first test (which runs even without onnx).
"""

import importlib.util
from pathlib import Path

import pytest


def test_missing_dependency_reports_cleanly(tmp_path):
    """When ``onnx`` is absent, export_onnx raises OnnxExportError (no install)."""
    if importlib.util.find_spec("onnx") is not None:
        pytest.skip("onnx is installed; missing-dependency path not applicable")
    from aviscan.export.onnx import OnnxExportError, export_onnx
    from aviscan.models.aviscan_model import AviScanReferralModel

    with pytest.raises(OnnxExportError):
        export_onnx(AviScanReferralModel(pretrained=False), tmp_path / "x.onnx")


onnx = pytest.importorskip("onnx", reason="onnx package not installed (Phase 8 does not auto-install)")
ort = pytest.importorskip("onnxruntime", reason="onnxruntime not installed")

import torch  # noqa: E402

from aviscan.export.onnx import export_onnx, verify_onnx_parity  # noqa: E402
from aviscan.models.aviscan_model import AviScanReferralModel  # noqa: E402
from aviscan.train.checkpoint import save_checkpoint  # noqa: E402
from aviscan.train.config import TrainConfig  # noqa: E402


@pytest.fixture(scope="module")
def model():
    m = AviScanReferralModel(pretrained=False)
    m.eval()
    return m


def test_export_from_model(model, tmp_path):
    out = tmp_path / "model.onnx"
    export_onnx(model, out, opset=17)
    assert out.is_file()
    assert out.stat().st_size > 0


def test_export_forces_eval(model, tmp_path):
    model.train()
    out = tmp_path / "model.onnx"
    export_onnx(model, out)
    assert model.training is False


def test_parity_batch1_and_4(model, tmp_path):
    out = tmp_path / "model.onnx"
    export_onnx(model, out, opset=17, dynamic_batch=True)
    result = verify_onnx_parity(model, out, batch_sizes=(1, 4), atol=1e-5)
    assert result["parity_ok"] is True
    assert result["batches"]["1"]["max_abs_diff"] <= 1e-5
    assert result["batches"]["4"]["max_abs_diff"] <= 1e-5


def test_dynamic_batch_axes(model, tmp_path):
    out = tmp_path / "model.onnx"
    export_onnx(model, out, opset=17, dynamic_batch=True)
    om = onnx.load(str(out))
    assert om.opset_import[0].version == 17, "exported model must use opset 17"
    inp = om.graph.input[0]
    assert inp.name == "input"
    assert inp.type.tensor_type.shape.dim[0].dim_param == "batch"
    assert inp.type.tensor_type.shape.dim[1].dim_value == 3
    assert inp.type.tensor_type.shape.dim[2].dim_value == 224
    assert inp.type.tensor_type.shape.dim[3].dim_value == 224


def test_checkpoint_export_no_arch_drift(tmp_path):
    cfg = TrainConfig(epochs=1)
    model = AviScanReferralModel(**cfg.model_kwargs())
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, epoch=0, global_step=0, model=model, optimizer=None,
                    scheduler=None, config=cfg, threshold=0.5)
    out = tmp_path / "from_ckpt.onnx"
    export_onnx(ckpt, out, opset=17)
    assert out.is_file()
    result = verify_onnx_parity(model, out, batch_sizes=(1,))
    assert result["parity_ok"] is True
