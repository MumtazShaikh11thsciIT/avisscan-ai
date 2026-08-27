"""Phase 8 inference API for AviScan.

Loads a Phase 7 checkpoint and provides a clean prediction interface.

Input contract: ``(B, 3, 224, 224)`` float32 RGB with values in **[0, 1]**.
The model applies ImageNet normalization internally through its registered
buffers, so inference must NOT apply an additional normalization step.

The model output is a raw referral logit; probability = ``sigmoid(logit)``;
referral decision = ``probability >= threshold``. The threshold defaults to
the value stored in the checkpoint; an explicit override is allowed; a
clinical threshold is never hard-coded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from ..data.loading import preprocess_image
from ..models.aviscan_model import AviScanReferralModel

#: Neutral fallback when neither the checkpoint nor the caller provides a
#: threshold. It is a neutral default, not a clinical operating point.
_DEFAULT_THRESHOLD = 0.5

#: Fixed inference spatial size (matches the Phase 7 training contract).
_INPUT_SIZE = 224

PathLike = Union[str, Path]


def _to_pil_image(image) -> Image.Image:
    """Convert a PIL image or ndarray to a uint8 RGB PIL image."""
    if isinstance(image, Image.Image):
        return image
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    if arr.dtype != np.uint8:
        # assume float values in [0, 1] -> scale to uint8
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


class InferenceModel:
    """Checkpoint-backed inference wrapper (zero training behavior)."""

    def __init__(self, model: torch.nn.Module, threshold: float, device: str = "cpu") -> None:
        self.model = model
        self.threshold = float(threshold)
        self.device = device
        model.eval()
        model.to(device)

    # -- preprocessing -------------------------------------------------------
    def _preprocess_single(self, image) -> torch.Tensor:
        """Preprocess one image (path, PIL Image, or ndarray) -> (3,224,224) [0,1]."""
        if isinstance(image, (str, Path)):
            return preprocess_image(image, size=(_INPUT_SIZE, _INPUT_SIZE), to_tensor=True)
        pil = _to_pil_image(image)
        return preprocess_image(pil, size=(_INPUT_SIZE, _INPUT_SIZE), to_tensor=True)

    # -- batch ---------------------------------------------------------------
    def predict_batch(self, tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict on a preprocessed batch ``(B, 3, 224, 224)`` float32 [0, 1].

        Returns ``logits`` (raw referral logits), ``probabilities``
        (``sigmoid(logits)``, within [0, 1]) and ``referrals`` (bool,
        ``probability >= threshold``), each shaped ``(B,)``.
        """
        if tensor.dim() != 4 or tensor.shape[1] != 3:
            raise ValueError(
                f"expected a (B, 3, H, W) float32 input in [0, 1], got {tuple(tensor.shape)}"
            )
        x = tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(x)
        probabilities = torch.sigmoid(logits).squeeze(-1)  # (B,)
        referrals = probabilities >= self.threshold
        return {
            "logits": logits.squeeze(-1),
            "probabilities": probabilities,
            "referrals": referrals,
        }

    # -- single image ---------------------------------------------------------
    def predict_image(self, image) -> Dict[str, Any]:
        """Predict on a single image (path, PIL Image, or ndarray).

        Returns ``logit``, ``probability``, ``referral``, and the
        ``threshold`` actually used.
        """
        tensor = self._preprocess_single(image).unsqueeze(0)
        out = self.predict_batch(tensor)
        return {
            "logit": float(out["logits"][0]),
            "probability": float(out["probabilities"][0]),
            "referral": bool(out["referrals"][0]),
            "threshold": self.threshold,
        }

    # -- manifest -------------------------------------------------------------
    def predict_manifest(self, manifest, batch_size: int = 16) -> List[Dict[str, Any]]:
        """Predict over every image in a ``DatasetManifest``.

        Returns one dict per record with the record identity fields plus
        ``logit``, ``probability``, ``referral`` and ``threshold``.
        """
        records = list(manifest)
        results: List[Dict[str, Any]] = []
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            tensors = [self._preprocess_single(r.image_path) for r in chunk]
            batch = torch.stack(tensors)
            out = self.predict_batch(batch)
            for i, rec in enumerate(chunk):
                results.append(
                    {
                        "image_path": rec.image_path,
                        "patient_id": rec.patient_id,
                        "original_label": rec.original_label,
                        "referral_label": rec.referral_label,
                        "logit": float(out["logits"][i]),
                        "probability": float(out["probabilities"][i]),
                        "referral": bool(out["referrals"][i]),
                        "threshold": self.threshold,
                    }
                )
        return results

    # -- attention ------------------------------------------------------------
    def attention_map(self, image) -> Dict[str, torch.Tensor]:
        """Return the Pecten attention outputs for one image via
        ``forward_with_attention`` (unmodified Phase 5/6 API).

        Returns ``local_logits`` ``(1, 4, H_feat, W_feat)`` (pre-sigmoid) and
        ``global_map`` ``(1, 1, H_feat, W_feat)`` (post-sigmoid).
        """
        tensor = self._preprocess_single(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _logits, local_logits, global_map = self.model.forward_with_attention(tensor)
        return {"local_logits": local_logits, "global_map": global_map}


def load_inference_model(
    checkpoint_path: PathLike,
    *,
    device: str = "cpu",
    threshold: Optional[float] = None,
) -> InferenceModel:
    """Load a Phase 7 checkpoint and build an :class:`InferenceModel`.

    The exact model architecture is rebuilt from the checkpoint's stored
    ``config`` (``TrainConfig``) — the architecture code is not duplicated.

    Args:
        checkpoint_path: Path to a Phase 7 checkpoint (``save_checkpoint``).
        device: Torch device string (default ``"cpu"``).
        threshold: Explicit referral threshold override. When ``None`` the
            threshold stored in the checkpoint is used; if the checkpoint has
            none, the neutral default 0.5 is used.

    Returns:
        An :class:`InferenceModel` in eval mode.
    """
    # Lazy imports: the training package imports ``aviscan.eval`` (via
    # ``train.loop``), and ``aviscan.eval`` imports this module; importing
    # the training package at module level would create an import cycle.
    from ..train.checkpoint import load_checkpoint
    from ..train.config import TrainConfig

    ck = load_checkpoint(checkpoint_path)
    cfg = TrainConfig.from_dict(ck["config"])
    model = AviScanReferralModel(**cfg.model_kwargs())
    model.load_state_dict(ck["model_state_dict"])
    if threshold is None:
        threshold = ck.get("threshold")
    if threshold is None:
        threshold = _DEFAULT_THRESHOLD
    return InferenceModel(model, threshold=threshold, device=device)
