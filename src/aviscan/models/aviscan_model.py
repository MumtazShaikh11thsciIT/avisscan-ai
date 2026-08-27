"""End-to-end AviScan referral model.

Pipeline::

    (B, 3, 224, 224) float32 [0,1]    ← Phase 2 preprocess_image output
        │
        ▼  ImageNet normalization (internal buffers)
        ▼
    MobileNetV3-Small backbone (torchvision .features)
        │  (B, 576, 7, 7)
        ▼
    PectenDualAttention (Phase 5, unchanged)
        │  residual: x + x·attn → (B, 576, 7, 7)
        ▼
    AdaptiveAvgPool2d(1) → flatten → Dropout → Linear(576 → 1)
        │
        ▼
    (B, 1) raw referral logit        ← no sigmoid inside model

The output is a single unconstrained logit matching the binary referral
target (0 = NO_REFERRAL, 1 = REFERRAL).  Sigmoid / thresholding belongs
to the training/evaluation phase (Phase 7+).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import PectenDualAttention

#: MobileNetV3-Small backbone output channels.
_BACKBONE_CHANNELS = 576

#: ImageNet colour-normalisation parameters (used when pretrained=True).
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class AviScanReferralModel(nn.Module):
    """End-to-end AviScan referral classification model.

    Args:
        pretrained: If True, load torchvision MobileNetV3-Small weights
            pre-trained on ImageNet (requires one-time network download).
            Default False — random init, fully offline, deterministic.
        attention_hidden: Bottleneck channels for the Pecten attention
            module (``hidden_channels`` in ``PectenDualAttention``).
        classifier_dropout: Dropout probability applied before the final
            linear layer.  0.0 keeps forward deterministic in train mode.
        normalize_input: If True (default), apply ImageNet mean/std
            normalisation to the raw [0,1] input before the backbone.
            Set to False if the caller provides pre-normalised inputs.
    """

    def __init__(
        self,
        *,
        pretrained: bool = False,
        attention_hidden: int = 64,
        classifier_dropout: float = 0.0,
        normalize_input: bool = True,
    ) -> None:
        super().__init__()

        # -- input normalisation -------------------------------------------
        if normalize_input:
            self.register_buffer(
                "_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1),
            )
        else:
            self._mean = None
            self._std = None

        # -- backbone ---------------------------------------------------------
        import torchvision.models as tv_models

        if pretrained:
            weights = tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        else:
            weights = None

        full = tv_models.mobilenet_v3_small(weights=weights)
        self.backbone = full.features  # type: ignore[assignment]
        # free the head (not needed; we supply our own classifier)
        del full

        # -- Pecten attention (Phase 5, !!!UNCHANGED!!!) --------------------
        self.attention = PectenDualAttention(
            in_channels=_BACKBONE_CHANNELS,
            hidden_channels=attention_hidden,
        )

        # -- global pooling + classifier -------------------------------------
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=classifier_dropout)
        self.classifier = nn.Linear(_BACKBONE_CHANNELS, 1)

        self._reset_classifier()

    def _reset_classifier(self) -> None:
        """Kaiming normal init for the classifier layer."""
        nn.init.kaiming_normal_(self.classifier.weight, mode="fan_out", nonlinearity="relu")
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)

    # -- public property -----------------------------------------------------
    @property
    def backbone_out_channels(self) -> int:
        """Number of channels in the backbone feature map (576)."""
        return _BACKBONE_CHANNELS

    # -- forward paths -------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: (B, 3, H, W) float32 [0,1] → (B, 1) raw logits.

        The output is an **unconstrained logit** — no sigmoid is applied.
        """
        logits, _local, _global = self._forward_impl(x)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the post-attention feature map ``(B, 576, H_feat, W_feat)``."""
        return self._extract_features(x)

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward returning intermediate attention maps.

        Returns:
            Tuple of ``(logits, local_logits, global_map)``:

            - ``logits``: ``(B, 1)`` — raw referral logits.
            - ``local_logits``: ``(B, 4, H_feat, W_feat)`` — pre-sigmoid
              local attention logits (for Phase 7 auxiliary supervision).
            - ``global_map``: ``(B, 1, H_feat, W_feat)`` — post-sigmoid
              global attention map.
        """
        return self._forward_impl(x)

    # -- internal impl -------------------------------------------------------
    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        if self._mean is not None:
            x = (x - self._mean) / self._std
        return x

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalise(x)
        x = self.backbone(x)
        x = self.attention(x)
        return x

    def _forward_impl(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._normalise(x)
        x = self.backbone(x)                               # (B, 576, H_f, W_f)
        x, local_logits, global_map = self.attention.forward_with_attention(x)
        pooled = self.pool(x).flatten(1)                   # (B, 576)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)                   # (B, 1)
        return logits, local_logits, global_map
