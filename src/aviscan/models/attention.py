"""Pecten-inspired dual spatial attention module for AviScan.

IDRiD lesion-segmentation masks (MA, HE, EX, SE) are used as spatial
supervision priors during training. The module learns a lesion-aware
attention map that is applied to the backbone feature map through a
residual connection.

Availability contract (key-presence-based, never pixel-value-based):
    - ``lesion_type in metadata["lesion_masks"]`` → annotation exists
      (``available=True``), even if the decoded mask is entirely zero.
    - key absent → annotation unavailable (``available=False``),
      excluded from auxiliary-loss supervision.
    - OD (optic disc) is always excluded from Pecten supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

#: The four lesion types used for local-attention supervision.
#: OD is **not** included — it is an anatomical landmark, not a lesion.
LESION_TYPES: Tuple[str, ...] = ("MA", "HE", "EX", "SE")


@dataclass(frozen=True)
class LesionMasks:
    """Decoded lesion masks with explicit per-channel availability.

    Attributes:
        masks: Float tensor ``(4, H, W)`` in [0, 1], channel order follows
            :data:`LESION_TYPES`. A zero mask is valid — it means the
            lesion is absent for that image.
        available: Boolean tensor ``(4,)`` — ``True`` iff the lesion type
            key was present in the manifest record's ``metadata["lesion_masks"]``.
            **Never inferred from pixel values.**
    """

    masks: torch.Tensor
    available: torch.Tensor


def load_lesion_masks(
    record,
    size: int,
    device: Optional[torch.device] = None,
) -> LesionMasks:
    """Decode IDRiD lesion masks from a :class:`ManifestRecord`.

    The availability flag is derived **exclusively** from key presence in
    ``metadata["lesion_masks"]`` — never from pixel values. A valid all-zero
    mask (lesion absent in the image) is correctly marked ``available=True``.

    Args:
        record: A manifest record with ``metadata["lesion_masks"]`` dict
            (keys: ``"MA"``, ``"HE"``, ``"EX"``, ``"SE"``, ``"OD"``;
            values: file paths as strings).
        size: Target spatial size (height == width) for the decoded masks.
        device: If provided, tensors are moved to this device.

    Returns:
        LesionMasks with ``masks`` shape ``(4, size, size)`` and
        ``available`` shape ``(4,)``.  Records without
        ``has_lesion_annotations`` or without a ``lesion_masks`` key return
        all masks zero and all ``available=False``.
    """
    import logging

    log = logging.getLogger(__name__)

    all_masks: list[torch.Tensor] = []
    all_available: list[bool] = []

    mask_dict = record.metadata.get("lesion_masks", {})

    for lesion_type in LESION_TYPES:
        path_str = mask_dict.get(lesion_type)
        if path_str is not None:
            path = Path(path_str)
            if path.is_file():
                all_available.append(True)
                try:
                    with Image.open(path) as img:
                        gray = img.convert("L")
                        arr = np.asarray(gray, dtype=np.float32)
                        # Binarize: any pixel > 0 is 1
                        binary = (arr > 0.5).astype(np.float32)
                        # Resize to target size (NEAREST preserves binary values)
                        pil_bin = Image.fromarray((binary * 255).astype(np.uint8))
                        pil_resized = pil_bin.resize((size, size), Image.Resampling.NEAREST)
                        arr_resized = np.asarray(pil_resized, dtype=np.float32) / 255.0
                        mask_tensor = torch.from_numpy(arr_resized)
                except Exception as exc:
                    log.warning("Failed to decode lesion mask %s: %s", path, exc)
                    all_available[-1] = False
                    mask_tensor = torch.zeros((size, size), dtype=torch.float32)
            else:
                log.warning("Lesion mask file not found: %s", path)
                all_available[-1] = False
                mask_tensor = torch.zeros((size, size), dtype=torch.float32)
        else:
            # Key absent — annotation unavailable, zero mask
            all_available.append(False)
            mask_tensor = torch.zeros((size, size), dtype=torch.float32)
        all_masks.append(mask_tensor)

    masks_tensor = torch.stack(all_masks, dim=0)  # (4, size, size)
    available_tensor = torch.tensor(all_available, dtype=torch.bool)

    if device is not None:
        masks_tensor = masks_tensor.to(device)
        available_tensor = available_tensor.to(device)

    return LesionMasks(masks=masks_tensor, available=available_tensor)


def lesion_attention_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    available: torch.Tensor,
) -> torch.Tensor:
    """BCE-with-logits auxiliary loss for the local attention branch.

    Only channels marked ``available=True`` contribute to the loss.
    An all-zero target with ``available=True`` provides genuine negative
    supervision (pulls predictions toward 0).  Channels with
    ``available=False`` are excluded from both numerator and denominator.

    An all-unavailable batch returns exactly ``0.0`` (no supervision).

    Args:
        predicted: Pre-sigmoid local logits ``(B, 4, H, W)``.
        target: Decoded binary masks ``(B, 4, H, W)``, values in [0, 1].
        available: Per-(batch, channel) availability ``(B, 4)`` bool.

    Returns:
        Scalar tensor; the mean BCE over available channels and pixels.
    """
    B, C, H, W = predicted.shape
    # Per-pixel BCE with logits (stable, numerically safe)
    per_pixel_bce = F.binary_cross_entropy_with_logits(
        predicted, target, reduction="none"
    )  # (B, 4, H, W)

    # Availability mask: broadcast from (B, 4) -> (B, 4, H, W)
    available_float = available.view(B, C, 1, 1).float()
    weight_map = available_float.expand_as(per_pixel_bce)

    weighted = per_pixel_bce * weight_map
    total_weight = weight_map.sum()

    if total_weight < 0.5:
        # All-unavailable: return 0.0 with gradient flow
        return torch.tensor(0.0, device=predicted.device, dtype=predicted.dtype)

    loss = weighted.sum() / total_weight
    return loss


class PectenDualAttention(nn.Module):
    """Pecten-inspired dual spatial attention module.

    Two parallel branches produce attention maps from the backbone feature
    map:

    * **Local branch** — ``1×1 conv → BN → ReLU → 1×1 conv`` producing
      4 pre-sigmoid logits (one per lesion type: MA, HE, EX, SE).  During
      training the logits are supervised by the decoded IDRiD lesion masks
      via :func:`lesion_attention_loss`.
    * **Global branch** — ``1×1 conv → BN → ReLU → 1×1 conv → sigmoid``
      producing a single complementary attention map.

    The two attention maps (local sigmoid + global sigmoid) are fused by a
    learned ``3×3 conv → BN → ReLU → 1×1 conv → sigmoid`` and applied to
    the input through a residual connection: ``out = x + x * attention``.

    Args:
        in_channels: Number of channels in the backbone feature map.
        hidden_channels: Bottleneck size for the 1×1 convs.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()

        self.local_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, len(LESION_TYPES), kernel_size=1),
        )

        self.global_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

        self.combine_conv = nn.Sequential(
            nn.Conv2d(len(LESION_TYPES) + 1, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Initialize conv weights with Kaiming normal (ReLU-friendly)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (inference). Returns the attended feature map.

        Shape:
            - Input: ``(B, C, H, W)``
            - Output: ``(B, C, H, W)``
        """
        out, _local_logits, _global = self._forward_impl(x)
        return out

    def forward_with_attention(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning intermediate attention maps.

        Returns:
            Tuple of ``(output, local_logits, global_map)``:

            - ``output``: ``(B, C, H, W)`` — attended feature map.
            - ``local_logits``: ``(B, 4, H, W)`` — pre-sigmoid local logits
              (for use with :func:`lesion_attention_loss`).
            - ``global_map``: ``(B, 1, H, W)`` — post-sigmoid global
              attention map.
        """
        return self._forward_impl(x)

    def _forward_impl(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_logits = self.local_conv(x)  # (B, 4, H, W)
        global_logits = self.global_conv(x)  # (B, 1, H, W)
        global_sigmoid = torch.sigmoid(global_logits)
        local_sigmoid = torch.sigmoid(local_logits)

        combined = torch.cat([local_sigmoid, global_sigmoid], dim=1)  # (B, 5, H, W)
        attention_logits = self.combine_conv(combined)  # (B, 1, H, W)
        attention = torch.sigmoid(attention_logits)

        out = x + x * attention
        return out, local_logits, global_sigmoid
