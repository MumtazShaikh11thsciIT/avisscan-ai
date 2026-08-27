"""Loss functions for Phase 7 training.

- ``referral_loss``: binary cross-entropy with logits for the raw referral
  logit output of ``AviScanReferralModel``. No sigmoid is inserted into the
  model; BCEWithLogits applies it internally in a numerically stable way.
- ``combined_referral_lesion_loss``: sums the referral loss with the existing
  Phase 5 ``lesion_attention_loss`` on the Pecten local logits.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ..models.attention import lesion_attention_loss


def pos_weight_from_counts(n_neg: int, n_pos: int) -> float:
    """Class-balance weight for BCEWithLogitsLoss.

    ``pos_weight = n_neg / n_pos`` up-weights the minority (referral) class.
    Returns 1.0 when either class is absent (no balancing needed).
    """
    if n_pos <= 0 or n_neg <= 0:
        return 1.0
    return float(n_neg / n_pos)


def referral_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    """Binary cross-entropy (with logits) for the raw referral logit.

    Args:
        logits: Raw referral logits, shape ``(B, 1)`` or ``(B,)``.
        targets: Binary referral labels (0 = no referral, 1 = referral),
            shape ``(B,)`` or ``(B, 1)``.
        pos_weight: Class-balance weight applied to the positive class.

    Returns:
        Scalar loss tensor.
    """
    targets = targets.float()
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)
    pw = None
    if pos_weight is not None and pos_weight != 1.0:
        pw = torch.tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)


def combined_referral_lesion_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    local_logits: torch.Tensor,
    masks: torch.Tensor,
    available: torch.Tensor,
    *,
    pos_weight: Optional[float] = None,
    lambda_aux: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined referral + Pecten lesion auxiliary loss.

    Args:
        logits: Raw referral logits ``(B, 1)``.
        targets: Binary referral labels ``(B,)``.
        local_logits: Pre-sigmoid local lesion logits ``(B, 4, H, W)`` from
            ``forward_with_attention``.
        masks: Decoded lesion masks ``(B, 4, H, W)`` in [0, 1].
        available: Per-(batch, channel) availability ``(B, 4)`` bool.
        pos_weight: Optional class-balance weight for the referral loss.
        lambda_aux: Weight applied to the lesion auxiliary loss.

    Returns:
        ``(total, main, aux)`` — combined scalar loss, referral loss, and
        lesion auxiliary loss.
    """
    main = referral_loss(logits, targets, pos_weight=pos_weight)
    aux = lesion_attention_loss(local_logits, masks, available)
    total = main + lambda_aux * aux
    return total, main, aux
