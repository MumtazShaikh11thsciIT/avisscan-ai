"""Model components.

Phase 5: Pecten-inspired dual spatial attention module and IDRiD
lesion-mask loading/loss utilities.
Phase 6: end-to-end AviScan referral model — MobileNetV3-Small backbone +
PectenDualAttention + global pooling + binary referral classifier.
"""

from .attention import (
    LESION_TYPES,
    LesionMasks,
    PectenDualAttention,
    lesion_attention_loss,
    load_lesion_masks,
)
from .aviscan_model import AviScanReferralModel

__all__ = [
    "AviScanReferralModel",
    "LESION_TYPES",
    "LesionMasks",
    "PectenDualAttention",
    "lesion_attention_loss",
    "load_lesion_masks",
]
