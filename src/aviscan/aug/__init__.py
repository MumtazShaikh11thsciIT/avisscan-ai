"""20D optical simulation / augmentation pipeline for fundus photographs.

Phase 3 implements deterministic, testable *engineering simulations* of
optical effects (vignetting, glare, radial distortion, chromatic
aberration). These are augmentation mechanics only — they do not claim to
reproduce real ophthalmic optics or clinically realistic behavior.
"""

from .optical import (
    OPERATION_ORDER,
    GlareSpot,
    OpticalAugmentationConfig,
    apply_chromatic_aberration,
    apply_glare,
    apply_optical_augmentation,
    apply_radial_distortion,
    apply_vignette,
    validate_chromatic_params,
    validate_glare_params,
    validate_radial_params,
    validate_vignette_params,
)

__all__ = [
    "OPERATION_ORDER",
    "GlareSpot",
    "OpticalAugmentationConfig",
    "apply_chromatic_aberration",
    "apply_glare",
    "apply_optical_augmentation",
    "apply_radial_distortion",
    "apply_vignette",
    "validate_chromatic_params",
    "validate_glare_params",
    "validate_radial_params",
    "validate_vignette_params",
]
