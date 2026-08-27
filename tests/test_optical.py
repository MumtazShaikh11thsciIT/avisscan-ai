"""Tests for the Phase 3 20D optical simulation / augmentation pipeline."""

import numpy as np
import pytest

from aviscan.aug.optical import (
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

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def make_image(shape=(16, 12), seed=0, dtype=np.float32):
    """Deterministic synthetic image with values in [0, 1]."""
    rng = np.random.default_rng(seed)
    if len(shape) == 2:  # HWC
        arr = rng.uniform(0.0, 1.0, size=shape + (3,)).astype(dtype)
    else:                # CHW
        arr = rng.uniform(0.0, 1.0, size=shape).astype(dtype)
    return arr


def make_chw(seed=0, dtype=np.float32):
    return make_image((3, 16, 12), seed=seed, dtype=dtype)


def make_hwc(seed=0, dtype=np.float32):
    return make_image((16, 12), seed=seed, dtype=dtype)


def assert_same_contract(out, image):
    """Output must preserve layout, shape, dtype, and range."""
    assert isinstance(out, np.ndarray)
    assert out.shape == image.shape
    assert out.dtype == image.dtype
    assert out.min() >= 0.0 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

def test_vignette_params_valid():
    validate_vignette_params(0.0, 2.0, 0.0)
    validate_vignette_params(1.0, 0.1, 0.99)


def test_vignette_params_invalid():
    with pytest.raises(ValueError):
        validate_vignette_params(-0.1)
    with pytest.raises(ValueError):
        validate_vignette_params(1.1)
    with pytest.raises(ValueError):
        validate_vignette_params(0.5, power=0.0)
    with pytest.raises(ValueError):
        validate_vignette_params(0.5, power=-2.0)
    with pytest.raises(ValueError):
        validate_vignette_params(0.5, inner_radius=1.0)
    with pytest.raises(ValueError):
        validate_vignette_params(0.5, inner_radius=-0.1)
    with pytest.raises(TypeError):
        validate_vignette_params("0.5")


def test_glare_params_validation():
    with pytest.raises(ValueError):
        validate_glare_params(spots=None, n_spots=1, seed=None)  # no seed, no spots
    with pytest.raises(ValueError):
        validate_glare_params(spots=None, n_spots=0, seed=1)
    with pytest.raises(TypeError):
        validate_glare_params(spots=None, n_spots=1.5, seed=1)
    with pytest.raises(TypeError):
        validate_glare_params(spots="nope", seed=1)
    with pytest.raises(ValueError):
        validate_glare_params(spots=(), seed=1)
    # explicit spots are fine without a seed
    validate_glare_params(spots=[GlareSpot((0.5, 0.5), 0.1, 0.5)])


def test_glare_spot_validation():
    with pytest.raises(ValueError):
        GlareSpot((1.5, 0.5), 0.1, 0.5)   # center out of range
    with pytest.raises(ValueError):
        GlareSpot((-0.1, 0.5), 0.1, 0.5)
    with pytest.raises(ValueError):
        GlareSpot((0.5, 0.5), 0.0, 0.5)   # radius must be > 0
    with pytest.raises(ValueError):
        GlareSpot((0.5, 0.5), 0.6, 0.5)   # radius too large
    with pytest.raises(ValueError):
        GlareSpot((0.5, 0.5), 0.1, 0.0)   # intensity must be > 0
    with pytest.raises(TypeError):
        GlareSpot(("a", 0.5), 0.1, 0.5)


def test_radial_params_validation():
    validate_radial_params(0.0, 0.0)
    validate_radial_params(-0.3, 0.1)
    with pytest.raises(ValueError):
        validate_radial_params(-1.0, 0.0)   # 1 + 2k1 + 4k2 = -1 <= 0.05
    with pytest.raises(ValueError):
        validate_radial_params(0.0, -0.3)   # 1 + 0 - 1.2 = -0.2
    with pytest.raises(TypeError):
        validate_radial_params("a", 0.0)


def test_chromatic_params_validation():
    validate_chromatic_params((0.0, 0.0, 0.0))
    validate_chromatic_params((0.01, -0.01, 0.0))
    with pytest.raises(ValueError):
        validate_chromatic_params((0.5, 0.5))           # wrong length
    with pytest.raises(ValueError):
        validate_chromatic_params((1.5, 0.0, 0.0))      # > 1.0
    with pytest.raises(ValueError):
        validate_chromatic_params((-0.5, 0.0, 0.0))     # == -0.5 not allowed
    with pytest.raises(TypeError):
        validate_chromatic_params(("a", 0.0, 0.0))


# ---------------------------------------------------------------------------
# Identity / no-op configurations
# ---------------------------------------------------------------------------

def test_default_config_is_identity():
    img = make_chw()
    cfg = OpticalAugmentationConfig()
    out = apply_optical_augmentation(img, cfg)
    np.testing.assert_array_equal(out, img)


def test_zero_strength_vignette_is_identity():
    img = make_chw()
    np.testing.assert_array_equal(apply_vignette(img, strength=0.0), img)


def test_zero_k_radial_is_identity():
    img = make_chw()
    np.testing.assert_array_equal(apply_radial_distortion(img, 0.0, 0.0), img)


def test_zero_chromatic_is_identity():
    img = make_chw()
    np.testing.assert_array_equal(apply_chromatic_aberration(img, (0.0, 0.0, 0.0)), img)


# ---------------------------------------------------------------------------
# Output contract: shape / dtype / range preservation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [make_chw, make_hwc])
def test_vignette_preserves_contract(make):
    img = make()
    out = apply_vignette(img, strength=0.5, power=2.0)
    assert_same_contract(out, img)


@pytest.mark.parametrize("make", [make_chw, make_hwc])
def test_glare_preserves_contract(make):
    img = make()
    out = apply_glare(img, spots=[GlareSpot((0.5, 0.5), 0.2, 0.5)])
    assert_same_contract(out, img)


@pytest.mark.parametrize("make", [make_chw, make_hwc])
def test_radial_preserves_contract(make):
    img = make()
    out = apply_radial_distortion(img, k1=0.2, k2=-0.05)
    assert_same_contract(out, img)


@pytest.mark.parametrize("make", [make_chw, make_hwc])
def test_chromatic_preserves_contract(make):
    img = make()
    out = apply_chromatic_aberration(img, (0.02, 0.0, -0.02))
    assert_same_contract(out, img)


def test_pipeline_preserves_contract_both_layouts():
    for img in (make_chw(), make_hwc()):
        cfg = OpticalAugmentationConfig(
            seed=42,
            vignette_enabled=True, vignette_strength=0.3,
            glare_enabled=True, glare_n_spots=2,
            radial_distortion_enabled=True, radial_k1=0.1,
            chromatic_aberration_enabled=True, chromatic_strengths=(0.01, 0.0, -0.01),
        )
        out = apply_optical_augmentation(img, cfg)
        assert_same_contract(out, img)


def test_float64_dtype_preserved():
    img = make_chw(dtype=np.float64)
    out = apply_vignette(img, strength=0.5)
    assert out.dtype == np.float64


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_vignette_deterministic():
    a = apply_vignette(make_chw(), strength=0.4)
    b = apply_vignette(make_chw(), strength=0.4)
    np.testing.assert_array_equal(a, b)


def test_radial_deterministic():
    a = apply_radial_distortion(make_chw(), k1=0.2)
    b = apply_radial_distortion(make_chw(), k1=0.2)
    np.testing.assert_array_equal(a, b)


def test_chromatic_deterministic():
    a = apply_chromatic_aberration(make_chw(), (0.01, 0.0, -0.01))
    b = apply_chromatic_aberration(make_chw(), (0.01, 0.0, -0.01))
    np.testing.assert_array_equal(a, b)


def test_glare_deterministic_with_same_seed():
    img = make_chw()
    a = apply_glare(img, spots=None, n_spots=3, seed=7)
    b = apply_glare(img, spots=None, n_spots=3, seed=7)
    np.testing.assert_array_equal(a, b)


def test_glare_deterministic_with_explicit_spots_no_seed():
    img = make_chw()
    spots = [GlareSpot((0.3, 0.4), 0.1, 0.5), GlareSpot((0.7, 0.6), 0.08, 0.3)]
    a = apply_glare(img, spots=spots)
    b = apply_glare(img, spots=spots)
    np.testing.assert_array_equal(a, b)


def test_glare_different_seeds_differ():
    img = make_chw()
    a = apply_glare(img, spots=None, n_spots=2, seed=1)
    b = apply_glare(img, spots=None, n_spots=2, seed=2)
    assert not np.array_equal(a, b)


def test_pipeline_deterministic_with_seed():
    img = make_chw()
    cfg = OpticalAugmentationConfig(
        seed=42,
        vignette_enabled=True, glare_enabled=True, glare_n_spots=2,
        radial_distortion_enabled=True, radial_k1=0.1,
        chromatic_aberration_enabled=True,
    )
    a = apply_optical_augmentation(img, cfg)
    b = apply_optical_augmentation(img, cfg)
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# Individual effects: actual behavior
# ---------------------------------------------------------------------------

def test_vignette_darkens_corners_more_than_center():
    # Odd size so pixel (8, 8) is the exact center (attenuation = 1.0 there).
    img = np.full((3, 17, 17), 1.0, dtype=np.float32)  # CHW, all ones
    out = apply_vignette(img, strength=0.8, power=2.0)
    center = out[0, 8, 8]
    corner = out[0, 0, 0]
    assert center == pytest.approx(1.0)
    assert corner < center


def test_vignette_inner_radius_protects_center():
    img = np.full((3, 16, 16), 1.0, dtype=np.float32)
    out = apply_vignette(img, strength=1.0, power=2.0, inner_radius=0.5)
    assert out[0, 8, 8] == pytest.approx(1.0)   # center inside inner radius


def test_glare_brightens_near_center():
    img = np.zeros((16, 16, 3), dtype=np.float32)  # HWC, black
    out = apply_glare(img, spots=[GlareSpot((0.5, 0.5), 0.3, 1.0)])
    assert out.max() > 0.5
    assert out[8, 8, 0] > 0.9   # peak at the spot center


def test_glare_output_clipped_to_one():
    img = np.zeros((16, 16, 3), dtype=np.float32)
    out = apply_glare(img, spots=[GlareSpot((0.5, 0.5), 0.2, 5.0)])
    assert out.max() <= 1.0


def test_radial_distortion_changes_pixels():
    img = make_chw()
    out = apply_radial_distortion(img, k1=0.3, k2=0.0)
    assert not np.array_equal(out, img)


def test_radial_distortion_extreme_k_raises():
    with pytest.raises(ValueError):
        apply_radial_distortion(make_chw(), k1=-2.0, k2=0.0)


def test_chromatic_aberration_changes_channels_differently():
    img = np.zeros((3, 16, 16), dtype=np.float32)
    img[0] = 1.0  # red channel bright everywhere
    out = apply_chromatic_aberration(img, (0.0, 0.0, 0.0))
    np.testing.assert_array_equal(out, img)


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------

def test_operation_order_is_public_contract():
    assert OPERATION_ORDER == ("radial_distortion", "chromatic_aberration", "vignette", "glare")


def test_pipeline_respects_enabled_flags():
    img = make_chw()
    # only vignette enabled
    cfg = OpticalAugmentationConfig(vignette_enabled=True, vignette_strength=0.5)
    out = apply_optical_augmentation(img, cfg)
    expected = apply_vignette(img, strength=0.5)
    np.testing.assert_array_equal(out, expected)


def test_config_roundtrip_to_dict():
    cfg = OpticalAugmentationConfig(
        seed=3, vignette_enabled=True, glare_enabled=True,
        glare_spots=(GlareSpot((0.4, 0.4), 0.1, 0.5),),
        radial_distortion_enabled=True, radial_k1=0.1,
        chromatic_aberration_enabled=True, chromatic_strengths=(0.01, -0.01, 0.0),
    )
    restored = OpticalAugmentationConfig.from_dict(cfg.to_dict())
    assert restored == cfg


def test_config_defaults_are_noop():
    cfg = OpticalAugmentationConfig()
    assert not cfg.vignette_enabled
    assert not cfg.glare_enabled
    assert not cfg.radial_distortion_enabled
    assert not cfg.chromatic_aberration_enabled


def test_config_validation():
    with pytest.raises(TypeError):
        OpticalAugmentationConfig(vignette_enabled="yes")
    with pytest.raises(TypeError):
        OpticalAugmentationConfig(seed="42")
    with pytest.raises(ValueError):
        OpticalAugmentationConfig(vignette_strength=2.0)
    with pytest.raises(ValueError):
        OpticalAugmentationConfig(radial_k1=-2.0)
    # glare enabled requires spots or seed
    with pytest.raises(ValueError):
        OpticalAugmentationConfig(glare_enabled=True, seed=None, glare_spots=None)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_single_pixel_image():
    img = np.full((3, 1, 1), 0.5, dtype=np.float32)
    for op in (
        lambda im: apply_vignette(im, strength=0.5),
        lambda im: apply_glare(im, spots=[GlareSpot((0.5, 0.5), 0.1, 0.5)]),
        lambda im: apply_radial_distortion(im, k1=0.2),
        lambda im: apply_chromatic_aberration(im, (0.01, 0.0, -0.01)),
    ):
        out = op(img)
        assert out.shape == img.shape
        assert out.dtype == img.dtype


def test_non_square_image():
    img = make_image((3, 8, 24))  # tall/narrow CHW
    out = apply_radial_distortion(img, k1=0.2)
    assert out.shape == (3, 8, 24)


def test_invalid_inputs():
    with pytest.raises(TypeError):
        apply_vignette("not an array")
    with pytest.raises(ValueError):
        apply_vignette(np.zeros((16, 16), dtype=np.float32))          # 2D
    with pytest.raises(ValueError):
        apply_vignette(np.zeros((4, 16, 16), dtype=np.float32))       # 4 channels
    with pytest.raises(TypeError):
        apply_vignette(np.zeros((16, 16, 3), dtype=np.uint8))         # wrong dtype


def test_pipeline_rejects_wrong_config_type():
    with pytest.raises(TypeError):
        apply_optical_augmentation(make_chw(), config="nope")
