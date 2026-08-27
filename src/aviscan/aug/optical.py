"""20D optical simulation / augmentation for fundus photographs.

Phase 3 scope: deterministic, testable *engineering simulations* of optical
effects seen through a 20D lens:

- circular aperture / vignetting (radial attenuation)
- glare / Purkinje-like reflections (localized bright regions)
- radial distortion (barrel/pincushion)
- chromatic aberration (channel-dependent radial displacement)

IMPORTANT: these transformations are engineering simulations for data
augmentation. They do NOT claim to reproduce real ophthalmic optics or
clinically realistic Purkinje/glare behavior.

Input/output contract (matches ``aviscan.data.loading.preprocess_image``):

- numpy float32 (or float64) array, shape ``(3, H, W)`` (CHW) or ``(H, W, 3)``
  (HWC); the layout is auto-detected and preserved.
- values expected in [0, 1]; outputs are clipped to [0, 1].
- all operations are deterministic: no random behavior without an explicit
  ``seed`` / explicit spot configuration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from ..logging import get_logger

log = get_logger(__name__)

#: Fixed composition order of the combined pipeline (geometric first,
#: photometric second). This is a public contract; do not reorder silently.
OPERATION_ORDER: Tuple[str, ...] = (
    "radial_distortion",
    "chromatic_aberration",
    "vignette",
    "glare",
)

Array = np.ndarray


# ---------------------------------------------------------------------------
# Input handling helpers
# ---------------------------------------------------------------------------

def _prepare(image: Array) -> Tuple[Array, str, np.dtype]:
    """Validate an input image; return (float array, layout, dtype).

    Layout detection: shape ``(3, H, W)`` with last dim != 3 is CHW;
    shape ``(H, W, 3)`` is HWC. Ambiguous ``(3, 3, 3)`` is treated as HWC.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"expected numpy array, got {type(image).__name__}")
    if image.ndim != 3:
        raise ValueError(f"expected 3D array (CHW or HWC), got shape {image.shape}")
    if image.shape[-1] == 3:
        layout = "hwc"
    elif image.shape[0] == 3:
        layout = "chw"
    else:
        raise ValueError(f"expected 3 channels (CHW or HWC), got shape {image.shape}")
    if image.dtype not in (np.float32, np.float64):
        raise TypeError(f"expected float32/float64 array, got {image.dtype}")
    return image, layout, image.dtype


def _to_hwc(image: Array, layout: str) -> Array:
    if layout == "chw":
        return np.ascontiguousarray(np.transpose(image, (1, 2, 0)))
    return image


def _finish(hwc: Array, layout: str, dtype: np.dtype) -> Array:
    hwc = np.clip(hwc, 0.0, 1.0)
    if layout == "chw":
        hwc = np.transpose(hwc, (2, 0, 1))
    return np.ascontiguousarray(hwc).astype(dtype)


def _normalized_grid(height: int, width: int) -> Tuple[Array, Array]:
    """Pixel-center grid normalized to [-1, 1] in both axes. Shapes (H, W)."""
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    return xx, yy


def _sample_bilinear(plane: Array, px: Array, py: Array) -> Array:
    """Bilinear sample with edge clamping. ``px``/``py`` are pixel coords."""
    h, w = plane.shape
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    top = plane[y0, x0] * (1.0 - fx) + plane[y0, x1] * fx
    bottom = plane[y1, x0] * (1.0 - fx) + plane[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


# ---------------------------------------------------------------------------
# 1. Circular aperture / vignetting
# ---------------------------------------------------------------------------

def validate_vignette_params(
    strength: float,
    power: float = 2.0,
    inner_radius: float = 0.0,
) -> None:
    """Validate vignette parameters.

    Raises:
        TypeError: If a parameter is not a real number.
        ValueError: If ``strength`` is outside [0, 1], ``power`` <= 0, or
            ``inner_radius`` outside [0, 1).
    """
    for name, val in (("strength", strength), ("power", power), ("inner_radius", inner_radius)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name} must be a number, got {val!r}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if power <= 0.0:
        raise ValueError(f"power must be > 0, got {power}")
    if not 0.0 <= inner_radius < 1.0:
        raise ValueError(f"inner_radius must be in [0, 1), got {inner_radius}")


def apply_vignette(
    image: Array,
    strength: float = 0.4,
    power: float = 2.0,
    inner_radius: float = 0.0,
) -> Array:
    """Apply circular aperture / radial vignetting.

    Multiplies pixel values by ``1 - strength * t**power`` where ``t`` is the
    normalized distance from the image center (0 at center, 1 at corners),
    with an optional ``inner_radius`` inside which no attenuation occurs.

    Args:
        image: CHW or HWC float array in [0, 1].
        strength: Max attenuation at the corners, in [0, 1]. 0 = no-op.
        power: Falloff exponent (> 0). Larger = tighter aperture.
        inner_radius: Fraction of the radius with no attenuation, in [0, 1).

    Returns:
        Same layout/dtype as input, values clipped to [0, 1].
    """
    validate_vignette_params(strength, power, inner_radius)
    arr, layout, dtype = _prepare(image)
    hwc = _to_hwc(arr, layout)
    h, w = hwc.shape[:2]

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    dy = (ys[:, None] - cy) / (cy if h > 1 else 1.0)
    dx = (xs[None, :] - cx) / (cx if w > 1 else 1.0)
    r = np.sqrt(dx * dx + dy * dy) / math.sqrt(2.0)  # 1.0 at corners
    t = np.clip((r - inner_radius) / max(1.0 - inner_radius, 1e-6), 0.0, 1.0)
    attenuation = 1.0 - strength * np.power(t, power)

    out = hwc * attenuation[..., None]
    log.debug("vignette: strength=%s power=%s inner_radius=%s", strength, power, inner_radius)
    return _finish(out, layout, dtype)


# ---------------------------------------------------------------------------
# 2. Glare / Purkinje reflection simulation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GlareSpot:
    """A single localized glare/reflection region.

    Attributes:
        center: (x, y) fractional image coordinates, each in [0, 1].
        radius: Spot radius as a fraction of the smaller image dimension
            (> 0, typically <= 0.5).
        intensity: Peak added brightness (> 0, typically <= 2.0; output is
            clipped to [0, 1] regardless).
    """

    center: Tuple[float, float]
    radius: float
    intensity: float

    def __post_init__(self) -> None:
        cx, cy = self.center
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (cx, cy)):
            raise TypeError(f"center must contain numbers, got {self.center!r}")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            raise ValueError(f"center must be in [0, 1] x [0, 1], got {self.center!r}")
        if not (isinstance(self.radius, (int, float)) and not isinstance(self.radius, bool)):
            raise TypeError(f"radius must be a number, got {self.radius!r}")
        if not 0.0 < self.radius <= 0.5:
            raise ValueError(f"radius must be in (0, 0.5], got {self.radius}")
        if not (isinstance(self.intensity, (int, float)) and not isinstance(self.intensity, bool)):
            raise TypeError(f"intensity must be a number, got {self.intensity!r}")
        if not self.intensity > 0.0:
            raise ValueError(f"intensity must be > 0, got {self.intensity}")


def validate_glare_params(
    spots: Optional[Sequence[GlareSpot]] = None,
    n_spots: int = 1,
    seed: Optional[int] = None,
) -> None:
    """Validate glare configuration.

    Either explicit ``spots`` or a ``seed`` (for generating spots
    deterministically) must be provided; otherwise ValueError is raised,
    because glare must never introduce random behavior without an explicit
    seed.
    """
    if spots is not None:
        if not isinstance(spots, (list, tuple)):
            raise TypeError(f"spots must be a sequence of GlareSpot, got {type(spots).__name__}")
        if len(spots) == 0:
            raise ValueError("spots must not be empty")
        for s in spots:
            if not isinstance(s, GlareSpot):
                raise TypeError(f"expected GlareSpot, got {type(s).__name__}")
        return
    if isinstance(n_spots, bool) or not isinstance(n_spots, int):
        raise TypeError(f"n_spots must be an int, got {n_spots!r}")
    if n_spots < 1:
        raise ValueError(f"n_spots must be >= 1, got {n_spots}")
    if seed is None:
        raise ValueError("glare requires explicit spots or a seed (no random behavior without a seed)")


def apply_glare(
    image: Array,
    spots: Optional[Sequence[GlareSpot]] = None,
    n_spots: int = 1,
    seed: Optional[int] = None,
) -> Array:
    """Add localized glare/reflection regions (Gaussian blobs).

    Args:
        image: CHW or HWC float array in [0, 1].
        spots: Explicit glare spots. If None, ``n_spots`` spots are generated
            deterministically from ``seed`` (required in that case).
        n_spots: Number of spots to generate when ``spots`` is None.
        seed: Seed for deterministic spot generation.

    Returns:
        Same layout/dtype as input, values clipped to [0, 1].
    """
    validate_glare_params(spots, n_spots, seed)
    arr, layout, dtype = _prepare(image)
    hwc = _to_hwc(arr, layout)
    h, w = hwc.shape[:2]

    if spots is None:
        rng = np.random.default_rng(seed)
        spots = [
            GlareSpot(
                center=(float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))),
                radius=float(rng.uniform(0.05, 0.2)),
                intensity=float(rng.uniform(0.2, 0.8)),
            )
            for _ in range(n_spots)
        ]

    out = hwc.copy()
    base = min(h, w)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    for spot in spots:
        cx_px = spot.center[0] * (w - 1)
        cy_px = spot.center[1] * (h - 1)
        sigma = max(spot.radius * base / 3.0, 1e-3)
        d2 = (xs - cx_px) ** 2 + (ys - cy_px) ** 2
        mask = spot.intensity * np.exp(-d2 / (2.0 * sigma * sigma))
        out += mask[..., None]
    log.debug("glare: %d spot(s), explicit=%s", len(spots), spots is not None)
    return _finish(out, layout, dtype)


# ---------------------------------------------------------------------------
# 3. Radial distortion
# ---------------------------------------------------------------------------

def validate_radial_params(k1: float, k2: float) -> None:
    """Validate radial distortion coefficients.

    Raises:
        TypeError: If a coefficient is not a real number.
        ValueError: If ``1 + 2*k1 + 4*k2 <= 0.05`` (would blow up at the
            corners of the normalized [-1, 1]^2 grid, where r^2 <= 2).
    """
    for name, val in (("k1", k1), ("k2", k2)):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name} must be a number, got {val!r}")
    if 1.0 + 2.0 * k1 + 4.0 * k2 <= 0.05:
        raise ValueError(
            f"coefficients too extreme: 1 + 2*k1 + 4*k2 = {1.0 + 2.0 * k1 + 4.0 * k2} "
            f"(must be > 0.05); got k1={k1}, k2={k2}"
        )


def apply_radial_distortion(image: Array, k1: float = 0.0, k2: float = 0.0) -> Array:
    """Apply radial (barrel/pincushion) distortion.

    Uses the division model ``r_src = r_dst / (1 + k1*r^2 + k2*r^4)`` on the
    normalized grid. ``k1 > 0`` compresses the periphery (barrel-like),
    ``k1 < 0`` stretches it (pincushion-like). Output dimensions equal input
    dimensions.

    Args:
        image: CHW or HWC float array in [0, 1].
        k1: First-order distortion coefficient.
        k2: Second-order distortion coefficient.

    Returns:
        Same layout/dtype as input, same dimensions, clipped to [0, 1].
    """
    validate_radial_params(k1, k2)
    arr, layout, dtype = _prepare(image)
    if k1 == 0.0 and k2 == 0.0:
        # Exact identity: skip sampling to avoid float32 remap drift.
        return image
    hwc = _to_hwc(arr, layout)
    h, w = hwc.shape[:2]
    xx, yy = _normalized_grid(h, w)
    r2 = xx * xx + yy * yy
    factor = 1.0 + k1 * r2 + k2 * r2 * r2
    factor = np.maximum(factor, 0.05)  # defensive clamp (validation already bounds it)
    src_x = xx / factor
    src_y = yy / factor
    px = (src_x + 1.0) * 0.5 * (w - 1)
    py = (src_y + 1.0) * 0.5 * (h - 1)

    hwc = _to_hwc(arr, layout)
    out = np.empty_like(hwc)
    for c in range(3):
        out[..., c] = _sample_bilinear(hwc[..., c], px, py)
    log.debug("radial distortion: k1=%s k2=%s", k1, k2)
    return _finish(out, layout, dtype)


# ---------------------------------------------------------------------------
# 4. Chromatic aberration
# ---------------------------------------------------------------------------

def validate_chromatic_params(strengths: Sequence[float]) -> None:
    """Validate per-channel chromatic aberration strengths.

    Raises:
        TypeError: If ``strengths`` is not a length-3 sequence of numbers.
        ValueError: If any strength is outside (-0.5, 1.0] (would make the
            sampling factor non-positive at the grid corners, r^2 <= 2).
    """
    if isinstance(strengths, (str, bytes)) or not isinstance(strengths, (list, tuple)):
        raise TypeError(f"strengths must be a length-3 sequence, got {type(strengths).__name__}")
    if len(strengths) != 3:
        raise ValueError(f"strengths must have exactly 3 entries (R, G, B), got {len(strengths)}")
    for name, val in zip(("R", "G", "B"), strengths):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name} strength must be a number, got {val!r}")
        if not -0.5 < val <= 1.0:
            raise ValueError(f"{name} strength must be in (-0.5, 1.0], got {val}")


def apply_chromatic_aberration(image: Array, strengths: Sequence[float] = (0.0, 0.0, 0.0)) -> Array:
    """Apply channel-dependent radial displacement (chromatic aberration).

    Each channel is sampled at ``r_src = r_dst * (1 + s_c * r^2)``; nonzero
    ``s_c`` produces color fringing toward/away from the center. Output
    dimensions equal input dimensions.

    Args:
        image: CHW or HWC float array in [0, 1].
        strengths: (R, G, B) displacement coefficients.

    Returns:
        Same layout/dtype as input, same dimensions, clipped to [0, 1].
    """
    validate_chromatic_params(strengths)
    arr, layout, dtype = _prepare(image)
    hwc = _to_hwc(arr, layout)
    h, w = hwc.shape[:2]
    xx, yy = _normalized_grid(h, w)
    r2 = xx * xx + yy * yy

    out = np.empty_like(hwc)
    for c, s in enumerate(strengths):
        if s == 0.0:
            out[..., c] = hwc[..., c]
            continue
        factor = 1.0 + s * r2
        px = (xx * factor + 1.0) * 0.5 * (w - 1)
        py = (yy * factor + 1.0) * 0.5 * (h - 1)
        out[..., c] = _sample_bilinear(hwc[..., c], px, py)
    log.debug("chromatic aberration: strengths=%s", strengths)
    return _finish(out, layout, dtype)


# ---------------------------------------------------------------------------
# 5. Combined optical augmentation pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpticalAugmentationConfig:
    """Reproducible configuration for the combined optical pipeline.

    All effects are disabled by default, so the default config is an
    identity (no-op) transformation. Operation order is fixed (see
    :data:`OPERATION_ORDER`): radial distortion -> chromatic aberration ->
    vignette -> glare.
    """

    #: Seed used for any stochastic effect (currently glare spot generation).
    seed: Optional[int] = None

    vignette_enabled: bool = False
    vignette_strength: float = 0.4
    vignette_power: float = 2.0
    vignette_inner_radius: float = 0.0

    glare_enabled: bool = False
    glare_spots: Optional[Tuple[GlareSpot, ...]] = None
    glare_n_spots: int = 1

    radial_distortion_enabled: bool = False
    radial_k1: float = 0.0
    radial_k2: float = 0.0

    chromatic_aberration_enabled: bool = False
    chromatic_strengths: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for flag in (
            "vignette_enabled",
            "glare_enabled",
            "radial_distortion_enabled",
            "chromatic_aberration_enabled",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} must be a bool, got {getattr(self, flag)!r}")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise TypeError(f"seed must be an int or None, got {self.seed!r}")
        validate_vignette_params(self.vignette_strength, self.vignette_power, self.vignette_inner_radius)
        validate_radial_params(self.radial_k1, self.radial_k2)
        validate_chromatic_params(self.chromatic_strengths)
        if self.glare_enabled:
            validate_glare_params(self.glare_spots, self.glare_n_spots, self.seed)

    def to_dict(self) -> dict:
        """Serialize the config (for reproducibility)."""
        return {
            "seed": self.seed,
            "vignette_enabled": self.vignette_enabled,
            "vignette_strength": self.vignette_strength,
            "vignette_power": self.vignette_power,
            "vignette_inner_radius": self.vignette_inner_radius,
            "glare_enabled": self.glare_enabled,
            "glare_spots": tuple(s.__dict__ for s in self.glare_spots) if self.glare_spots else None,
            "glare_n_spots": self.glare_n_spots,
            "radial_distortion_enabled": self.radial_distortion_enabled,
            "radial_k1": self.radial_k1,
            "radial_k2": self.radial_k2,
            "chromatic_aberration_enabled": self.chromatic_aberration_enabled,
            "chromatic_strengths": tuple(self.chromatic_strengths),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OpticalAugmentationConfig":
        """Deserialize a config produced by :meth:`to_dict`."""
        payload = dict(data)
        spots = payload.get("glare_spots")
        payload["glare_spots"] = tuple(GlareSpot(**s) for s in spots) if spots else None
        return cls(**payload)


def apply_optical_augmentation(image: Array, config: OpticalAugmentationConfig) -> Array:
    """Apply the combined optical augmentation pipeline.

    Effects are applied in :data:`OPERATION_ORDER`, skipping disabled ones.
    The operation is deterministic given the config (glare requires explicit
    spots or a config seed).

    Args:
        image: CHW or HWC float array in [0, 1].
        config: Pipeline configuration.

    Returns:
        Augmented array, same layout/dtype/dimensions as input.
    """
    if not isinstance(config, OpticalAugmentationConfig):
        raise TypeError(f"config must be OpticalAugmentationConfig, got {type(config).__name__}")
    _prepare(image)  # validate input up front
    out = image
    for op in OPERATION_ORDER:
        enabled = getattr(config, f"{op}_enabled")
        if not enabled:
            continue
        if op == "radial_distortion":
            out = apply_radial_distortion(out, config.radial_k1, config.radial_k2)
        elif op == "chromatic_aberration":
            out = apply_chromatic_aberration(out, config.chromatic_strengths)
        elif op == "vignette":
            out = apply_vignette(out, config.vignette_strength, config.vignette_power, config.vignette_inner_radius)
        elif op == "glare":
            out = apply_glare(out, spots=config.glare_spots, n_spots=config.glare_n_spots, seed=config.seed)
    return out
