"""Tests for minimal image loading/preprocessing."""

import numpy as np
import pytest
from PIL import Image

from aviscan.data.fixtures import make_fixture_image, write_corrupt_image
from aviscan.data.loading import (
    ImageLoadError,
    image_to_array,
    load_image,
    preprocess_image,
    resize_image,
    to_rgb,
)


# ---------------------------------------------------------------------------
# load_image
# ---------------------------------------------------------------------------

def test_load_image_ok(tmp_path):
    path = make_fixture_image(tmp_path / "img.png")
    img = load_image(path)
    assert img.mode == "RGB"
    assert img.size == (16, 12)


def test_load_image_missing_raises(tmp_path):
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "nope.png")


def test_load_image_corrupt_raises(tmp_path):
    path = write_corrupt_image(tmp_path / "corrupt.png")
    with pytest.raises(ImageLoadError):
        load_image(path)


# ---------------------------------------------------------------------------
# to_rgb
# ---------------------------------------------------------------------------

def test_to_rgb_keeps_rgb():
    img = Image.new("RGB", (4, 4), (10, 20, 30))
    assert to_rgb(img).mode == "RGB"


def test_to_rgb_converts_grayscale():
    img = Image.new("L", (4, 4), 128)
    rgb = to_rgb(img)
    assert rgb.mode == "RGB"
    arr = np.asarray(rgb)
    assert arr.shape == (4, 4, 3)
    # grayscale values replicated across channels
    assert np.all(arr[:, :, 0] == 128)
    assert np.all(arr[:, :, 1] == 128)
    assert np.all(arr[:, :, 2] == 128)


def test_to_rgb_converts_palette():
    img = Image.new("P", (4, 4), 0)
    assert to_rgb(img).mode == "RGB"


# ---------------------------------------------------------------------------
# resize_image
# ---------------------------------------------------------------------------

def test_resize_int_is_square():
    img = Image.new("RGB", (20, 10), (1, 2, 3))
    out = resize_image(img, 32)
    assert out.size == (32, 32)


def test_resize_tuple_pil_convention():
    img = Image.new("RGB", (20, 10), (1, 2, 3))
    out = resize_image(img, (64, 48))  # (width, height)
    assert out.size == (64, 48)


# ---------------------------------------------------------------------------
# preprocess_image
# ---------------------------------------------------------------------------

def test_preprocess_returns_chw_float32_normalized(tmp_path):
    path = make_fixture_image(tmp_path / "img.png", size=(16, 12))
    arr = preprocess_image(path, size=(8, 6))
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.shape == (3, 6, 8)  # (C, H, W)
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_preprocess_accepts_pil_image_directly(tmp_path):
    path = make_fixture_image(tmp_path / "img.png", size=(16, 12))
    img = load_image(path)
    arr = preprocess_image(img, size=8)
    assert arr.shape == (3, 8, 8)


def test_preprocess_deterministic(tmp_path):
    path = make_fixture_image(tmp_path / "img.png", size=(16, 12))
    a = preprocess_image(path, size=(8, 6))
    b = preprocess_image(path, size=(8, 6))
    np.testing.assert_array_equal(a, b)


def test_preprocess_missing_raises(tmp_path):
    with pytest.raises(ImageLoadError):
        preprocess_image(tmp_path / "missing.png")


def test_preprocess_to_tensor(tmp_path):
    torch = pytest.importorskip("torch")
    path = make_fixture_image(tmp_path / "img.png", size=(16, 12))
    t = preprocess_image(path, size=(8, 6), to_tensor=True)
    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.float32
    assert tuple(t.shape) == (3, 6, 8)


def test_image_to_array_ranges():
    img = Image.new("RGB", (2, 2), (255, 128, 0))
    arr = image_to_array(img)
    assert arr.dtype == np.float32
    assert arr.shape == (2, 2, 3)
    np.testing.assert_allclose(arr[0, 0], [1.0, 128.0 / 255.0, 0.0])
