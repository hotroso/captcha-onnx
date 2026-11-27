"""Unit tests for image loading and preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from captcha_onnx.config import OCRConfig
from captcha_onnx.exceptions import ImageLoadError
from captcha_onnx.preprocessing import preprocess_batch, preprocess_image

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SAMPLE_IMAGE = ASSETS_DIR / "2ABJNN.png"


def test_preprocess_from_path_and_str() -> None:
    cfg = OCRConfig()
    tensor_path = preprocess_image(SAMPLE_IMAGE, cfg)
    tensor_str = preprocess_image(str(SAMPLE_IMAGE), cfg)

    assert tensor_path.shape == (200, 40, 1)
    assert tensor_path.dtype == np.float32
    assert 0.0 <= float(tensor_path.min()) <= float(tensor_path.max()) <= 1.0
    np.testing.assert_array_equal(tensor_path, tensor_str)


def test_preprocess_from_bytes_and_stream() -> None:
    cfg = OCRConfig()
    raw_bytes = SAMPLE_IMAGE.read_bytes()

    t_path = preprocess_image(SAMPLE_IMAGE, cfg)
    t_bytes = preprocess_image(raw_bytes, cfg)
    t_bytearray = preprocess_image(bytearray(raw_bytes), cfg)
    t_stream = preprocess_image(io.BytesIO(raw_bytes), cfg)

    np.testing.assert_array_equal(t_path, t_bytes)
    np.testing.assert_array_equal(t_path, t_bytearray)
    np.testing.assert_array_equal(t_path, t_stream)


def test_preprocess_from_pil_and_numpy() -> None:
    cfg = OCRConfig()
    with Image.open(SAMPLE_IMAGE) as img:
        t_pil = preprocess_image(img, cfg)
        rgba_arr = np.asarray(img)
        t_rgba = preprocess_image(rgba_arr, cfg)
        gray_arr = np.asarray(img.convert("RGB").convert("L"))
        t_gray = preprocess_image(gray_arr, cfg)
        t_gray_3d = preprocess_image(gray_arr[:, :, None], cfg)
        t_float = preprocess_image(gray_arr.astype(np.float32) / 255.0, cfg)

    np.testing.assert_array_equal(t_pil, t_rgba)
    np.testing.assert_array_equal(t_pil, t_gray)
    np.testing.assert_array_equal(t_pil, t_gray_3d)
    np.testing.assert_allclose(t_pil, t_float, atol=1e-6)


def test_preprocess_resizes_non_default_dimensions() -> None:
    cfg = OCRConfig(image_width=100, image_height=20, transpose_image=False)
    arr = np.full((60, 300, 3), 128, dtype=np.uint8)
    tensor = preprocess_image(arr, cfg)
    assert tensor.shape == (20, 100, 1)


def test_preprocess_batch_stacks_inputs() -> None:
    cfg = OCRConfig()
    batch = preprocess_batch([SAMPLE_IMAGE, SAMPLE_IMAGE.read_bytes()], cfg)
    assert batch.shape == (2, 200, 40, 1)
    np.testing.assert_array_equal(batch[0], batch[1])


def test_preprocess_invalid_inputs_raise() -> None:
    cfg = OCRConfig()

    with pytest.raises(ImageLoadError, match="not found"):
        preprocess_image("does_not_exist.png", cfg)

    with pytest.raises(ImageLoadError, match="Empty"):
        preprocess_image(b"", cfg)

    with pytest.raises(ImageLoadError, match="Failed to decode"):
        preprocess_image(b"not-an-image", cfg)

    with pytest.raises(ImageLoadError, match="Unsupported NumPy"):
        preprocess_image(np.zeros((10,), dtype=np.uint8), cfg)

    with pytest.raises(ImageLoadError, match="Unsupported image input"):
        preprocess_image(12345, cfg)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must not be empty"):
        preprocess_batch([], cfg)
