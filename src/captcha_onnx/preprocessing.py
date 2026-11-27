"""In-memory image loading and preprocessing for CRNN-CTC models."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from captcha_onnx.config import OCRConfig
from captcha_onnx.exceptions import ImageLoadError

ImageInput = Union[
    str,
    os.PathLike[str],
    bytes,
    bytearray,
    BinaryIO,
    Image.Image,
    np.ndarray,
]


def _array_to_pil_grayscale(arr: np.ndarray) -> Image.Image:
    """Convert a 2D or 3D NumPy array into a grayscale PIL Image."""
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.ndim not in (2, 3):
        raise ImageLoadError(f"Unsupported NumPy image shape: {arr.shape}")

    if arr.ndim == 3 and arr.shape[2] not in (3, 4):
        raise ImageLoadError(
            f"Expected 1, 3, or 4 channels for NumPy image, got {arr.shape[2]}"
        )

    if np.issubdtype(arr.dtype, np.floating):
        scaled = arr * 255.0 if arr.size > 0 and float(np.max(arr)) <= 1.0 else arr
        uint8_arr = np.clip(np.round(scaled), 0, 255).astype(np.uint8)
    else:
        uint8_arr = np.clip(arr, 0, 255).astype(np.uint8)

    if uint8_arr.ndim == 2:
        return Image.fromarray(uint8_arr, mode="L")
    # Drop alpha channel (if RGBA) to match OpenCV IMREAD_COLOR + BGR2GRAY training pipeline.
    return Image.fromarray(uint8_arr[:, :, :3], mode="RGB").convert("L")


def load_grayscale_image(image: ImageInput) -> Image.Image:
    """Load any supported ``ImageInput`` into a grayscale (mode ``'L'``) PIL Image."""
    if isinstance(image, np.ndarray):
        return _array_to_pil_grayscale(image)

    if isinstance(image, Image.Image):
        return image.copy() if image.mode == "L" else image.convert("RGB").convert("L")

    if isinstance(image, (str, os.PathLike)):
        path = Path(image)
        if not path.is_file():
            raise ImageLoadError(f"Image file not found: {path}")
        try:
            with Image.open(path) as pil_img:
                return (
                    pil_img.copy()
                    if pil_img.mode == "L"
                    else pil_img.convert("RGB").convert("L")
                )
        except (OSError, UnidentifiedImageError) as exc:
            raise ImageLoadError(f"Failed to decode image file '{path}': {exc}") from exc

    if isinstance(image, (bytes, bytearray)):
        if not image:
            raise ImageLoadError("Empty image bytes provided")
        try:
            with Image.open(io.BytesIO(image)) as pil_img:
                return (
                    pil_img.copy()
                    if pil_img.mode == "L"
                    else pil_img.convert("RGB").convert("L")
                )
        except (OSError, UnidentifiedImageError) as exc:
            raise ImageLoadError(f"Failed to decode image bytes: {exc}") from exc

    if hasattr(image, "read"):
        raw = image.read()
        if not isinstance(raw, (bytes, bytearray)):
            raise ImageLoadError("File-like object must return bytes when read()")
        return load_grayscale_image(raw)

    raise ImageLoadError(f"Unsupported image input type: {type(image).__name__}")


def preprocess_image(image: ImageInput, config: OCRConfig) -> np.ndarray:
    """Preprocess a single image into a float32 tensor ready for model inference.

    Returns:
        NumPy float32 array of shape ``(image_width, image_height, 1)`` if
        ``config.transpose_image`` is True, otherwise ``(image_height, image_width, 1)``.
    """
    gray = load_grayscale_image(image)
    target_size = (config.image_width, config.image_height)
    if gray.size != target_size:
        gray = gray.resize(target_size, Image.Resampling.BILINEAR)

    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if config.transpose_image:
        arr = arr.T
    return np.expand_dims(arr, axis=-1)


def preprocess_batch(images: Sequence[ImageInput], config: OCRConfig) -> np.ndarray:
    """Preprocess a non-empty sequence of images into a 4D float32 batch tensor."""
    if not images:
        raise ValueError("images sequence must not be empty")
    return np.stack([preprocess_image(img, config) for img in images], axis=0)
