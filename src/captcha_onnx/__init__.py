"""Lightweight CRNN-CTC OCR library powered by ONNX Runtime."""

from __future__ import annotations

from captcha_onnx.backends import InferenceBackend, OnnxBackend, TensorFlowBackend
from captcha_onnx.config import (
    DEFAULT_CHARACTERS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    OCRConfig,
    PredictionResult,
)
from captcha_onnx.exceptions import (
    BackendNotInstalledError,
    CaptchaOCRError,
    ImageLoadError,
    ModelLoadError,
)
from captcha_onnx.preprocessing import ImageInput
from captcha_onnx.recognizer import (
    CaptchaOCR,
    get_default_recognizer,
    predict,
    predict_batch,
    predict_batch_results,
    predict_result,
)

__version__ = "1.0.0"

__all__ = [
    "BackendNotInstalledError",
    "CaptchaOCR",
    "CaptchaOCRError",
    "DEFAULT_CHARACTERS",
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "ImageInput",
    "ImageLoadError",
    "InferenceBackend",
    "ModelLoadError",
    "OCRConfig",
    "OnnxBackend",
    "PredictionResult",
    "TensorFlowBackend",
    "__version__",
    "get_default_recognizer",
    "predict",
    "predict_batch",
    "predict_batch_results",
    "predict_result",
]
