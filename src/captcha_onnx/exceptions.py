"""Custom exception hierarchy for captcha_onnx."""

from __future__ import annotations


class CaptchaOCRError(Exception):
    """Base exception for all captcha_onnx errors."""


class ModelLoadError(CaptchaOCRError):
    """Raised when a model file cannot be found or loaded."""


class ImageLoadError(CaptchaOCRError):
    """Raised when an input image cannot be decoded or preprocessed."""


class BackendNotInstalledError(CaptchaOCRError):
    """Raised when an optional inference backend dependency is missing."""
