"""Unit tests for inference backends and factory auto-detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from captcha_onnx.backends import OnnxBackend, TensorFlowBackend, load_backend
from captcha_onnx.exceptions import BackendNotInstalledError, ModelLoadError


def test_load_backend_missing_onnx_file(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="not found"):
        OnnxBackend(tmp_path / "missing.onnx")


def test_load_backend_unsupported_extension(tmp_path: Path) -> None:
    dummy = tmp_path / "model.bin"
    dummy.write_bytes(b"123")
    with pytest.raises(ModelLoadError, match="Cannot infer backend"):
        load_backend(dummy)


def test_load_backend_invalid_backend_name(tmp_path: Path) -> None:
    dummy = tmp_path / "model.onnx"
    dummy.write_bytes(b"123")
    with pytest.raises(ModelLoadError, match="Unsupported backend"):
        load_backend(dummy, backend="unknown")


def test_load_bundled_with_non_onnx_backend_raises() -> None:
    with pytest.raises(ModelLoadError, match="only supports the 'onnx' backend"):
        load_backend(None, backend="tensorflow")


def test_tensorflow_backend_raises_helpful_error_when_missing(tmp_path: Path) -> None:
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        with pytest.raises(BackendNotInstalledError, match=r"captcha-onnx\[tensorflow\]"):
            TensorFlowBackend(tmp_path / "model.h5")
    else:
        with pytest.raises(ModelLoadError, match="not found"):
            TensorFlowBackend(tmp_path / "missing.h5")
