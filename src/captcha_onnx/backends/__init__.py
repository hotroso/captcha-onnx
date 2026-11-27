"""Inference backend protocol and factory."""

from __future__ import annotations

import os
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from captcha_onnx.backends.onnx_backend import OnnxBackend
from captcha_onnx.backends.tf_backend import TensorFlowBackend
from captcha_onnx.exceptions import ModelLoadError

DEFAULT_MODEL_RESOURCE = "default.onnx"
_TF_EXTENSIONS = {".h5", ".hdf5", ".keras"}


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol implemented by all model inference backends."""

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """Return class probability tensor of shape ``(batch, timesteps, classes)``."""
        ...


def load_bundled_onnx_bytes() -> bytes:
    """Read the bundled default ONNX model bytes from package resources."""
    try:
        model_file = resources.files("captcha_onnx.models").joinpath(DEFAULT_MODEL_RESOURCE)
        return model_file.read_bytes()
    except Exception as exc:
        raise ModelLoadError(
            f"Bundled default model '{DEFAULT_MODEL_RESOURCE}' could not be loaded: {exc}"
        ) from exc


def load_backend(
    model_path: str | os.PathLike[str] | None = None,
    *,
    backend: str | None = None,
    providers: Sequence[str] | None = None,
) -> InferenceBackend:
    """Create an inference backend based on model path and explicit backend hint.

    Args:
        model_path: Path to an ``.onnx``, ``.h5``, or ``.keras`` model file.
            When ``None``, the bundled default ONNX model is loaded.
        backend: Optional backend override (``"onnx"`` or ``"tensorflow"``).
            When ``None``, automatically inferred from ``model_path``.
        providers: Optional ONNX Runtime execution providers (e.g.
            ``["CUDAExecutionProvider", "CPUExecutionProvider"]``).
    """
    if model_path is None:
        if backend is not None and backend.lower() != "onnx":
            raise ModelLoadError(
                f"Bundled default model only supports the 'onnx' backend, got '{backend}'"
            )
        return OnnxBackend(load_bundled_onnx_bytes(), providers=providers)

    path = Path(model_path)
    chosen = backend.lower() if backend is not None else _infer_backend_name(path)

    if chosen == "onnx":
        return OnnxBackend(path, providers=providers)
    if chosen in {"tensorflow", "tf", "keras"}:
        return TensorFlowBackend(path)

    raise ModelLoadError(
        f"Unsupported backend '{chosen}'. Expected 'onnx' or 'tensorflow'."
    )


def _infer_backend_name(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        return "onnx"
    if suffix in _TF_EXTENSIONS or path.is_dir():
        return "tensorflow"
    raise ModelLoadError(
        f"Cannot infer backend from model path '{path}'. "
        "Use a .onnx, .h5, or .keras file, or pass backend='onnx'|'tensorflow'."
    )


__all__ = [
    "InferenceBackend",
    "OnnxBackend",
    "TensorFlowBackend",
    "load_backend",
    "load_bundled_onnx_bytes",
]
