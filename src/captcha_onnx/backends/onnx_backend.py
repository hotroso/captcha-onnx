"""ONNX Runtime inference backend (default)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from captcha_onnx.exceptions import BackendNotInstalledError, ModelLoadError


class OnnxBackend:
    """Inference backend powered by ``onnxruntime``."""

    def __init__(
        self,
        model: str | os.PathLike[str] | bytes,
        providers: Sequence[str] | None = None,
        sess_options: Any = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise BackendNotInstalledError(
                "onnxruntime is required for the ONNX backend. "
                "Install it with: pip install onnxruntime"
            ) from exc

        selected_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]

        if isinstance(model, (str, os.PathLike)):
            model_path = Path(model)
            if not model_path.is_file():
                raise ModelLoadError(f"ONNX model file not found: {model_path}")
            source: str | bytes = str(model_path)
        elif isinstance(model, bytes):
            source = model
        else:
            raise ModelLoadError(f"Unsupported ONNX model source type: {type(model).__name__}")

        try:
            self._session = ort.InferenceSession(
                source,
                sess_options=sess_options,
                providers=selected_providers,
            )
        except Exception as exc:
            raise ModelLoadError(f"Failed to load ONNX model: {exc}") from exc

        self._input_name: str = self._session.get_inputs()[0].name
        self._output_name: str = self._session.get_outputs()[0].name

    @property
    def input_name(self) -> str:
        """Return the model's primary input tensor name."""
        return self._input_name

    @property
    def output_name(self) -> str:
        """Return the model's primary output tensor name."""
        return self._output_name

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """Run forward inference on a preprocessed float32 batch tensor."""
        inputs = np.ascontiguousarray(batch, dtype=np.float32)
        outputs = self._session.run([self._output_name], {self._input_name: inputs})
        return np.asarray(outputs[0], dtype=np.float32)
