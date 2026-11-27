"""Optional TensorFlow / Keras inference backend for `.h5` and `.keras` models."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from captcha_onnx.exceptions import BackendNotInstalledError, ModelLoadError


class TensorFlowBackend:
    """Inference backend powered by TensorFlow/Keras (optional extra ``[tensorflow]``)."""

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        try:
            from tensorflow import keras
        except ImportError as exc:
            raise BackendNotInstalledError(
                "TensorFlow is required to load .h5/.keras models. "
                "Install the optional extra with: pip install captcha-onnx[tensorflow]"
            ) from exc

        path = Path(model_path)
        if not path.exists():
            raise ModelLoadError(f"Keras/TensorFlow model not found: {path}")

        try:
            self._model = keras.models.load_model(str(path), compile=False)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load Keras model '{path}': {exc}") from exc

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """Run forward inference on a preprocessed float32 batch tensor."""
        inputs = np.ascontiguousarray(batch, dtype=np.float32)
        outputs = self._model.predict(inputs, verbose=0)
        return np.asarray(outputs, dtype=np.float32)
