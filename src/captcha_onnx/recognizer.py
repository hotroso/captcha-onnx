"""High-level CaptchaOCR recognizer and module-level convenience functions."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import lru_cache

from captcha_onnx.backends import InferenceBackend, load_backend
from captcha_onnx.config import OCRConfig, PredictionResult
from captcha_onnx.decoder import decode_ctc_greedy
from captcha_onnx.preprocessing import ImageInput, preprocess_batch


class CaptchaOCR:
    """High-level OCR recognizer for fixed-alphabet CRNN-CTC captcha models.

    By default, loads the bundled lightweight ONNX model (no TensorFlow required).
    Custom ``.onnx`` models—or Keras ``.h5``/``.keras`` models when installed with
    ``pip install captcha-onnx[tensorflow]``—are also supported.

    Example:
        >>> from captcha_onnx import CaptchaOCR
        >>> ocr = CaptchaOCR()
        >>> ocr.predict("captcha.png")
        '2ABJNN'
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        config: OCRConfig | None = None,
        backend: str | InferenceBackend | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.config: OCRConfig = config if config is not None else OCRConfig()

        if isinstance(backend, InferenceBackend):
            self._backend: InferenceBackend = backend
        else:
            self._backend = load_backend(
                model_path=model_path,
                backend=backend,
                providers=providers,
            )

    @property
    def backend(self) -> InferenceBackend:
        """Return the active inference backend."""
        return self._backend

    def predict(self, image: ImageInput) -> str:
        """Recognize text from a single image.

        Args:
            image: File path, ``Path``, raw image ``bytes``, binary stream,
                ``PIL.Image.Image``, or ``numpy.ndarray``.

        Returns:
            Decoded text string.
        """
        return self.predict_result(image).text

    def predict_result(self, image: ImageInput) -> PredictionResult:
        """Recognize text and confidence metadata from a single image."""
        return self.predict_batch_results([image])[0]

    def predict_batch(self, images: Sequence[ImageInput]) -> list[str]:
        """Recognize text from a batch of images in a single model forward pass."""
        if not images:
            return []
        return [res.text for res in self.predict_batch_results(images)]

    def predict_batch_results(self, images: Sequence[ImageInput]) -> list[PredictionResult]:
        """Recognize text and confidence metadata for a batch of images."""
        if not images:
            return []
        batch_tensor = preprocess_batch(images, self.config)
        probabilities = self._backend.predict(batch_tensor)
        return decode_ctc_greedy(probabilities, self.config)

    def __call__(self, image: ImageInput) -> str:
        """Shorthand alias for :meth:`predict`."""
        return self.predict(image)


@lru_cache(maxsize=1)
def get_default_recognizer() -> CaptchaOCR:
    """Return a lazily-initialized, cached default :class:`CaptchaOCR` instance."""
    return CaptchaOCR()


def predict(image: ImageInput) -> str:
    """Recognize text from a single image using the cached default model."""
    return get_default_recognizer().predict(image)


def predict_result(image: ImageInput) -> PredictionResult:
    """Recognize text and confidence from a single image using the default model."""
    return get_default_recognizer().predict_result(image)


def predict_batch(images: Sequence[ImageInput]) -> list[str]:
    """Recognize text from multiple images using the cached default model."""
    return get_default_recognizer().predict_batch(images)


def predict_batch_results(images: Sequence[ImageInput]) -> list[PredictionResult]:
    """Recognize text and confidence from multiple images using the default model."""
    return get_default_recognizer().predict_batch_results(images)
