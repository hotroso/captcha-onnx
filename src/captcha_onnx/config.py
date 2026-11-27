"""Configuration models and defaults for captcha_onnx."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_IMAGE_WIDTH = 200
DEFAULT_IMAGE_HEIGHT = 40
DEFAULT_TRIM_END = 2

DEFAULT_CHARACTERS: tuple[str, ...] = (
    "2", "3", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "X", "Y", "Z",
)


@dataclass(frozen=True)
class OCRConfig:
    """Configuration controlling preprocessing and CTC decoding.

    Attributes:
        characters: Ordered sequence of output characters matching model class indices.
        image_width: Target image width expected by the model.
        image_height: Target image height expected by the model.
        blank_index: CTC blank token index. Defaults to ``len(characters)``.
        trim_end: Number of trailing timesteps to drop before CTC decoding.
        transpose_image: Whether to transpose ``(H, W)`` to ``(W, H)`` before inference.
    """

    characters: tuple[str, ...] = field(default=DEFAULT_CHARACTERS)
    image_width: int = DEFAULT_IMAGE_WIDTH
    image_height: int = DEFAULT_IMAGE_HEIGHT
    blank_index: int | None = None
    trim_end: int = DEFAULT_TRIM_END
    transpose_image: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.characters, tuple):
            object.__setattr__(self, "characters", tuple(self.characters))
        if not self.characters:
            raise ValueError("characters must not be empty")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image_width and image_height must be positive integers")
        if self.trim_end < 0:
            raise ValueError("trim_end must be >= 0")

    @property
    def resolved_blank_index(self) -> int:
        """Return the effective CTC blank class index."""
        return len(self.characters) if self.blank_index is None else self.blank_index


@dataclass(frozen=True)
class PredictionResult:
    """Structured OCR prediction result.

    Attributes:
        text: Decoded text string.
        confidence: Mean confidence score in ``[0.0, 1.0]`` across decoded characters.
        char_confidences: Confidence score for each decoded character.
    """

    text: str
    confidence: float
    char_confidences: tuple[float, ...] = ()
