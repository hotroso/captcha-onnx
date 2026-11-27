"""Unit tests for CTC greedy decoding and OCRConfig validation."""

from __future__ import annotations

import numpy as np
import pytest

from captcha_onnx.config import OCRConfig
from captcha_onnx.decoder import decode_ctc_greedy


def _make_probs(seq: list[tuple[int, float]], num_classes: int) -> np.ndarray:
    """Create a (1, T, C) probability tensor where each step peaks at (idx, prob)."""
    probs = np.full((1, len(seq), num_classes), 0.001, dtype=np.float32)
    for t, (idx, p) in enumerate(seq):
        probs[0, t, idx] = p
    return probs


def test_ctc_greedy_collapses_repeats_and_blanks() -> None:
    cfg = OCRConfig(characters=("A", "B", "C"), trim_end=0)
    # Blank index is 3. Sequence: A, A, blank, A, B, B, blank, C
    probs = _make_probs(
        [(0, 0.8), (0, 0.95), (3, 0.99), (0, 0.9), (1, 0.7), (1, 0.85), (3, 0.9), (2, 0.6)],
        num_classes=4,
    )
    results = decode_ctc_greedy(probs, cfg)
    assert len(results) == 1
    res = results[0]
    assert res.text == "AABC"
    assert res.char_confidences == pytest.approx((0.95, 0.9, 0.85, 0.6), abs=1e-5)
    assert res.confidence == pytest.approx(np.mean([0.95, 0.9, 0.85, 0.6]), abs=1e-5)


def test_ctc_greedy_trims_trailing_timesteps() -> None:
    cfg = OCRConfig(characters=("A", "B"), trim_end=2)
    # Trailing two 'B' steps should be trimmed away.
    probs = _make_probs([(0, 0.9), (2, 0.9), (1, 0.9), (1, 0.9)], num_classes=3)
    res = decode_ctc_greedy(probs, cfg)[0]
    assert res.text == "A"


def test_ctc_greedy_all_blanks_returns_empty() -> None:
    cfg = OCRConfig(characters=("A", "B"), trim_end=0)
    probs = _make_probs([(2, 0.99), (2, 0.99), (2, 0.99)], num_classes=3)
    res = decode_ctc_greedy(probs, cfg)[0]
    assert res.text == ""
    assert res.confidence == 0.0
    assert res.char_confidences == ()


def test_ctc_greedy_rejects_wrong_dimensions() -> None:
    cfg = OCRConfig(characters=("A", "B"))
    with pytest.raises(ValueError, match="3D probabilities"):
        decode_ctc_greedy(np.zeros((10, 3), dtype=np.float32), cfg)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="characters"):
        OCRConfig(characters=())
    with pytest.raises(ValueError, match="positive"):
        OCRConfig(image_width=0)
    with pytest.raises(ValueError, match="trim_end"):
        OCRConfig(trim_end=-1)
