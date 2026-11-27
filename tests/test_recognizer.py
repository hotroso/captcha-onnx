"""End-to-end tests for CaptchaOCR with the bundled ONNX model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import captcha_onnx
from captcha_onnx import CaptchaOCR, OCRConfig

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

EXPECTED_FIXTURES = [
    ("2ABJNN.png", "2ABJNN"),
    ("2B87DN.png", "2B87DN"),
    ("2BENRW.png", "2BENRW"),
    ("2BFZBG.png", "2BFZBG"),
    ("2C7WKD.png", "2C7WKD"),
]


@pytest.fixture(scope="module")
def ocr() -> CaptchaOCR:
    return CaptchaOCR()


@pytest.mark.parametrize(("filename", "expected"), EXPECTED_FIXTURES)
def test_predict_bundled_model_fixtures(ocr: CaptchaOCR, filename: str, expected: str) -> None:
    result = ocr.predict_result(ASSETS_DIR / filename)
    assert result.text == expected
    assert 0.85 <= result.confidence <= 1.0
    assert len(result.char_confidences) == len(expected)


def test_predict_accepts_multiple_input_types(ocr: CaptchaOCR) -> None:
    path = ASSETS_DIR / "2C7WKD.png"
    raw_bytes = path.read_bytes()
    with Image.open(path) as img:
        pil_img = img.copy()
        np_arr = np.asarray(img)

    assert ocr.predict(path) == "2C7WKD"
    assert ocr(str(path)) == "2C7WKD"
    assert ocr.predict(raw_bytes) == "2C7WKD"
    assert ocr.predict(pil_img) == "2C7WKD"
    assert ocr.predict(np_arr) == "2C7WKD"


def test_predict_batch_matches_individual(ocr: CaptchaOCR) -> None:
    paths = [ASSETS_DIR / name for name, _ in EXPECTED_FIXTURES]
    expected = [label for _, label in EXPECTED_FIXTURES]

    assert ocr.predict_batch(paths) == expected
    assert ocr.predict_batch([]) == []
    assert ocr.predict_batch_results([]) == []


def test_module_level_convenience_functions() -> None:
    path = ASSETS_DIR / "2ABJNN.png"
    assert captcha_onnx.predict(path) == "2ABJNN"
    res = captcha_onnx.predict_result(path)
    assert res.text == "2ABJNN"
    assert res.confidence > 0.9
    assert captcha_onnx.predict_batch([path, ASSETS_DIR / "2BENRW.png"]) == ["2ABJNN", "2BENRW"]


def test_custom_injected_backend() -> None:
    class DummyBackend:
        def predict(self, batch: np.ndarray) -> np.ndarray:
            out = np.zeros((batch.shape[0], 5, 4), dtype=np.float32)
            out[:, 0, 0] = 0.99  # 'X'
            out[:, 1, 3] = 0.99  # blank
            out[:, 2, 1] = 0.98  # 'Y'
            out[:, 3, 2] = 0.97  # 'Z'
            out[:, 4, 3] = 0.99  # blank
            return out

    custom_ocr = CaptchaOCR(
        config=OCRConfig(characters=("X", "Y", "Z"), trim_end=0),
        backend=DummyBackend(),
    )
    arr = np.zeros((40, 200), dtype=np.uint8)
    result = custom_ocr.predict_result(arr)
    assert result.text == "XYZ"
    assert result.confidence == pytest.approx(0.98, abs=1e-4)
