"""Pure-NumPy CTC greedy decoder."""

from __future__ import annotations

import numpy as np

from captcha_onnx.config import OCRConfig, PredictionResult


def decode_ctc_greedy(
    probabilities: np.ndarray,
    config: OCRConfig,
) -> list[PredictionResult]:
    """Decode a batch of CTC probability sequences using greedy decoding.

    Args:
        probabilities: Array of shape ``(batch, timesteps, num_classes)`` containing
            per-timestep class probabilities.
        config: OCR configuration specifying the character set and CTC parameters.

    Returns:
        A list of ``PredictionResult`` objects, one per item in the batch.
    """
    if probabilities.ndim != 3:
        raise ValueError(
            f"Expected 3D probabilities array (batch, timesteps, classes), got shape {probabilities.shape}"
        )

    if config.trim_end > 0 and probabilities.shape[1] > config.trim_end:
        probs = probabilities[:, : -config.trim_end, :]
    else:
        probs = probabilities

    blank_idx = config.resolved_blank_index
    num_chars = len(config.characters)
    best_indices = np.argmax(probs, axis=-1)
    best_scores = np.max(probs, axis=-1)

    results: list[PredictionResult] = []
    for seq_indices, seq_scores in zip(best_indices, best_scores, strict=True):
        chars: list[str] = []
        char_confs: list[float] = []
        prev_idx: int = -1

        for raw_idx, raw_score in zip(seq_indices, seq_scores, strict=True):
            idx = int(raw_idx)
            score = float(raw_score)

            if idx == prev_idx:
                # Keep the highest probability across consecutive identical timesteps.
                if idx != blank_idx and 0 <= idx < num_chars and char_confs:
                    char_confs[-1] = max(char_confs[-1], score)
                continue

            if idx != blank_idx and 0 <= idx < num_chars:
                chars.append(config.characters[idx])
                char_confs.append(score)

            prev_idx = idx

        mean_conf = float(np.mean(char_confs)) if char_confs else 0.0
        results.append(
            PredictionResult(
                text="".join(chars),
                confidence=mean_conf,
                char_confidences=tuple(char_confs),
            )
        )

    return results
