"""Shared image sizing for diagnostic video panels."""

from __future__ import annotations

import numpy as np


def fit_frame(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Scale to fit a (width, height) canvas, centered on a black background."""
    import cv2

    width, height = size
    src_height, src_width = frame.shape[:2]
    if min(width, height, src_width, src_height) <= 0:
        raise ValueError("Frame and canvas dimensions must be positive")

    scale = min(width / src_width, height / src_height)
    fitted_width = max(1, round(src_width * scale))
    fitted_height = max(1, round(src_height * scale))
    x = (width - fitted_width) // 2
    y = (height - fitted_height) // 2
    resized = cv2.resize(
        frame, (fitted_width, fitted_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    panel = np.zeros((height, width, *frame.shape[2:]), dtype=frame.dtype)
    panel[y : y + fitted_height, x : x + fitted_width] = resized.reshape(
        fitted_height, fitted_width, *frame.shape[2:]
    )
    return panel
