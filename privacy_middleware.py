"""Shared privacy filter for blurring estimated head regions in CV frames."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def apply_privacy_blur(
    frame: np.ndarray,
    person_boxes: Sequence[Sequence[float]],
    head_fraction: float = 0.30,
) -> tuple[np.ndarray, int]:
    """Return a copy with the top portion of each detected person box blurred.

    This lightweight filter estimates head regions from person detections; it is
    not a face detector. Keep source frames local and use the returned sanitized
    frame for previews, annotations, and saved media.
    """
    if not 0.0 < head_fraction <= 1.0:
        raise ValueError("head_fraction must be in (0, 1]")
    sanitized = frame.copy()
    height, width = sanitized.shape[:2]
    blurred = 0
    for box in person_boxes:
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = map(int, box)
        left, right = max(0, x1), min(width, x2)
        top, bottom = max(0, y1), min(height, y1 + max(1, int((y2 - y1) * head_fraction)))
        region = sanitized[top:bottom, left:right]
        if region.size == 0:
            continue
        rh, rw = region.shape[:2]
        if min(rh, rw) < 3:
            region[:] = np.mean(region, axis=(0, 1), dtype=np.float64).astype(np.uint8)
        else:
            kernel = min(51, max(3, (min(rh, rw) // 2) | 1))
            region[:] = cv2.GaussianBlur(region, (kernel, kernel), 0)
        blurred += 1
    return sanitized, blurred
