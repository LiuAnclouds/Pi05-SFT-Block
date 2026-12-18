"""Shared pure-OpenCV image resizing helper used across client and training packages."""
from __future__ import annotations

import cv2
import numpy as np


def resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale an ``[H, W, C]`` image so its longest side does not exceed ``max_side``.

    Preserves aspect ratio using area interpolation (``cv2.INTER_AREA``) and leaves
    the image untouched when ``max_side <= 0`` or both sides already fit.

    Args:
        image: Input uint8 image array ``[H, W, 3]`` (BGR or RGB).
        max_side: Maximum output side length in pixels (``<= 0`` disables resizing).

    Returns:
        Resized image array (or original ``image`` when no downscaling is needed).
    """
    if max_side <= 0:
        return image
    h, w = image.shape[:2]
    scale = max(h, w) / float(max_side)
    if scale <= 1.0:
        return image
    new_w = max(1, int(round(w / scale)))
    new_h = max(1, int(round(h / scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
