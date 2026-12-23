"""5. solis: etiķetes un kroņkorķa izgriešana un izmēra pielāgošana."""

from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection


def crop(
    img: np.ndarray, det: Detection, size: int, margin: float = 0.0
) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = det.box
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    x0, x1 = max(int(round(x0 - mx)), 0), min(int(round(x1 + mx)), w)
    y0, y1 = max(int(round(y0 - my)), 0), min(int(round(y1 + my)), h)
    return cv2.resize(
        img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA
    )
