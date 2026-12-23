"""6. solis: vienas klases anomāliju noteikšana (PatchCore)."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .runtime import session


class AnomalyModel:
    def __init__(
        self, path, threshold: float, provider: str = "cpu", threads: int = 0
    ):
        self.session = session(path, provider, threads)
        self.input = self.session.get_inputs()[0].name
        self.threshold = threshold
        self.run_ms = 0.0

    def predict(self, crop: np.ndarray) -> tuple[float, np.ndarray]:
        """Anomālijas vērtējums un anomāliju karte izgriezumam."""
        t = time.perf_counter()
        # normalizācija iekļauta modeļa grafā
        blob = cv2.dnn.blobFromImage(crop, 1 / 255, swapRB=True)
        score, amap = self.session.run(None, {self.input: blob})
        self.run_ms = (time.perf_counter() - t) * 1000
        return float(np.ravel(score)[0]), amap.squeeze()

    def is_abnormal(self, score: float) -> bool:
        return score > self.threshold
