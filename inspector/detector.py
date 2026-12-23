"""2. solis: kroņkorķa, pildījuma līnijas un etiķetes atrašana abos attēlos."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .runtime import session

CLASSES = ("cap", "fill_line", "label")


@dataclass(frozen=True)
class Detection:
    """Atrasts objekts: taisnstūris oriģinālā attēla pikseļos un ticamība."""

    name: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    confidence: float

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]


class Detector:
    def __init__(
        self,
        path,
        confidence: dict,
        provider: str = "cpu",
        threads: int = 0,
    ):
        self.session = session(path, provider, threads)
        node = self.session.get_inputs()[0]
        self.input = node.name
        self.height, self.width = node.shape[2:]
        self.confidence = confidence
        self.pre_ms = self.run_ms = 0.0

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Samazina attēlu, saglabājot proporcijas, un papildina malas."""
        h, w = img.shape[:2]
        s = min(self.height / h, self.width / w)
        nw, nh = round(w * s), round(h * s)
        dx, dy = (self.width - nw) // 2, (self.height - nh) // 2
        if s <= 0.5:
            # vispirms divreiz mazāks: ātrāk un bez izlaistiem pikseļiem
            half = (w // 2, h // 2)
            img = cv2.resize(img, half, interpolation=cv2.INTER_AREA)
        canvas = np.full((self.height, self.width, 3), 114, np.uint8)
        canvas[dy : dy + nh, dx : dx + nw] = cv2.resize(img, (nw, nh))
        return cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True), s, dx, dy

    def raw(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Modeļa izeja: taisnstūri attēla pikseļos (n, 4) un ticamība (n, 3)."""
        t0 = time.perf_counter()
        blob, s, dx, dy = self.preprocess(img)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input: blob})[0][0].T
        t2 = time.perf_counter()
        self.pre_ms, self.run_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
        center, half = out[:, :2], out[:, 2:4] / 2
        boxes = np.hstack([center - half, center + half])
        boxes = (boxes - (dx, dy, dx, dy)) / s
        h, w = img.shape[:2]
        return boxes.clip(0, (w, h, w, h)), out[:, 4:]

    def detect(self, img: np.ndarray) -> dict[str, Detection]:
        """Katrai klasei ticamākais objekts, ja ticamība pārsniedz slieksni.

        Katra daļa attēlā ir tikai viena, tādēļ pārklājošos taisnstūru atlase
        (NMS) nav vajadzīga.
        """
        boxes, scores = self.raw(img)
        found = {}
        for c, name in enumerate(CLASSES):
            i = int(scores[:, c].argmax())
            if scores[i, c] >= self.confidence[name]:
                box = tuple(float(v) for v in boxes[i])
                found[name] = Detection(name, box, float(scores[i, c]))
        return found

    def all(self, img: np.ndarray, floor: float = 0.001) -> list[Detection]:
        """Visi objekti pēc NMS ar pārklājuma slieksni 0,7 (mAP aprēķinam)."""
        boxes, scores = self.raw(img)
        found = []
        for c, name in enumerate(CLASSES):
            keep = np.where(scores[:, c] > floor)[0]
            b, p = boxes[keep], scores[keep, c]
            xywh = np.hstack([b[:, :2], b[:, 2:] - b[:, :2]])
            for i in cv2.dnn.NMSBoxes(xywh.tolist(), p.tolist(), floor, 0.7):
                box = tuple(float(v) for v in b[i])
                found.append(Detection(name, box, float(p[i])))
        return found
