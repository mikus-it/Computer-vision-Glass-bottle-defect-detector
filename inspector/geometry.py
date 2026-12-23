"""4. solis: telpiskā kalibrācija, pildījuma attālums un etiķetes slīpums (FP-2, FP-5)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .detector import Detection


def scale_from_reference(width_px: float, width_mm: float) -> float:
    """Mēroga koeficients k = Lref / lref (1.1. formula)."""
    if width_px <= 0:
        raise ValueError("Etalona platumam jābūt pozitīvam")
    return width_mm / width_px


def scale_from_chessboard(
    img: np.ndarray, pattern: tuple[int, int], square_mm: float
) -> float:
    """Mēroga koeficients pēc šaha galdiņa iekšējo stūru vidējā attāluma."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, pattern)
    if not ok:
        raise ValueError("Šaha galdiņš attēlā nav atrasts")
    corners = cv2.cornerSubPix(
        gray,
        corners,
        (7, 7),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.001),
    )
    grid = corners.reshape(pattern[1], pattern[0], 2)
    return square_mm / float(
        np.linalg.norm(np.diff(grid, axis=1), axis=2).mean()
    )


def fill_distance(cap: Detection, line: Detection, mm_per_px: float) -> float:
    """Attālums no kroņkorķa augšmalas līdz pildījuma līnijai, mm (1.2. formula)."""
    y_line = (line.box[1] + line.box[3]) / 2
    return mm_per_px * (y_line - cap.box[1])


def label_tilt(img: np.ndarray, label: Detection) -> float | None:
    """Etiķetes augšmalas leņķis pret horizontāli, grādos.

    Taisnstūra augšējā daļā ar Canny atrod malas un katrā kolonnā paņem
    augšējo malas punktu. Taisni izvēlas pēc lielākā atbilstošo punktu skaita
    (RANSAC princips), lai to nesabojātu ieplēsts vai atlipis stūris.
    Atgriež None, ja malas punktu ir par maz.
    """
    x0, y0, x1, y1 = label.box
    w, h = x1 - x0, y1 - y0
    # malas pie pudeles kontūras neizmanto
    xa, xb = int(x0 + 0.10 * w), int(x1 - 0.10 * w)
    ya, yb = max(int(y0 - 0.03 * h), 0), int(y0 + 0.13 * h)
    roi = img[ya:yb, xa:xb]
    if roi.size == 0:
        return None
    # zilajā kanālā dzintara un sarkanas krāsas dzēriens ir tumšs, papīrs gaišs
    blue = cv2.GaussianBlur(roi[..., 0], (5, 5), 0)
    edge = (cv2.Canny(blue, 30, 80) > 0) & (
        cv2.Sobel(blue, cv2.CV_16S, 0, 1, ksize=3) > 0
    )
    cols = np.where(edge.any(0))[0]
    if len(cols) < 0.4 * roi.shape[1]:
        return None
    rows = edge[:, cols].argmax(0).astype(float)
    step = max(len(cols) // 24, 1)
    c, r = cols[::step].astype(float), rows[::step]
    i, j = np.triu_indices(len(c), 6)  # taisnes caur punktu pāriem
    k = (r[j] - r[i]) / (c[j] - c[i])
    b = r[i] - k * c[i]
    tol = 0.013 * w  # pielaide aptver arī malas dabisko izliekumu
    dist = np.abs(r[None] - (k[:, None] * c[None] + b[:, None]))
    votes = (dist <= tol).sum(1)
    line = np.array([k[votes.argmax()], b[votes.argmax()]])
    for _ in range(4):  # precizē ar mazāko kvadrātu metodi
        keep = np.abs(rows - np.polyval(line, cols)) <= tol
        line = np.polyfit(cols[keep], rows[keep], 1)
    return math.degrees(math.atan(line[0]))
