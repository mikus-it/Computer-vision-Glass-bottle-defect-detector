"""1. solis: attēlu pāru ielāde un līnijas plūsmas simulācija (FP-1)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class BottlePair:
    """Vienas pudeles sānskata un augšskata attēls."""

    id: str
    side: np.ndarray
    top: np.ndarray
    load_ms: float = 0.0
    due: float = 0.0  # laiks, kad pudele sasniedz pārbaudes zonu, s


def read_image(path: str | Path) -> np.ndarray:
    # np.fromfile + imdecode, lai Windows vidē strādātu arī ceļi ar latviešu burtiem
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"Attēlu nevar nolasīt: {path}")
    return img


def load_pair(
    side: str | Path, top: str | Path, pair_id: str | None = None
) -> BottlePair:
    t = time.perf_counter()
    pair = BottlePair(
        pair_id or Path(side).stem, read_image(side), read_image(top)
    )
    pair.load_ms = (time.perf_counter() - t) * 1000
    return pair


class PairSource:
    """Attēlu pāri no mapes ar apakšmapēm side un top; pāri saista vienāds datnes nosaukums."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        tops = {
            p.stem: p
            for p in (self.folder / "top").iterdir()
            if p.suffix.lower() in EXTENSIONS
        }
        sides = sorted(
            p
            for p in (self.folder / "side").iterdir()
            if p.suffix.lower() in EXTENSIONS
        )
        self.files = [
            (p.stem, p, tops[p.stem]) for p in sides if p.stem in tops
        ]
        self.unpaired = [p.stem for p in sides if p.stem not in tops]

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[BottlePair]:
        for pair_id, side, top in self.files:
            yield load_pair(side, top, pair_id)

    def feed(
        self, rate: float, limit: int | None = None
    ) -> Iterator[BottlePair]:
        """Padod pārus ar noteiktu intensitāti (pudeles sekundē). Ja apstrāde kavējas, nākamo pāri dod uzreiz."""
        start = time.perf_counter()
        for i in range(limit or len(self.files)):
            due = start + i / rate
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            pair_id, side, top = self.files[i % len(self.files)]
            pair = load_pair(side, top, pair_id)
            pair.due = due
            yield pair
