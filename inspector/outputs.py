"""Rezultātu izvade: žurnāls (FP-9), izbrāķēšanas signāls (FP-7) un vizualizācija (FP-8)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .decision import REJECT, Result

FIELDS = (
    "laiks",
    "pudele",
    "statuss",
    "iemesli",
    "pildijums_mm",
    "slipums_grad",
    "etiketes_vertejums",
    "korka_vertejums",
    "t_ieg_ms",
    "t_prieks_ms",
    "t_prog_ms",
    "t_pec_ms",
    "t_kop_ms",
)


def row(r: Result) -> dict:
    num = lambda v, n: None if v is None else round(v, n)
    return dict(
        zip(
            FIELDS,
            (
                datetime.now().astimezone().isoformat(timespec="milliseconds"),
                r.id,
                r.status,
                "; ".join(x.value for x in r.reasons),
                num(r.fill_mm, 2),
                num(r.tilt_deg, 2),
                num(r.label_score, 3),
                num(r.cap_score, 3),
                *(
                    num(r.times.get(k, 0.0), 2)
                    for k in ("ieg", "prieks", "prog", "pec")
                ),
                num(r.total_ms, 2),
            ),
        )
    )


class Journal:
    """Raksta vienu ierakstu katrai pudelei CSV vai JSON Lines datnē."""

    def __init__(self, folder: str | Path, fmt: str = "csv"):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.fmt = fmt
        self.path = Path(folder) / (
            "zurnals.csv" if fmt == "csv" else "zurnals.jsonl"
        )
        self.file = self.path.open(
            "w", encoding="utf-8-sig" if fmt == "csv" else "utf-8", newline=""
        )
        self.writer = (
            csv.DictWriter(self.file, FIELDS, delimiter=";")
            if fmt == "csv"
            else None
        )
        if self.writer:
            self.writer.writeheader()

    def write(self, r: Result) -> None:
        if self.writer:
            self.writer.writerow(
                {k: "" if v is None else v for k, v in row(r).items()}
            )
        else:
            self.file.write(json.dumps(row(r), ensure_ascii=False) + "\n")

    def close(self) -> None:
        self.file.close()


@dataclass(frozen=True)
class RejectSignal:
    time: str
    bottle: str
    reasons: tuple[str, ...]


class RejectSimulator:
    """Simulē PLK izgrūdēja izeju: reālu iekārtu nevada, tikai reģistrē notikumu."""

    def __init__(self, folder: str | Path):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.path = Path(folder) / "izbrakesanas_signali.jsonl"
        self.path.write_text("", "utf-8")
        self.events: list[RejectSignal] = []

    def trigger(self, r: Result) -> RejectSignal | None:
        if r.status != REJECT:
            return None
        e = RejectSignal(
            datetime.now().astimezone().isoformat(timespec="milliseconds"),
            r.id,
            tuple(x.value for x in r.reasons),
        )
        self.events.append(e)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "laiks": e.time,
                        "pudele": e.bottle,
                        "izeja": 1,
                        "iemesli": e.reasons,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return e


NAMES = {
    "cap": "kroņkorķis",
    "fill_line": "pildījuma līnija",
    "label": "etiķete",
}
COLORS = {
    "cap": (42, 120, 214),
    "fill_line": (235, 104, 52),
    "label": (0, 131, 0),
}


def _font(size: int):
    for name in ("DejaVuSans.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _draw(img: np.ndarray, dets: dict, height: int, scale: float):
    s = height / img.shape[0]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    d, size = ImageDraw.Draw(im), round(18 * scale)
    font, pad = _font(size), round(4 * scale)
    for det in dets.values():
        x0, y0, x1, y1 = (v * s for v in det.box)
        color = COLORS[det.name]
        d.rectangle((x0, y0, x1, y1), outline=color, width=3)
        text = _comma(f"{NAMES[det.name]} {det.confidence:.2f}")
        w, h = d.textlength(text, font=font) + 2 * pad, size + 2 * pad
        # pildījuma līnijai uzraksts zem taisnstūra, lai neaizsegtu kroņkorķi
        y = y1 if det.name == "fill_line" else max(y0 - h, 0)
        x = min(max(x0, 0), im.width - w)
        d.rectangle((x, y, x + w, y + h), fill=color)
        d.text((x + pad, y + pad / 2), text, fill="white", font=font)
    return im


def _comma(text: str) -> str:
    return text.replace(".", ",").replace("-", "−")


def visualize(
    side: np.ndarray,
    top: np.ndarray,
    r: Result,
    limits: dict | None = None,
    height: int = 820,
    scale: float = 1.0,
) -> np.ndarray:
    """Abi skatpunkti ar taisnstūriem, statuss, iemesli un mērījumi."""
    a = _draw(side, r.side, height, scale)
    b = _draw(top, r.top, height, scale)
    big, normal = _font(round(24 * scale)), _font(round(18 * scale))
    row_big, row, pad = (round(v * scale) for v in (34, 27, 12))
    bad = r.status == REJECT
    head = [f"{r.id}: {r.status}"] + [x.value for x in r.reasons]
    bar = row_big * len(head) + pad
    width = a.width + b.width + 6
    out = Image.new("RGB", (width, height + bar + 3 * row + pad), "white")
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 6, 0))
    d = ImageDraw.Draw(out)
    color = (166, 27, 27) if bad else (12, 122, 62)
    d.rectangle((0, height, width, height + bar), fill=color)
    for i, text in enumerate(head):
        y = height + pad / 2 + i * row_big
        d.text((pad, y), text, fill="white", font=big)

    def num(v, digits, unit=""):
        return "nav" if v is None else _comma(f"{v:.{digits}f}") + unit

    allowed = ""
    if limits:
        allowed = f" ({limits['min_mm']:g} līdz {limits['max_mm']:g} mm)"
    left = (
        f"Δh = {num(r.fill_mm, 1, ' mm')}{allowed}",
        f"etiķetes slīpums: {num(r.tilt_deg, 1, '°')}",
        f"laiks: {num(r.total_ms, 0, ' ms')}",
    )
    right = (
        "anomālijas vērtējums:",
        f"etiķetei {num(r.label_score, 1)}",
        f"kroņkorķim {num(r.cap_score, 1)}",
    )
    for i, (t1, t2) in enumerate(zip(left, right)):
        y = height + bar + pad / 2 + i * row
        d.text((pad, y), t1, fill=(31, 45, 61), font=normal)
        d.text((a.width + 6 + pad, y), t2, fill=(31, 45, 61), font=normal)
    return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)
