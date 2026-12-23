"""Komandrindas saskarne.

python -m inspector run data/test --rate 3.89
python -m inspector single sanskats.jpg augsskats.jpg
python -m inspector calibrate attels.jpg --chessboard 9x6 --square 5
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from . import config, geometry
from .decision import REJECT
from .outputs import Journal, RejectSimulator, visualize
from .pipeline import Inspector
from .source import PairSource, load_pair, read_image


def save_image(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(
        str(path)
    )


def run(a, cfg) -> int:
    source = PairSource(a.folder)
    if not len(source):
        print(
            "Mapē nav attēlu pāru (vajadzīgas apakšmapes side un top)",
            file=sys.stderr,
        )
        return 2
    for name in source.unpaired:
        print(
            f"Brīdinājums: pudelei {name} nav augšskata attēla, tā izlaista",
            file=sys.stderr,
        )
    inspector = Inspector(cfg)
    out = Path(a.output or cfg.output["dir"])
    journal, rejects = Journal(out, cfg.output["log"]), RejectSimulator(out)

    def after(r):
        journal.write(r)
        rejects.trigger(r)

    rate = a.rate if a.rate is not None else cfg.stream["bottles_per_second"]
    pairs = source.feed(rate, a.limit) if rate > 0 else iter(source)
    count, reasons, times, start = Counter(), Counter(), [], time.perf_counter()
    for pair in pairs:
        r = inspector.inspect(pair, after)
        count[r.status] += 1
        reasons.update(x.value for x in r.reasons)
        times.append(r.total_ms)
        keep = cfg.output["save_images"]
        if keep == "all" or (keep == "rejected" and r.status == REJECT):
            save_image(
                out / "atteli" / f"{r.id}.jpg",
                visualize(pair.side, pair.top, r, cfg.fill),
            )
        if not a.quiet:
            print(
                f"{r.id}  {r.status:7s} {r.total_ms:6.1f} ms  {'; '.join(x.value for x in r.reasons)}"
            )
        if a.limit and len(times) >= a.limit:
            break
    journal.close()
    n = len(times)
    print(
        f"\nPārbaudītas {n} pudeles {time.perf_counter() - start:.1f} s, derīgas {count['DERĪGA']}, brāķis {count[REJECT]}"
    )
    for name, k in reasons.most_common():
        print(f"  {name}: {k}")
    print(
        f"Vidējais apstrādes laiks {sum(times) / n:.1f} ms, žurnāls: {journal.path}"
    )
    return 0


def single(a, cfg) -> int:
    pair = load_pair(a.side, a.top)
    r = Inspector(cfg).inspect(pair)
    out = Path(a.output or cfg.output["dir"]) / f"{r.id}_rezultats.jpg"
    save_image(out, visualize(pair.side, pair.top, r, cfg.fill))
    print(
        f"{r.id}: {r.status}"
        + (f" ({'; '.join(x.value for x in r.reasons)})" if r.reasons else "")
    )
    print(f"attēls ar rezultātu: {out}")
    return 1 if r.status == REJECT else 0


def calibrate(a, cfg) -> int:
    if a.chessboard:
        cols, rows = (int(v) for v in a.chessboard.lower().split("x"))
        k = sum(
            geometry.scale_from_chessboard(
                read_image(p), (cols, rows), a.square
            )
            for p in a.images
        ) / len(a.images)
    else:  # pēc kroņkorķa platuma sānskatā
        det = Inspector(cfg).detector
        found = [det.detect(read_image(p)).get("cap") for p in a.images]
        widths = sorted(d.width for d in found if d)
        if not widths:
            print("Kroņkorķis nevienā attēlā nav atrasts", file=sys.stderr)
            return 2
        k = geometry.scale_from_reference(
            widths[len(widths) // 2], cfg.calibration["reference_mm"]
        )
    print(f"mm_per_px: {k:.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="inspector",
        description="Stikla pudeļu iepakojuma defektu noteikšana",
    )
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="pārbauda mapi ar attēlu pāriem")
    p.add_argument("folder")
    p.add_argument(
        "--rate", type=float, help="pudeles sekundē; 0 nozīmē bez gaidīšanas"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--output")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=run)
    p = sub.add_parser("single", help="pārbauda vienu pudeli")
    p.add_argument("side")
    p.add_argument("top")
    p.add_argument("--output")
    p.set_defaults(fn=single)
    p = sub.add_parser("calibrate", help="aprēķina mēroga koeficientu k")
    p.add_argument("images", nargs="+")
    p.add_argument("--chessboard", help="iekšējo stūru skaits, piemēram, 9x6")
    p.add_argument(
        "--square", type=float, default=5.0, help="šaha lauciņa mala, mm"
    )
    p.set_defaults(fn=calibrate)
    a = ap.parse_args(argv)
    return a.fn(a, config.load(a.config))
