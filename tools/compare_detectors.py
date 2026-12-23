"""Objektu noteikšanas modeļu salīdzinājums (2.3. nodaļa).

Visiem modeļiem izmanto vienu un to pašu izejas nolasīšanas kodu. Nosaka mAP
validācijas un testa kopā un viena attēla izpildes laiku.

Lietošana:
    python tools/compare_detectors.py yolo26n=models/detector.onnx \\
        yolo11n=runs/onnx11/yolo11n.onnx
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from common import annotations, save

from inspector.detector import CLASSES, Detector
from inspector.metrics import mean_ap
from inspector.source import PairSource


def quality(det: Detector, folder: Path) -> dict:
    ann = annotations(folder)
    preds, truths = {c: [] for c in CLASSES}, {c: {} for c in CLASSES}
    for pair in PairSource(folder):
        for view, img in (("side", pair.side), ("top", pair.top)):
            key = f"{pair.id}_{view}"
            for d in det.all(img):
                preds[d.name].append((key, d.confidence, d.box))
            for c, box in ann[pair.id][view].items():
                truths[c][key] = box
    return mean_ap(preds, truths)


def speed(models: dict[str, Detector], folder: Path, n: int) -> dict:
    """Modeļus pārbauda pamīšus, lai datora noslodze tos ietekmētu vienādi."""
    ms = {k: [] for k in models}
    for i, pair in zip(range(n + 5), PairSource(folder)):
        for img in (pair.side, pair.top):
            for name, det in models.items():
                t = time.perf_counter()
                det.raw(img)
                if i >= 5:  # pirmās piecas pudeles ir iesildīšana
                    ms[name].append((time.perf_counter() - t) * 1000)
    return {
        k: dict(mean=np.mean(v), median=np.median(v), p95=np.percentile(v, 95))
        for k, v in ms.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", help="nosaukums=datne.onnx")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="results/detector_compare.json")
    a = ap.parse_args()
    floor = {c: 0.0 for c in CLASSES}
    models = {}
    for item in a.models:
        name, path = item.split("=", 1)
        models[name] = Detector(path, floor, threads=a.threads)
    ms = speed(models, Path(a.data) / "test", a.n)
    out = {}
    for name, det in models.items():
        out[name] = dict(ms=ms[name]["mean"], speed=ms[name])
        for part in ("val", "test"):
            q = out[name][part] = quality(det, Path(a.data) / part)
            print(
                f"{name:10s} {part:5s} mAP@0,50 {q['map50']:.4f}",
                f"mAP@0,50-0,95 {q['map50_95']:.4f}",
                {k: round(v["ap50_95"], 3) for k, v in q["per_class"].items()},
            )
        print(f"{name:10s} {out[name]['ms']:.1f} ms vienam attēlam")
    save(a.out, out)


if __name__ == "__main__":
    main()
