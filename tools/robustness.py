"""Uzticamība mainīgos attēlu iegūšanas apstākļos (NFP-4).

Testa kopas daļai mākslīgi maina apgaismojumu, kameras leņķi un attēla kvalitāti un atkārto
novērtējumu ar tiem pašiem modeļiem un sliekšņiem.

Lietošana:
    python tools/robustness.py --data data/test --good 60 --per 10
"""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np
from common import annotations, save
from evaluate import judge, summarize

from inspector import config
from inspector.pipeline import Inspector
from inspector.source import BottlePair, load_pair


def gain(k):
    lut = np.clip(np.arange(256) * k, 0, 255).astype(np.uint8)
    return lambda im, rng: cv2.LUT(im, lut)


def color(k):  # k > 1 siltāka gaisma
    lut = np.stack(
        [np.clip(np.arange(256) * v, 0, 255) for v in (1 / k, 1, k)], 1
    )[:, None].astype(np.uint8)
    return lambda im, rng: cv2.LUT(im, lut)


def side_light(k):  # viena puse gaišāka, otra tumšāka
    def f(im, rng):
        g = np.linspace(1 - k, 1 + k, im.shape[1], dtype=np.float32) * 128
        return cv2.multiply(
            im,
            cv2.merge(
                [
                    np.repeat(
                        np.clip(g, 0, 255).astype(np.uint8)[None],
                        im.shape[0],
                        0,
                    )
                ]
                * 3
            ),
            scale=1 / 128,
        )

    return f


def rotate(deg):
    def f(im, rng):
        h, w = im.shape[:2]
        return cv2.warpAffine(
            im,
            cv2.getRotationMatrix2D(
                (w / 2, h / 2), deg * rng.choice([-1, 1]), 1
            ),
            (w, h),
            borderMode=cv2.BORDER_REPLICATE,
        )

    return f


def pitch(deg):
    """Kamera pacelta un noliekta par deg grādiem ap attēla centru."""

    def f(im, rng):
        h, w = im.shape[:2]
        focus, a = 1.8 * h, math.radians(deg)
        center = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
        # plaknes punkts (x, y) kameras koordinātās: (x, y cos a, y sin a + f)
        view = np.array(
            [
                [focus, 0, 0],
                [0, focus * math.cos(a), 0],
                [0, math.sin(a), focus],
            ]
        )
        H = np.linalg.inv(center) @ view @ center
        return cv2.warpPerspective(
            im, H, (w, h), borderMode=cv2.BORDER_REPLICATE
        )

    return f


def distance(k):
    def f(im, rng):
        h, w = im.shape[:2]
        return cv2.warpAffine(
            im,
            cv2.getRotationMatrix2D((w / 2, h / 2), 0, k),
            (w, h),
            flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return f


def blur(s):
    return lambda im, rng: cv2.GaussianBlur(im, (0, 0), s)


def motion(n):  # kustības izplūdums konveijera virzienā
    k = np.full((1, n), 1 / n, np.float32)
    return lambda im, rng: cv2.filter2D(im, -1, k)


def noise(s):
    def f(im, rng):
        n = rng.normal(0, s, (im.shape[0] // 2, im.shape[1] // 2, 3)).astype(
            np.float32
        )
        n = np.concatenate(
            [
                np.concatenate([n, n[:, ::-1]], 1),
                np.concatenate([n[::-1], n[::-1, ::-1]], 1),
            ],
            0,
        )
        return cv2.add(im[: n.shape[0], : n.shape[1]], n, dtype=cv2.CV_8U)

    return f


def jpeg(q):
    return lambda im, rng: cv2.imdecode(
        cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1],
        cv2.IMREAD_COLOR,
    )


# grupa, nosaukums, funkcija, līmenis (0 = etalons, 1 = mērens, 2 = stiprs traucējums)
CONDITIONS = [
    ("Etalons", "bez izmaiņām", lambda im, rng: im, 0),
    ("Apgaismojums", "spilgtums −20 %", gain(0.8), 1),
    ("Apgaismojums", "spilgtums +20 %", gain(1.2), 1),
    ("Apgaismojums", "spilgtums −40 %", gain(0.6), 2),
    ("Apgaismojums", "spilgtums +40 %", gain(1.4), 2),
    ("Apgaismojums", "siltāka gaisma (±8 %)", color(1.08), 1),
    ("Apgaismojums", "nevienmērīgs no sāniem (±20 %)", side_light(0.2), 1),
    ("Kameras novietojums", "pagriezta par 1°", rotate(1), 1),
    ("Kameras novietojums", "pagriezta par 3°", rotate(3), 2),
    ("Kameras novietojums", "noliekta par 3°", pitch(3), 1),
    ("Kameras novietojums", "noliekta par 8°", pitch(8), 2),
    ("Kameras novietojums", "attālums +3 %", distance(1 / 1.03), 1),
    ("Kameras novietojums", "attālums +10 %", distance(1 / 1.10), 2),
    ("Attēla kvalitāte", "izplūdums σ = 2 px", blur(2), 1),
    ("Attēla kvalitāte", "izplūdums σ = 5 px", blur(5), 2),
    ("Attēla kvalitāte", "kustības izplūdums 9 px", motion(9), 1),
    ("Attēla kvalitāte", "kustības izplūdums 25 px", motion(25), 2),
    ("Attēla kvalitāte", "troksnis σ = 8", noise(8), 1),
    ("Attēla kvalitāte", "troksnis σ = 20", noise(20), 2),
    ("Attēla kvalitāte", "JPEG kvalitāte 50", jpeg(50), 1),
    ("Attēla kvalitāte", "JPEG kvalitāte 15", jpeg(15), 2),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/test")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--good", type=int, default=60)
    ap.add_argument(
        "--per",
        type=int,
        default=10,
        help="pudeļu skaits katram defekta veidam",
    )
    ap.add_argument("--out", default="results/robustness.json")
    a = ap.parse_args()
    ins, ann = Inspector(config.load(a.config)), annotations(a.data)
    chosen, count = [], {}
    for i, t in ann.items():
        key = t["reasons"][0] if t["reasons"] else ""
        if count.get(key, 0) < (a.per if key else a.good):
            count[key] = count.get(key, 0) + 1
            chosen.append(i)
    rows = [[] for _ in CONDITIONS]
    for n, i in enumerate(chosen):
        pair = load_pair(f"{a.data}/side/{i}.jpg", f"{a.data}/top/{i}.jpg", i)
        for c, (_, _, fn, _) in enumerate(CONDITIONS):
            rng = np.random.default_rng(1000 * c + n)
            r = ins.inspect(
                BottlePair(
                    i,
                    np.ascontiguousarray(fn(pair.side, rng)),
                    np.ascontiguousarray(fn(pair.top, rng)),
                )
            )
            rows[c].append(judge(r, ann[i]))
    out = dict(n=len(chosen), counts=count, conditions=[])
    for (group, name, _, level), part in zip(CONDITIONS, rows):
        s = summarize(part)
        b = s["bottle"]
        out["conditions"].append(dict(group=group, name=name, level=level, **s))
        print(
            f"{group:20s} {name:32s} P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f} FRR {b['frr']:.3f}  "
            f"MAE {s.get('fill_err', {}).get('mae', float('nan')):.2f} mm"
        )
    save(a.out, out)


if __name__ == "__main__":
    main()
