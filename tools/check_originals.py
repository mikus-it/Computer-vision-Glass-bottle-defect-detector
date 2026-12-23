"""Pārbaude ar astoņiem oriģinālajiem fotoattēliem, kas nav pārveidoti.

Septiņi pāri: derīga pudele un pudeles ar vienu īstu defektu. Fotoattēlus tikai palielina vai
samazina līdz kameras izmēram.
"""

import argparse
from pathlib import Path

import cv2
from common import save

from inspector import config
from inspector.pipeline import Inspector
from inspector.source import BottlePair

PAIRS = [
    ("derīga pudele", "side_good", "top_good", []),
    ("trūkstoša etiķete", "side_nolabel", "top_good", ["trūkstoša etiķete"]),
    (
        "nepietiekams pildījums",
        "side_low",
        "top_good",
        ["nepietiekams pildījums"],
    ),
    ("šķība etiķete", "side_skew", "top_good", ["šķība etiķete"]),
    (
        "trūkstošs kroņkorķis (augšskatā)",
        "side_good",
        "top_nocap",
        ["trūkstošs kroņkorķis"],
    ),
    ("nepareizs kroņkorķis", "side_good", "top_wrong", ["anomāls kroņkorķis"]),
    (
        "deformēts kroņkorķis",
        "side_good",
        "top_deformed",
        ["anomāls kroņkorķis"],
    ),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photos", default="photos")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/originals.json")
    a = ap.parse_args()
    ins, rows = Inspector(config.load(a.config)), []
    read = lambda n: cv2.resize(
        cv2.imread(str(Path(a.photos) / f"{n}.png")),
        (1536, 2048),
        interpolation=cv2.INTER_CUBIC,
    )
    for name, side, top, expected in PAIRS:
        r = ins.inspect(BottlePair(name, read(side), read(top)))
        rows.append(
            dict(
                name=name,
                expected=expected,
                found=[x.value for x in r.reasons],
                status=r.status,
                fill=r.fill_mm,
                tilt=r.tilt_deg,
                label=r.label_score,
                cap=r.cap_score,
            )
        )
        print(
            name,
            "->",
            r.status,
            rows[-1]["found"],
            {
                k: None if rows[-1][k] is None else round(rows[-1][k], 2)
                for k in ("fill", "tilt", "label", "cap")
            },
        )
    save(a.out, rows)
