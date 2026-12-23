"""Izveido nelielu paraugu mapi automātiskajiem testiem un demonstrācijai."""

import argparse
import json
import shutil
from pathlib import Path

WANTED = [([], None)] * 4 + [
    (["trukstoss_kronkorkis"], None),
    (["anomals_kronkorkis"], "nepareizs"),
    (["anomals_kronkorkis"], "deformets"),
    (["trukstosa_etikete"], None),
    (["anomala_etikete"], "ieplesta"),
    (["anomala_etikete"], "saburzita"),
    (["skiba_etikete"], ""),
    (["nepietiekams_pildijums"], None),
    (["parpildijums"], None),
    (["pildijums_nav_nosakams"], "putas"),
    (["trukstosa_etikete", "nepietiekams_pildijums"], None),
]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="samples")
a = ap.parse_args()
rows = [
    r
    for s in ("test", "multi")
    for r in json.loads(
        (Path(a.data) / s / "annotations.json").read_text("utf-8")
    )
]
picked = []
for reasons, kind in WANTED:
    r = next(
        r
        for r in rows
        if r["reasons"] == reasons
        and (kind is None or r["kind"] == kind)
        and r not in picked
    )
    picked.append(r)
    for view in ("side", "top"):
        (Path(a.out) / view).mkdir(parents=True, exist_ok=True)
        shutil.copy(
            Path(a.data) / r["set"] / view / f"{r['id']}.jpg",
            Path(a.out) / view,
        )
(Path(a.out) / "annotations.json").write_text(
    json.dumps(picked, ensure_ascii=False, indent=1), "utf-8"
)
print(len(picked), "pāri")
