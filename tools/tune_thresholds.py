"""Sliekšņu noteikšana ar sliekšņu kopu (1.7. nodaļa). Gala testa kopu šeit neizmanto.

Katram slieksnim nosaka pieļaujamo intervālu: apakšējā robeža ir mazākais slieksnis, ar kuru
nepamatoti izbrāķētu paraugu īpatsvars nepārsniedz --frr, augšējā robeža ir lielākais slieksnis,
ar kuru jutība sasniedz 1.4. tabulas mērķi. Izvēlas intervāla viduspunktu. Ja intervāls ir
tukšs, izvēlas slieksni ar augstāko F1 (viduspunktu starp blakus vērtībām).

Lietošana:
    python tools/tune_thresholds.py --data data/threshold --config config.yaml --write
"""

from __future__ import annotations

import argparse
import re

import numpy as np
from common import annotations, save

from inspector import config
from inspector.crops import crop
from inspector.detector import CLASSES
from inspector.metrics import auroc
from inspector.pipeline import Inspector
from inspector.source import PairSource

TARGET = {"label": 0.90, "cap": 0.95}


def choose(good, bad, target, frr):
    """Slieksnis, apakšējā un augšējā robeža pēc datnes sākumā aprakstītās kārtības."""
    good, bad = np.sort(good), np.sort(bad)
    # virs apakšējās robežas drīkst būt tikai frr daļa labo paraugu
    low = good[min(int(np.ceil((1 - frr) * len(good))) - 1, len(good) - 1)]
    # zem augšējās robežas drīkst būt tikai 1 - target daļa defektu
    high = bad[int(np.floor((1 - target) * len(bad)))]
    if low < high:
        return float(low + high) / 2, float(low), float(high)
    values = np.unique(np.concatenate([good, bad]))
    middle = (values[:-1] + values[1:]) / 2
    tp = np.array([(bad > t).sum() for t in middle])
    fp = np.array([(good > t).sum() for t in middle])
    f1 = 2 * tp / (tp + fp + len(bad))
    return float(middle[f1 == f1.max()].mean()), float(low), float(high)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/threshold")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--frr", type=float, default=0.01)
    ap.add_argument("--out", default="results/thresholds.json")
    ap.add_argument(
        "--write",
        action="store_true",
        help="ieraksta sliekšņus konfigurācijas datnē",
    )
    a = ap.parse_args()
    cfg, ann = config.load(a.config), annotations(a.data)
    ins = Inspector(cfg)
    size, margin = cfg.anomaly["input_size"], cfg.anomaly["margin"]
    conf = {c: {"present": [], "absent": []} for c in CLASSES}
    score = {
        "label": {"good": [], "bad": [], "skewed": []},
        "cap": {"good": [], "bad": []},
    }
    rows = []
    for pair in PairSource(a.data):
        t = ann[pair.id]
        best = {}
        for view, img in (("side", pair.side), ("top", pair.top)):
            top = {}
            for d in ins.detector.all(img):
                if d.name not in top or d.confidence > top[d.name].confidence:
                    top[d.name] = d
            best[view] = top
            for c in (CLASSES if view == "side" else ("cap",)):
                v = top[c].confidence if c in top else 0.0
                conf[c]["present" if c in t[view] else "absent"].append(v)
        rec = dict(
            id=pair.id,
            reasons=t["reasons"],
            kind=t["kind"],
            severity=t["severity"],
        )
        if "label" in t["side"] and "label" in best["side"]:
            s, _ = ins.label_model.predict(
                crop(pair.side, best["side"]["label"], size, margin["label"])
            )
            rec["label"] = s
            group = (
                "bad"
                if "anomala_etikete" in t["reasons"]
                else "skewed" if "skiba_etikete" in t["reasons"] else "good"
            )
            score["label"][group].append(s)
        if "cap" in t["top"] and "cap" in best["top"]:
            s, _ = ins.cap_model.predict(
                crop(pair.top, best["top"]["cap"], size, margin["cap"])
            )
            rec["cap"] = s
            score["cap"][
                "bad" if "anomals_kronkorkis" in t["reasons"] else "good"
            ].append(s)
        rows.append(rec)

    out = {"confidence": {}, "anomaly": {}, "rows": rows}
    text = open(a.config, encoding="utf-8").read()
    for c in CLASSES:
        lo = max(conf[c]["absent"], default=0.0)
        hi = min(v for v in conf[c]["present"] if v > lo)
        t = round((lo + hi) / 2, 2) if lo < hi else 0.5
        out["confidence"][c] = dict(
            threshold=t,
            max_absent=lo,
            min_present=hi,
            n_absent=len(conf[c]["absent"]),
            n_present=len(conf[c]["present"]),
        )
        print(
            f"{c}: ticamība bez objekta līdz {lo:.3f}, ar objektu no {hi:.3f}, slieksnis {t:.2f}"
        )
        text = re.sub(
            rf"(?m)^(    {c}: )[\d.]+$", rf"\g<1>{t:.2f}", text, count=1
        )
    for part in ("label", "cap"):
        good, bad = score[part]["good"], score[part]["bad"]
        t, lo, hi = choose(good, bad, TARGET[part], a.frr)
        t = round(t, 2)
        out["anomaly"][part] = dict(
            threshold=t,
            low=lo,
            high=hi,
            auroc=auroc(good, bad),
            good=good,
            bad=bad,
            skewed=score[part].get("skewed", []),
            recall=float(np.mean(np.array(bad) > t)),
            frr=float(np.mean(np.array(good) > t)),
        )
        o = out["anomaly"][part]
        print(
            f"{part}: labi {np.min(good):.2f}..{np.max(good):.2f}, defekti {np.min(bad):.2f}..{np.max(bad):.2f}, "
            f"AUROC {o['auroc']:.4f}, slieksnis {t}, jutība {o['recall']:.3f}, FRR {o['frr']:.3f}"
        )
        head, tail = text.split("  threshold:", 1)
        text = (
            head
            + "  threshold:"
            + re.sub(
                rf"(?m)^(    {part}: )[\d.]+$", rf"\g<1>{t:.2f}", tail, count=1
            )
        )
    save(a.out, out)
    if a.write:
        open(a.config, "w", encoding="utf-8").write(text)
        print("sliekšņi ierakstīti", a.config)


if __name__ == "__main__":
    main()
