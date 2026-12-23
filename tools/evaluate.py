"""Prototipa kvalitātes novērtēšana ar testa kopu pēc 1.4. tabulas rādītājiem.

Lietošana:
    python tools/evaluate.py --data data/test --out results/test.json
"""

from __future__ import annotations

import argparse

import numpy as np
from common import CODES, ORDER, annotations, primary, save

from inspector import config
from inspector.decision import Reason
from inspector.detector import CLASSES
from inspector.metrics import binary, mean_ap, wilson
from inspector.pipeline import Inspector
from inspector.source import PairSource

# Šķības etiķetes izgriezums tiešām atšķiras no normāla, tādēļ papildu iemeslu
# "anomāla etiķete" šādai pudelei neuzskata par kļūdu.
ALSO_RIGHT = {Reason.SKEWED_LABEL.value: {Reason.ABNORMAL_LABEL.value}}


def wrong_extra(row: dict) -> set[str]:
    """Iemesli, kas norādīti nepamatoti."""
    allowed = set(row["truth"]).union(
        *(ALSO_RIGHT.get(t, set()) for t in row["truth"])
    )
    return set(row["found"]) - allowed


def summarize(rows: list[dict]) -> dict:
    """Rādītāji no pudeļu rezultātu saraksta (katrā: truth, found, kļūdas mērījumiem)."""
    truth, pred = [bool(r["truth"]) for r in rows], [
        bool(r["found"]) for r in rows
    ]
    out = {"n": len(rows), "bottle": binary(truth, pred)}
    b = out["bottle"]
    b["recall_ci"], b["frr_ci"] = wilson(b["tp"], b["tp"] + b["fn"]), wilson(
        b["fp"], b["fp"] + b["tn"]
    )
    b["precision_ci"] = wilson(b["tp"], b["tp"] + b["fp"])
    out["reasons"], out["types"] = {}, {}
    for r in ORDER:
        v = r.value
        used = [
            x
            for x in rows
            if v in x["truth"] or v not in x["found"] or v in wrong_extra(x)
        ]
        out["reasons"][v] = binary(
            [v in x["truth"] for x in used], [v in x["found"] for x in used]
        )
        part = [x for x in rows if v in x["truth"]]
        out["types"][v] = dict(
            n=len(part),
            rejected=sum(bool(x["found"]) for x in part),
            right=sum(v in x["found"] for x in part),
            extra=sum(bool(wrong_extra(x)) for x in part),
            also=sum(
                bool(set(x["found"]) - set(x["truth"]) - wrong_extra(x))
                for x in part
            ),
        )
    kinds = {}
    for x in rows:
        if x["kind"]:
            k = kinds.setdefault(x["kind"], dict(n=0, rejected=0, right=0))
            k["n"] += 1
            k["rejected"] += bool(x["found"])
            k["right"] += set(x["truth"]) <= set(x["found"])
    out["kinds"] = kinds
    for key in ("fill_err", "tilt_err"):
        e = np.array([x[key] for x in rows if x[key] is not None])
        if len(e):
            out[key] = dict(
                n=len(e),
                mae=np.abs(e).mean(),
                bias=e.mean(),
                p95=np.percentile(np.abs(e), 95),
                max=np.abs(e).max(),
            )
    names = ["derīga"] + [r.value for r in ORDER]
    m = np.zeros((len(names), len(names)), int)
    for x in rows:
        p = primary(
            [r for r in ORDER if r.value in x["truth"]],
            [r for r in ORDER if r.value in x["found"]],
        )
        m[
            names.index(x["truth"][0]) if x["truth"] else 0,
            names.index(p.value) if p else 0,
        ] += 1
    out["confusion"] = dict(names=names, matrix=m.tolist())
    return out


def judge(r, t: dict) -> dict:
    """Vienas pudeles rezultāts salīdzinājumā ar patieso anotāciju t."""
    err = lambda a, b: None if a is None or b is None else a - b
    return dict(
        id=r.id,
        truth=[CODES[c].value for c in t["reasons"]],
        found=[x.value for x in r.reasons],
        kind=t["kind"],
        severity=t["severity"],
        fill_true=t["fill_mm"],
        fill=r.fill_mm,
        tilt_true=t["tilt_deg"],
        tilt=r.tilt_deg,
        label=r.label_score,
        cap=r.cap_score,
        fill_err=err(r.fill_mm, t["fill_mm"]),
        tilt_err=err(r.tilt_deg, t["tilt_deg"]),
        ms=r.total_ms,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/test")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/test.json")
    ap.add_argument("--no-map", action="store_true")
    a = ap.parse_args()
    ins, ann = Inspector(config.load(a.config)), annotations(a.data)
    rows, preds, truths = [], {c: [] for c in CLASSES}, {c: {} for c in CLASSES}
    for pair in PairSource(a.data):
        t = ann[pair.id]
        rows.append(judge(ins.inspect(pair), t))
        if a.no_map:
            continue
        for view, img in (("side", pair.side), ("top", pair.top)):
            key = f"{pair.id}_{view}"
            for d in ins.detector.all(img):
                preds[d.name].append((key, d.confidence, d.box))
            for c, box in t[view].items():
                truths[c][key] = box
    out = summarize(rows)
    if not a.no_map:
        out["detection"] = mean_ap(preds, truths)
    out["rows"] = rows
    save(a.out, out)
    b = out["bottle"]
    print(
        f"pudeles {out['n']}: TP {b['tp']} FP {b['fp']} FN {b['fn']} TN {b['tn']}  P {b['precision']:.3f} "
        f"R {b['recall']:.3f} F1 {b['f1']:.3f} FRR {b['frr']:.3f}"
    )
    for name, r in out["reasons"].items():
        t = out["types"][name]
        print(
            f"  {name:34s} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f}  izbrāķētas {t['rejected']}/{t['n']}, "
            f"ar papildu iemeslu {t['extra']}"
        )
    print(
        "pēc veida",
        {
            k: f"{v['rejected']}/{v['n']} ({v['right']})"
            for k, v in out["kinds"].items()
        },
    )
    print("pildījums", {k: round(v, 3) for k, v in out["fill_err"].items()})
    print("slīpums", {k: round(v, 3) for k, v in out["tilt_err"].items()})
    if not a.no_map:
        d = out["detection"]
        print(
            f"mAP@0,50 {d['map50']:.4f}  mAP@0,50-0,95 {d['map50_95']:.4f}",
            {
                k: {m: round(x, 3) for m, x in v.items()}
                for k, v in d["per_class"].items()
            },
        )
    for x in rows:
        if bool(x["truth"]) != bool(x["found"]) or not set(x["truth"]) <= set(
            x["found"]
        ):
            num = {
                k: None if x[k] is None else round(x[k], 2)
                for k in (
                    "fill_true",
                    "fill",
                    "tilt_true",
                    "tilt",
                    "label",
                    "cap",
                    "severity",
                )
            }
            print(
                "  kļūda", x["id"], x["truth"], "->", x["found"], x["kind"], num
            )


if __name__ == "__main__":
    main()
