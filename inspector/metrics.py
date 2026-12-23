"""Novērtēšanas rādītāji pēc 1.5. nodaļas formulām."""

from __future__ import annotations

import numpy as np


def binary(truth: list[bool], pred: list[bool]) -> dict:
    """TP, FP, FN, TN, precizitāte, jutība, F1 un FRR (1.3. līdz 1.6. formula). Pozitīvs = brāķis."""
    t, p = np.asarray(truth, bool), np.asarray(pred, bool)
    tp, fp, fn, tn = (
        int((t & p).sum()),
        int((~t & p).sum()),
        int((t & ~p).sum()),
        int((~t & ~p).sum()),
    )
    div = lambda a, b: a / b if b else float("nan")
    P, R = div(tp, tp + fp), div(tp, tp + fn)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=P,
        recall=R,
        f1=div(2 * tp, 2 * tp + fp + fn),
        frr=div(fp, fp + tn),
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % ticamības intervāls īpatsvaram (Vilsona metode)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def iou(a, b) -> float:
    """Pārklājuma attiecība (1.7. formula)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def average_precision(preds: list[tuple], truths: dict, thr: float) -> float:
    """AP vienai klasei. preds: (attēls, ticamība, taisnstūris); truths: attēls -> taisnstūris (viens attēlā)."""
    if not truths:
        return float("nan")
    preds = sorted(preds, key=lambda x: -x[1])
    used, tp = set(), np.zeros(len(preds))
    for i, (img, _, box) in enumerate(preds):
        if img in truths and img not in used and iou(box, truths[img]) >= thr:
            tp[i] = 1
            used.add(img)
    if not len(preds):
        return 0.0
    ctp = np.cumsum(tp)
    rec, prec = ctp / len(truths), ctp / (np.arange(len(preds)) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    grid = np.linspace(0, 1, 101)  # 101 punkta interpolācija kā COCO
    idx = np.searchsorted(rec, grid, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def mean_ap(preds: dict, truths: dict) -> dict:
    """mAP@0,50 un mAP@0,50-0,95 (1.8. formula). Abas vārdnīcas: klase -> dati."""
    per = {}
    for name in truths:
        aps = [
            average_precision(preds.get(name, []), truths[name], t)
            for t in np.arange(0.5, 1.0, 0.05)
        ]
        per[name] = dict(ap50=aps[0], ap50_95=float(np.mean(aps)))
    return dict(
        per_class=per,
        map50=float(np.mean([v["ap50"] for v in per.values()])),
        map50_95=float(np.mean([v["ap50_95"] for v in per.values()])),
    )


def auroc(good: list[float], bad: list[float]) -> float:
    """Varbūtība, ka defektam vērtējums ir augstāks nekā labam paraugam."""
    g, b = np.asarray(good), np.asarray(bad)
    return float(
        ((b[:, None] > g[None]).sum() + 0.5 * (b[:, None] == g[None]).sum())
        / (len(g) * len(b))
    )
