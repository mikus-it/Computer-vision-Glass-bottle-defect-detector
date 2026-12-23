"""Pudeles pārbaudes ķēde: septiņi soļi no attēlu pāra līdz lēmumam."""

from __future__ import annotations

import time

from . import decision, geometry
from .anomaly import AnomalyModel
from .config import Settings
from .crops import crop
from .decision import Reason, Result
from .detector import Detector
from .source import BottlePair


class Inspector:
    def __init__(self, cfg: Settings):
        m = cfg.models
        opt = dict(
            provider=m.get("provider", "cpu"), threads=m.get("threads", 0)
        )
        self.cfg = cfg
        self.detector = Detector(
            cfg.path("detector"),
            cfg.detector["confidence"],
            **opt,
        )
        self.label_model = AnomalyModel(
            cfg.path("anomaly_label"), cfg.anomaly["threshold"]["label"], **opt
        )
        self.cap_model = AnomalyModel(
            cfg.path("anomaly_cap"), cfg.anomaly["threshold"]["cap"], **opt
        )

    def inspect(self, pair: BottlePair, after=None) -> Result:
        """Pārbauda vienu pudeli.

        after(result) ir žurnalēšanas funkcija, kuras laiku ieskaita Tpēc.
        """
        cfg = self.cfg
        t = {"ieg": pair.load_ms, "prieks": 0.0, "prog": 0.0, "pec": 0.0}
        r = Result(pair.id, times=t)

        # 2. solis: viens modelis apstrādā abus attēlus
        r.side = self.detector.detect(pair.side)
        t["prieks"] += self.detector.pre_ms
        t["prog"] += self.detector.run_ms
        r.top = self.detector.detect(pair.top)
        t["prieks"] += self.detector.pre_ms
        t["prog"] += self.detector.run_ms
        # augšskatā vajadzīgs tikai kroņkorķis
        r.top = {k: v for k, v in r.top.items() if k == "cap"}

        # 3. un 4. solis: esamība, pildījuma līmenis, etiķetes slīpums
        s = time.perf_counter()
        r.reasons += decision.presence(r.side, r.top)
        if "cap" in r.side and "fill_line" in r.side:
            r.fill_mm = geometry.fill_distance(
                r.side["cap"], r.side["fill_line"], cfg.calibration["mm_per_px"]
            )
        if "label" in r.side:
            r.tilt_deg = geometry.label_tilt(pair.side, r.side["label"])
        r.reasons += decision.check_fill(r.fill_mm, cfg.fill)
        r.reasons += decision.check_tilt(r.tilt_deg, cfg.label["max_tilt_deg"])
        t["pec"] += (time.perf_counter() - s) * 1000

        # 5. un 6. solis: izgriešana un izskata pārbaude tikai atrastajām daļām
        label = (r.side, pair.side, "label", self.label_model)
        cap = (r.top, pair.top, "cap", self.cap_model)
        for (dets, img, name, model), reason in (
            (label, Reason.ABNORMAL_LABEL),
            (cap, Reason.ABNORMAL_CAP),
        ):
            if name not in dets:
                continue
            s = time.perf_counter()
            patch = crop(
                img,
                dets[name],
                cfg.anomaly["input_size"],
                cfg.anomaly["margin"][name],
            )
            t["prieks"] += (time.perf_counter() - s) * 1000
            score, _ = model.predict(patch)
            t["prog"] += model.run_ms
            setattr(r, f"{name}_score", score)
            if model.is_abnormal(score):
                r.reasons.append(reason)

        # 7. solis: lēmums izriet no iemeslu saraksta; žurnāls un signāls
        if after:
            s = time.perf_counter()
            after(r)
            t["pec"] += (time.perf_counter() - s) * 1000
        return r
