"""Kopīgas palīgfunkcijas eksperimentu skriptiem."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspector.decision import Reason  # noqa: E402

# iemeslu kodi datu kopas anotācijās -> prototipa iemesli
CODES = dict(
    trukstoss_kronkorkis=Reason.MISSING_CAP,
    anomals_kronkorkis=Reason.ABNORMAL_CAP,
    trukstosa_etikete=Reason.MISSING_LABEL,
    anomala_etikete=Reason.ABNORMAL_LABEL,
    skiba_etikete=Reason.SKEWED_LABEL,
    nepietiekams_pildijums=Reason.UNDERFILL,
    parpildijums=Reason.OVERFILL,
    pildijums_nav_nosakams=Reason.NO_LEVEL,
)
ORDER = list(CODES.values())


def annotations(folder: str | Path) -> dict[str, dict]:
    return {
        r["id"]: r
        for r in json.loads(
            (Path(folder) / "annotations.json").read_text("utf-8")
        )
    }


def save(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=float), "utf-8"
    )


def primary(truth: list, found: list):
    """Galvenais iemesls sajaukšanas matricai: patiesais, ja tas atrasts, citādi pirmais no atrastajiem."""
    for r in truth:
        if r in found:
            return r
    return next((r for r in ORDER if r in found), None)
