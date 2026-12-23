"""3. un 7. solis: esamības pārbaude un gala lēmums (FP-3 līdz FP-6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .detector import Detection


class Reason(str, Enum):
    """Izbrāķēšanas iemesli; vērtība ir teksts, ko redz lietotājs un žurnāls."""

    MISSING_CAP = "trūkstošs kroņkorķis"
    ABNORMAL_CAP = "anomāls kroņkorķis"
    MISSING_LABEL = "trūkstoša etiķete"
    ABNORMAL_LABEL = "anomāla etiķete"
    SKEWED_LABEL = "šķība etiķete"
    UNDERFILL = "nepietiekams pildījums"
    OVERFILL = "pārpildījums"
    NO_LEVEL = "pildījuma līmenis nav nosakāms"


OK, REJECT = "DERĪGA", "BRĀĶIS"


@dataclass
class Result:
    """Vienas pudeles pārbaudes rezultāts."""

    id: str
    side: dict[str, Detection] = field(default_factory=dict)
    top: dict[str, Detection] = field(default_factory=dict)
    fill_mm: float | None = None
    tilt_deg: float | None = None
    label_score: float | None = None
    cap_score: float | None = None
    reasons: list[Reason] = field(default_factory=list)
    times: dict[str, float] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return REJECT if self.reasons else OK

    @property
    def total_ms(self) -> float:
        """Pilnais cikla laiks Tkop (1.10. formula)."""
        return sum(self.times.values())


def presence(side: dict, top: dict) -> list[Reason]:
    """Kroņkorķim jābūt abos attēlos, etiķetei un līnijai sānskatā."""
    reasons = []
    if "cap" not in side or "cap" not in top:
        reasons.append(Reason.MISSING_CAP)
    if "label" not in side:
        reasons.append(Reason.MISSING_LABEL)
    if "fill_line" not in side:
        reasons.append(Reason.NO_LEVEL)
    return reasons


def check_fill(fill_mm: float | None, limits: dict) -> list[Reason]:
    if fill_mm is None:
        return []
    if fill_mm > limits["max_mm"]:
        return [Reason.UNDERFILL]
    if fill_mm < limits["min_mm"]:
        return [Reason.OVERFILL]
    return []


def check_tilt(tilt_deg: float | None, max_tilt: float) -> list[Reason]:
    return (
        [Reason.SKEWED_LABEL]
        if tilt_deg is not None and abs(tilt_deg) > max_tilt
        else []
    )
