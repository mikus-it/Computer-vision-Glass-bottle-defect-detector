"""Konfigurācijas nolasīšana un pārbaude (NFP-5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """Nepilnīga vai nekorekta konfigurācijas datne."""


@dataclass(frozen=True)
class Settings:
    models: dict
    detector: dict
    calibration: dict
    fill: dict
    label: dict
    anomaly: dict
    stream: dict
    output: dict
    root: Path

    def path(self, name: str) -> Path:
        """Modeļa ceļš attiecībā pret konfigurācijas datnes mapi."""
        p = Path(self.models[name])
        return p if p.is_absolute() else self.root / p


def load(path: str | Path, **overrides) -> Settings:
    path = Path(path)
    data = yaml.safe_load(path.read_text("utf-8")) or {}
    for key, value in overrides.items():  # piem., models__threads=1
        section, name = key.split("__", 1)
        data.setdefault(section, {})[name] = value
    sections = (
        "models",
        "detector",
        "calibration",
        "fill",
        "label",
        "anomaly",
        "stream",
        "output",
    )
    missing = [s for s in sections if s not in data]
    if missing:
        raise ConfigError(f"Konfigurācijā trūkst sadaļu: {', '.join(missing)}")
    if data["calibration"]["mm_per_px"] <= 0:
        raise ConfigError("Mēroga koeficientam k jābūt pozitīvam")
    if data["fill"]["min_mm"] >= data["fill"]["max_mm"]:
        raise ConfigError(
            "Pildījuma diapazonam jāizpilda nosacījums min_mm < max_mm"
        )
    if data["stream"]["bottles_per_second"] <= 0:
        raise ConfigError("Padeves intensitātei jābūt pozitīvai")
    return Settings(
        **{s: data[s] for s in sections}, root=path.resolve().parent
    )
