import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspector import config  # noqa: E402
from inspector.pipeline import Inspector  # noqa: E402
from inspector.source import load_pair  # noqa: E402

SAMPLES = ROOT / "samples"


@pytest.fixture(scope="session")
def cfg():
    return config.load(ROOT / "config.yaml")


@pytest.fixture(scope="session")
def inspector(cfg):
    return Inspector(cfg)


@pytest.fixture(scope="session")
def truth():
    return {
        r["id"]: r
        for r in json.loads((SAMPLES / "annotations.json").read_text("utf-8"))
    }


@pytest.fixture(scope="session")
def check(inspector, truth):
    """Pārbauda pirmo paraugu ar prasīto defektu (un bojājuma veidu) un atgriež (rezultāts, anotācija)."""
    cache = {}

    def run(*reasons, kind=None):
        for i, t in truth.items():
            if t["reasons"] == list(reasons) and (
                kind is None or t["kind"] == kind
            ):
                if i not in cache:
                    cache[i] = inspector.inspect(
                        load_pair(
                            SAMPLES / "side" / f"{i}.jpg",
                            SAMPLES / "top" / f"{i}.jpg",
                            i,
                        )
                    )
                return cache[i], t
        raise LookupError(f"nav parauga: {reasons} {kind}")

    return run
