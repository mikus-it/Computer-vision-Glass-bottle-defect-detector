"""Funkcionālā testēšana: katrs tests pārbauda vienu 1.5. vai 1.6. tabulas prasību."""

import csv
import json
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

from inspector import config, geometry
from inspector.decision import OK, REJECT, Reason
from inspector.outputs import FIELDS, Journal, RejectSimulator, visualize
from inspector.pipeline import Inspector
from inspector.source import PairSource, load_pair

from conftest import ROOT, SAMPLES


# ---- FP-1: attēlu ievade un plūsma
def test_fp1_1_pairs_are_loaded_in_order():
    pairs = list(PairSource(SAMPLES))
    assert len(pairs) == len(list((SAMPLES / "side").glob("*.jpg")))
    assert [p.id for p in pairs] == sorted(p.id for p in pairs)
    assert all(p.side.ndim == 3 and p.top.ndim == 3 for p in pairs)


def test_fp1_2_feed_keeps_line_rate():
    rate, n = 14000 / 3600, 12
    start = time.perf_counter()
    assert sum(1 for _ in PairSource(SAMPLES).feed(rate, n)) == n
    assert time.perf_counter() - start == pytest.approx(
        (n - 1) / rate, abs=0.15
    )


def test_fp1_3_single_bottle_from_command_line(tmp_path, truth):
    i = next(k for k, t in truth.items() if not t["reasons"])
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "inspector",
            "single",
            str(SAMPLES / "side" / f"{i}.jpg"),
            str(SAMPLES / "top" / f"{i}.jpg"),
            "--output",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
    )
    assert p.returncode == 0, p.stderr.decode()
    assert (tmp_path / f"{i}_rezultats.jpg").exists()


def test_fp1_4_broken_and_unpaired_images_are_reported(tmp_path):
    for view in ("side", "top"):
        (tmp_path / view).mkdir()
    (tmp_path / "side" / "A.jpg").write_bytes(b"nav attels")
    (tmp_path / "top" / "A.jpg").write_bytes(b"nav attels")
    (tmp_path / "side" / "B.jpg").write_bytes(b"")
    source = PairSource(tmp_path)
    assert source.unpaired == ["B"]
    with pytest.raises(OSError):
        next(iter(source))


# ---- FP-2: telpiskā kalibrācija
def test_fp2_1_scale_from_known_width():
    assert geometry.scale_from_reference(189, 28.6) == pytest.approx(
        0.15132, abs=1e-5
    )


def test_fp2_2_scale_from_chessboard():
    cell, board = 40, np.full(
        (480, 560), 255, np.uint8
    )  # viena lauciņa mala 40 px = 5 mm
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board[
                    80 + r * cell : 80 + (r + 1) * cell,
                    80 + c * cell : 80 + (c + 1) * cell,
                ] = 0
    k = geometry.scale_from_chessboard(
        cv2.cvtColor(board, cv2.COLOR_GRAY2BGR), (9, 6), 5.0
    )
    assert k == pytest.approx(5 / cell, rel=0.005)


def test_fp2_3_scale_from_detected_cap(inspector, cfg, truth):
    widths = [
        inspector.detector.detect(
            load_pair(
                SAMPLES / "side" / f"{i}.jpg", SAMPLES / "top" / f"{i}.jpg"
            ).side
        )["cap"].width
        for i, t in truth.items()
        if not t["reasons"]
    ]
    k = geometry.scale_from_reference(
        float(np.median(widths)), cfg.calibration["reference_mm"]
    )
    assert k == pytest.approx(28.6 / 189, rel=0.03)


# ---- FP-3: kroņkorķi
def test_fp3_1_missing_cap(check):
    r, _ = check("trukstoss_kronkorkis")
    assert r.status == REJECT and Reason.MISSING_CAP in r.reasons


def test_fp3_2_wrong_cap(check):
    r, _ = check("anomals_kronkorkis", kind="nepareizs")
    assert r.status == REJECT and Reason.ABNORMAL_CAP in r.reasons


def test_fp3_3_deformed_cap_is_rejected(check):
    r, _ = check("anomals_kronkorkis", kind="deformets")
    assert r.status == REJECT and {
        Reason.ABNORMAL_CAP,
        Reason.MISSING_CAP,
    } & set(r.reasons)


def test_fp3_4_good_cap_is_accepted(check):
    r, _ = check()
    assert not {Reason.ABNORMAL_CAP, Reason.MISSING_CAP} & set(r.reasons)


# ---- FP-4: etiķetes
def test_fp4_1_missing_label(check):
    r, _ = check("trukstosa_etikete")
    assert r.status == REJECT and Reason.MISSING_LABEL in r.reasons


def test_fp4_2_skewed_label(check):
    r, t = check("skiba_etikete")
    assert Reason.SKEWED_LABEL in r.reasons
    assert r.tilt_deg == pytest.approx(t["tilt_deg"], abs=1.0)


@pytest.mark.parametrize("kind", ["ieplesta", "saburzita"])
def test_fp4_3_damaged_label(check, kind):
    r, _ = check("anomala_etikete", kind=kind)
    assert r.status == REJECT and Reason.ABNORMAL_LABEL in r.reasons


# ---- FP-5: pildījuma līmenis
def test_fp5_1_underfill(check):
    r, t = check("nepietiekams_pildijums")
    assert Reason.UNDERFILL in r.reasons and r.fill_mm == pytest.approx(
        t["fill_mm"], abs=2.0
    )


def test_fp5_2_overfill(check):
    r, t = check("parpildijums")
    assert Reason.OVERFILL in r.reasons and r.fill_mm == pytest.approx(
        t["fill_mm"], abs=2.0
    )


def test_fp5_3_level_not_measurable(check):
    r, _ = check("pildijums_nav_nosakams")
    assert Reason.NO_LEVEL in r.reasons and r.fill_mm is None


def test_fp5_4_limits_come_from_config(truth):
    i, t = next((k, t) for k, t in truth.items() if not t["reasons"])
    pair = load_pair(
        SAMPLES / "side" / f"{i}.jpg", SAMPLES / "top" / f"{i}.jpg", i
    )
    strict = config.load(
        ROOT / "config.yaml",
        fill__min_mm=t["fill_mm"] + 3,
        fill__max_mm=t["fill_mm"] + 9,
    )
    assert Reason.OVERFILL in Inspector(strict).inspect(pair).reasons


# ---- FP-6: apvienotais lēmums
def test_fp6_1_good_bottle(check):
    r, _ = check()
    assert r.status == OK and r.reasons == []


def test_fp6_2_two_defects_give_two_reasons(check):
    r, _ = check("trukstosa_etikete", "nepietiekams_pildijums")
    assert r.status == REJECT and {
        Reason.MISSING_LABEL,
        Reason.UNDERFILL,
    } <= set(r.reasons)


# ---- FP-7: izbrāķēšanas signāls
def test_fp7_reject_signal(check, tmp_path):
    sim = RejectSimulator(tmp_path)
    good, bad = check()[0], check("trukstoss_kronkorkis")[0]
    assert sim.trigger(good) is None
    e = sim.trigger(bad)
    assert e.bottle == bad.id and e.time.startswith("20") and e.reasons
    lines = sim.path.read_text("utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["pudele"] == bad.id


# ---- FP-8: vizualizācija
def test_fp8_visualization(check, cfg):
    r, t = check("skiba_etikete")
    pair = load_pair(
        SAMPLES / "side" / f"{t['id']}.jpg",
        SAMPLES / "top" / f"{t['id']}.jpg",
        t["id"],
    )
    img = visualize(pair.side, pair.top, r, cfg.fill)
    assert img.shape[0] > 820 and img.shape[1] > 1200
    # sarkana statusa josla zem attēliem un zilā krāsā iezīmēts kroņkorķis
    red = np.abs(img[824].astype(int) - (27, 27, 166)).sum(1) < 30
    blue = np.abs(img[:820].astype(int) - (214, 120, 42)).sum(2) < 30
    assert red.mean() > 0.9 and blue.sum() > 200


# ---- FP-9: žurnāls
@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_fp9_journal(check, tmp_path, fmt):
    j = Journal(tmp_path, fmt)
    for r in (check()[0], check("parpildijums")[0]):
        j.write(r)
    j.close()
    if fmt == "csv":
        rows = list(
            csv.DictReader(j.path.open(encoding="utf-8-sig"), delimiter=";")
        )
    else:
        rows = [json.loads(x) for x in j.path.read_text("utf-8").splitlines()]
    assert len(rows) == 2 and tuple(rows[0]) == FIELDS
    assert rows[0]["statuss"] == OK and "pārpildījums" in rows[1]["iemesli"]


# ---- NFP-5 un NFP-6
def test_nfp5_1_threshold_from_config_changes_decision(truth):
    i = next(k for k, t in truth.items() if not t["reasons"])
    pair = load_pair(
        SAMPLES / "side" / f"{i}.jpg", SAMPLES / "top" / f"{i}.jpg", i
    )
    strict = Inspector(
        config.load(
            ROOT / "config.yaml", anomaly__threshold={"label": 0.0, "cap": 0.0}
        )
    )
    assert {Reason.ABNORMAL_LABEL, Reason.ABNORMAL_CAP} <= set(
        strict.inspect(pair).reasons
    )


@pytest.mark.parametrize(
    "change",
    [
        {"fill__min_mm": 50},
        {"calibration__mm_per_px": 0},
        {"stream__bottles_per_second": -1},
    ],
)
def test_nfp5_2_invalid_config_is_refused(change):
    with pytest.raises(config.ConfigError):
        config.load(ROOT / "config.yaml", **change)


def test_nfp6_runs_without_training_libraries():
    code = "import sys, inspector.pipeline, inspector.cli; print('torch' in sys.modules or 'ultralytics' in sys.modules)"
    assert (
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == "False"
    )
