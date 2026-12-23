"""Sintētiskās datu kopas ģenerators.

No astoņiem autora uzņemtiem fotoattēliem izveido pudeļu attēlu pārus (sānskats un
augšskats), kuriem precīzi zināmi ierobežojošie taisnstūri, pildījuma attālums milimetros,
etiķetes slīpums un patiesais izbrāķēšanas iemesls.

Lietošana:
    python tools/generate_dataset.py --photos photos --out data --workers 2
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W, H = 1536, 2048  # simulētās kameras izšķirtspēja (3,1 MP), px
CAP_MM = 28.6  # aizvalcēta 26 mm kroņkorķa ārējais diametrs, mm
CAP_BOX = (682, 294, 871, 369)  # kroņkorķis sānskatā, px
CAP_TOP = 294.0  # kroņkorķa augšmala, px
K_TRUE = CAP_MM / (CAP_BOX[2] - CAP_BOX[0])  # patiesais mērogs sānskatā, mm/px
FILL_NOM = 34.0  # nominālais attālums, mm
FILL_MIN, FILL_MAX = 29.0, 39.0  # pieņemtā pielaide, mm
TILT_MAX = 2.0  # pieņemtā etiķetes slīpuma robeža, grādi
LINE_H = 18  # pildījuma līnijas taisnstūra augstums, px
TW, TH = 768, 1024  # augšskata sintēzes izmērs (pirms palielināšanas)
TC = (387.0, 490.5)  # kroņkorķa centrs augšskatā
TR = 130.0  # kroņkorķa rādiuss augšskatā

REASONS = (
    "trukstoss_kronkorkis",
    "anomals_kronkorkis",
    "trukstosa_etikete",
    "anomala_etikete",
    "skiba_etikete",
    "nepietiekams_pildijums",
    "parpildijums",
    "pildijums_nav_nosakams",
)

# stikla kontūra sānskatā: rinda, kreisā mala, labā mala
OUTLINE = np.array(
    [
        (300, 690, 862),
        (372, 690, 862),
        (390, 686, 866),
        (415, 682, 869),
        (438, 683, 868),
        (448, 692, 861),
        (470, 689, 862),
        (500, 684, 864),
        (530, 679, 866),
        (570, 671, 874),
        (610, 664, 881),
        (650, 655, 888),
        (690, 650, 889),
        (730, 648, 890),
        (770, 645, 892),
        (810, 633, 904),
        (850, 607, 929),
        (880, 584, 946),
        (920, 564, 969),
        (960, 553, 980),
        (1000, 545, 985),
        (1100, 541, 985),
        (1300, 540, 982),
        (1600, 537, 979),
        (1800, 538, 976),
        (1900, 545, 963),
        (1960, 580, 925),
    ],
    float,
)


def edges(y):
    return np.interp(y, OUTLINE[:, 0], OUTLINE[:, 1]), np.interp(
        y, OUTLINE[:, 0], OUTLINE[:, 2]
    )


def u8(a):
    return np.clip(a, 0, 255).astype(np.uint8)


def blend(dst, src, alpha):
    """dst = src*alpha + dst*(1-alpha); alpha ir uint8 maska."""
    a = cv2.merge([alpha] * 3)
    return cv2.add(
        cv2.multiply(src, a, scale=1 / 255),
        cv2.multiply(dst, cv2.bitwise_not(a), scale=1 / 255),
    )


def smooth_noise(rng, h, w, cell):
    n = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(
        np.float32
    )
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


class Studio:
    """Sagatavo no fotoattēliem slāņus, kas visiem paraugiem ir kopīgi."""

    def __init__(self, folder):
        rd = lambda n: cv2.imread(str(Path(folder) / f"{n}.png"))
        self.F, self.E, self.S = (
            rd(n)[:H, :W] for n in ("side_nolabel", "side_low", "side_skew")
        )
        self._outline_mask()
        self._tint()
        self._label()
        self._no_cap()
        tops = {
            n: cv2.resize(
                rd(f"top_{n}"), (TW + 1, TH), interpolation=cv2.INTER_AREA
            )[:, :TW]
            for n in ("good", "nocap", "wrong", "deformed")
        }
        self.top = tops
        yy, xx = np.mgrid[0:TH, 0:TW].astype(np.float32)
        r = np.hypot(xx - TC[0], yy - TC[1])
        self.m_cap = u8(255 * np.clip((150 - r) / 5, 0, 1))
        self.m_body = u8(255 * np.clip((213 - r) / 6, 0, 1))
        self.noise = [
            np.random.default_rng(s)
            .normal(0, 1, (H + 64, W + 64))
            .astype(np.float32)
            for s in range(3)
        ]

    def _outline_mask(self):
        y = np.arange(H)
        l, r = edges(y)
        x = np.arange(W)[None]
        m = np.minimum(x - l[:, None], r[:, None] - x)
        self.m_glass = u8(255 * np.clip(m / 3, 0, 1))
        self.m_glass[:300] = 0
        self.u = np.clip((x - l[:, None]) / (r - l)[:, None], 0, 1).astype(
            np.float32
        )

    def _tint(self):
        """Šķidruma krāsas attiecība (pilna pudele / tukša pudele) atkarībā no vietas kakliņā."""

        def ratio(y0, y1):
            f, e, u = (
                a[y0:y1].astype(np.float32) for a in (self.F, self.E, self.u)
            )
            inside = self.m_glass[y0:y1] > 200
            b = (u[inside] * 63.99).astype(int)
            out = np.zeros((64, 3), np.float32)
            for c in range(3):
                out[:, c] = np.bincount(b, f[..., c][inside], 64) / np.maximum(
                    np.bincount(b, e[..., c][inside], 64), 1
                )
            return cv2.GaussianBlur(out, (1, 5), 0)

        idx = (self.u * 63.99).astype(int)
        self.filled = self.E.copy()
        self.filled[372:600] = u8(
            self.E[372:600] * ratio(545, 700)[idx[372:600]]
        )
        self.empty = self.F.copy()
        self.empty[:862] = self.E[:862]
        for y in range(
            862, 1060
        ):  # tukšs plecs: stiepj kakliņa rindas līdz pudeles platumam
            ys = int(864 - (y - 862) * 0.35)
            l0, r0 = (int(v) for v in edges(ys))
            l1, r1 = (int(v) for v in edges(y))
            self.empty[y, l1:r1] = cv2.resize(
                self.E[ys : ys + 1, l0:r0], (r1 - l1, 1)
            )[0]
        self.empty[855:1060] = cv2.GaussianBlur(self.empty[855:1060], (3, 7), 0)

    def _label(self):
        d = np.abs(self.E.astype(int) - self.F).sum(2)
        d[:1008] = 0
        m = cv2.morphologyEx(
            (d > 48).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        m = np.zeros((H, W), np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((41, 41), np.uint8))
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (5, 5), 0)
        self.label, self.m_label = self.E.copy(), m
        y, x = np.where(m > 127)
        self.label_box = (x.min(), y.min(), x.max() + 1, y.max() + 1)
        w = x.max() - x.min()  # etiķetes slīpums pašā fotoattēlā, to atskaita
        c = np.arange(x.min() + int(0.12 * w), x.max() - int(0.12 * w))
        self.base_tilt = math.degrees(
            math.atan(np.polyfit(c, (m[:, c] > 127).argmax(0), 1)[0])
        )
        # ārpus etiķetes turpina malas krāsu, lai pagrieztai etiķetei nebūtu tumšas maliņas
        inv = (m < 200).astype(np.uint8)
        small = cv2.inpaint(
            cv2.resize(self.label, None, fx=0.25, fy=0.25),
            cv2.resize(
                inv, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST
            ),
            5,
            cv2.INPAINT_TELEA,
        )
        big = cv2.resize(small, (W, H))
        self.label = np.where(cv2.merge([inv] * 3) > 0, big, self.label)

    def _no_cap(self):
        """Pudeles kakliņš bez kroņkorķa: fons no blakus zonas un no stikla veidota atveres mala."""
        im = self.F.copy()
        y0, y1, x0, x1 = 276, 373, 664, 890
        dx = 236
        src = im[y0:y1, x0 - dx : x1 - dx].astype(np.float32)
        lf = cv2.GaussianBlur(src, (0, 0), 25)
        a = im[y0:y1, x0 - 24 : x0].astype(np.float32).mean((0, 1))
        b = im[y0:y1, x1 : x1 + 24].astype(np.float32).mean((0, 1))
        t = np.linspace(0, 1, x1 - x0, dtype=np.float32)[None, :, None]
        im[y0:y1, x0:x1] = u8(src - lf + a + (b - a) * t)
        lip = cv2.resize(self.F[378:428, 686:866], (172, 72))
        lip = cv2.GaussianBlur(cv2.flip(lip, 0), (5, 5), 0)
        m = np.zeros((72, 172), np.uint8)
        cv2.rectangle(m, (0, 12), (171, 71), 255, -1)
        cv2.ellipse(m, (86, 13), (85, 11), 0, 0, 360, 255, -1)
        yy = np.linspace(0, 1, 72)[:, None, None]
        lip = u8(lip * (1.04 - 0.10 * yy))
        cv2.ellipse(
            lip, (86, 13), (84, 10), 0, 0, 360, (196, 206, 212), 2, cv2.LINE_AA
        )
        cv2.ellipse(
            lip, (86, 14), (56, 6), 0, 0, 360, (96, 106, 116), 2, cv2.LINE_AA
        )
        cv2.ellipse(
            lip, (86, 14), (52, 5), 0, 0, 360, (150, 160, 168), -1, cv2.LINE_AA
        )
        cv2.line(lip, (2, 14), (2, 71), (104, 112, 120), 2, cv2.LINE_AA)
        cv2.line(lip, (169, 14), (169, 71), (104, 112, 120), 2, cv2.LINE_AA)
        roi = im[301:373, 690:862]
        im[301:373, 690:862] = blend(roi, lip, cv2.GaussianBlur(m, (3, 3), 0))
        im[366:380, 684:868] = cv2.GaussianBlur(im[366:380, 684:868], (1, 7), 0)
        self.nocap_side = im
        cap = np.zeros((H, W), np.uint8)
        d = np.abs(self.F.astype(int) - im).sum(2)[276:376, 660:894]
        c = cv2.morphologyEx(
            (d > 40).astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            np.ones((13, 13), np.uint8),
        )
        c[92:] = 0
        cap[276:376, 660:894] = cv2.GaussianBlur(
            cv2.morphologyEx(c, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)),
            (3, 3),
            0,
        )
        self.m_capside = cap


# ---- etiķetes bojājumi
def label_damage(rng, img, mask, box, kind, s):
    """Uzliek etiķetei bojājumu. s ir smagums no 0 līdz 1."""
    img, mask = img.copy(), mask.copy()
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if kind == "ieplesta":  # izplēsts gabals no malas vai stūra
        size = (0.10 + 0.32 * s) * w
        side = rng.integers(4)
        cx = [
            x0 + 6,
            x1 - 6,
            x0 + rng.uniform(0.15, 0.85) * w,
            x0 + rng.uniform(0.15, 0.85) * w,
        ][side]
        cy = [
            y0 + rng.uniform(0.1, 0.9) * h,
            y0 + rng.uniform(0.1, 0.9) * h,
            y0 + 10,
            y1 - 22,
        ][side]
        R = int(size * 1.6)
        yy, xx = np.mgrid[-R:R, -R:R].astype(np.float32)
        n = 0.8 * smooth_noise(
            rng, 2 * R, 2 * R, max(10, R // 2)
        ) + 0.14 * smooth_noise(rng, 2 * R, 2 * R, 11)
        fld = np.hypot(xx, yy * rng.uniform(0.7, 1.3)) / size + 0.9 * (
            n - 0.47
        )  # robaina mala no trokšņa lauka
        rim = (3 + 9 * smooth_noise(rng, 2 * R, 2 * R, 26)) / size
        big = cv2.copyMakeBorder(
            np.zeros_like(mask), R, R, R, R, cv2.BORDER_CONSTANT
        )
        edge = big.copy()
        ya, xa = int(cy), int(cx)
        big[ya : ya + 2 * R, xa : xa + 2 * R] = u8(
            255 * np.clip((1 - fld) * size / 2, 0, 1)
        )
        edge[ya : ya + 2 * R, xa : xa + 2 * R] = u8(
            235 * np.clip((1 + rim - fld) * size / 2, 0, 1)
        )
        cut, edge = big[R:-R, R:-R], edge[R:-R, R:-R]
        img = blend(img, np.full_like(img, (206, 213, 220)), edge)
        mask = cv2.min(mask, cv2.bitwise_not(cut))
    elif kind == "saburzita":  # krokas: ģeometriska nobīde un ēnojums
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        disp = np.zeros((h, w), np.float32)
        shade = np.ones((h, w), np.float32)
        for _ in range(rng.integers(2, 4 + int(4 * s))):
            th = rng.uniform(-1.2, 1.2)
            d = (xx - rng.uniform(0.15, 0.85) * w) * math.cos(th) + (
                yy - rng.uniform(0.1, 0.9) * h
            ) * math.sin(th)
            t = -(xx - w / 2) * math.sin(th) + (yy - h / 2) * math.cos(th)
            env = np.exp(-((t / (rng.uniform(0.18, 0.5) * h)) ** 2))
            sg = rng.uniform(4, 9)
            g = np.exp(-((d / sg) ** 2)) * env
            disp += (3 + 9 * s) * g
            shade += (
                (0.10 + 0.34 * s)
                * (d / sg)
                * np.exp(0.5 - (d / sg) ** 2)
                * env
                * rng.choice([-1, 1])
            )
        roi = cv2.remap(
            img[y0:y1, x0:x1],
            xx + disp,
            yy + 0.5 * disp,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        img[y0:y1, x0:x1] = u8(roi * np.clip(shade, 0.35, 1.4)[..., None])
    elif kind == "netira":  # traips
        r = int((0.06 + 0.20 * s) * w)
        cx, cy = int(x0 + rng.uniform(0.15, 0.85) * w), int(
            y0 + rng.uniform(0.1, 0.9) * h
        )
        n = smooth_noise(rng, 2 * r, 2 * r, max(6, r // 3))
        yy, xx = np.mgrid[-r:r, -r:r].astype(np.float32)
        a = np.clip(
            (1.05 - np.hypot(xx, yy) / r) * 1.6 + (n - 0.5) * 1.5, 0, 1
        ) * (0.35 + 0.5 * s)
        col = np.array(
            [(40, 58, 84), (52, 44, 50), (70, 60, 150)][rng.integers(3)],
            np.float32,
        )
        ya, xa = max(cy - r, 0), max(cx - r, 0)
        yb, xb = min(cy + r, H), min(cx + r, W)
        a = a[ya - cy + r : yb - cy + r, xa - cx + r : xb - cx + r, None]
        img[ya:yb, xa:xb] = u8(img[ya:yb, xa:xb] * (1 - a) + col * a)
    elif (
        kind == "saskrapeta"
    ):  # nodilums: druka nobrāzta līdz papīram vai stiklam
        cx, cy = (
            x0 + rng.uniform(0.2, 0.8) * w,
            y0 + rng.uniform(0.15, 0.85) * h,
        )
        th = rng.uniform(0, np.pi)
        glass = np.zeros_like(mask)
        paper = np.zeros_like(mask)
        for i in range(int(4 + 14 * s)):
            L = rng.uniform(0.10, 0.22 + 0.3 * s) * w
            ox, oy = rng.normal(0, 0.06 * w, 2)
            t = th + rng.normal(0, 0.12)
            p = np.array(
                [
                    [cx + ox - L * math.cos(t), cy + oy - L * math.sin(t)],
                    [cx + ox + rng.normal(0, 6), cy + oy + rng.normal(0, 6)],
                    [cx + ox + L * math.cos(t), cy + oy + L * math.sin(t)],
                ],
                np.int32,
            )
            cv2.polylines(
                glass if i % 3 == 0 else paper,
                [p],
                False,
                255,
                int(rng.integers(2, 4 + int(5 * s))),
                cv2.LINE_AA,
            )
        img = blend(
            img,
            np.full_like(img, (206, 212, 220)),
            cv2.multiply(paper, 220, scale=1 / 255),
        )
        mask = cv2.min(mask, cv2.bitwise_not(glass))
    elif kind == "atlipusi":  # atlocīts stūris ar redzamu papīra aizmuguri
        a, b = (0.16 + 0.34 * s) * w, (0.14 + 0.34 * s) * w * rng.uniform(
            0.8, 1.3
        )
        right, bottom = rng.random() < 0.5, rng.random() < 0.5
        cx, cy = (x1 - 3 if right else x0 + 3), (y1 - 60 if bottom else y0 + 4)
        sx, sy = (-1 if right else 1), (-1 if bottom else 1)
        p1, p2, pc = (
            np.array([cx + sx * a, cy]),
            np.array([cx, cy + sy * b]),
            np.array([cx, cy]),
        )
        far = pc + np.array([-sx * 60, -sy * 90])
        cut = np.zeros_like(mask)
        cv2.fillPoly(
            cut,
            [
                np.array(
                    [p1 + [0, -sy * 90], p1, p2, p2 + [-sx * 60, 0], far],
                    np.int32,
                )
            ],
            255,
            cv2.LINE_AA,
        )
        n = p2 - p1
        n = n / np.linalg.norm(n)
        q = pc - p1
        mir = (
            p1 + 2 * np.dot(q, n) * n - q
        )  # stūra spoguļattēls pret locījuma līniju
        flap = np.zeros_like(mask)
        cv2.fillPoly(
            flap, [np.array([p1, p2, mir], np.int32)], 255, cv2.LINE_AA
        )
        shadow = cv2.GaussianBlur(flap, (0, 0), 9)
        img = blend(img, u8(img * 0.55), shadow)
        mask = cv2.min(mask, cv2.bitwise_not(cut))
        g = np.linspace(0.90, 1.04, W, dtype=np.float32)[
            None, :, None
        ] * np.array((196, 204, 212), np.float32)
        img = blend(img, np.repeat(u8(g), H, 0), flap)
    return img, mask


# ---- kroņkorķa bojājumi
def rot_patch(img, ang, scale=1.0, dx=0.0, dy=0.0, sq=1.0, sq_ang=0.0):
    m = cv2.getRotationMatrix2D(TC, ang, scale)
    if sq != 1.0:  # saspiešana virzienā sq_ang (sašķiebts korķis)
        c, s = math.cos(sq_ang), math.sin(sq_ang)
        R = np.array([[c, s], [-s, c]])
        A = R.T @ np.diag([sq, 1.0]) @ R
        t = np.array(TC)
        m = np.hstack([A @ m[:, :2], (A @ (m[:, 2] - t) + t)[:, None]])
    m[0, 2] += dx
    m[1, 2] += dy
    return (
        cv2.warpAffine(
            img,
            m,
            (TW, TH),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        ),
        m,
    )


def cap_damage(rng, img, kind, s):
    """Labam kroņkorķim uzliek iespiedumu, rūsu vai skrāpējumus (augšskats)."""
    cx, cy = TC
    yy, xx = np.mgrid[0:TH, 0:TW].astype(np.float32)
    if kind == "iespiests":
        out = img
        for _ in range(1 + int(rng.random() < 0.4)):
            a, d = rng.uniform(0, 2 * np.pi), rng.uniform(20, 100)
            px, py, R = cx + d * math.cos(a), cy + d * math.sin(a), 24 + 48 * s
            ux, uy = xx - px, yy - py
            g = np.exp(-(ux**2 + uy**2) / (R * R))
            k = (0.25 + 0.45 * s) * g
            out = cv2.remap(out, xx + k * ux, yy + k * uy, cv2.INTER_LINEAR)
            la = rng.uniform(0, 2 * np.pi)
            sh = (
                1
                + (0.55 + 0.75 * s)
                * g
                * (ux * math.cos(la) + uy * math.sin(la))
                / R
            )
            out = u8(out * np.clip(sh, 0.3, 1.7)[..., None])
        return out
    a = np.zeros((TH, TW), np.float32)
    if kind == "rusa":
        for _ in range(rng.integers(1, 3 + int(5 * s))):
            t, d, r = (
                rng.uniform(0, 2 * np.pi),
                rng.uniform(0, 118),
                8 + rng.uniform(8, 40) * (0.4 + s),
            )
            g = (
                1.1
                - np.hypot(xx - cx - d * math.cos(t), yy - cy - d * math.sin(t))
                / r
            )
            a = np.maximum(a, g)
        a = np.clip(
            a * 1.5 + (smooth_noise(rng, TH, TW, 9) - 0.5) * 1.3 * (a > -0.3),
            0,
            1,
        ) * (0.5 + 0.4 * s)
        col = np.array((28, 52, 96), np.float32)
    else:  # noskrāpēts: gaišas un tumšas svītras
        m = np.zeros((TH, TW), np.uint8)
        for _ in range(int(3 + 12 * s)):
            t, d, L, q = (
                rng.uniform(0, 2 * np.pi),
                rng.uniform(0, 90),
                rng.uniform(40, 110),
                rng.uniform(0, np.pi),
            )
            px, py = cx + d * math.cos(t), cy + d * math.sin(t)
            cv2.line(
                m,
                (int(px - L * math.cos(q)), int(py - L * math.sin(q))),
                (int(px + L * math.cos(q)), int(py + L * math.sin(q))),
                255,
                int(rng.integers(2, 4 + int(3 * s))),
                cv2.LINE_AA,
            )
        a = m.astype(np.float32) / 255 * (0.55 + 0.35 * s)
        col = np.array(
            (70, 74, 78) if rng.random() < 0.5 else (214, 220, 224), np.float32
        )
    a *= np.clip((TR - np.hypot(xx - cx, yy - cy)) / 3, 0, 1)
    return u8(img * (1 - a[..., None]) + col * a[..., None])


# ---- attēlu salikšana
def paste_line(st, im, L):
    """Šķidruma virsmas josla no oriģinālā attēla, pielāgota kakliņa platumam augstumā L."""
    y = int(round(L))
    l0, r0 = edges(518)
    l1, r1 = edges(y)
    x0, x1 = int(l1) + 1, int(r1)
    band = cv2.resize(st.F[509:535, int(l0) + 1 : int(r0)], (x1 - x0, 26))
    yy = y - 9
    a = np.interp(np.arange(26), [0, 4, 15, 25], [0, 255, 255, 0]).astype(
        np.uint8
    )
    a = np.repeat(a[:, None], x1 - x0, 1)
    a = cv2.min(a, st.m_glass[yy : yy + 26, x0:x1])
    im[yy : yy + 26, x0:x1] = blend(im[yy : yy + 26, x0:x1], band, a)


def side_image(st, rng, p):
    """Sānskats pēc parametru vārdnīcas p. Atgriež attēlu un patiesos taisnstūrus."""
    L = CAP_TOP + p["dh"] / K_TRUE
    im = st.F.copy()
    y = int(round(L))
    if y >= 518:  # līmenis zemāks nekā fotoattēlā
        ye = min(y, 1050)
        im[300 : min(ye, 862)] = st.empty[300 : min(ye, 862)]
        if y > 862:
            im[862:ye] = blend(
                st.F[862:ye], st.empty[862:ye], st.m_glass[862:ye]
            )
    else:  # līmenis augstāks: tukšo kakliņu iekrāso
        im[372:545] = st.E[372:545]
        im[y:545] = blend(im[y:545], st.filled[y:545], st.m_glass[y:545])
        f = np.linspace(0, 1, 30)[:, None, None]
        im[530:560] = u8(im[530:560] * (1 - f) + st.F[530:560] * f)
    if y < 1012:
        paste_line(st, im, L)
    # šķidruma krāsas partijas svārstības
    boxes = {}
    if p["cover"] is None and y < 1000:
        l, r = edges(y)
        boxes["fill_line"] = (l, L - LINE_H / 2, r, L + LINE_H / 2)
    if p["cover"] == "putas":
        y0, y1 = int(rng.uniform(382, 440)), int(
            max(L, 470) + rng.uniform(100, 180)
        )
        h = y1 - y0
        n = (
            0.5 * smooth_noise(rng, h, W, 18)
            + 0.3 * smooth_noise(rng, h, W, 7)
            + 0.2 * smooth_noise(rng, h, W, 3)
        )
        lit = (0.80 + 0.20 * np.sin(np.pi * st.u[y0:y1])) * (0.90 + 0.16 * n)
        foam = u8(np.array((190, 208, 220), np.float32) * lit[..., None])
        for _ in range(int(h * 1.2)):  # atsevišķi burbuļi
            c = (int(rng.uniform(640, 910)), int(rng.uniform(0, h)))
            cv2.circle(
                foam,
                c,
                int(rng.integers(2, 7)),
                tuple(
                    int(v)
                    for v in np.array((178, 196, 208)) * rng.uniform(0.86, 1.08)
                ),
                1,
                cv2.LINE_AA,
            )
        wave = smooth_noise(rng, 2, W, 40)[0] * 22
        t = np.arange(h)[:, None]
        a = (
            np.clip((t - wave) / 9, 0, 1)
            * np.clip((h - t - wave * 1.6) / 40, 0, 1)
            * 0.97
        )
        a = cv2.min(u8(255 * a), st.m_glass[y0:y1])
        im[y0:y1] = blend(im[y0:y1], foam, a)
    elif p["cover"] == "atspidums":
        l, r = edges(y)
        g = np.zeros((H, W), np.uint8)
        cv2.ellipse(
            g,
            (
                int((l + r) / 2 + rng.uniform(-8, 8)),
                y + int(rng.uniform(-8, 8)),
            ),
            (int((r - l) * 0.56), int(rng.uniform(34, 70))),
            0,
            0,
            360,
            255,
            -1,
        )
        g = cv2.resize(
            cv2.GaussianBlur(cv2.resize(g, None, fx=0.25, fy=0.25), (0, 0), 4),
            (W, H),
        )
        im = blend(im, np.full_like(im, (246, 250, 252)), g)
    elif p["cover"] == "kondensats":
        y0, y1 = 384, int(max(L, 500) + rng.uniform(60, 180))
        roi = im[y0:y1]
        soft = cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(roi, None, fx=0.25, fy=0.25), (0, 0), 14
            ),
            (roi.shape[1], roi.shape[0]),
        )
        h = y1 - y0
        soft = u8(
            soft * 0.40
            + np.array((178, 188, 194), np.float32)
            * 0.60
            * (0.94 + 0.12 * smooth_noise(rng, h, W, 30))[..., None]
        )
        for _ in range(int(h * 2.2)):  # pilieni
            c, r = (int(rng.uniform(610, 930)), int(rng.uniform(0, h))), int(
                rng.integers(2, 6)
            )
            cv2.circle(soft, c, r, (150, 158, 166), 1, cv2.LINE_AA)
            cv2.circle(
                soft,
                (c[0] - 1, c[1] - 1),
                max(r - 2, 1),
                (212, 218, 222),
                -1,
                cv2.LINE_AA,
            )
        a = np.interp(
            np.arange(h), [0, 26, h - 70, h], [0, 255, 255, 0]
        ).astype(np.uint8)
        im[y0:y1] = blend(
            roi, soft, cv2.min(np.repeat(a[:, None], W, 1), st.m_glass[y0:y1])
        )
    # etiķete
    if p["label"] == "real_skew":
        im[930:] = st.S[930:]
        boxes["label"] = (537, 985, 985, 1817)
        p["tilt"] = 12.0
    elif p["label"] != "none":
        lab, m = st.label, st.m_label
        if p["label"] != "good":
            lab, m = label_damage(
                rng, lab, m, st.label_box, p["label"], p["sev"]
            )
        x0, y0, x1, y1 = st.label_box
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        A = cv2.getRotationMatrix2D(c, -(p["tilt"] - st.base_tilt), 1.0)
        A[0, 2] += p["ldx"]
        A[1, 2] += p["ldy"]
        ya, yb = 900, 1900
        A2 = A.copy()
        A2[1, 2] -= ya
        lab = cv2.warpAffine(
            lab,
            A2,
            (W, yb - ya),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        m = cv2.warpAffine(m, A2, (W, yb - ya), flags=cv2.INTER_LINEAR)
        m = cv2.min(m, st.m_glass[ya:yb])
        im[ya:yb] = blend(im[ya:yb], lab, m)
        yy, xx = np.where(m[::2, ::2] > 127)
        boxes["label"] = (
            xx.min() * 2,
            yy.min() * 2 + ya,
            xx.max() * 2 + 2,
            yy.max() * 2 + 2 + ya,
        )
    # kroņkorķis
    if p["cap"] == "none":
        a = cv2.dilate(st.m_capside, np.ones((9, 9), np.uint8))[270:380]
        im[270:373] = st.nocap_side[270:373]
        del a
    elif p["cap"] in ("deformets", "sasvernies", "iespiests"):
        im[270:373] = st.nocap_side[270:373]
        cx, cy = 776, 352
        if p["cap"] == "deformets":
            sx, ang, dx, dy = (
                rng.uniform(0.55, 0.75),
                rng.uniform(-9, 9),
                rng.uniform(-28, 28),
                rng.uniform(-4, 4),
            )
        elif p["cap"] == "sasvernies":
            sx, ang, dx, dy = (
                0.985,
                rng.choice([-1, 1]) * rng.uniform(3, 8),
                rng.uniform(-6, 6),
                rng.uniform(-7, -2),
            )
        else:
            sx, ang, dx, dy = (
                rng.uniform(0.95, 1.0),
                rng.uniform(-1.5, 1.5),
                0,
                rng.uniform(0, 3),
            )
        A = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        A[:, 0] *= sx
        A[0, 2] += (1 - sx) * cx * math.cos(math.radians(ang)) + dx
        A[1, 2] += dy
        cap = cv2.warpAffine(st.F, A, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(st.m_capside, A, (W, H), flags=cv2.INTER_LINEAR)
        im = blend(im, cap, m)
        yy, xx = np.where(m[250:400] > 127)
        boxes["cap"] = (xx.min(), yy.min() + 250, xx.max() + 1, yy.max() + 251)
    else:
        boxes["cap"] = CAP_BOX
    return im, boxes


def top_image(st, rng, p):
    base = st.top["nocap"]
    body, _ = rot_patch(base, rng.uniform(0, 360))
    im = blend(base, body, st.m_body)
    kind = p["cap"]
    boxes = {}
    if kind != "none":
        src = {"nepareizs": "wrong", "deformets": "deformed"}.get(kind, "good")
        img = st.top[src]
        if kind in ("iespiests", "rusa", "noskrapets"):
            img = cap_damage(rng, img, kind, p["sev"])
        # ikdienas sīkie skrāpējumi uz laba korķa
        if src == "good" and kind != "noskrapets":
            lay = np.zeros((TH, TW), np.uint8)
            for _ in range(rng.integers(0, 7)):
                a, d, q, L = (
                    rng.uniform(0, 6.28),
                    rng.uniform(0, 95),
                    rng.uniform(0, 3.14),
                    rng.uniform(8, 34),
                )
                x, y = TC[0] + d * math.cos(a), TC[1] + d * math.sin(a)
                cv2.line(
                    lay,
                    (int(x - L * math.cos(q)), int(y - L * math.sin(q))),
                    (int(x + L * math.cos(q)), int(y + L * math.sin(q))),
                    int(rng.integers(20, 60)),
                    1,
                    cv2.LINE_AA,
                )
            img = blend(img, np.full_like(img, (205, 222, 226)), lay)
        sq, sa, dx, dy = 1.0, 0.0, rng.normal(0, 1.0), rng.normal(0, 1.0)
        if kind == "sasvernies":
            sq, sa = rng.uniform(0.86, 0.95), rng.uniform(0, 3.14)
            d = 8 + 22 * p["sev"]
            dx, dy = d * math.cos(sa), d * math.sin(sa)
        ang, sc = rng.uniform(0, 360), rng.normal(1, 0.004)
        patch, M = rot_patch(img, ang, sc, dx, dy, sq, sa)
        mask = st.m_cap
        if kind == "sasvernies":
            yy, xx = np.mgrid[0:TH, 0:TW].astype(np.float32)
            only = u8(
                255
                * np.clip((TR + 3 - np.hypot(xx - TC[0], yy - TC[1])) / 3, 0, 1)
            )
            mask = cv2.warpAffine(only, M, (TW, TH))
        gr = rng.uniform(
            0, 6.28
        )  # nedaudz atšķirīgs apgaismojuma virziens uz metāla
        yy, xx = np.mgrid[0:TH:8, 0:TW:8].astype(np.float32)
        sh = (
            1
            + rng.uniform(0, 0.07)
            * ((xx - TC[0]) * math.cos(gr) + (yy - TC[1]) * math.sin(gr))
            / TR
        )
        sh = cv2.resize(
            u8(np.clip(sh * rng.normal(1, 0.02), 0.75, 1.25) * 200), (TW, TH)
        )
        patch = cv2.multiply(patch, cv2.merge([sh] * 3), scale=1 / 200)
        im = blend(im, patch, mask)
        if kind == "deformets":  # korķa redzamā daļa ir aptuveni pusaplis
            t = np.radians(np.linspace(-78, 78, 40))
            pts = np.stack(
                [TC[0] + 128 * np.cos(t), TC[1] + 128 * np.sin(t)], 1
            )
            pts = np.vstack(
                [pts, [[TC[0] - 2, TC[1] - 124], [TC[0] - 2, TC[1] + 124]]]
            )
            pts = pts @ M[:, :2].T + M[:, 2]
        else:
            t = np.linspace(0, 6.28, 90)
            pts = (
                np.stack([TC[0] + TR * np.cos(t), TC[1] + TR * np.sin(t)], 1)
                @ M[:, :2].T
                + M[:, 2]
            )
        boxes["cap"] = (*pts.min(0), *pts.max(0))
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
    return im, {k: tuple(v * 2 for v in b) for k, b in boxes.items()}


def camera(st, rng, im, boxes, jit):
    """Kameras un apgaismojuma dabiskās svārstības: neliela nobīde, spilgtums, krāsa, troksnis."""
    A = cv2.getRotationMatrix2D(
        (W / 2, H / 2), rng.normal(0, 0.10), rng.normal(1, 0.0015)
    )
    A[0, 2] += rng.normal(0, jit)
    A[1, 2] += rng.normal(0, jit * 0.6)
    im = cv2.warpAffine(
        im, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    out = {}
    for k, (x0, y0, x1, y1) in boxes.items():
        q = (
            np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ A[:, :2].T
            + A[:, 2]
        )
        cx0, cx1 = q[:, 0].min(), q[:, 0].max()
        out[k] = [
            round(float(v), 1)
            for v in (
                cx0,
                (q[0, 1] + q[1, 1]) / 2,
                cx1,
                (q[2, 1] + q[3, 1]) / 2,
            )
        ]
    gain, gam = rng.normal(1.0, 0.035), rng.normal(1.0, 0.03)
    wb = rng.normal(1.0, 0.010, 3)
    x = np.arange(256) / 255
    lut = np.stack(
        [u8(255 * np.clip(gain * wb[c], 0.6, 1.5) * x**gam) for c in range(3)],
        1,
    )[:, None]
    im = cv2.LUT(im, lut)
    sig = abs(rng.normal(0, 0.35))
    if sig > 0.25:
        im = cv2.GaussianBlur(im, (0, 0), sig)
    n = st.noise[rng.integers(3)]
    oy, ox = rng.integers(0, 64, 2)
    noise = cv2.multiply(
        n[oy : oy + H, ox : ox + W], float(rng.uniform(1.2, 2.8))
    )
    im = cv2.add(im, cv2.merge([noise] * 3), dtype=cv2.CV_8U)
    return im, out


# ---- paraugu plāns
def base_params(rng):
    return dict(
        dh=float(
            np.clip(rng.normal(FILL_NOM, 1.3), FILL_MIN + 0.8, FILL_MAX - 0.8)
        ),
        cover=None,
        label="good",
        tilt=float(np.clip(rng.normal(0, 0.45), -1.2, 1.2)),
        ldx=float(np.clip(rng.normal(0, 3.5), -9, 9)),
        ldy=float(np.clip(rng.normal(0, 5), -13, 13)),
        cap="good",
        sev=0.0,
    )


def apply_reason(rng, p, reason, i, unseen):
    """Pievieno parametriem defektu. unseen=True pievieno arī tikai testa kopai paredzētos veidus."""
    p["sev"] = float(rng.uniform(0, 1))
    if reason == "trukstoss_kronkorkis":
        p["cap"] = "none"
    elif reason == "anomals_kronkorkis":
        kinds = ["nepareizs", "nepareizs", "iespiests", "rusa", "noskrapets"]
        if unseen:
            kinds += ["deformets", "deformets", "sasvernies"]
        p["cap"] = kinds[i % len(kinds)]
    elif reason == "trukstosa_etikete":
        p["label"] = "none"
    elif reason == "anomala_etikete":
        kinds = ["ieplesta", "saburzita", "netira"] + (
            ["saskrapeta", "atlipusi"] if unseen else []
        )
        p["label"] = kinds[i % len(kinds)]
    elif reason == "skiba_etikete":
        if unseen and i % 8 == 0:
            p["label"] = "real_skew"
        else:
            p["tilt"] = float(rng.choice([-1, 1]) * rng.uniform(2.5, 9.0))
    elif reason == "nepietiekams_pildijums":
        p["dh"] = float(FILL_MAX + 1.0 + min(rng.exponential(16), 60))
    elif reason == "parpildijums":
        p["dh"] = float(FILL_MIN - rng.uniform(1.0, 11.0))
    elif reason == "pildijums_nav_nosakams":
        k = ["putas", "putas", "atspidums", "kondensats", "zem_etiketes"][i % 5]
        if k == "zem_etiketes":
            p["dh"], p["cover"] = float(rng.uniform(116, 122)), k
        else:
            p["cover"] = k
    return p


SETS = {
    "train": (200, 0),
    "val": (50, 0),
    "threshold": (100, 15),
    "test": (200, 25),
}
SEED = {"train": 11, "val": 22, "threshold": 33, "test": 44}
_st = None


def plan():
    jobs = []
    for name, (good, per) in SETS.items():
        n = 0
        for i in range(good):
            n += 1
            jobs.append(
                (
                    name,
                    f"{name[:2].upper()}{n:04d}",
                    [],
                    i,
                    SEED[name] * 100000 + n,
                )
            )
        for r in REASONS:
            for i in range(per):
                n += 1
                jobs.append(
                    (
                        name,
                        f"{name[:2].upper()}{n:04d}",
                        [r],
                        i,
                        SEED[name] * 100000 + n,
                    )
                )
    combos = [
        ("trukstosa_etikete", "nepietiekams_pildijums"),
        ("trukstoss_kronkorkis", "skiba_etikete"),
        ("anomals_kronkorkis", "parpildijums"),
        ("skiba_etikete", "nepietiekams_pildijums"),
        ("trukstoss_kronkorkis", "trukstosa_etikete"),
    ]
    for i in range(10):  # pudeles ar diviem defektiem funkcionālajam testam
        jobs.append(
            ("multi", f"MU{i + 1:04d}", list(combos[i % 5]), i, 5500000 + i)
        )
    return jobs


def make(job):
    global _st
    name, pid, reasons, i, seed, photos, out = job
    if _st is None:
        cv2.setNumThreads(1)
        _st = Studio(photos)
    rng = np.random.default_rng(seed)
    p = base_params(rng)
    for r in reasons:
        p = apply_reason(rng, p, r, i, unseen=name in ("test", "multi"))
    side, bs = side_image(_st, rng, p)
    top, bt = top_image(_st, rng, p)
    side, bs = camera(_st, rng, side, bs, 4.0)
    top, bt = camera(_st, rng, top, bt, 9.0)
    d = Path(out) / name
    for view, im in (("side", side), ("top", top)):
        (d / view).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(d / view / f"{pid}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
    kind = [
        v
        for v in (
            p["cap"] if p["cap"] not in ("good", "none") else None,
            p["label"] if p["label"] not in ("good", "none") else None,
            p["cover"],
        )
        if v
    ]
    return dict(
        id=pid,
        set=name,
        reasons=reasons,
        kind="+".join(kind),
        severity=round(p["sev"], 3),
        fill_mm=round(p["dh"], 2) if "fill_line" in bs else None,
        tilt_deg=round(p["tilt"], 2) if "label" in bs else None,
        side=bs,
        top=bt,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photos", default="photos")
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="ģenerēt tikai norādītās kopas")
    a = ap.parse_args()
    jobs = [
        (*j, a.photos, a.out) for j in plan() if not a.only or j[0] in a.only
    ]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(make, jobs, chunksize=8))
    for name in {r["set"] for r in rows}:
        part = [r for r in rows if r["set"] == name]
        (Path(a.out) / name / "annotations.json").write_text(
            json.dumps(part, ensure_ascii=False, indent=1), "utf-8"
        )
        print(name, len(part), "pāri")


if __name__ == "__main__":
    main()
