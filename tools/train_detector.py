"""Objektu noteikšanas modeļa apmācība ar pārneses mācīšanos un eksports ONNX formātā.

Apmācībai un validācijai izmanto tikai attēlus bez defektiem. Abi skatpunkti ir vienā datu
kopā, tādēļ viens modelis atrod kroņkorķi, pildījuma līniju un etiķeti sānskatā un kroņkorķi
augšskatā.

Lietošana:
    python tools/train_detector.py --data data --weights yolo26n.pt --epochs 12
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

CLASSES = ("cap", "fill_line", "label")


def to_yolo(root: Path, out: Path, size: int) -> Path:
    """Samazina attēlus līdz apmācības izmēram un pārvērš anotācijas YOLO formātā."""
    for split in ("train", "val"):
        rows = json.loads(
            (root / split / "annotations.json").read_text("utf-8")
        )
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for r in rows:
            for view in ("side", "top"):
                img = cv2.imread(str(root / split / view / f"{r['id']}.jpg"))
                h, w = img.shape[:2]
                s = size / max(h, w)
                name = f"{r['id']}_{view}"
                cv2.imwrite(
                    str(out / "images" / split / f"{name}.jpg"),
                    cv2.resize(
                        img,
                        (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA,
                    ),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                lines = [
                    f"{CLASSES.index(k)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                    f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                    for k, (x0, y0, x1, y1) in r[view].items()
                ]
                (out / "labels" / split / f"{name}.txt").write_text(
                    "\n".join(lines)
                )
    cfg = out / "data.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    cfg.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n"
    )
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--freeze", type=int, default=0, help="nemainīgo tīkla slāņu skaits"
    )
    ap.add_argument("--name", default="detector")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    from ultralytics import YOLO

    cfg = to_yolo(Path(a.data), Path(a.data) / "yolo", a.imgsz)
    model = YOLO(a.weights)
    model.train(
        data=str(cfg),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        freeze=a.freeze or None,
        seed=1,
        workers=1,
        patience=0,
        nbs=16,
        warmup_epochs=2,
        project=str(Path(a.runs).resolve()),
        name=a.name,
        exist_ok=True,
        # tikai reālistiskas izmaiņas (1.3. nodaļa): bez spoguļošanas un apgriešanas
        fliplr=0.0,
        flipud=0.0,
        degrees=2.0,
        translate=0.08,
        scale=0.25,
        mosaic=0.5,
        close_mosaic=4,
        hsv_h=0.01,
        hsv_s=0.35,
        hsv_v=0.35,
        erasing=0.0,
        plots=True,
        verbose=False,
    )
    best = YOLO(str(Path(a.runs) / a.name / "weights" / "best.pt"))
    # nms=None: izeja ir (1, 4 + klases, 8400) bez taisnstūru atlases grafā.
    # YOLO26 otrai izejai (nms=False) īsā apmācībā ticamība bija nestabila.
    onnx = best.export(
        format="onnx",
        imgsz=[a.imgsz, a.imgsz * 3 // 4],  # kameras attēls ir 3 : 4
        opset=17,
        simplify=True,
        device="cpu",
        nms=None,
    )
    Path(a.out).mkdir(exist_ok=True)
    shutil.copy(onnx, Path(a.out) / f"{a.name}.onnx")
    print("saglabāts", Path(a.out) / f"{a.name}.onnx")


if __name__ == "__main__":
    main()
