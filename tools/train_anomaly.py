"""PatchCore atmiņas banku izveide etiķetei un kroņkorķim un eksports ONNX formātā.

Izmanto tikai attēlus bez defektiem. Izgriezumus veido ar apmācīto objektu noteikšanas modeli,
lai tie būtu tādi paši kā prototipa darbībā.

Lietošana:
    python tools/train_anomaly.py --data data --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspector import config  # noqa: E402
from inspector.crops import crop  # noqa: E402
from inspector.detector import Detector  # noqa: E402
from inspector.source import PairSource  # noqa: E402


class Exported(torch.nn.Module):
    """PatchCore kopā ar ImageNet normalizāciju; ieeja ir RGB attēls robežās no 0 līdz 1."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        """Vērtējums kā Anomalib, bet karte paliek pazīmju izmērā (32 × 32).

        Pilna izmēra karti lēmumam neizmanto, un tās aprēķins ir lēns.
        """
        net = self.core
        parts = net.feature_extractor((x - self.mean) / self.std)
        parts = {k: net.feature_pooler(v) for k, v in parts.items()}
        emb = net.generate_embedding(parts)
        h, w = emb.shape[-2:]
        flat = net.reshape_embedding(emb)
        dist, near = net.nearest_neighbors(embedding=flat, n_neighbors=1)
        score = net.compute_anomaly_score(
            dist.reshape(1, -1), near.reshape(1, -1), flat
        )
        return score, dist.reshape(1, 1, h, w)


def collect(cfg, folder) -> dict[str, np.ndarray]:
    det = Detector(cfg.path("detector"), cfg.detector["confidence"])
    size, margin = cfg.anomaly["input_size"], cfg.anomaly["margin"]
    out = {"label": [], "cap": []}
    for pair in PairSource(folder):
        for name, img in (("label", pair.side), ("cap", pair.top)):
            d = det.detect(img).get(name)
            if d is None:
                print(f"brīdinājums: {pair.id} attēlā nav atrasts {name}")
                continue
            out[name].append(crop(img, d, size, margin[name])[..., ::-1])
    return {k: np.stack(v) for k, v in out.items()}


def build(
    crops: np.ndarray,
    ratio: float,
    backbone: str,
    weights: str | None,
    seed: int = 1,
):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    torch.manual_seed(seed)
    core = PatchcoreModel(
        layers=("layer2", "layer3"),
        backbone=backbone,
        pre_trained=weights is None,
        num_neighbors=9,
    )
    if weights:  # svari no lokālas datnes (bez interneta)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        net = core.feature_extractor.feature_extractor
        own = net.state_dict()
        net.load_state_dict(
            {k: v for k, v in state.items() if k in own}, strict=True
        )
    model = Exported(core)
    model.train()
    core.feature_extractor.eval()
    x = torch.from_numpy(crops.copy()).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        for i in range(0, len(x), 16):
            core((x[i : i + 16] - model.mean) / model.std)
        core.subsample_embedding(ratio)
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--ratio",
        type=float,
        default=0.01,
        help="atmiņas bankas daļa (coreset)",
    )
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument(
        "--backbone-weights",
        help="lokāla svaru datne; bez tās svarus lejupielādē timm",
    )
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    cfg = config.load(a.config)
    crops = collect(cfg, Path(a.data) / "train")
    size = cfg.anomaly["input_size"]
    for name, x in crops.items():
        t = time.time()
        model = build(x, a.ratio, a.backbone, a.backbone_weights)
        path = cfg.path(f"anomaly_{name}")
        path = path.with_name(path.stem + a.suffix + path.suffix)
        torch.onnx.export(
            model,
            torch.zeros(1, 3, size, size),
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["image"],
            output_names=["score", "map"],
        )
        print(
            f"{name}: {len(x)} attēli, banka {tuple(model.core.memory_bank.shape)}, {time.time() - t:.0f} s, {path}"
        )


if __name__ == "__main__":
    main()
