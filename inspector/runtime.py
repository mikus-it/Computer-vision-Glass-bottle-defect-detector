"""Vienota ONNX Runtime sesijas izveide visiem modeļiem (NFP-6)."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort


def session(
    path: str | Path, provider: str = "cpu", threads: int = 0
) -> ort.InferenceSession:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Modeļa datne nav atrasta: {path}")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # gaidīšanas režīmā pavedieni neaizņem kodolus, kas vajadzīgi OpenCV
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    names = ["CPUExecutionProvider"]
    if provider == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "CUDA nav pieejama: uzstādiet onnxruntime-gpu vai lietojiet provider: cpu"
            )
        names.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(path), opt, providers=names)
