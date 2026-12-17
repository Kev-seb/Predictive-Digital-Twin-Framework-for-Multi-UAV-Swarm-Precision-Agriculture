"""
Export the rice-disease classifier for edge devices (drone companion computer, Jetson, phone).

    python scripts/export_edge.py                       # -> models/edge/rice_disease_effb0.onnx (+ .json)
    python scripts/export_edge.py --check 200           # also time CPU inference

The ONNX file runs with ONNX Runtime anywhere (CPU, CUDA, DirectML). On a
Jetson, build a TensorRT engine from it there (half precision):

    trtexec --onnx=rice_disease_effb0.onnx --saveEngine=rice_disease_effb0_fp16.engine --fp16

The export is checked against PyTorch on random inputs (max |difference| in
the class probabilities), and the metadata file carries the class names and
the input normalisation, so the edge code needs no PyTorch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "models" / "edge"


def export(out_dir: Path = OUT, opset: int = 17) -> Path:
    import torch
    from src.ai_engine import leaf_disease as ld
    m, ck, _ = ld._load()
    m = m.to("cpu").eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rice_disease_effb0.onnx"
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(m, x, str(path), input_names=["image"], output_names=["logits"], opset_version=opset,
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    meta = {"classes": ck["classes"], "normalize": ck["normalize"], "input": [None, 3, 224, 224],
            "preprocess": "resize shorter side to 256, centre-crop 224, RGB 0-1, normalise", "opset": opset,
            "source": "models/disease/rice_disease_effb0.pt"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def check(path: Path, n: int = 8) -> dict:
    import onnxruntime as ort
    import torch
    from src.ai_engine import leaf_disease as ld
    m, _, _ = ld._load()
    m = m.to("cpu").eval()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).normal(size=(n, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        ref = torch.softmax(m(torch.from_numpy(x)), 1).numpy()
    got = sess.run(None, {"image": x})[0]
    got = np.exp(got - got.max(1, keepdims=True))
    got /= got.sum(1, keepdims=True)
    return {"max_prob_diff": float(np.abs(ref - got).max()), "same_top1": bool((ref.argmax(1) == got.argmax(1)).all())}


def bench(path: Path, runs: int = 100) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).normal(size=(1, 3, 224, 224)).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"image": x})
    t = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"image": x})
    ms = (time.perf_counter() - t) / runs * 1000
    return {"cpu_ms_per_image": round(ms, 2), "images_per_s": round(1000 / ms, 1),
            "size_mb": round(path.stat().st_size / 1e6, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=100, help="benchmark runs (0 = skip)")
    a = ap.parse_args()
    p = export()
    res = {"file": str(p.relative_to(ROOT)), **check(p)}
    if a.check:
        res.update(bench(p, a.check))
    meta = json.loads(p.with_suffix(".json").read_text())
    meta["verification"] = res
    p.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
