"""Compare qnn-net-run float outputs against the first frame's HF reference."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--min-cosine", type=float)
    args = parser.parse_args()
    root = args.root
    results = root / "context/nchw/Result_0"
    metrics = {}
    for name in ("high_res_0", "high_res_1", "image_embedding"):
        ref = np.load(root / f"{name}.npy").astype(np.float64).ravel()
        out = np.fromfile(results / f"{name}.raw", dtype=np.float32).astype(np.float64)
        if ref.shape != out.shape or not np.isfinite(out).all():
            raise ValueError(f"{name}: invalid size or non-finite values")
        scale = np.linalg.norm(ref) * np.linalg.norm(out)
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"{name}: invalid tensor norm")
        metrics[name] = dict(cosine=float(ref @ out / scale), mae=float(np.abs(ref - out).mean()))
    report = json.dumps(metrics, indent=2)
    print(report)
    (root / "context/metrics.json").write_text(report + "\n")
    if args.min_cosine is not None:
        for name, values in metrics.items():
            if values["cosine"] < args.min_cosine:
                raise SystemExit(f"{name}: cosine below {args.min_cosine}")


if __name__ == "__main__":
    main()
