"""Compare standalone HTP outputs with captured HF decoder and memory outputs."""
import json
import numpy as np
from export_video_heads import ROOT, NAMES


def main():
    passed = True
    for name, (_, outputs) in NAMES.items():
        root = ROOT / name
        report = {}
        for i in (0, 1):
            row = report[str(i)] = {}
            values = {}
            for key in outputs:
                ref = np.load(root / f"{key}{i}.npy").astype(np.float64)
                raw = root / "results" / f"Result_{i}" / f"{key}.raw"
                y = np.fromfile(raw, np.float32).astype(np.float64).reshape(ref.shape)
                values[key] = (ref, y)
                cosine = np.vdot(ref, y) / (np.linalg.norm(ref) * np.linalg.norm(y))
                row[key] = dict(cosine=float(cosine), mae=float(abs(ref - y).mean()))
                passed &= bool(cosine >= 0.99)
            if name == "mask_decoder":
                a, b = [scores.argmax() for scores in values["scores"]]
                x, y = values["masks"]
                x, y = x[0, a] > 0, y[0, b] > 0
                row["selected_iou"] = float((x & y).sum() / max(1, (x | y).sum()))
                passed &= bool(a == b and row["selected_iou"] >= 0.99)
        print(name, report)
        (root / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("Check decoder candidate selection, IoU and cosine thresholds")


if __name__ == "__main__":
    main()
