import json
import numpy as np

from export_memory_attention import ROOT, CASES


def main():
    report = {}
    for index, frame in enumerate(CASES):
        output = ROOT / "results" / f"Result_{index}" / "conditioned.raw"
        actual = np.fromfile(output, np.float32).astype(np.float64)
        ref = np.load(ROOT / f"ref{frame}.npy").astype(np.float64).ravel()
        cosine = ref @ actual / (np.linalg.norm(ref) * np.linalg.norm(actual))
        report[frame] = dict(cosine=float(cosine), mae=float(abs(ref - actual).mean()))
    print(report)
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(row["cosine"] >= 0.99 for row in report.values()):
        raise SystemExit("HTP cosine similarity below 0.99")


if __name__ == "__main__":
    main()
