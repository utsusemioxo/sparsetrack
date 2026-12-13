"""Summarize basic QAIRT 2.48 profiles. Execution events are nested, not additive."""
import csv
from pathlib import Path
from statistics import mean, median
import sys

MODULES = ("image_encoder", "memory_attention", "mask_decoder", "memory_encoder")


def summarize(folder):
    times = {}
    rows = []
    for name in MODULES:
        with (folder / f"{name}.csv").open() as f:
            events = [r for r in csv.reader(f, skipinitialspace=True)
                      if len(r) == 7 and r[1] == "EXECUTE" and r[3:6] == ["US", "BACKEND", "ROOT"]]

        def samples(label):
            data = [float(r[2]) / 1000 for r in events if r[6] == label]
            if len(data) != 110:
                raise ValueError(f"{name}: expected 110 {label} events, got {len(data)}")
            return data[10:]

        latency = samples("QNN (execute) time")
        htp = samples("Accelerator (execute excluding wait) time")
        times[name] = mean(latency)
        rows.append([name, mean(latency), median(latency), sorted(latency)[94], mean(htp)])
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["module", "mean_ms", "p50_ms", "p95_ms", "accelerator_excl_wait_ms"])
        writer.writerows(rows)
    for name, *values in rows:
        print(name, *(round(v, 3) for v in values))
    base = sum(times[m] for m in MODULES[:3])
    for stride in (1, 5):
        ms = base + times["memory_encoder"] / stride
        print(f"Estimated stride {stride}: {ms:.3f} ms, {1000/ms:.2f} FPS")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
