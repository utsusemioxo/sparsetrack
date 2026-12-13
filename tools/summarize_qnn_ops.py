"""Group detailed QAIRT sub-events by exported op names, excluding the first run."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys


def summarize(folder):
    with (folder / "operators.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["module", "op_label", "avg_cycles", "percent_of_reported_cycles"])
        for name in ("image_encoder", "memory_attention"):
            runs = []
            with (folder / f"{name}.csv").open() as data:
                for row in csv.reader(data, skipinitialspace=True):
                    if len(row) != 7 or row[1] != "EXECUTE":
                        continue
                    if row[3:6] == ["US", "NETRUN", "ROOT"]:
                        runs.append(Counter())
                    if row[3:6] == ["CYCLES", "BACKEND", "SUB-EVENT"]:
                        match = re.search(r"/([A-Za-z]+)(?:_\d+)?:OpId_", row[6])
                        label = match.group(1) if match else "Other"
                        if label == "Sigmoid" and "/act" in row[6]:
                            label = "Sigmoid (GELU)"
                        runs[-1][label] += int(row[2])
            if len(runs) != 6 or not all(runs):
                raise ValueError(f"{name}: expected six detailed runs with cycle counts")
            counts = sum(runs[1:], Counter())
            for op, cycles in counts.most_common():
                pct = 100 * cycles / sum(counts.values())
                writer.writerow([name, op, cycles / 5, pct])
                print(name, op, f"{pct:.2f}%")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
