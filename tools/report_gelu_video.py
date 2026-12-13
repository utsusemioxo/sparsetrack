"""Produce per-video consistency metrics and a frame-aligned comparison."""
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_gelu_video import ROOT

NAMES = ("native", "sigmoid")
COLORS = ("#be3522", "#136cb2")
LABELS = ("Native GELU", "Sigmoid GELU")
FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19)


def chart(rows):
    image = Image.new("RGB", (1400, 510), "white")
    draw = ImageDraw.Draw(image)
    draw.text((80, 20), "Mask IoU vs HF FP32    /    512 px, stride 5    /    Butterfly", "#152139", font=FONT)
    for i, value in enumerate(np.arange(0, 1.01, 0.2)):
        y = 430 - i * 70
        draw.line((80, y, 1336, y), "#dee4ea", 1)
        draw.text((65, y), f"{value:.1f}", "#546077", font=FONT, anchor="rm")
    def x(frame):
        return 80 + frame * 1256 / 299
    for frame in (0, 50, 100, 150, 200, 250, 299):
        draw.text((x(frame), 448), str(frame), "#546077", font=FONT, anchor="mt")
    for idx, name in enumerate(NAMES):
        color = COLORS[idx]
        draw.text((900 + 210 * idx, 20), LABELS[idx], color, font=FONT)
        prev = None
        for r in rows[name]:
            if not r["iou"]:
                prev = None
                continue
            point = (x(int(r["frame"])), 430 - 350 * float(r["iou"]))
            if prev is not None:
                draw.line((prev, point), color, 3)
            prev = point
    draw.text((708, 474), "Frame", "#546077", font=FONT, anchor="mt")
    image.save(ROOT / "iou.png")


def montage(rows, indices):
    videos = [cv2.VideoCapture(str(ROOT / f"{v}.mp4")) for v in ("hf", *NAMES)]
    result = Image.new("RGB", (1440, 308 * len(indices)), "#152139")
    draw = ImageDraw.Draw(result)
    for j, i in enumerate(indices):
        for k, cap in enumerate(videos):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(i)
            label = f"HF FP32   /   frame {i}"
            if k:
                score = rows[NAMES[k-1]][i]["iou"]
                label = LABELS[k-1] + (f"   /   IoU {float(score):.3f}" if score else "   /   both empty")
            draw.text((480*k+12, 308*j+8), label, "white", font=FONT)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result.paste(Image.fromarray(rgb).resize((480, 270)), (480*k, 308*j+38))
    for cap in videos:
        cap.release()
    result.save(ROOT / "comparison.jpg", quality=95)


def main():
    rows = {name: [] for name in NAMES}
    with (ROOT / "per_frame.csv").open() as f:
        for row in csv.DictReader(f):
            rows[row["encoder"]].append(row)
    summary = {}
    worst = []
    for name, data in rows.items():
        if [int(r["frame"]) for r in data] != list(range(300)):
            raise ValueError("Incomplete comparison")
        valid = [r for r in data if r["iou"]]
        scores = np.array([float(r["iou"]) for r in valid])
        distances = [float(r["center_px"]) for r in valid if r["center_px"]]
        worst.append(int(valid[scores.argmin()]["frame"]))
        summary[name] = dict(
            mean_iou=float(scores.mean()), median_iou=float(np.median(scores)),
            p05_iou=float(np.percentile(scores, 5)), min_iou=float(scores.min()), worst_frame=worst[-1],
            below_05=int((scores < .5).sum()), below_09=int((scores < .9).sum()),
            hf_empty=sum(int(r["hf_area"]) == 0 for r in data),
            encoder_empty=sum(int(r["area"]) == 0 for r in data), both_empty=len(data)-len(valid),
            mean_center_px=float(np.mean(distances)) if distances else None, center_samples=len(distances),
            mean_embedding_cosine=float(np.mean([float(r["embedding_cosine"]) for r in data])),
        )
    report = json.dumps(summary, indent=2)
    print(report)
    (ROOT / "summary.json").write_text(report + "\n")
    chart(rows)
    montage(rows, sorted(set([0, 150, *worst, 299])))


if __name__ == "__main__":
    main()
