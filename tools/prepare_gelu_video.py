"""Prepare the butterfly clip for repeated QNN encoder runs."""
from pathlib import Path

import cv2
import torch
from transformers import Sam2VideoProcessor

ROOT = Path("outputs/qnn/512/gelu_video")
VIDEO = "third_party/edgetam/examples/13_butterfly.mp4"


def main():
    torch.set_num_threads(4)
    p = Sam2VideoProcessor.from_pretrained("models/hf")
    p.target_size = 512
    p.image_processor.size = {"height": 512, "width": 512}
    cap = cv2.VideoCapture(VIDEO)
    inputs = ROOT / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    with (inputs / "frames.txt").open("w") as f:
        for i in range(300):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {i}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            x = p(images=rgb, return_tensors="pt").pixel_values
            x.numpy().tofile(inputs / f"{i}.raw")
            print(f"{i}.raw", file=f)
    cap.release()


if __name__ == "__main__":
    main()
