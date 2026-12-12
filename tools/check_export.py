"""Feed ONNX outputs back into the next step and check the exported fixture."""
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    root = Path("outputs/mobile")
    history = []
    for i in range(4):
        if i < 3:
            session = ort.InferenceSession(str(root / f"step{i}.onnx"), providers=["CPUExecutionProvider"])
        inputs = [np.fromfile(root / f"frame{i}.raw", np.float32)]
        inputs.extend(history or [np.fromfile(root / "point.raw", np.float32)])
        feed = {
            spec.name: value.reshape(spec.shape)
            for spec, value in zip(session.get_inputs(), inputs, strict=True)
        }
        logits, *state = session.run(None, feed)
        history = history[:3] + state
        reference = np.fromfile(root / f"ref{i}.raw", np.float32).reshape(logits.shape)
        np.testing.assert_array_less(np.abs(logits - reference), 0.1)
        mask, expected = logits > 0, reference > 0
        union = np.count_nonzero(mask | expected)
        iou = np.count_nonzero(mask & expected) / union if union else 0
        print(f"frame {i} IoU {iou:.6f}")
        if iou < 0.99:
            raise ValueError("Mask mismatch or empty reference")


if __name__ == "__main__":
    main()
