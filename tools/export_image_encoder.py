# SPDX-License-Identifier: Apache-2.0
# Portions adapted from Hugging Face Transformers (EdgeTAM Video).
# Copyright 2025 the HuggingFace Team. All rights reserved.
# Modified by SparseTrack contributors. See THIRD_PARTY_NOTICES.md for changes.
"""Export EdgeTAM's projected FPN outputs, before memory conditioning."""
import argparse
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from sparsetrack import RESOLUTIONS, load

OUTPUTS = ["high_res_0", "high_res_1", "image_embedding"]


class _OnnxGelu(torch.autograd.Function):
    # The legacy exporter otherwise decomposes GELU into Erf and arithmetic.
    @staticmethod
    def forward(ctx, x):
        return torch.nn.functional.gelu(x)

    @staticmethod
    def symbolic(g, x):
        return g.op("Gelu", x).setType(x.type())


class NativeGelu(torch.nn.Module):
    def forward(self, x):
        return _OnnxGelu.apply(x)


class HtpGelu(torch.nn.Module):
    """Tanh-approximate GELU via sigmoid(2z), avoiding the HTP Erf path."""

    def forward(self, x):
        return x * torch.sigmoid(1.5957691216 * x * (1 + 0.044715 * x * x))


class ImageEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vision = model.vision_encoder
        self.proj0 = model.mask_decoder.conv_s0
        self.proj1 = model.mask_decoder.conv_s1

    def forward(self, pixels):
        features = self.vision(pixels, return_dict=True).fpn_hidden_states
        return self.proj0(features[0]), self.proj1(features[1]), features[2]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--htp-gelu", action="store_true",
                        help="Use a sigmoid implementation of approximate GELU for HTP")
    parser.add_argument("--model", default="models/hf")
    parser.add_argument("--video", default="third_party/edgetam/examples/13_butterfly.mp4")
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=512)
    args = parser.parse_args()
    n = args.resolution
    root = Path("outputs/qnn") / str(n)
    root.mkdir(parents=True, exist_ok=True)
    model, processor = load(args.model, "cpu", resolution=n)
    path = root / "image_encoder.onnx"
    encoder = deepcopy(ImageEncoder(model)).eval()
    activation = HtpGelu if args.htp_gelu else NativeGelu
    count = 0
    for name, layer in list(encoder.named_modules()):
        if isinstance(layer, torch.nn.GELU):
            encoder.set_submodule(name, activation())
            count += 1
    torch.onnx.export(encoder, torch.zeros(1, 3, n, n), path, input_names=["pixels"],
                      output_names=OUTPUTS, opset_version=18 if args.htp_gelu else 20, dynamo=False)
    onnx.checker.check_model(str(path))
    if not args.htp_gelu:
        ops = [node.op_type for node in onnx.load(path).graph.node]
        if not count or ops.count("Gelu") != count or "Erf" in ops:
            raise RuntimeError("Expected native ONNX Gelu throughout Image Encoder")
        print(f"Exported {count} native Gelu nodes")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    video = cv2.VideoCapture(args.video)
    try:
        for i in range(2):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Need two frames from {args.video}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pixels = processor(images=rgb, return_tensors="pt").pixel_values
            reference = model.get_image_features(pixels)
            position = reference.fpn_position_encoding[-1].numpy()
            actual = session.run(OUTPUTS, {"pixels": pixels.numpy()})
            for name, seq, output, scale in zip(
                OUTPUTS, reference.fpn_hidden_states, actual, (4, 8, 16), strict=True
            ):
                expected = seq.permute(1, 2, 0).reshape(1, -1, n // scale, n // scale).numpy()
                diff = np.abs(expected - output)
                print(i, name, output.shape, "max_abs", diff.max(), "mean_abs", diff.mean())
                if args.htp_gelu:
                    cosine = np.vdot(output, expected) / (np.linalg.norm(output) * np.linalg.norm(expected))
                    print("cosine vs original HF", cosine)
                    if not cosine >= 0.999:
                        raise ValueError(f"{name}: GELU approximation deviates from HF")
                else:
                    np.testing.assert_allclose(output, expected, atol=1e-3, rtol=1e-4, equal_nan=False)
                if i == 0:
                    np.save(root / f"{name}.npy", expected)
            if i == 0:
                # Position depends only on the spatial grid. Save in HF sequence layout.
                initial_position = position
                np.save(root / "vision_position.npy", position)
                pixels.numpy().tofile(root / "pixels_nchw.raw")
            else:
                np.testing.assert_array_equal(initial_position, position)
    finally:
        video.release()


if __name__ == "__main__":
    main()
