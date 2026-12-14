# SPDX-License-Identifier: Apache-2.0
# Portions adapted from Hugging Face Transformers (EdgeTAM Video).
# Copyright 2025 the HuggingFace Team. All rights reserved.
# Modified by SparseTrack contributors. See THIRD_PARTY_NOTICES.md for changes.
"""Static EdgeTAM memory attention, 512 input, one object and one head."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from sparsetrack import load

ROOT = Path("outputs/qnn/512/memory_attention")
CASES = (1, 6, 16, 31)
INPUTS = ("vision", "memory", "memory_pos", "bias")
SPATIAL = 7 * 512
TOTAL = SPATIAL + 16 * 4


class Attention(torch.nn.Module):
    def __init__(self, module, vision_position):
        super().__init__()
        # Apply the same orthogonal permutation to Q and K, leaving Q @ K.T
        # invariant. Keep the HF reference untouched and V in its original order.
        self.layers = deepcopy(module.layers)
        order = torch.arange(256).view(128, 2).T.reshape(-1)
        for layer in self.layers:
            for block in (layer.self_attn, layer.cross_attn_image):
                if block.num_attention_heads != 1 or block.head_dim != 256:
                    raise ValueError("Expected one 256-channel attention head")
                for proj in (block.q_proj, block.k_proj):
                    with torch.no_grad():
                        proj.weight.copy_(proj.weight[order])
                        proj.bias.copy_(proj.bias[order])
        self.norm = module.layer_norm
        self.register_buffer("position", vision_position.T.contiguous() * 0.1)
        cos, sin = module.rotary_emb(vision_position, module.position_ids)
        self.register_buffer("cos", cos.reshape(1024, 256))
        self.register_buffer("sin", sin.reshape(1024, 256))
        # Only the second half of each spatial memory receives key RoPE.
        # The 64 object pointer tokens use the identity rotation.
        ck, sk = module.rotary_emb(vision_position, module.position_ids_k)
        for name, values, identity in (("ck", ck, 1.), ("sk", sk, 0.)):
            grid = values.reshape(256, 256)
            slot = torch.cat((torch.full_like(grid, identity), grid))
            self.register_buffer(name, torch.cat((slot.repeat(7, 1), grid.new_full((64, 256), identity))))

        # Bake the sign change into the sine table. Pointer tokens and
        # unrotated channels retain cos=1, sin=0.
        for name in ("cos", "sin", "ck", "sk"):
            table = getattr(self, name)[:, order].contiguous()
            if name in ("sin", "sk"):
                table[:, :128].neg_()
            setattr(self, name, table)

    @staticmethod
    def rotate(x, cos, sin):
        even, odd = x.split(128, dim=-1)
        return x * cos + torch.cat((odd, even), dim=-1) * sin

    def attend(self, block, x, memory=None, pos=None, bias=None):
        q = self.rotate(block.q_proj(x), self.cos, self.sin)
        if memory is None:
            k = self.rotate(block.k_proj(x), self.cos, self.sin)
            v = block.v_proj(x)
        else:
            k = self.rotate(block.k_proj(memory + pos), self.ck, self.sk)
            v = block.v_proj(memory)
        scores = (q @ k.T) * block.scaling
        if bias is not None:
            scores = scores + bias
        return block.o_proj(scores.softmax(-1) @ v)

    def forward(self, vision, memory, memory_pos, bias):
        x = (vision.reshape(256, 1024) + self.position).T
        for layer in self.layers:
            x = x + self.attend(layer.self_attn, layer.layer_norm1(x))
            x = x + self.attend(layer.cross_attn_image, layer.layer_norm2(x), memory, memory_pos, bias)
            x = x + layer.mlp(layer.layer_norm3(x))
        return self.norm(x).T.reshape(1, 256, 32, 32)


def pack(kwargs):
    spatial = kwargs["num_spatial_memory_tokens"] * 512
    pointers = kwargs["num_object_pointer_tokens"]
    bias = torch.full((1, TOTAL), -10000.)
    bias[:, :spatial] = 0
    bias[:, SPATIAL:SPATIAL + pointers] = 0

    def pad(value):
        result = value.new_zeros(TOTAL, 64)
        result[:spatial] = value[:spatial, 0]
        result[SPATIAL:SPATIAL + pointers] = value[spatial:, 0]
        return result

    vision = kwargs["current_vision_features"][:, 0].T.reshape(1, 256, 32, 32)
    return vision, pad(kwargs["memory"]), pad(kwargs["memory_posision_embeddings"]), bias


@torch.no_grad()
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    model, processor = load("models/hf", "cpu", memory_stride=5, resolution=512)
    session = processor.init_video_session(inference_device="cpu")
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
        input_points=[[[[544, 328]]]], input_labels=[[[1]]], original_size=(720, 1280))
    samples = []

    def capture(module, args, kwargs, output):
        if i in CASES:
            samples.append((pack(kwargs), kwargs["current_vision_position_embeddings"][:, 0],
                            output.reshape(1024, 256).T.reshape(1, 256, 32, 32)))

    hook = model.memory_attention.register_forward_hook(capture, with_kwargs=True)
    video = cv2.VideoCapture("third_party/edgetam/examples/13_butterfly.mp4")
    try:
        for i in range(max(CASES) + 1):
            ok, image = video.read()
            if not ok:
                raise RuntimeError(f"Cannot read frame {i}")
            pixels = processor(images=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), return_tensors="pt")
            model(inference_session=session, frame_idx=i, frame=pixels.pixel_values[0])
    finally:
        video.release()
        hook.remove()

    wrapper = Attention(model.memory_attention, samples[0][1]).eval()
    path = ROOT / "memory_attention.onnx"
    torch.onnx.export(wrapper, samples[0][0], path, input_names=list(INPUTS),
                      output_names=["conditioned"], opset_version=18, dynamo=False)
    onnx.checker.check_model(str(path))
    if any(node.op_type == "Gather" for node in onnx.load(path).graph.node):
        raise RuntimeError("Unexpected Gather in static memory attention graph")
    runtime = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    lines = []
    for idx, (inputs, position, expected) in zip(CASES, samples, strict=True):
        torch.testing.assert_close(position, samples[0][1])
        data = {k: v.numpy() for k, v in zip(INPUTS, inputs, strict=True)}
        actual = runtime.run(None, data)[0]
        print(idx, "valid tokens", int((inputs[-1] == 0).sum()), "max error", abs(actual - expected.numpy()).max())
        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-3, rtol=1e-4, equal_nan=False)
        np.save(ROOT / f"ref{idx}.npy", expected.numpy())
        for key, value in data.items():
            value.tofile(ROOT / f"{key}{idx}.raw")
        lines.append(" ".join(f"{key}:={key}{idx}.raw" for key in INPUTS))
    (ROOT / "inputs.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
