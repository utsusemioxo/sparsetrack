# SPDX-License-Identifier: Apache-2.0
# Portions adapted from Hugging Face Transformers (EdgeTAM Video).
# Copyright 2025 the HuggingFace Team. All rights reserved.
# Modified by SparseTrack contributors. See THIRD_PARTY_NOTICES.md for changes.
"""Fixed-shape 512 decoder and memory writer, with HF inputs captured at frames 0 and 5."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from export_image_encoder import HtpGelu
from sparsetrack import load

ROOT = Path("outputs/qnn/512")
NAMES = {
    "mask_decoder": (["conditioned", "high_res_0", "high_res_1", "prompt"],
                     ["masks", "scores", "pointers", "presence"]),
    "memory_encoder": (["vision", "mask_for_mem"], ["memory_features"]),
}


class Decoder(torch.nn.Module):
    def __init__(self, model, kwargs):
        super().__init__()
        self.decoder = model.mask_decoder
        self.projection = model.object_pointer_proj
        self.register_buffer("pos", kwargs["image_positional_embeddings"].contiguous())
        self.register_buffer("dense", kwargs["dense_prompt_embeddings"][:, :, :1, :1].clone())

    def forward(self, conditioned, high_res_0, high_res_1, prompt):
        masks, scores, tokens, presence = self.decoder(
            conditioned, self.pos, prompt, self.dense, True, [high_res_0, high_res_1]
        )
        return masks.squeeze(1), scores.reshape(1, 3), self.projection(tokens).reshape(3, 256), presence.reshape(1, 1)


class Writer(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.memory_encoder
        self.perceiver = model.spatial_perceiver

    def forward(self, vision, mask_for_mem):
        features, position = self.encoder(vision, mask_for_mem)
        return self.perceiver(features, position)[0]


def export(name, wrapper, samples):
    root = ROOT / name
    root.mkdir(exist_ok=True, parents=True)
    inputs, outputs = NAMES[name]
    path = root / f"{name}.onnx"
    wrapper = deepcopy(wrapper).eval()
    for key, mod in list(wrapper.named_modules()):
        if isinstance(mod, torch.nn.GELU):
            wrapper.set_submodule(key, HtpGelu())
    torch.onnx.export(wrapper, samples[0][0], path, opset_version=18, dynamo=False,
                      input_names=inputs, output_names=outputs)
    onnx.checker.check_model(str(path))
    runtime = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    lines = []
    for i, (args, refs) in enumerate(samples):
        data = {k: x.numpy() for k, x in zip(inputs, args, strict=True)}
        actual = runtime.run(outputs, data)
        for key, value in data.items():
            value.tofile(root / f"{key}{i}.raw")
        lines.append(" ".join(f"{k}:={k}{i}.raw" for k in inputs))
        for key, out, ref in zip(outputs, actual, refs, strict=True):
            target = ref.numpy().reshape(out.shape)
            np.save(root / f"{key}{i}.npy", target)
            np.testing.assert_allclose(out, target, atol=0.1, rtol=0.02, equal_nan=False)
            print(name, i, key, out.shape, abs(out - target).max())
    (root / "inputs.txt").write_text("\n".join(lines) + "\n")


@torch.no_grad()
def main():
    model, processor = load("models/hf", "cpu", memory_stride=5, resolution=512)
    session = processor.init_video_session(inference_device="cpu")
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
        input_points=[[[[544, 328]]]], input_labels=[[[1]]], original_size=(720, 1280))
    dec, mem, context = [], [], []

    def capture_decoder(module, args, kw, out):
        if i in (0, 5):
            context.append(kw)
            masks, scores, tokens, presence = out
            data = (kw["image_embeddings"], *kw["high_resolution_features"], kw["sparse_prompt_embeddings"])
            dec.append((data, (masks, scores, model.object_pointer_proj(tokens), presence)))

    hooks = [model.mask_decoder.register_forward_hook(capture_decoder, with_kwargs=True),
             model.memory_encoder.register_forward_pre_hook(lambda mod, args: mem.append(args))]
    video = cv2.VideoCapture("third_party/edgetam/examples/13_butterfly.mp4")
    writes = []
    try:
        for i in range(6):
            ok, frame = video.read()
            if not ok:
                raise RuntimeError("Missing sample video frame")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            model(inference_session=session, frame_idx=i, frame=processor(images=rgb, return_tensors="pt").pixel_values[0])
            if i in (0, 5):
                bank = session.output_dict_per_obj[0]
                state = bank["cond_frame_outputs" if not i else "non_cond_frame_outputs"][i]
                writes.append((mem[-1], (state["maskmem_features"],)))
                if not i:
                    pos = state["maskmem_pos_enc"]
                else:
                    torch.testing.assert_close(pos, state["maskmem_pos_enc"])
    finally:
        video.release()
        for hook in hooks:
            hook.remove()
    np.save(ROOT / "memory_position.npy", pos.numpy())
    np.save(ROOT / "memory_temporal.npy", model.memory_temporal_positional_encoding.detach().numpy())
    np.save(ROOT / "no_memory.npy", model.no_memory_embedding.detach().numpy())
    np.save(ROOT / "no_object.npy", model.no_object_pointer.detach().numpy())
    export("mask_decoder", Decoder(model, context[0]), dec)
    export("memory_encoder", Writer(model), writes)


if __name__ == "__main__":
    main()
