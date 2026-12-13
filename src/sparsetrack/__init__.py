import argparse
from pathlib import Path

import cv2
import torch
from transformers import EdgeTamVideoModel, Sam2VideoProcessor

from .sparse_edgetam import SparseEdgeTamVideoModel


RESOLUTIONS = (512, 768, 1024)


def load(path, device, memory_stride=1, resolution=1024):
    if memory_stride < 1:
        raise ValueError("memory_stride must be positive")
    cls = EdgeTamVideoModel if memory_stride == 1 else SparseEdgeTamVideoModel
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {RESOLUTIONS}")
    config = cls.config_class.from_pretrained(path)
    config.image_size = config.prompt_encoder_config.image_size = resolution
    config.memory_attention_rope_feat_sizes = [resolution // 16] * 2
    config.vision_config.backbone_feature_sizes = [[resolution // k] * 2 for k in (4, 8, 16)]
    model = cls.from_pretrained(path, config=config, attn_implementation="eager").eval().to(device)
    if memory_stride > 1:
        model.memory_stride = memory_stride
    processor = Sam2VideoProcessor.from_pretrained(path)
    processor.target_size = resolution
    processor.image_processor.size = {"height": resolution, "width": resolution}
    return model, processor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--point", nargs=2, type=int, required=True)
    parser.add_argument("--model", default="models/hf")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=1024)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--output", type=Path, default=Path("outputs/track.mp4"))
    parser.add_argument("--memory-stride", type=int, default=1,
                        help="Write spatial memory every N frames (default: 1)")
    args = parser.parse_args()
    if args.memory_stride < 1:
        parser.error("--memory-stride must be positive")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.video.resolve() == args.output.resolve():
        parser.error("Choose a separate output file")
    cap = cv2.VideoCapture(str(args.video))
    ok, frame = cap.read()
    if not ok:
        parser.error("Cannot read video")
    h, w = frame.shape[:2]
    x, y = args.point
    if not (0 <= x < w and 0 <= y < h):
        parser.error("Point outside frame")
    model, processor = load(args.model, args.device, args.memory_stride, args.resolution)
    session = processor.init_video_session(inference_device=args.device)
    processor.add_inputs_to_inference_session(
        session, frame_idx=0, obj_ids=1, input_points=[[[[x, y]]]],
        input_labels=[[[1]]], original_size=(h, w),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
    if not writer.isOpened():
        raise OSError(args.output)
    history = max((model.num_maskmem - 1) * args.memory_stride,
                  model.config.max_object_pointers_in_encoder)
    i = 0
    try:
        while ok and (args.frames is None or i < args.frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pixels = processor(images=rgb, return_tensors="pt").pixel_values[0]
            out = model(inference_session=session, frame_idx=i, frame=pixels.to(args.device))
            mask = processor.post_process_masks([out.pred_masks.cpu()], [(h, w)])[0].squeeze().numpy() > 0
            frame[mask] = frame[mask] * .5 + [0, 0, 127.5]
            writer.write(frame)
            session.processed_frames.pop(i)
            session.frames_tracked_per_obj[0].pop(i, None)
            session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(i - history, None)
            print(i, args.device, int(mask.sum()), flush=True)
            i += 1
            ok, frame = cap.read()
    finally:
        writer.release()
        cap.release()
