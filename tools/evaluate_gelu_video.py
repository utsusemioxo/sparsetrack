"""Compare independent sparse trackers, changing only the encoder features."""
import csv
from contextlib import ExitStack

import cv2
import numpy as np
import torch

from prepare_gelu_video import ROOT, VIDEO
from sparsetrack import load

VARIANTS = ("hf", "native", "sigmoid")
OUTPUTS = ("high_res_0", "high_res_1", "image_embedding")


def center(mask):
    moments = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    size = moments["m00"]
    return np.array([moments["m10"], moments["m01"]]) / size if size else None


def read_features(name, index, reference):
    path = ROOT / name / f"Result_{index}"
    features = []
    for key, ref in zip(OUTPUTS, reference, strict=True):
        x = np.fromfile(path / f"{key}.raw", np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite output in {path}")
        features.append(torch.from_numpy(x).view(1, ref.shape[-1], -1).permute(2, 0, 1).reshape_as(ref))
    return features


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model, processor = load("models/hf", "cpu", memory_stride=5, resolution=512)
    history = max(5 * (model.num_maskmem - 1), model.config.max_object_pointers_in_encoder)
    sessions, writers = {}, {}
    with ExitStack() as stack:
        cap = cv2.VideoCapture(VIDEO)
        stack.callback(cap.release)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        for name in VARIANTS:
            session = processor.init_video_session(inference_device="cpu")
            processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
                input_points=[[[[544, 328]]]], input_labels=[[[1]]], original_size=(h, w))
            sessions[name] = session
            writer = cv2.VideoWriter(str(ROOT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not writer.isOpened():
                raise OSError(name)
            stack.callback(writer.release)
            writers[name] = writer
        f = stack.enter_context((ROOT / "per_frame.csv").open("w", newline=""))
        table = csv.writer(f)
        table.writerow(["frame", "encoder", "hf_area", "area", "iou", "center_px", "embedding_cosine"])
        for i in range(300):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing frame {i}")
            pixels = torch.from_numpy(np.fromfile(ROOT / "inputs" / f"{i}.raw", np.float32)).view(1, 3, 512, 512)
            hf = model.get_image_features(pixels)
            reference = hf.fpn_hidden_states
            for name, session in sessions.items():
                features = reference if name == "hf" else read_features(name, i, reference)
                session.cache.cache_vision_features(i, dict(vision_feats=features,
                    vision_pos_embeds=hf.fpn_position_encoding))
                pred = model(inference_session=session, frame_idx=i, frame=pixels[0])
                mask = processor.post_process_masks([pred.pred_masks], [(h, w)])[0].squeeze().numpy() > 0
                session.processed_frames.pop(i)
                session.frames_tracked_per_obj[0].pop(i, None)
                session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(i - history, None)
                overlay = frame.copy()
                overlay[mask] = overlay[mask] * .5 + [0, 0, 127.5]
                writers[name].write(overlay)
                if name == "hf":
                    baseline = mask
                    centroid = center(mask)
                    continue
                union = np.count_nonzero(mask | baseline)
                iou = np.count_nonzero(mask & baseline) / union if union else None
                current = center(mask)
                distance = np.linalg.norm(current - centroid) if current is not None and centroid is not None else None
                cosine = torch.cosine_similarity(features[-1].flatten(), reference[-1].flatten(), dim=0)
                table.writerow([i, name, baseline.sum(), mask.sum(), iou, distance, cosine.item()])
            if i % 25 == 0:
                f.flush()
                print(i, flush=True)


if __name__ == "__main__":
    main()
