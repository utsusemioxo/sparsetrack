"""生成独立的 HF 参考掩码，仅用于离线评估，不传给设备。"""
from pathlib import Path
import numpy as np
import torch
from sparsetrack import load

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/p1"
DATA = ROOT / "outputs/qnn/512"


@torch.inference_mode()
def reference():
    torch.set_num_threads(4)
    model, processor = load(str(ROOT / "models/hf"), "cpu", memory_stride=5, resolution=512)
    session = processor.init_video_session(inference_device="cpu")
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
        input_points=[[[[544, 328]]]], input_labels=[[[1]]], original_size=(720, 1280))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "hf.bits.tmp").open("wb") as f:
        for i in range(300):
            x = np.fromfile(DATA / f"gelu_video/inputs/{i}.raw", np.float32)
            pred = model(inference_session=session, frame_idx=i, frame=torch.from_numpy(x.reshape(3, 512, 512)))
            mask = processor.post_process_masks([pred.pred_masks], [(720, 1280)])[0]
            np.packbits(mask.squeeze().numpy() > 0).tofile(f)
            session.processed_frames.pop(i)
            session.frames_tracked_per_obj[0].pop(i, None)
            session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(i - 30, None)
    (OUT / "hf.bits.tmp").replace(OUT / "hf.bits")


if __name__ == "__main__":
    reference()
