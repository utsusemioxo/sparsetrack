"""Export fixed-shape conditioning, first propagation and recurrent graphs."""
from pathlib import Path
import cv2
import torch
from sparsetrack import load

STATE = ["maskmem_features", "maskmem_pos_enc", "object_pointer"]
ROOT = Path("outputs/mobile")


class Step(torch.nn.Module):
    def __init__(self, model, processor, index):
        super().__init__()
        self.model = model
        self.processor = processor
        self.index = index

    def forward(self, pixels, *args):
        session = self.processor.init_video_session()
        session.obj_id_to_idx(1)
        bank = session.output_dict_per_obj[0]
        if self.index == 0:
            session.obj_with_new_inputs = [1]
            session.add_point_inputs(0, 0, dict(point_coords=args[0], point_labels=torch.ones(1, 1, 1, dtype=torch.long)))
        else:
            bank["cond_frame_outputs"][0] = dict(zip(STATE, args[:3]))
            if self.index == 2:
                bank["non_cond_frame_outputs"][1] = dict(zip(STATE, args[3:]))
        result = self.model(inference_session=session, frame_idx=self.index, frame=pixels)
        data = bank["non_cond_frame_outputs" if self.index else "cond_frame_outputs"][self.index]
        return (result.pred_masks, *(data[k] for k in STATE))


@torch.no_grad()
def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    model, processor = load("models/hf", "cpu")
    video = cv2.VideoCapture("third_party/edgetam/examples/13_butterfly.mp4")
    history = []
    for i in range(4):
        frame = cv2.cvtColor(video.read()[1], cv2.COLOR_BGR2RGB)
        pixels = processor(images=frame, return_tensors="pt").pixel_values[0]
        pixels.numpy().tofile(ROOT / f"frame{i}.raw")
        step = Step(model, processor, min(i, 2)).eval()
        point = torch.tensor([[[[544 * 1024 / 1280, 328 * 1024 / 720]]]])
        args = (pixels, *history) if i else (pixels, point)
        names = ["pixels"] + ([f"s{k}" for k in range(len(history))] if i else ["point"])
        result = step(*args)
        print([v.shape for v in result], flush=True)
        result[0].numpy().tofile(ROOT / f"ref{i}.raw")
        if not i:
            point.numpy().tofile(ROOT / "point.raw")
        history = history[:3] + list(result[1:])
        if i < 3:
            torch.onnx.export(step, args, ROOT / f"step{i}.onnx", dynamo=False,
                              opset_version=18, input_names=names, output_names=["mask", *STATE])


if __name__ == "__main__":
    main()
