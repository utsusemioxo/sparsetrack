"""部署 P1 的 512 单目标测试。主机只向手机发送静态参数和像素。"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from check import MODELS, WORK, adb
from reference import DATA, OUT, ROOT, reference


def run_device():
    subprocess.run(["bash", ROOT / "android/native/build.sh"], check=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        for model in MODELS:
            folder = DATA / ("context" if model == "image_encoder" else model)
            shutil.copy(folder / f"{model}_v81.bin", stage / f"{model}.bin")
        for lib in (DATA / "context/device").glob("libQnn*.so"):
            shutil.copy(lib, stage)
        shutil.copy(WORK / "build/qnn_track", stage)
        for name in ("memory_position", "memory_temporal", "no_memory", "no_object"):
            dtype = np.float16 if name == "no_object" else np.float32
            np.load(DATA / f"{name}.npy").astype(dtype).tofile(stage / name.removeprefix("memory_"))
        for i, key in enumerate(("initial", "empty")):
            np.fromfile(DATA / f"mask_decoder/prompt{i}.raw", np.float32).astype(np.float16).tofile(stage / key)
        with (stage / "pixels.f16").open("wb") as pixels:
            for i in range(300):
                x = np.fromfile(DATA / f"gelu_video/inputs/{i}.raw", np.float32)
                x.reshape(3, 512, 512).astype(np.float16).tofile(pixels)
        remote = "/data/local/tmp/sparsetrack-p1-" + stage.name
        try:
            adb("push", str(stage), remote)
            adb("shell", f"cd {remote} && mkdir out && chmod 755 qnn_track && "
                "LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD ./qnn_track")
            adb("pull", remote + "/out", str(stage / "out"))
            for path in (stage / "out").iterdir():
                path.replace(OUT / path.name)
        finally:
            adb("shell", "rm", "-rf", remote)


def evaluate():
    import csv
    import json
    import cv2
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(4)
    timings = np.genfromtxt(OUT / "latency.csv", delimiter=",", skip_header=1)
    np.testing.assert_array_equal(timings[:, 0], np.arange(300))
    summary = {}
    for j, name in enumerate(MODELS, 1):
        times = timings[:, j]
        active = np.ones(300, dtype=bool)
        if name == "memory_attention":
            active[0] = False
        elif name == "memory_encoder":
            active = np.arange(300) % 5 == 0
        np.testing.assert_array_equal(times > 0, active)
        summary[name] = dict(calls=int(active.sum()), mean_ms=times[active].mean())
    ms = timings[:, -1]
    summary.update(process_mean_ms=ms.mean(), process_p95_ms=np.percentile(ms, 95),
                   process_fps=1000/ms.mean())
    logits = np.fromfile(OUT / "logits.f16", np.float16).reshape(300, 128, 128)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite QNN logits")
    hf = np.fromfile(OUT / "hf.bits", np.uint8).reshape(300, 720, 160)
    cap = cv2.VideoCapture(str(ROOT / "third_party/edgetam/examples/13_butterfly.mp4"))
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1280x720", "-r", str(cap.get(cv2.CAP_PROP_FPS)), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart",
           str(OUT / "butterfly_qnn.mp4")]
    ious = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, (OUT / "accuracy.csv").open("w") as f:
        table = csv.writer(f)
        table.writerow(["frame", "hf_area", "qnn_area", "iou"])
        for i, raw in enumerate(logits):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing video frame {i}")
            # 先上采样再阈值化，保持与 HF 原尺寸 IoU 的评估方式一致。
            x = torch.from_numpy(raw).float()[None, None]
            mask = F.interpolate(x, size=(720, 1280), mode="bilinear", align_corners=False)[0, 0].numpy() > 0
            ref = np.unpackbits(hf[i], axis=1).astype(bool)
            union = (mask | ref).sum()
            iou = (mask & ref).sum() / union if union else 1.
            ious.append(iou)
            table.writerow([i, ref.sum(), mask.sum(), iou])
            frame[mask] = frame[mask] * .5 + [0, 0, 127.5]
            encoder.stdin.write(frame.tobytes())
    cap.release()
    if encoder.returncode:
        raise RuntimeError("FFmpeg failed")
    summary.update(mean_iou=np.mean(ious), min_iou=min(ious), worst_frame=int(np.argmin(ious)))
    report = json.dumps(summary, indent=2)
    (OUT / "summary.json").write_text(report + "\n")
    print(report)
    if summary["mean_iou"] < .95:
        raise SystemExit("Mean IoU below P1 target")


if __name__ == "__main__":
    run_device()
    reference()
    evaluate()
