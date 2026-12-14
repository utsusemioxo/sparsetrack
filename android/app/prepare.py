"""仅打包本地设备需要的资源，不将 SDK 或模型提交到仓库。"""
from pathlib import Path
import shutil
import numpy as np
from safetensors import safe_open

root = Path(__file__).resolve().parents[2]
data = root / "outputs/qnn/512"
assets = root / "outputs/app/assets"
libs = root / "outputs/app/libs/arm64-v8a"
for folder in (assets, libs):
    folder.mkdir(parents=True, exist_ok=True)
for model in ("image_encoder", "memory_attention", "memory_encoder", "mask_decoder"):
    src = data / ("context" if model == "image_encoder" else model)
    shutil.copy(src / f"{model}_v81.bin", assets / f"{model}.bin")
for name in ("System", "Htp", "HtpV81", "HtpV81Stub", "HtpV81Skel", "HtpPrepare"):
    shutil.copy(data / f"context/device/libQnn{name}.so", libs)
shutil.copy(root / "third_party/edgetam/examples/13_butterfly.mp4", assets / "demo.mp4")
with safe_open(root / "models/hf/model.safetensors", framework="numpy") as model:
    matrix = model.get_tensor("prompt_encoder.shared_embedding.positional_embedding")
    foreground = model.get_tensor("prompt_encoder.point_embed.weight")[1]
    padding = model.get_tensor("prompt_encoder.not_a_point_embed.weight")[0]
# 校验首帧归一化坐标与 HF 导出时的半像素偏移一致。
xy = np.array([544 / 1280, 328 / 720], dtype=np.float32)
phase = ((xy + .5 / 512) * 2 - 1) @ matrix * (2 * np.pi)
prompt = np.r_[np.r_[np.sin(phase), np.cos(phase)] + foreground, padding]
np.testing.assert_allclose(prompt, np.fromfile(data / "mask_decoder/prompt0.raw", np.float32), atol=1e-5)
with (assets / "params").open("wb") as f:
    for name in ("memory_position", "memory_temporal", "no_memory", "no_object"):
        np.load(data / f"{name}.npy").astype(np.float32).tofile(f)
    np.fromfile(data / "mask_decoder/prompt1.raw", np.float32).tofile(f)
    for a in (matrix, foreground, padding):
        a.astype(np.float32).tofile(f)
