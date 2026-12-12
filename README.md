# SparseTrack

用 Hugging Face [EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf) 做单目标跟踪。以下命令在项目根目录执行，示例依赖已有的 third_party/edgetam 视频。

## Mac 视频

```bash
uv sync --locked
uv run hf download yonigozlan/EdgeTAM-hf --revision c266ce53b3fc00f0f495b583f6a116c4e57f53bb --local-dir models/hf
uv run sparsetrack third_party/edgetam/examples/13_butterfly.mp4 \
  --point 544 328 --device cpu --output outputs/butterfly.mp4
```

换视频时，选择第一帧目标内部的一个点。坐标从原图左上角开始，先 x 后 y，单位为像素。可用 `--frames 24` 试跑。输出为红色半透明叠加的无声 MP4，终端依次打印帧号、设备和掩码像素数。默认在可用时选择 MPS，实测路径为 CPU。

### 稀疏更新空间记忆

```bash
uv run sparsetrack third_party/edgetam/examples/13_butterfly.mp4 \
  --point 544 328 --device cpu --memory-stride 5 --output outputs/sparse5.mp4
```

默认值 1 直接使用 HF 原生模型。设为 5 时，第 0、5、10 等帧写入空间记忆。每帧仍输出掩码和目标指针，首帧之后每帧都执行 Memory Attention。读取首帧及之前最近 6 个关键帧，按关键帧顺序分配时间位置。目标指针仍按原始帧号读取。该策略只用于 Mac 单目标、首帧提示、正向跟踪，未接入 ONNX 导出和 Android。

用 `uv run python -m unittest discover -s tests` 检查读写顺序和历史窗口。

## 导出和回归测试

```bash
uv run python tools/export_video.py
uv run python tools/check_export.py
```

导出器使用蝴蝶视频前四帧生成测试张量及 PyTorch 参考值。输出在 `outputs/mobile/`。三个 ONNX 图均为 FP32，opset 18，固定单目标和单个前景点。图的输入可以替换为其他视频的张量。

| 图 | 帧号 | 除 pixels 外的输入 |
| --- | --- | --- |
| step0.onnx | 0 | point，形状 [1,1,1,2]，值为 [1024*x/宽,1024*y/高] |
| step1.onnx | 1 | 首帧状态 s0 到 s2 |
| step2.onnx | 2 及以后 | 首帧状态 s0 到 s2，加上一帧状态 s3 到 s5 |

pixels 为 RGB [3,1024,1024]。按处理器配置双线性缩放至正方形，除以 255，再按通道减去 [0.485,0.456,0.406] 并除以 [0.229,0.224,0.225]。输出依次为 mask logits [1,1,256,256]、记忆特征、位置编码和目标指针。后三个张量按顺序组成一组状态。显示时先双线性放大 logits 至原图，再按大于零分割。

Mac 命令使用模型默认历史。导出图仅保留首帧和最近一帧，从第 4 帧起可能与默认历史产生差异。测试用相同短历史的 PyTorch 作为参考，比较低分辨率二值掩码，IoU 至少为 0.99 才通过。该指标衡量转换一致性，无法衡量真实跟踪精度。

## Android arm64 实机验证

需要 adb、已授权设备、Mac Android NDK 和 ONNX Runtime Android。NDK 路径可用 ANDROID_NDK_HOME 覆盖。

```bash
curl -fL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar -o /tmp/edge.aar
unzip -oq /tmp/edge.aar 'headers/*' 'jni/arm64-v8a/*' -d /tmp/edgeort
bash android/check.sh
```

脚本会编译 C++ 程序，推送约 332 MB 到 /data/local/tmp/sparsetrack-hf 并在 CPU 上检查四帧。测试输入已在 Mac 解码和预处理，手机自行计算并传递每帧状态。程序和数据保留在手机上。可再次执行以下命令。

```bash
adb shell 'cd /data/local/tmp/sparsetrack-hf && LD_LIBRARY_PATH=. ./check'
```

当前没有接入 Android 视频解码、相机或 QNN/HTP。已有的 models/qualcomm 与本次导出的图接口不同，不能混用。
