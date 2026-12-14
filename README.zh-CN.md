# SparseTrack

[English](README.md) · [Apache-2.0](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)

用 Hugging Face [EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf) 做单目标跟踪。以下命令在项目根目录执行，示例视频和权重需要单独下载。已有视频可跳过下面的下载命令。

```bash
mkdir -p third_party/edgetam/examples
curl -fL https://raw.githubusercontent.com/facebookresearch/EdgeTAM/7711e012a30a2402c4eaab637bdb00a521302c91/examples/13_butterfly.mp4 \
  -o third_party/edgetam/examples/13_butterfly.mp4
```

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

此 CPU 示例不包含 Android 视频解码、相机或 QNN/HTP。已有的 models/qualcomm 与本次导出的图接口不同，不能混用。

## HF Image Encoder 转 QNN V81

在 Mac 项目根目录执行 `bash qnn/convert_encoder.sh 512`。需要本地 HF 权重、蝴蝶样例、uv、OrbStack 的 ubuntu24 和 ADB 已授权的 SM8850。虚拟机需提供 `~/qnn/activate.sh`，设置 QAIRT_SDK_ROOT、ARM64 工具路径和 Python 环境。验证版本为 QAIRT 2.48.40。可用 QNN_VM 指定实例名。

脚本验证两帧 ONNX 输出，在虚拟机跳过 ONNX 自动简化并转换 FP16 DLC，再在手机上生成 Context Binary，运行首帧 NCHW 输入。重复运行会更新 outputs/qnn/512 和手机 /data/local/tmp/sparsetrack-qnn512 下的同名产物。分辨率参数也接受 768 和 1024，只有 512 完成了实机验证。

- 编译产物为 `outputs/qnn/512/context/image_encoder_v81.bin`。
- `uv run python tools/check_qnn_encoder.py outputs/qnn/512` 可离线重算 context/metrics.json。一键脚本要求首帧三个输出分别达到 0.99 余弦相似度，MAE 仅作诊断。
- 默认用 ONNX opset 20 的原生 `Gelu`。SM8850 的 512 实测中，该版本平均约 12.85 ms，首帧 image_embedding 余弦相似度约 0.9316。脚本在模型生成、部署和回传后执行 0.99 检查，因此此版本会以非零状态退出。查看 context/metrics.json 区分精度未达标与转换失败。
- 可执行 `bash qnn/convert_encoder.sh 512 sigmoid` 重新部署较慢的 Sigmoid 近似版。切回原生用 `bash qnn/convert_encoder.sh 512 native`。该开关只影响 Image Encoder。
- Android CPU 四帧测试使用独立的 ONNX 图。

## 512 视频模块的 V81 转换

在同一台 SM8850 上按顺序运行。第一条会将 QAIRT Android 工具及依赖放到手机 /data/local/tmp/sparsetrack-qnn512，后两条复用这套环境。

```bash
bash qnn/convert_encoder.sh 512 sigmoid
bash qnn/convert_memory_attention.sh
bash qnn/convert_video_heads.sh
```

产物在 outputs/qnn/512 下。memory_attention、mask_decoder、memory_encoder 各自目录包含 ONNX、FP16 DLC、V81 bin、输入、输出和 metrics.json。可离线运行 `uv run python tools/check_memory_attention.py` 和 `uv run python tools/check_video_heads.py` 重算结果。每个模块使用相同 HF 权重生成的独立输入，当前没有将 HTP 的输出串联成整段视频。

- 首帧的原始特征加 no_memory.npy 后进入解码。后续帧把原始特征送入 Memory Attention。当前帧的位置编码已内置。memory 和 memory_pos 为 [3648,64]，先放最多 7×512 个空间 token，从索引 3584 起放最多 16×4 个指针 token。空间位置编码需叠加 HF 的时间位置编码。bias 为 [1,3648]，有效位为 0，空位为 -10000，空位内容填零。参考 tools/export_memory_attention.py 的 pack。样例为 stride 5 的第 1、6、16、31 帧，从第 0 帧计数。
- Mask Decoder 输入融合特征、两个高分辨率特征和 HF 稀疏提示嵌入 [1,1,2,256]。示例 prompt0.raw 为首帧指定点，prompt1.raw 为跟踪空提示。任意新点击需另算提示嵌入。输出三组候选掩码和对应指针，按 scores 最大值选同一个索引。presence 不大于 0 时用 -1024 掩码及 no_object.npy。
- Memory Encoder 输入原始特征和 [1,1,512,512] 的 mask_for_mem。双线性放大选中 logits 后，首帧取大于零的二值结果，跟踪帧取 sigmoid，再乘 20 减 10。图包含 Spatial Perceiver。输出 [1,512,64]，固定位置编码单独保存为 memory_position.npy。解码和写入检查用第 0、5 帧。

### SM8850 单模块计时

完成三条转换命令后，在 Mac 运行 `bash qnn/benchmark_512.sh`。手机必须保留已部署的 bin、运行库和测试输入。结果在 outputs/qnn/512/bench/时间戳/summary.csv。可用 `uv run python tools/summarize_qnn.py 结果目录` 重新统计。

qnn-net-run 以 sustained_high_performance 配置循环读取各模块的样例输入，启用 basic profiling，关闭输出保存。每个模块执行 110 次，按顺序丢弃前 10 次。主指标为 QNN (execute) time，P95 取排序后第 95 个值。Accelerator (execute excluding wait) time 是其中的加速器时间，不重复相加。估算跟踪帧耗时为前三个模块的均值之和加上写记忆模块均值除以更新间隔，不包括首帧、上下文加载、视频处理和模块间调度。

性能模式对比用 `bash qnn/benchmark_512.sh burst` 和 `bash qnn/benchmark_512.sh sustained_high_performance`。每轮使用独立的手机日志目录，避免读到 SDK 之前轮换的日志。

算子分析用 `bash qnn/benchmark_512.sh sustained_high_performance detailed`。仅测 Image Encoder 与 Memory Attention，各执行 6 次，舍弃第 1 次，输出 operators.csv。百分比为按图中算子标签归组的子事件周期占比。编译器可能融合算子，详细采样也有额外开销，请用 basic 模式比较推理延迟。

### Memory Attention 的 RoPE 通道重排

`bash qnn/convert_memory_attention.sh` 默认导出无 Gather 的版本。导出副本把单头 Q、K 投影的输出通道和偏置按偶数、奇数分组，位置表同步排列，负号预先合入正弦表。Q、K 同时重排保持点积不变。V 和原始 HF 权重不变。脚本检查 ONNX 不含 Gather，并验证四组真实输入。

在 SM8850 的持续高性能模式下，按旧、新、新、旧的顺序各执行 110 次，每轮丢弃前 10 次。512 单目标下 Memory Attention 平均 QNN 执行时间从 43.89 ms 降到 19.76 ms。该指标仅针对本模块。运行 `bash qnn/benchmark_512.sh` 可复测当前手机上的四个模块。

### 评估 Image Encoder 对视频跟踪的影响

使用蝴蝶样例前 300 帧、原图点 (544,328)、512 输入及 stride 5。需要提前准备 outputs/qnn/512/context/image_encoder_v81.bin（原生）和 outputs/qnn/512/sigmoid_backup/image_encoder_v81.bin（Sigmoid）。如从头构建，先转换 sigmoid 并复制其 bin 到 sigmoid_backup，再转换 native。手机需保留转换脚本部署的运行库和 qnn-net-run。

```bash
uv run python tools/prepare_gelu_video.py
bash qnn/collect_gelu_video.sh
uv run python tools/evaluate_gelu_video.py
uv run python tools/report_gelu_video.py
```

结果保存在 outputs/qnn/512/gelu_video。前两步生成约 3.2 GiB 的输入和真机输出，手机临时目录在退出时清理。后两步可在 Mac 离线重复运行。仅替换每帧三组视觉特征，位置编码来自 HF。三条跟踪路径独立更新记忆，其他模块共用 HF FP32 权重。IoU 在原始视频尺寸计算，双空掩码不参与均值，单空记零。中心距离仅统计双方都非空的帧。per_frame.csv 使用从零开始的帧号。该对比衡量相对 HF 的一致性，未使用人工标注。
