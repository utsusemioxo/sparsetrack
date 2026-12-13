# P0 · Android QNN Runtime

从仓库根目录运行，连接一台开启 ADB 的 SM8850 设备。

```bash
uv run --frozen python android/native/check.py
```

仅编译用 `bash android/native/build.sh`。默认使用 macOS Android SDK 的 NDK
27.0.12077973、CMake 3.22.1 和 Ninja，路径可以分别通过
`ANDROID_NDK_HOME` 和 `CMAKE_BIN_DIR` 指定。

- 从 QAIRT 2.48.40.260702 的 `include/QNN` 复制头文件目录到
  `outputs/p0/QNN`，或设置 `QNN_INCLUDE_DIR` 指向包含 `QnnInterface.h` 的目录。
- 复用仓库中 QNN 转换脚本在 `outputs/qnn/512` 下生成的四个 V81 bin、
  `context/device/libQnn*.so`、输入清单、RAW 和 qnn-net-run 参考输出。
  SDK 和模型不随源码分发。
- 测试脚本自动编译、部署、运行和拉取结果，并在退出时清理临时目录。
  CLI 按图的实际精度转换 FP32 RAW，输出必须有限且最大绝对误差不超过 1e-5。

`core/` 仅负责加载和同步执行单图 context。Runtime 共享 HTP backend 和 device，
Model 持有图、元数据与可复用的输入输出缓冲区。当前只支持固定形状的 FP16/FP32。
`cli/` 先加载全部模型，再逐个回放独立样本。此测试验证运行时与 qnn-net-run
的一致性，不衡量 HF 精度、跟踪效果或视频帧率。
