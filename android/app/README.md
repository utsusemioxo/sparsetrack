# SparseTrack Android 点选跟踪

面向 SM8850 / HTP V81 的本地调试应用。使用系统文件选择器读取视频，不需要存储权限。
启动后显示示例首帧，点击画面中的蝴蝶立即开始单目标跟踪。可暂停、继续，或按
“重新选点”返回首帧。选择其他视频后也从首帧点选。运行期间不播放声音，不导出视频。
界面采用 Kotlin 和 Jetpack Compose。“拍摄视频”调用系统相机，完成后回到首帧点选。
录制保存在应用私有 recordings 目录，下一次成功录制会覆盖上一次。需要保留的素材请用
手机相机另行保存，再通过“导入 MP4”选择。当前不支持取景器实时跟踪。


从仓库根目录执行以下命令，使用 JDK 17 或 21、项目自带的 Gradle 8.13 Wrapper、SDK 36、
NDK 27.0.12077973、CMake 3.22.1 和 uv。

```bash
bash android/build_app.sh
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n dev.sparsetrack/.MainActivity
```

构建脚本依赖 P1 的四个 V81 模型及 SDK 库、输出常量、HF 原始权重和示例 MP4。
prepare.py 提取正点的 Fourier 矩阵与权重，并用原始首帧提示校验坐标变换。
资源生成到 outputs/app，实际推理无需联网或连接电脑。调试包含有 SDK 库、模型
和示例视频，对外分发前需确认对应的授权。

Kotlin 使用 MediaMetadataRetriever 按帧解码，要求视频提供帧数并支持索引读取。
工作线程经 JNI 转换 FP16 输入并调用已有 C++ Tracker，CPU 处理首帧提示和红色遮罩，
四个图使用 QNN HTP。FPS 是帧更新速率的平滑值，HTP 是本帧 graphExecute 调用的
耗时之和。按处理速度逐帧展示，不按原视频时钟丢帧。App 预处理与 P1 的 HF 离线输入
存在差异，P1 的 IoU 不适用于该应用。
