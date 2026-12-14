# SparseTrack

[简体中文](README.zh-CN.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

SparseTrack tracks one object from a single click on the first video frame.
It runs [EdgeTAM Video](https://huggingface.co/yonigozlan/EdgeTAM-hf) on a Mac
and includes tools to export, validate and profile individual model components on
Qualcomm Hexagon V81.

**Current scope.** The Python tracker processes full videos. The Android CPU example
checks four frames with ONNX Runtime. The QNN scripts run four modules independently
on an SM8850 device. Full on-device video tracking is still in development.

## Track a video

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root.

```bash
uv sync --locked
uv run hf download yonigozlan/EdgeTAM-hf --revision c266ce53b3fc00f0f495b583f6a116c4e57f53bb --local-dir models/hf
uv run sparsetrack video.mp4 --point 544 328 --device cpu --output outputs/track.mp4
```

Replace `video.mp4` with your video and choose a point inside the object.
Coordinates are original-frame pixels measured from the top left, x first.
The output is a silent MP4 with a translucent red mask. Use `--frames 24` for a short run.
The CLI selects MPS when available. The measurements below used CPU as the HF reference.

### Reproduce the example

The export and evaluation scripts expect Meta's butterfly clip at the path below.
Download it separately or use an existing checkout of EdgeTAM.

```bash
mkdir -p third_party/edgetam/examples
curl -fL https://raw.githubusercontent.com/facebookresearch/EdgeTAM/7711e012a30a2402c4eaab637bdb00a521302c91/examples/13_butterfly.mp4 \
  -o third_party/edgetam/examples/13_butterfly.mp4
uv run sparsetrack third_party/edgetam/examples/13_butterfly.mp4 \
  --point 544 328 --device cpu --resolution 512 --memory-stride 5 \
  --output outputs/butterfly.mp4
uv run python -m unittest discover -s tests
```

The default resolution is 1024. The CLI also accepts 768 and 512. A memory stride of 1
uses the upstream model. At stride 5 the tracker writes spatial memory on frames
0, 5, 10 and so on. Each tracking frame reads the initial memory and up to six
previous writes. Object pointers still update every frame, with up to 16 retained.

## Android CPU check

The FP32 ONNX example uses a separate 1024-pixel export with a shorter history.
It retains the first frame and the previous frame. Install ADB and the Android NDK
on macOS, set `ANDROID_NDK_HOME` if needed, and connect one authorized ARM64 device.

```bash
uv run python tools/export_video.py
uv run python tools/check_export.py
curl -fL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar -o /tmp/edge.aar
unzip -oq /tmp/edge.aar 'headers/*' 'jni/arm64-v8a/*' -d /tmp/edgeort
bash android/check.sh
```

The check copies about 332 MB to `/data/local/tmp/sparsetrack-hf` and compares
four low-resolution masks against the same short-history PyTorch reference.

## Qualcomm QNN on SM8850

The tested setup uses a Mac with ADB, OrbStack, an Ubuntu 24.04 ARM64 VM named
`ubuntu24` and a connected SM8850 phone. Override the VM name with `QNN_VM`.
Install [QAIRT](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/linux_setup.html)
separately. The tested SDK version was 2.48.40. The scripts source
`~/qnn/activate.sh` inside the VM. It must activate the conversion environment,
set `QAIRT_SDK_ROOT`, and expose the ARM64 tools and libraries on `PATH` and
`LD_LIBRARY_PATH`. The VM must see this checkout under `/mnt/mac`.

Run these commands in order on the Mac. The first deploys the Android tools
and libraries used by the other two. They write to `outputs/qnn/512` and
`/data/local/tmp/sparsetrack-qnn512` on the phone.

```bash
bash qnn/convert_encoder.sh 512 sigmoid
bash qnn/convert_memory_attention.sh
bash qnn/convert_video_heads.sh
bash qnn/benchmark_512.sh sustained_high_performance
```

The scripts convert ONNX to FP16 DLC in the VM and compile HTP context binaries
on the device. The attention exporter groups even and odd rotary channels in
the Q and K weights to avoid runtime Gather operations. A mask excludes unused
memory slots. The decoder expects precomputed prompt embeddings.

**Encoder choice.** The command above uses a Sigmoid approximation for closer
agreement with HF. The faster default, `bash qnn/convert_encoder.sh 512 native`,
deploys native GELU. On the test device its first-frame embedding cosine was
0.9316, below the 0.99 check. The script therefore exited nonzero after deployment.
Inspect `outputs/qnn/512/context/metrics.json` before using that variant.

### Measured results

| Experiment | Reference | Alternative |
| --- | --- | --- |
| Memory Attention mean latency | Interleaved RoPE 43.89 ms | Grouped RoPE 19.76 ms |
| Image Encoder mean latency | Sigmoid 34.87 ms | Native GELU 12.85 ms |
| Mean mask IoU against HF | Sigmoid 0.9949 | Native GELU 0.9728 |

Latency is per module on SM8850 HTP at 512 pixels with sustained high performance.
Each run discards 10 warm-ups and measures 100 executions. The mask comparison
uses 300 frames of one butterfly clip at stride 5. Only the encoder ran on the phone.
Each variant used an independent HF tracker on the Mac. IoU measures agreement
with HF predictions. Ground-truth annotations and end-to-end device FPS were
unavailable for this evaluation.

For operator profiles use `bash qnn/benchmark_512.sh sustained_high_performance detailed`.
The [Chinese guide](README.zh-CN.md) includes tensor layouts and the commands
for reproducing the three-way video comparison.

## License

SparseTrack source code is available under [Apache-2.0](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and separately
obtained dependencies, model weights, media and Qualcomm software.
