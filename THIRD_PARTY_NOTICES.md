# Third-party notices

SparseTrack is an independent project. The [Apache License 2.0](LICENSE) covers
SparseTrack source code. Third-party materials remain subject to their own terms.

## Hugging Face Transformers

Copyright 2025 the HuggingFace Team. All rights reserved.

SparseTrack adapts portions of the [EdgeTAM Video implementation](https://github.com/huggingface/transformers/tree/main/src/transformers/models/edgetam_video)
from [Transformers](https://github.com/huggingface/transformers), licensed under
[Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE).
The implementation was tested with Transformers 5.27.1.

Changes made by SparseTrack contributors include the following.

- `src/sparsetrack/sparse_edgetam.py` schedules spatial memory writes and selects earlier keyframes.
- `tools/export_image_encoder.py` groups feature extraction and two feature projections for export and provides a deployment-specific GELU option.
- `tools/export_memory_attention.py` packs variable history into a fixed tensor, masks empty slots and reorders rotary embedding channels.
- `tools/export_video_heads.py` separates decoding, pointer projection and spatial memory generation for independent execution.

## Gradle Wrapper

The Gradle Wrapper scripts and JAR in `android/` are distributed under the
[Apache License 2.0](LICENSE). The JAR includes its license in `META-INF/LICENSE`.

## Separately obtained materials

- [Meta EdgeTAM](https://github.com/facebookresearch/EdgeTAM) publishes its code under
  [Apache-2.0](https://github.com/facebookresearch/EdgeTAM/blob/main/LICENSE).
  The example video is fetched separately. Check the rights to any media before sharing it or derived visualizations.
- The [EdgeTAM-hf model card](https://huggingface.co/yonigozlan/EdgeTAM-hf) identifies
  the checkpoint as Apache-2.0. This repository does not include weights or converted models.
- [Qualcomm AI Runtime](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk)
  tools, headers, libraries and firmware are supplied separately by Qualcomm.
  Obtain them under the applicable Qualcomm terms. Review those terms before redistributing
  SDK components or compiled artifacts.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) is distributed separately under
  its [MIT license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE).
  The Android check uses its headers and shared library from a separately downloaded AAR.
- Python dependencies are listed in `pyproject.toml` and pinned in `uv.lock`.
  Each dependency retains its own license.
