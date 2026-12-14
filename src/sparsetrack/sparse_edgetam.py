# SPDX-License-Identifier: Apache-2.0
# Portions adapted from Hugging Face Transformers (EdgeTAM Video).
# Copyright 2025 the HuggingFace Team. All rights reserved.
# Modified by SparseTrack contributors. See THIRD_PARTY_NOTICES.md for changes.
"""Sparse spatial memory for forward streaming with a first-frame prompt."""

from transformers import EdgeTamVideoModel


class SparseEdgeTamVideoModel(EdgeTamVideoModel):
    memory_stride = 1

    def _run_single_frame_inference(
        self, *, frame_idx, is_init_cond_frame, run_mem_encoder, **kwargs
    ):
        keyframe = is_init_cond_frame or frame_idx % self.memory_stride == 0
        return super()._run_single_frame_inference(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            run_mem_encoder=run_mem_encoder and keyframe,
            **kwargs,
        )

    def _gather_memory_frame_outputs(
        self, inference_session, obj_idx, frame_idx, track_in_reverse_time=False
    ):
        if self.memory_stride == 1:
            return super()._gather_memory_frame_outputs(
                inference_session, obj_idx, frame_idx, track_in_reverse_time
            )
        if track_in_reverse_time:
            raise NotImplementedError("Sparse tracking supports forward streaming only")

        bank = inference_session.output_dict_per_obj[obj_idx]
        conditioning, _ = self._select_closest_cond_frames(
            frame_idx, bank["cond_frame_outputs"], max_cond_frame_num=self.config.max_cond_frame_num
        )
        memories = [(0, output) for output in conditioning.values()]
        # Read strictly earlier writes. Slot 1 is the newest, even on a write frame.
        stride = self.memory_stride
        newest = (frame_idx - 1) // stride * stride
        for slot in range(self.num_maskmem - 1, 0, -1):
            index = newest - (slot - 1) * stride
            if index <= 0:
                continue
            output = bank["non_cond_frame_outputs"][index]
            memories.append((slot, output))
        return memories
