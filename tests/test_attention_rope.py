import unittest

import torch
from transformers.models.edgetam_video.modeling_edgetam_video import (
    EdgeTamVideoMemoryAttention,
    EdgeTamVideoConfig,
)

from tools.export_memory_attention import Attention, pack


class RopeExportTest(unittest.TestCase):
    @torch.no_grad()
    def test_padded_attention_matches_hf(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            config = EdgeTamVideoConfig(memory_attention_rope_feat_sizes=[32, 32])
            config._attn_implementation = "eager"
            original = EdgeTamVideoMemoryAttention(config).eval()
            position = torch.randn(1024, 1, 256)
            kwargs = dict(
                current_vision_features=torch.randn_like(position),
                current_vision_position_embeddings=position,
                memory=torch.randn(516, 1, 64),
                memory_posision_embeddings=torch.randn(516, 1, 64),
                num_spatial_memory_tokens=1,
                num_object_pointer_tokens=4,
            )
            ref = original(**kwargs).reshape(1024, 256).T.reshape(1, 256, 32, 32)
            wrapper = Attention(original, position[:, 0]).eval()
            torch.testing.assert_close(wrapper(*pack(kwargs)), ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(original(**kwargs).reshape(1024, 256).T.reshape_as(ref), ref)
