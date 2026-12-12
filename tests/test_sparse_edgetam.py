import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import EdgeTamVideoModel

from sparsetrack.sparse_edgetam import SparseEdgeTamVideoModel


class SparseMemoryTest(unittest.TestCase):
    def setUp(self):
        # Test scheduling independently of the weights and video decoder.
        self.model = SparseEdgeTamVideoModel.__new__(SparseEdgeTamVideoModel)
        self.model.memory_stride = 5
        self.model.num_maskmem = 7
        self.model.config = SimpleNamespace(max_cond_frame_num=-1)

    def test_writes(self):
        with patch.object(EdgeTamVideoModel, "_run_single_frame_inference") as run:
            for i in range(12):
                self.model._run_single_frame_inference(
                    frame_idx=i, is_init_cond_frame=i == 0, run_mem_encoder=True
                )
            writes = [c.kwargs["frame_idx"] for c in run.call_args_list if c.kwargs["run_mem_encoder"]]
            self.assertEqual(writes, [0, 5, 10])

    def test_read_before_write_and_eviction(self):
        tracked = {}
        bank = {"cond_frame_outputs": {0: 0}, "non_cond_frame_outputs": tracked}
        session = SimpleNamespace(output_dict_per_obj={0: bank})
        for i in range(1, 101):
            actual = self.model._gather_memory_frame_outputs(session, 0, i)
            recent = list(range(5, i, 5))[-6:]
            expected = [(0, 0)] + list(zip(range(len(recent), 0, -1), recent))
            self.assertEqual(actual, expected)
            tracked[i] = i if i % 5 == 0 else None
            tracked.pop(i - 30, None)
