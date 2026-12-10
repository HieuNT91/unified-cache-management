"""CPU checks of the cached-prefill plans ported from TreeKV-QC."""
import unittest
import torch

from ucm.sparse.prophetkv.tree_attention import rmask_plan, suffix_plan


class MaskPlansTests(unittest.TestCase):
    def test_partition_for_partial_and_final_steps(self):
        bounds = [0, 8, 16, 24, 32, 36]
        fresh = torch.tensor([8, 10, 15, 16, 18, 23, 25, 30])
        for start, end in ((8, 19), (19, 28), (28, 34), (34, 36)):
            positions = torch.cat((fresh[(start <= fresh) & (fresh < end)],
                                   torch.arange(max(32, start), max(32, end))))
            plan = rmask_plan(positions, bounds, fresh, end)
            context = positions[positions < 32]
            if len(context):
                self.assertEqual(positions[plan['rows']].tolist(), context.tolist())
                qs, counts, starts, lengths, relative = plan['b']
                prefix_end = plan['a'][-1]
                for offset, count, chunk_start, kv_len in zip(qs, counts, starts, lengths):
                    chunk_start = int(chunk_start)
                    for row in range(offset, offset + count):
                        pos = int(context[row])
                        first = plan['compact'][:prefix_end[row]+1].tolist()
                        second = list(range(chunk_start, chunk_start+int(relative[row])+1))
                        self.assertEqual(first, list(range(8))+fresh[fresh < chunk_start].tolist())
                        self.assertEqual(second, list(range(chunk_start, pos+1)))
                        self.assertLessEqual(relative[row]+1, kv_len)
            else:
                self.assertIsNone(plan)

            suffix = suffix_plan(positions, bounds, fresh)
            if end > 32:
                self.assertEqual(suffix['allowed'].tolist(), list(range(8))+fresh.tolist())
                self.assertEqual(positions[suffix['rows']].tolist(), list(range(max(start, 32), end)))
                self.assertEqual(suffix['ckB'].tolist(), [0, end-32])
            else:
                self.assertIsNone(suffix)
