"""Exercise the before/after attention callbacks with an actual sparse slot gap."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ucm.sparse.prophetkv.selection import RequestMetadata


class AuditSlotTests(unittest.TestCase):
    def setup_step(self, audit):
        from test_chunked_prefill import WorkerStateTests

        sparse = WorkerStateTests.sparse()
        sparse.audit = audit
        bounds = (0, 64, 4160, 8256, 12352, 16448, 20544, 24640, 28736, 32832, 33088, 40000)
        sparse.request_state.arm(RequestMetadata('r', bounds, (33089, 39999)))
        sparse.build_sparse_meta(*WorkerStateTests.entry(64, 4, 40000, first=True))
        sparse.current_positions = sparse.step_positions = torch.tensor([64, 66])
        sparse.projection_count = 2
        sparse.attn_metadata.slot_mapping = sparse.step_positions
        return sparse

    def test_ordinary_prefill_verifies_positions_without_audit_slot_work(self):
        sparse = self.setup_step(False)
        context = SimpleNamespace(no_compile_layers={'layer': SimpleNamespace()})
        self.assertFalse(hasattr(sparse, 'full_slots'))
        self.assertFalse(hasattr(sparse, 'prefix_blocks'))
        with patch('ucm.sparse.prophetkv.attention.install'), patch('torch.isin', side_effect=AssertionError):
            sparse.attention_begin(torch.zeros(2, 1, 1), None, None, 'layer', context)
            self.assertIsNone(sparse.pending_audit)
            event, = sparse.selection_diagnostics
            self.assertEqual(event['kind'], 'layer_counts')
            self.assertTrue(event['selected_set_verified'])
            self.assertEqual(event['selected_positions'].tolist(), [64, 66])
            sparse.current_positions = torch.tensor([64, 65])
            with self.assertRaisesRegex(RuntimeError, 'Layer selected-set mismatch'):
                sparse.attention_begin(torch.zeros(2, 1, 1), None, None, 'layer', context)

    def test_component_audit_preserves_and_checks_the_skipped_slots(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), patch('ucm.sparse.prophetkv.attention.install'):
                sparse = self.setup_step(True)
                cache = torch.zeros(2, 2, 64, 1, 1)
                context = SimpleNamespace(virtual_engine=0, no_compile_layers={'layer': SimpleNamespace(kv_cache=[cache])})
                query = torch.zeros(2, 1, 1)
                key, value = torch.ones_like(query), torch.full_like(query, 2)
                sparse.attention_begin(query, key, value, 'layer', context)
                self.assertEqual(sparse.full_slots.tolist(), [64, 65, 66, 67])
                self.assertEqual(sparse.prefix_blocks.tolist(), [0])
                self.assertEqual(sparse.skipped_slots.tolist(), [65, 67])
                cache[0, 1, [0, 2]] = key
                cache[1, 1, [0, 2]] = value
                if corrupt:
                    cache[0, 1, 1] = 9
                    with self.assertRaisesRegex(RuntimeError, 'preservation audit failed'):
                        sparse.attention_finished(query, key, value, None, 'layer', context)
                else:
                    sparse.attention_finished(query, key, value, None, 'layer', context)
                    counts, audit = sparse.selection_diagnostics
                    self.assertEqual(counts['selected_positions'].tolist(), [64, 66])
                    self.assertEqual(audit['kind'], 'fusion_audit')
                    self.assertEqual(audit['skipped_tokens'], 2)
                    self.assertTrue(all(audit[k] for k in ('selected_set_verified', 'k_write_verified',
                        'v_write_verified', 'skipped_preserved', 'prefix_preserved', 'suffix_verified')))
                    self.assertIsNone(sparse.pending_audit)
