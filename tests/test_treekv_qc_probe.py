"""Query contrast is taken after the layer and tensor-parallel averages."""
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from runner.tree_prophetkv import METHOD, QC_METHOD, validate_selection, write_f3
from ucm.sparse.prophetkv import attention, runtime
from ucm.sparse.prophetkv.layers import resolve_layers
from ucm.sparse.prophetkv.selection import RequestMetadata


class TreeKVQCProbeTests(unittest.TestCase):
    def test_reduction_order_reader_rows_selection_and_evidence(self):
        bounds = (0, 64, 128, 384)
        question = (378, 379)
        layers = [NS(self_attn=NS(o_proj=lambda x: (x, None), head_dim=2),
                     post_attention_layernorm=lambda x, r: (x, r), mlp=lambda x: x)
                  for _ in range(64)]
        cache = torch.zeros(2, 6, 64, 1, 2)
        aligned = set()
        model = NS(layers=layers, get_input_embeddings=lambda ids: ids.float()[:, None].expand(-1, 2))
        context = NS(virtual_engine=0, no_compile_layers={
            f'model.layers.{i}.self_attn.attn': NS(kv_cache=[cache]) for i in range(len(layers))})
        sparse = NS(method=QC_METHOD, scoring_layers=resolve_layers(QC_METHOD), ratio=.25,
                    prompt_token_ids=tuple(range(bounds[-1])), model=model,
                    request=RequestMetadata('qc-test', bounds, question), selection_diagnostics=[],
                    attn_metadata=NS(block_table=torch.arange(6)[None]),
                    connector=NS(wait_for_layer_load=aligned.add, prophet_aligned=aligned))

        def project(layer, hidden, residual, positions):
            query = positions.float()[:, None, None].expand(-1, 1, 2)
            return query, query, query, hidden

        rows = []
        def importance(q, k):
            ids = q[:, 0, 0].tolist()
            rows.append(ids)
            result = torch.ones(len(k))
            # Each later reader increases one token and decreases another.
            delta = sum(p - question[0] for p in ids) / len(ids) / 10
            result[90] += delta
            result[91] -= delta
            return result

        reductions = []
        def reduce(local):
            reductions.append(local.clone())
            other = torch.ones_like(local)
            if len(reductions) == 1:
                other[90] -= .5
                other[91] += .5
            return local + other

        group = NS(world_size=2, broadcast=lambda x, src: x)
        modules = {'vllm.forward_context': NS(get_forward_context=lambda: context),
                   'vllm.distributed': NS(get_tp_group=lambda: group, tensor_model_parallel_all_reduce=reduce)}
        def sink_kernel(q, k, v, out, *args, **kwargs):
            out.zero_()

        with tempfile.TemporaryDirectory() as root:
            write_f3(root, 'qc-test', list(range(64, 128)), [.5] * 64)
            sparse.tree_f3_config = dict(cache_dir=root, namespace='qc-test')
            with patch.dict(sys.modules, modules), patch.object(runtime, 'project', project), \
                    patch.object(runtime, 'context_importance', importance), \
                    patch.object(attention, 'positional_kernel', return_value=sink_kernel), \
                    patch('torch.cuda.synchronize'):
                selected = runtime.probe(sparse, torch.arange(128, 384), torch.zeros(256, 2))

        self.assertEqual(rows, [list(range(378, 384)), [378]] * 64)
        self.assertEqual(len(reductions), 2)
        torch.testing.assert_close(reductions[1], torch.ones(128))
        expected = torch.zeros(64)
        expected[91 - 64] = .125
        event = sparse.selection_diagnostics[0]
        torch.testing.assert_close(event['scores'], expected)
        self.assertIn(91, selected.tolist())
        self.assertEqual(len(aligned), 64)
        self.assertEqual(torch.count_nonzero(cache).item(), 0)
        event.update(scores=event['scores'].tolist(), selected_positions=selected.tolist())
        sample = dict(boundaries=bounds, question_positions=list(question))
        self.assertEqual(validate_selection(event, sample, .25, QC_METHOD), selected.tolist())
        with self.assertRaises(RuntimeError):
            validate_selection(event, sample, .25, METHOD)
        with self.assertRaises(RuntimeError):
            validate_selection(dict(event, null_reader_position=379), sample, .25, QC_METHOD)
