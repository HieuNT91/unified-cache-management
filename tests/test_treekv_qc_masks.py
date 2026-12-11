"""Exercise the source TreeKV-QC two-part RMASK and question mask on CPU."""
import sys
import types
import unittest
from unittest.mock import patch

import torch

from ucm.sparse.prophetkv import qc_attention
from ucm.sparse.prophetkv.tree_attention import dense_reference


def cpu_attention(query, key, value, last_visible, scale):
    heads_per_group = query.shape[1] // key.shape[1]
    keys = key.repeat_interleave(heads_per_group, dim=1)
    values = value.repeat_interleave(heads_per_group, dim=1)
    logits = torch.einsum('qhd,khd->qhk', query, keys) * scale
    logits.masked_fill_(torch.arange(len(keys)) > last_visible[:, None, None], -torch.inf)
    return torch.einsum('qhk,khd->qhd', logits.softmax(-1), values), logits.logsumexp(-1)


def cpu_ragged(query, key, value, out, qs, qn, ks, kn, qpos, max_q_len, *, is_causal, sm_scale, config, lse):
    for start, count, base, length in zip(qs.tolist(), qn.tolist(), ks.tolist(), kn.tolist()):
        rows = slice(start, start + count)
        visible = slice(base, base + length)
        out[rows], lse[rows] = cpu_attention(query[rows], key[visible], value[visible], qpos[rows], sm_scale)


def cpu_varlen(query, key, value, *, softmax_scale, causal, **kwargs):
    last = len(key) - len(query) + torch.arange(len(query)) if causal else torch.full((len(query),), len(key)-1)
    output, lse = cpu_attention(query, key, value, last, softmax_scale)
    return output, lse.T


class QCMaskTests(unittest.TestCase):
    def test_partial_prefill_steps_match_independent_masked_reference(self):
        generator = torch.Generator().manual_seed(1987)
        bounds = [0, 4, 9, 13, 18, 25]
        selected = torch.tensor([4, 8, 9, 11, 16, 17])
        k = torch.randn(25, 2, 8, generator=generator)
        v = torch.randn(25, 2, 8, generator=generator)
        q = torch.randn(25, 4, 8, generator=generator)
        sparse = types.SimpleNamespace(request=types.SimpleNamespace(request_id='test', boundaries=bounds),
                                       coverage_selected=selected)
        modules = {'ucm.sparse.prophetkv.causal_fa2_kernel': types.SimpleNamespace(
                       ragged_positions_attention_fwd=cpu_ragged),
                   'vllm.vllm_flash_attn': types.SimpleNamespace(flash_attn_varlen_func=cpu_varlen)}
        # The first step ends inside a reused chunk, the next crosses into the suffix,
        # and the last consists entirely of suffix rows with bottom-right causality.
        with patch.dict(sys.modules, modules):
            for start, end in ((4, 12), (12, 20), (20, 25)):
                positions = torch.cat((selected[(selected >= start) & (selected < end)],
                                       torch.arange(max(18, start), max(18, end))))
                sparse.step_start, sparse.step_end = start, end
                sparse.fusion_positions = positions
                expected = dense_reference(q[positions], k[:end], v[:end], positions, bounds, selected)
                output = torch.full_like(q[positions], torch.nan)
                qc_attention.apply_masks(sparse, q[positions], k[:end], v[:end], 8 ** -.5, output)
                torch.testing.assert_close(output, expected)
                old_plan = sparse._qc_mask_plans
                qc_attention.apply_masks(sparse, q[positions], k[:end], v[:end], 8 ** -.5, output)
                self.assertIs(sparse._qc_mask_plans, old_plan)
