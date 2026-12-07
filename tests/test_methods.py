"""CPU tests: method registry, plain layout, model profiles, TreeKV budget, selection replay of every method."""
import copy
import math
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from runner.config import METHODS, configurations, engine_config, validate_sample
from runner.layout import boundaries, context_end
from runner.profiles import profile_of
from runner.verify import verify_diagnostics

NS = types.SimpleNamespace


class RegistryTests(unittest.TestCase):
    def test_configurations(self):
        names = [c['name'] for c in configurations()]
        self.assertEqual(names, ['full'] + [f'{m}-{p}' for m in METHODS[1:] for p in (10, 20, 30)])
        self.assertEqual([c['name'] for c in configurations(['treekv'], [20])], ['treekv-20'])
        for bad in (['nope'], ['full', 'full'], []):
            with self.assertRaises(ValueError):
                configurations(bad)
        with self.assertRaises(ValueError):
            configurations(percentages=[0])

    def test_variant_masks(self):
        """treekv is the only shipped TreeKV; the diagnostic variants differ from it in exactly one factor."""
        from runner.config import TREEKV
        from ucm.sparse.prophetkv import prophetkv as worker
        from ucm.sparse.prophetkv.selection import TREEKV as WORKER_TREEKV
        self.assertEqual(METHODS[1:], worker.METHODS)
        self.assertEqual(TREEKV, WORKER_TREEKV)
        expected = dict(prophetkv=(False, False, False), cacheblend=(False, False, False), epic=(False, False, False),
                        infoflow=(False, False, False), treekv=(True, True, True), treekv_noqm=(True, True, False),
                        treekv_nomask=(True, False, False), prophetkv_mask=(False, True, True),
                        treekv_qread=(True, False, False), treekv_nos4=(True, False, False),
                        treekv_topk=(True, False, False), treekv_sqm2=(True, True, True), treekv_sqm4=(True, True, True),
                        treekv_sqm8=(True, True, True), treekv_link=(True, True, True),
                        treekv_qmlast=(True, True, True), treekv_qmstat=(True, True, True),
                        treekv_rows=(True, True, True), treekv_qc=(True, True, True),
                        treekv_qcl=(True, True, True))
        for method, (tree, masks, question) in expected.items():
            sparse = NS(method=method)
            self.assertEqual((method in TREEKV, worker.ProphetKV.masks.fget(sparse),
                              worker.ProphetKV.question_mask.fget(sparse)), (tree, masks, question), method)
            penalty = worker.ProphetKV.question_penalty.fget(sparse)
            self.assertEqual(penalty, float(method[-1]) if method.startswith('treekv_sqm') else None, method)
            self.assertEqual(worker.ProphetKV.last_row_free.fget(sparse), method in ('treekv_qmlast', 'treekv_qcl'), method)

    def test_engine_config(self):
        full = engine_config('/m', 'qwen3-4b-instruct-2507', cached=False)
        self.assertNotIn('kv_transfer_config', full)
        self.assertEqual((full['max_model_len'], full['max_num_batched_tokens'], full['block_size']), (73728, 16384, 64))
        self.assertFalse(full['enable_prefix_caching'])
        cached = engine_config('/m', 'llama-3.1-8b-instruct', cached=True, cache_dir='/c', window=116736,
                               transfer_buffers=2048, record_link_strength=True)
        extra = cached['kv_transfer_config']['kv_connector_extra_config']
        self.assertEqual(cached['max_model_len'], 116736)
        self.assertEqual(extra['ucm_connectors'][0]['ucm_connector_config']['buffer_number'], 2048)
        sparse = extra['ucm_sparse_config']['ProphetKV']
        self.assertEqual((sparse['chunk_end_token_id'], sparse['record_link_strength']), (-1, True))
        self.assertNotIn('rope_scaling', cached)
        self.assertEqual(engine_config('/m', 'qwen3-32b', cached=False)['rope_scaling']['factor'], 4.0)
        with self.assertRaises(ValueError):
            engine_config('/m', 'qwen3-4b-instruct-2507', cached=True)


class LayoutTests(unittest.TestCase):
    def test_boundaries_share_context_end_across_chunk_sizes(self):
        length, question = 64631, 64538
        small, large = boundaries(length, question, 512), boundaries(length, question, 4096)
        self.assertEqual(small[-2:], large[-2:])
        self.assertEqual(context_end(length, question), 64320)  # min(question, length - 256) rounded down to 64
        self.assertTrue(all(b % 64 == 0 for b in small[:-1]))
        self.assertEqual(small[:3], [0, 512, 1024])
        self.assertGreaterEqual(length - small[-2], 256)
        self.assertLessEqual(small[-2], question)
        # A question far from the end still leaves the whole question in the suffix.
        b = boundaries(70000, 60001, 4096)
        self.assertEqual(b[-2], 59968)  # 60001 rounded down to a 64-token block
        with self.assertRaises(ValueError):
            boundaries(1000, 900, 4096)
        with self.assertRaises(ValueError):
            boundaries(70000, 60001, 100)

    def sample(self, chunk=512):
        ids = list(range(5000))
        return dict(token_ids=ids, boundaries=boundaries(5000, 4900, chunk), chunk_size=chunk, layout='plain',
                    question_positions=list(range(4900, 4950)), thinking=False, max_output_tokens=32)

    def test_validate_sample(self):
        validate_sample(self.sample(), 8192, 512)
        with self.assertRaises(ValueError):
            validate_sample(self.sample(), 8192, 4096)  # chunk size mismatch
        with self.assertRaises(ValueError):
            validate_sample(self.sample(), 5010, 512)   # prompt + output exceeds the window
        leaked = self.sample(); leaked['answers'] = ['x']
        with self.assertRaises(ValueError):
            validate_sample(leaked, 8192, 512)
        early = self.sample(); early['question_positions'] = [100]
        with self.assertRaises(ValueError):
            validate_sample(early, 8192, 512)


class ProfileTests(unittest.TestCase):
    def test_three_checkpoints(self):
        qwen4 = dict(model_type='qwen3', num_hidden_layers=36, hidden_size=2560, max_position_embeddings=262144)
        qwen32 = dict(model_type='qwen3', num_hidden_layers=64, hidden_size=5120, max_position_embeddings=40960)
        llama = dict(model_type='llama', num_hidden_layers=32, hidden_size=4096, max_position_embeddings=131072,
                     rope_scaling=dict(rope_type='llama3', factor=8.0))
        self.assertEqual(profile_of(qwen4)[0], 'qwen3-4b-instruct-2507')
        self.assertEqual(profile_of(qwen32)[0], 'qwen3-32b')
        self.assertEqual(profile_of(llama)[0], 'llama-3.1-8b-instruct')
        for bad in (dict(qwen4, max_position_embeddings=40960), dict(llama, model_type='mistral'),
                    dict(qwen4, quantization_config={'bits': 4})):
            with self.assertRaises(ValueError):
                profile_of(bad)


class TreeBudgetTests(unittest.TestCase):
    def sparse(self, ratio, b, method='treekv'):
        tokens = list(range(b[-1]))
        store = {hash(tuple(tokens[a:z])): np.random.default_rng(a).random(z - a) for a, z in zip(b[1:-2], b[2:-1])}
        return NS(method=method, ratio=ratio, link_store=store, prompt_token_ids=tokens)

    def test_selection_variants(self):
        from ucm.sparse.prophetkv import runtime
        b = (0, 64, 128, 192, 256, 512)
        scores = torch.rand(256)
        with patch.object(runtime, 'tp_group', lambda: NS(world_size=1)):
            base = runtime.tree_selection(self.sparse(.25, b), scores, b)
            for method in ('treekv_noqm', 'treekv_nomask', 'treekv_qread', 'treekv_sqm4', 'treekv_link',
                           'treekv_qmlast', 'treekv_rows', 'treekv_qc', 'treekv_qcl'):  # same selection as treekv
                self.assertEqual(runtime.tree_selection(self.sparse(.25, b, method), scores, b)[1].tolist(),
                                 base[1].tolist())
            self.assertNotIn('link_strength', base[2])
            link = runtime.tree_selection(self.sparse(.25, b, 'treekv_link'), scores, b)[2]['link_strength']
            self.assertEqual(runtime.tree_selection(self.sparse(.25, b, 'treekv_rows'), scores, b)[2]['link_strength'],
                             link)
            self.assertEqual(len(link), 192)
            self.assertEqual([i for i, x in enumerate(link) if x is None], [0, 64, 128])
            _, selected, extra = runtime.tree_selection(self.sparse(.25, b, 'treekv_nos4'), scores, b)
            self.assertEqual(extra['forced'], [])
            self.assertEqual(len(selected), 48)
            _, selected, extra = runtime.tree_selection(self.sparse(.25, b, 'treekv_topk'), scores, b)
            rest = [p for p in (torch.argsort(scores[64:], descending=True, stable=True) + 64).tolist()
                    if p not in extra['forced']][:48 - len(extra['forced'])]
            self.assertEqual(selected.tolist(), sorted(extra['forced'] + rest))

    def test_forced_tokens_are_inside_the_budget(self):
        from ucm.sparse.prophetkv import runtime
        b = (0, 64, 128, 192, 256, 512)
        scores = torch.rand(256)
        with patch.object(runtime, 'tp_group', lambda: NS(world_size=1)):
            eligible, selected, extra = runtime.tree_selection(self.sparse(.25, b), scores, b)
            self.assertEqual(len(eligible), 192)
            self.assertEqual(len(selected), math.floor(192 * .25))
            self.assertEqual(extra['forced'], [64, 65, 66, 67, 128, 129, 130, 131, 192, 193, 194, 195])
            self.assertTrue(set(extra['forced']) <= set(selected.tolist()))
            self.assertEqual(selected.tolist(), sorted(set(selected.tolist())))
            with self.assertRaisesRegex(ValueError, 'forced'):
                runtime.tree_selection(self.sparse(.05, b), scores, b)  # 9 < 12 forced

    def test_tree_need_matches_brute_force(self):
        from ucm.sparse.prophetkv.selection import tree_need
        rng = np.random.default_rng(0)
        for n in (1, 2, 7, 30):
            s, u = rng.random(n), rng.random(n)
            s[0] = -np.inf
            need = tree_need(s, u)

            def brute(a, z, best):  # node [a, z): split at the weakest inner gap, leftmost on ties
                d = u[a:z].mean()
                best = max(best, d)
                if z - a == 1:
                    return {a: max(u[a], best)}
                k = min(range(a + 1, z), key=lambda i: (s[i], i))
                return {**brute(a, k, best), **brute(k, z, best)}
            expected = brute(0, n, -np.inf)
            np.testing.assert_allclose(need, [expected[t] for t in range(n)])


class ChunkKeyTests(unittest.TestCase):
    def test_identical_chunks_never_share_a_block_file(self):
        # UCM 0.3.0's store merges reads of one file within a load, so a block file loaded into two GPU blocks
        # is read short; every chunk position must have its own keys, identical chunks included.
        from runner.sweep import PromptCache
        from ucm.sparse.prophetkv.lifecycle import seed_value
        filler = list(range(1000, 1128))
        ids = list(range(128)) + filler * 3 + list(range(5000, 5300))
        b = [0, 128, 256, 384, 512, 812]
        sample = dict(token_ids=ids, boundaries=b)
        cache = PromptCache('/tmp/unused', '/m', 1, 'a' * 32, sample)
        self.assertEqual(len(cache.chunks), 4)                 # no deduplication of the three filler chunks
        self.assertEqual(len(cache.files), 4 * 2)              # 4 chunks x 2 blocks, all distinct
        self.assertNotEqual(seed_value('a' * 32, 1), seed_value('a' * 32, 2))
        with self.assertRaises(ValueError):
            seed_value('a' * 32, '1')


class ReplayTests(unittest.TestCase):
    def events(self, method, ratio, selected, scores, b, **extra):
        length = b[-1]
        event = dict(kind='selection', method=method, ratio=ratio, scores=scores, selected_positions=selected,
                     alignment_count=4, **extra)
        events = [event]
        required = selected + list(range(b[-2], length))
        for start in range(b[1], length, 16384):
            stop = min(start + 16384, length)
            positions = [p for p in required if start <= p < stop]
            events.append(dict(kind='prefill_step', start=start, end=stop, scheduled_tokens=stop - start,
                               recomputed_tokens=len(positions), no_forward=not positions,
                               prefill_complete=stop == length))
            events.extend(dict(kind='layer_counts', layer=f'model.layers.{i}.self_attn.attn', start=start, end=stop,
                               selected_positions=positions, selected_set_verified=True, projection_tokens=len(positions),
                               attention_tokens=len(positions), ffn_tokens=len(positions)) for i in range(4))
        return [dict(rank=0, diagnostics=events)]

    def test_topk_methods_replay(self):
        b = [0, 64, 128, 192, 600]
        scores = [float((i * 37) % 11) for i in range(128)]
        for method in ('prophetkv', 'cacheblend'):
            order = sorted(range(128), key=lambda i: (-scores[i], i))[:25]
            selected = sorted(i + 64 for i in order)
            workers = self.events(method, .2, selected, scores, b)
            self.assertEqual(verify_diagnostics(workers, dict(boundaries=b), method, .2, 1, 4), selected)
            wrong = copy.deepcopy(workers)
            wrong[0]['diagnostics'][0]['selected_positions'] = selected[1:] + [127]
            with self.assertRaises(RuntimeError):
                verify_diagnostics(wrong, dict(boundaries=b), method, .2, 1, 4)
            with self.assertRaises(RuntimeError):
                verify_diagnostics(workers, dict(boundaries=b), 'treekv' if method == 'prophetkv' else 'prophetkv',
                                   .2, 1, 4)

    def test_treekv_replay_requires_forced_inside_budget(self):
        b = [0, 64, 128, 192, 600]
        forced = [64, 65, 66, 67, 128, 129, 130, 131]
        selected = sorted(forced + list(range(140, 157)))  # 25 = floor(128 * .2)
        workers = self.events('treekv', .2, selected, [1.] * 128, b, forced=forced, budget=25)
        verify_diagnostics(workers, dict(boundaries=b), 'treekv', .2, 1, 4)
        over = self.events('treekv', .2, sorted(forced + list(range(140, 158))), [1.] * 128, b, forced=forced,
                           budget=26)
        with self.assertRaisesRegex(RuntimeError, 'TreeKV'):
            verify_diagnostics(over, dict(boundaries=b), 'treekv', .2, 1, 4)
        missing = self.events('treekv', .2, sorted(forced[1:] + list(range(140, 158))), [1.] * 128, b,
                              forced=forced, budget=25)
        with self.assertRaisesRegex(RuntimeError, 'TreeKV'):
            verify_diagnostics(missing, dict(boundaries=b), 'treekv', .2, 1, 4)


if __name__ == '__main__':
    unittest.main()


class BaselineSelectionTests(unittest.TestCase):
    def test_epic_positions(self):
        from ucm.sparse.prophetkv.selection import epic_positions
        b = [0, 128, 640, 1024, 1600, 2000]  # reused chunks 512, 384, 576; suffix 400
        for ratio in (0.1, 0.15, 0.2, 0.3, 1.0):
            sel = epic_positions(b, ratio)
            self.assertEqual(len(sel), math.floor(1472 * ratio))
            self.assertEqual(sel, sorted(set(sel)))
            for a, z in zip(b[1:-2], b[2:-1]):
                mine = [p for p in sel if a <= p < z]
                self.assertEqual(mine, list(range(a, a + len(mine))))  # a head of the chunk
                self.assertLessEqual(abs(len(mine) - (z - a) * len(sel) / 1472), 1)
        self.assertEqual(epic_positions(b, 1.0), list(range(128, 1600)))

    def test_infoflow_attention(self):
        from ucm.sparse.prophetkv.selection import infoflow_attention
        torch.manual_seed(0)
        C, S, H, Hk, D = 50, 12, 8, 2, 16
        q, ck, ks = torch.randn(S, H, D), torch.randn(C, Hk, D), torch.randn(S, Hk, D)
        rows = torch.tensor([3, 7, 11])
        got = infoflow_attention(q[rows], ck, ks, rows, D ** -.5, row_tile=2)
        keys = torch.cat((ck, ks)).repeat_interleave(H // Hk, dim=1)
        want = torch.zeros(len(rows), C)
        for i, r in enumerate(rows.tolist()):
            logits = torch.einsum('hd,khd->hk', q[r], keys[:C + r + 1]) * D ** -.5
            want[i] = logits.softmax(-1)[:, :C].sum(0)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


class LinkStrengthTilingTests(unittest.TestCase):
    def test_row_tiles_match_the_full_band(self):
        from ucm.sparse.prophetkv.selection import F3Recorder
        torch.manual_seed(0)
        T, H, Hk, D = 301, 4, 2, 16
        q, k = torch.randn(T, H * D), torch.randn(T, Hk * D)
        full = F3Recorder(tuple(range(T)), D, 8); full.add_layer(0, q, k)
        tiled = F3Recorder(tuple(range(T)), D, 8); tiled.ROWS = 64; tiled.add_layer(0, q, k)
        torch.testing.assert_close(tiled.acc, full.acc, rtol=1e-5, atol=1e-6)


def _cpu_varlen(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, softmax_scale, causal,
                return_softmax_lse):
    """CPU stand-in for flash_attn_varlen_func with one sequence: GQA, bottom-right causal; returns (out, lse[H, Nq])."""
    g = q.shape[1] // k.shape[1]
    kk, vv = k.float().repeat_interleave(g, 1), v.float().repeat_interleave(g, 1)
    s = torch.einsum('qhd,khd->hqk', q.float(), kk) * softmax_scale
    if causal:
        nq, nk = len(q), len(k)
        s = s.masked_fill(torch.arange(nk)[None, :] > torch.arange(nq)[:, None] + nk - nq, float('-inf'))
    lse = torch.logsumexp(s, -1)
    return torch.einsum('hqk,khd->qhd', (s - lse[..., None]).exp(), vv), lse


class SoftQuestionMaskTests(unittest.TestCase):
    """attention.masked_suffix_attention against a dense reference: hard mask = allowed context + causal suffix;
    soft mask (treekv_sqm*) = every context key, the stale ones with logits lowered by the penalty."""

    def setUp(self):
        torch.manual_seed(0)
        self.ctx, self.nq, H, Hkv, D = 64, 5, 4, 2, 8
        n = self.ctx + self.nq
        self.query, self.k, self.v = torch.randn(n, H, D), torch.randn(n, Hkv, D), torch.randn(n, Hkv, D)
        self.positions = torch.arange(self.ctx, n)  # the step computes the prompt suffix
        self.bounds = [0, 16, 40, self.ctx, n]
        self.allowed = torch.cat((torch.arange(16), torch.tensor([20, 21, 33, 50, 51, 52])))
        self.scale = D ** -.5
        import sys
        self.mods = patch.dict(sys.modules, {'vllm': types.ModuleType('vllm'),
                                             'vllm.vllm_flash_attn': NS(flash_attn_varlen_func=_cpu_varlen)})
        self.mods.start()

    def tearDown(self):
        self.mods.stop()

    def reference(self, penalty):
        q = self.query[self.ctx:]; g = q.shape[1] // self.k.shape[1]
        s = torch.einsum('qhd,khd->hqk', q, self.k.repeat_interleave(g, 1)) * self.scale
        bias = torch.zeros(len(self.k))
        stale = torch.ones(self.ctx, dtype=torch.bool); stale[self.allowed] = False
        bias[:self.ctx][stale] = float('-inf') if penalty is None else -penalty
        causal = torch.arange(len(self.k))[None, :] > self.positions[:, None]
        s = (s + bias).masked_fill(causal, float('-inf'))
        return torch.einsum('hqk,khd->qhd', s.softmax(-1), self.v.repeat_interleave(g, 1))

    def run_mask(self, penalty):
        from ucm.sparse.prophetkv.attention import masked_suffix_attention, suffix_plan
        plan = suffix_plan(self.positions, self.bounds, self.allowed, soft=penalty is not None)
        out = torch.zeros(self.nq, *self.query.shape[1:])
        masked_suffix_attention(self.query[self.ctx:], self.k, self.v, plan, self.scale, out, penalty)
        return out

    def test_hard_and_soft_match_reference(self):
        for penalty in (None, 0., 2., 4., 8.):
            torch.testing.assert_close(self.run_mask(penalty), self.reference(penalty), atol=1e-5, rtol=1e-5,
                                       msg=str(penalty))

    def test_soft_limits(self):
        torch.testing.assert_close(self.run_mask(60.), self.run_mask(None), atol=1e-5, rtol=1e-5)
        q = self.query[self.ctx:]; g = q.shape[1] // self.k.shape[1]
        s = torch.einsum('qhd,khd->hqk', q, self.k.repeat_interleave(g, 1)) * self.scale
        s = s.masked_fill(torch.arange(len(self.k))[None, :] > self.positions[:, None], float('-inf'))
        plain = torch.einsum('hqk,khd->qhd', s.softmax(-1), self.v.repeat_interleave(g, 1))
        torch.testing.assert_close(self.run_mask(0.), plain, atol=1e-5, rtol=1e-5)

    def test_last_row_free(self):
        """treekv_qmlast: every suffix row but the last is masked; the last row keeps the plain attention in out."""
        from ucm.sparse.prophetkv.attention import masked_suffix_attention, suffix_plan
        plan = suffix_plan(self.positions, self.bounds, self.allowed, last_free=True)
        self.assertEqual(plan['rows'].tolist(), list(range(self.nq - 1)))
        out = torch.full((self.nq, *self.query.shape[1:]), 7.)
        masked_suffix_attention(self.query[self.ctx:], self.k, self.v, plan, self.scale, out)
        torch.testing.assert_close(out[:-1], self.reference(None)[:-1], atol=1e-5, rtol=1e-5)
        self.assertTrue(bool((out[-1] == 7.).all()))

    def test_question_mass_record(self):
        """treekv_qmstat: the hard-mask output is unchanged; the record is lse_stale - lse_allowed per head."""
        from ucm.sparse.prophetkv.attention import masked_suffix_attention, suffix_plan
        plan = suffix_plan(self.positions, self.bounds, self.allowed, soft=True)
        got = []
        out = torch.zeros(self.nq, *self.query.shape[1:])
        masked_suffix_attention(self.query[self.ctx:], self.k, self.v, plan, self.scale, out, None, got.append)
        torch.testing.assert_close(out, self.run_mask(None), atol=0, rtol=0)
        q = self.query[self.ctx:]; g = q.shape[1] // self.k.shape[1]
        s = torch.einsum('qhd,khd->qhk', q, self.k.repeat_interleave(g, 1)[:self.ctx]) * self.scale
        stale = torch.ones(self.ctx, dtype=torch.bool); stale[self.allowed] = False
        d = torch.logsumexp(s[..., stale], -1) - torch.logsumexp(s[..., ~stale], -1)
        self.assertEqual(len(got), 1)
        torch.testing.assert_close(torch.tensor(got[0]['last_row']), d[-1], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(torch.tensor(got[0]['mean_rows']), d.mean(0), atol=1e-4, rtol=1e-4)
