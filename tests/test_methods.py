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
        """treekv and treekv_qc share the tree selection and the masks; no other method masks."""
        from runner.config import TREEKV
        from ucm.sparse.prophetkv import prophetkv as worker
        from ucm.sparse.prophetkv.selection import TREEKV as WORKER_TREEKV
        self.assertEqual(METHODS[1:], worker.METHODS)
        self.assertEqual(TREEKV, WORKER_TREEKV)
        expected = dict(prophetkv=(False, False), cacheblend=(False, False), epic=(False, False),
                        infoflow=(False, False), treekv=(True, True), treekv_qc=(True, True))
        self.assertEqual(set(expected), set(worker.METHODS))
        for method, (tree, masks) in expected.items():
            sparse = NS(method=method)
            self.assertEqual((method in TREEKV, worker.ProphetKV.masks.fget(sparse)), (tree, masks), method)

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


class NullMuTests(unittest.TestCase):
    def test_committed_files(self):
        """Every committed mu matches its profile; a profile without one is refused with the command that makes it."""
        from runner.config import NULL_MU, null_mu_file
        from runner.profiles import PROFILES
        files = sorted(p.stem for p in NULL_MU.glob('*.pt'))
        self.assertLessEqual({'llama-3.1-8b-instruct', 'qwen3-4b-instruct-2507'}, set(files))
        for name in files:
            mu = torch.load(null_mu_file(name), weights_only=True)['mu']
            self.assertEqual((mu.dtype, mu.ndim, mu.shape[0]), (torch.float32, 3, PROFILES[name]['num_hidden_layers']))
            self.assertTrue(torch.isfinite(mu).all())
        with self.assertRaisesRegex(FileNotFoundError, 'calibrate_null_mu'):
            null_mu_file('no-such-profile')

    def test_calibration(self):
        """The hooks average the pre-RoPE queries of every position after the skipped ones (Qwen3: after q_norm)."""
        from runner.calibrate_null_mu import mean_queries, sequences
        from transformers import LlamaConfig, LlamaModel, Qwen3Config, Qwen3Model
        batches = sequences(lambda t: [ord(c) % 50 for c in t], ['abcdefgh'] * 9, tokens=20, seq=16, skip=4)
        self.assertEqual([len(s) for s in batches], [16, 16])
        with self.assertRaises(ValueError):
            sequences(lambda t: [1] * len(t), ['short'], tokens=20, seq=16, skip=4)
        kw = dict(vocab_size=50, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2)
        for config, decoder in ((LlamaConfig(**kw), LlamaModel), (Qwen3Config(head_dim=16, **kw), Qwen3Model)):
            torch.manual_seed(0)
            inner = decoder(config).eval()
            model = NS(config=config, model=inner, get_input_embeddings=inner.get_input_embeddings)
            mu, count = mean_queries(model, batches, 4)
            self.assertEqual(count, 24)
            with torch.inference_mode():
                a, rows = inner.layers[0].self_attn, []
                for ids in batches:
                    q = a.q_proj(inner.layers[0].input_layernorm(inner.embed_tokens(torch.tensor([ids]))))
                    q = q.view(16, 4, -1)
                    rows.append((a.q_norm(q) if hasattr(a, 'q_norm') else q)[4:])
            torch.testing.assert_close(mu[0], torch.cat(rows).mean(0))

    def test_rank_slice(self):
        """Each tensor-parallel rank reads its own heads; a mu of another shape is refused."""
        from runner.config import null_mu_file
        from ucm.sparse.prophetkv import runtime
        full = torch.load(null_mu_file('qwen3-4b-instruct-2507'), weights_only=True)['mu']
        def sparse(heads, dim=128):
            return NS(profile_name='qwen3-4b-instruct-2507',
                      model=NS(layers=[NS(self_attn=NS(num_heads=heads, head_dim=dim))] * 36))
        for rank in (0, 1):
            with patch.object(runtime, 'tp_group', lambda: NS(world_size=2, rank_in_group=rank)):
                self.assertTrue(torch.equal(runtime.null_mu(sparse(16), 'cpu'), full[:, rank * 16:(rank + 1) * 16]))
                with self.assertRaises(RuntimeError):
                    runtime.null_mu(sparse(32), 'cpu')


class TreeBudgetTests(unittest.TestCase):
    def sparse(self, ratio, b, method='treekv'):
        tokens = list(range(b[-1]))
        store = {hash(tuple(tokens[a:z])): np.random.default_rng(a).random(z - a) for a, z in zip(b[1:-2], b[2:-1])}
        return NS(method=method, ratio=ratio, link_store=store, prompt_token_ids=tokens)

    def test_selection_variants(self):
        """treekv_qc: stable top-k of tree_need_chunks over the forced chunk heads; treekv: of tree_need."""
        from ucm.sparse.prophetkv import runtime
        from ucm.sparse.prophetkv.selection import tree_need, tree_need_chunks
        b = (0, 64, 128, 192, 256, 512)
        scores = torch.rand(256)
        with patch.object(runtime, 'tp_group', lambda: NS(world_size=1)):
            for method in ('treekv', 'treekv_qc'):
                sparse = self.sparse(.25, b, method)
                s = np.concatenate([sparse.link_store[hash(tuple(range(a, z)))] for a, z in ((64, 128), (128, 192), (192, 256))])
                s[[0, 64, 128]] = -np.inf
                u = scores[64:].double().numpy()
                need = tree_need(s, u) if method == 'treekv' else tree_need_chunks(s, u, [0, 64, 128, 192], 4)
                heads = {c + i for c in (0, 64, 128) for i in range(4)}
                rest = [t for t in np.argsort(-need, kind='stable') if t not in heads][:48 - 12]
                self.assertEqual(runtime.tree_selection(sparse, scores, b)[1].tolist(),
                                 sorted(int(t) + 64 for t in heads | set(rest)))

    def test_tree_need_chunks(self):
        """The root splits straight into the chunks: no chunk inherits from its neighbours; chunk heads are in no mean."""
        import numpy as np
        from ucm.sparse.prophetkv.selection import tree_need_chunks
        starts = [0, 8, 16, 24, 32]
        s = np.full(32, .5); u = np.repeat([4., 0., 0., 10.], 8)
        self.assertEqual(list(tree_need_chunks(s, u, starts, 0)[::8]), [4, 3.5, 3.5, 10])
        for a in starts[:-1]: u[a:a + 4] = 1000
        need = tree_need_chunks(s, u, starts, 4)
        self.assertEqual(list(need[4::8]), [4, 3.5, 3.5, 10]); self.assertEqual(need[0], 0)
        rng = np.random.default_rng(0); s = rng.random(32); u = rng.random(32)
        body = np.ones(32, bool)
        for a in starts[:-1]: body[a:a + 4] = False
        def nodes(a, z):
            yield a, z
            if z - a > 1:
                m = a + 1 + int(np.argmin(s[a + 1:z])); yield from nodes(a, m); yield from nodes(m, z)
        want = np.zeros(32)
        for a, z in zip(starts[:-1], starts[1:]):
            for x, y in nodes(a + 4, z): want[x:y] = np.maximum(want[x:y], u[x:y].mean())
        want[body] = np.maximum(want[body], u[body].mean())
        np.testing.assert_allclose(tree_need_chunks(s, u, starts, 4), want, rtol=1e-12)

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


class QuestionMaskTests(unittest.TestCase):
    """attention.masked_suffix_attention against a dense reference: the suffix rows attend the allowed context keys
    (chunk 0 and the recomputed positions) and the causal suffix."""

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

    def test_matches_reference(self):
        from ucm.sparse.prophetkv.attention import masked_suffix_attention, suffix_plan
        q = self.query[self.ctx:]; g = q.shape[1] // self.k.shape[1]
        s = torch.einsum('qhd,khd->hqk', q, self.k.repeat_interleave(g, 1)) * self.scale
        bias = torch.zeros(len(self.k))
        stale = torch.ones(self.ctx, dtype=torch.bool); stale[self.allowed] = False
        bias[:self.ctx][stale] = float('-inf')
        s = (s + bias).masked_fill(torch.arange(len(self.k))[None, :] > self.positions[:, None], float('-inf'))
        reference = torch.einsum('hqk,khd->qhd', s.softmax(-1), self.v.repeat_interleave(g, 1))
        plan = suffix_plan(self.positions, self.bounds, self.allowed)
        out = torch.zeros(self.nq, *self.query.shape[1:])
        masked_suffix_attention(q, self.k, self.v, plan, self.scale, out)
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)
