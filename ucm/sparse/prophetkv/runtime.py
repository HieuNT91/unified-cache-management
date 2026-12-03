"""Token selection before layer 0 of a cached prompt, using the loaded decoder and the once-aligned paged KV.

  prophetkv   probe: the question rows run through every layer on the stale cache; score = attention mass on each
              context key (softmax over all context keys, mean over question rows, heads and layers).
  treekv      probe from the first question token to the end of the prompt, with the first 4 tokens of every reused
              chunk recomputed in a local copy of the cache; need = tree_need(link strength, score); the same
              4 tokens per chunk are forced and counted inside the budget.
  cacheblend  CacheBlend (YaoJiayi/CacheBlend, vllm_blend/vllm/attention/backends/xformers.py): every context token
              is recomputed at layer 0 and layer 1 (its fresh K/V replace the stale K/V of those two layers);
              score = squared L2 distance between fresh and stale layer-1 values, summed over heads and dims.
Every method recomputes floor(ratio * eligible) context tokens; eligible = reused context (chunk 0 is exact).
"""
import math
import time
import torch
from .selection import context_importance, select, LayerAlignment

S4 = 4  # forced leading tokens of every reused chunk (TreeKV)


def delta_rotation_table(table):
    """Remove only YaRN's common magnitude multiplier from delta rotations (1.0 for native RoPE tables)."""
    if (not isinstance(table, torch.Tensor) or table.ndim != 2 or
            not table.shape[0] or not table.shape[1] or table.shape[1] % 2):
        raise RuntimeError('Expected an initialized two-dimensional RoPE cos/sin cache')
    amplitude = table[0, :table.shape[-1] // 2].float().mean()
    if not torch.isfinite(amplitude) or amplitude <= 0:
        raise RuntimeError('Invalid RoPE magnitude scale')
    return (table.float() / amplitude).to(table.dtype)


def tp_group():
    from vllm.distributed import get_tp_group
    return get_tp_group()


def all_reduce(x):
    from vllm.distributed import tensor_model_parallel_all_reduce
    return tensor_model_parallel_all_reduce(x) if tp_group().world_size > 1 else x


def broadcast(selected):
    group = tp_group()
    if group.world_size > 1 and selected.numel():
        selected = group.broadcast(selected, src=0)
    return selected


def project(layer, hidden, residual, positions):
    """input_layernorm + QKV (+ per-head q/k RMSNorm on Qwen3) + RoPE, as the decoder layer computes them."""
    if residual is None:
        residual = hidden
        hidden = layer.input_layernorm(hidden)
    else:
        hidden, residual = layer.input_layernorm(hidden, residual)
    a = layer.self_attn
    qkv, _ = a.qkv_proj(hidden)
    q, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
    if hasattr(a, 'q_norm'):
        q = a.q_norm(q.reshape(-1, a.num_heads, a.head_dim)).reshape(-1, a.q_size)
        k = a.k_norm(k.reshape(-1, a.num_kv_heads, a.head_dim)).reshape(-1, a.kv_size)
    q, k = a.rotary_emb(positions, q, k)
    return (q.reshape(-1, a.num_heads, a.head_dim), k.reshape(-1, a.num_kv_heads, a.head_dim),
            v.reshape(-1, a.num_kv_heads, a.head_dim), residual)


def finish_layer(layer, attention, residual):
    """o_proj + post_attention_layernorm + MLP for rows whose attention output is `attention` [n, H, D]."""
    h, _ = layer.self_attn.o_proj(attention.reshape(len(attention), -1))
    h, residual = layer.post_attention_layernorm(h, residual)
    return layer.mlp(h), residual


def head_dim(layer):
    return layer.self_attn.head_dim


def setup(worker):
    from ucm.sparse.state import get_ucm_sparse, has_ucm_sparse
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from runner.profiles import profile_of
    if not has_ucm_sparse():
        return {'full': True}
    sparse = get_ucm_sparse()
    model = worker.model_runner.model.model
    _, spec = profile_of(worker.vllm_config.model_config.hf_config)
    if model.__class__.__name__ != spec['model_class'] or len(model.layers) != spec['num_hidden_layers']:
        raise RuntimeError(f"Model must be an unpartitioned {spec['model_class']} (TP supported, PP unsupported)")
    sparse.model = model
    group = get_kv_transfer_group()
    connector = getattr(group, 'connector', group)
    sparse.connector = connector
    # YaRN embeds a magnitude scale in Q/K. Delta rotation must not apply it twice to keys that were already
    # rotated during chunk construction.
    if not hasattr(connector, 'prophet_delta_normalized'):
        # vLLM 0.9.2 does not always call the connector's model setup hook.
        if getattr(connector, 'cos_sin_cache', None) is None:
            connector.setup_model(worker.model_runner.model)
        connector.cos_sin_cache = delta_rotation_table(connector.cos_sin_cache)
        connector.prophet_delta_normalized = True
    if hasattr(connector, 'prophet_aligned'):
        return {'installed': True}
    guard = LayerAlignment()
    connector.prophet_aligned = guard.layers
    wait = connector.wait_for_layer_load
    connector.wait_for_layer_load = lambda name: guard.apply(name, wait)
    return {'installed': True, 'layers': len(model.layers)}


def set_request(worker, request_id, boundaries, question_positions):
    from ucm.sparse.state import get_ucm_sparse
    from .selection import RequestMetadata
    get_ucm_sparse().request_state.arm(RequestMetadata(request_id, tuple(boundaries), tuple(question_positions)))


def forced_positions(b):
    """The first S4 tokens of every reused chunk."""
    return [x + i for x in b[1:-2] for i in range(S4) if x + i < b[-2]]


def tree_selection(sparse, scores, b):
    """need(t) on the min-Cartesian tree of each chunk's construction-time link strength (selection.tree_need,
    chunk starts are -inf gaps), u = probe scores normalised to sum 1. The budget floor(ratio * eligible) INCLUDES
    the forced first S4 tokens of every reused chunk; the rest is filled by need (stable top-k)."""
    import numpy as np
    from .selection import tree_need
    eligible = scores[b[1]:]
    t0 = time.perf_counter()
    store, tokens = getattr(sparse, 'link_store', {}), sparse.prompt_token_ids
    s = np.empty(b[-2] - b[1])
    for a, z in zip(b[1:-2], b[2:-1]):
        key = hash(tuple(tokens[a:z]))
        if key not in store:
            raise RuntimeError('Missing construction-time link strength for a context chunk')
        s[a - b[1]:z - b[1]] = store[key]; s[a - b[1]] = -np.inf
    u = eligible.double().cpu().numpy(); u = u / max(u.sum(), 1e-30)
    need = tree_need(s, u)
    forced = forced_positions(b)
    count = math.floor(len(eligible) * sparse.ratio)
    if count < len(forced):
        raise ValueError(f'Budget {count} is below the {len(forced)} forced chunk-start tokens; raise the ratio')
    chosen = set(forced)
    for p in np.argsort(-need, kind='stable') + b[1]:
        if len(chosen) >= count:
            break
        chosen.add(int(p))
    selected = torch.tensor(sorted(chosen), device=scores.device, dtype=torch.long)
    return eligible, broadcast(selected), dict(budget=count, forced=forced, tree_seconds=time.perf_counter() - t0)


def readers(sparse):
    """Probe rows, relative to the fresh suffix: the question (ProphetKV) or everything from the first question
    token to the end of the prompt (TreeKV)."""
    b, q = sparse.request.boundaries, sparse.request.question_positions
    rows = range(q[0], b[-1]) if sparse.method == 'treekv' else q
    return [p - b[-2] for p in rows]


@torch.inference_mode()
def probe(sparse, query_budget=16384):
    """ProphetKV / TreeKV probe. The saved fresh suffix runs through every layer on the stale cache (attention over
    all context keys and the causal suffix); the reader rows' attention on context keys is accumulated per layer.
    No paged KV is changed. Returns (eligible scores, selected positions, diagnostics)."""
    from vllm.forward_context import get_forward_context
    from torch.nn.attention.bias import causal_lower_right
    context = get_forward_context()
    meta = sparse.request
    b = meta.boundaries
    n_suffix = b[-1] - b[-2]
    model = sparse.model
    device = model.embed_tokens.weight.device
    ids = torch.tensor(sparse.prompt_token_ids[b[-2]:], device=device)
    hidden = torch.cat([model.get_input_embeddings(ids[a:a + query_budget]) for a in range(0, n_suffix, query_budget)])
    positions = torch.arange(b[-2], b[-1], device=device)
    residual = None
    qp = torch.tensor(readers(sparse), device=device)
    s4 = sparse.method == 'treekv'
    if s4:
        # The first S4 tokens of every reused chunk are the sinks every later token of the chunk attends; left stale
        # they distort the probe's reading of the whole chunk. They are recomputed layer by layer alongside the
        # suffix, into a local copy of the context only, never into the paged cache.
        from .attention import positional_attention
        pos4 = torch.tensor(forced_positions(b), device=device, dtype=torch.long)
        h4 = model.get_input_embeddings(torch.tensor([sparse.prompt_token_ids[p] for p in pos4.tolist()],
                                                     device=device))
        r4 = None
        z4 = torch.zeros(1, device=device, dtype=torch.int32)
    scores = torch.zeros(b[-2], device=device, dtype=torch.float32)
    blocks = sparse.attn_metadata.block_table[0].long()
    cp = torch.arange(b[-2], device=device)
    slots = blocks[cp // sparse.block_size] * sparse.block_size + cp % sparse.block_size
    started = time.perf_counter()
    for i, layer in enumerate(model.layers):
        name = f'model.layers.{i}.self_attn.attn'
        sparse.connector.wait_for_layer_load(name)
        cache = context.no_compile_layers[name].kv_cache[context.virtual_engine]
        ck = cache[0, slots // sparse.block_size, slots % sparse.block_size]  # advanced indexing: a copy
        cv = cache[1, slots // sparse.block_size, slots % sparse.block_size]
        if s4:
            q4, k4, v4, r4 = project(layer, h4, r4, pos4)
            ck[pos4] = k4; cv[pos4] = v4
            o4 = torch.empty_like(q4)
            positional_attention(q4, ck, cv, o4, z4, torch.tensor([len(pos4)], device=device, dtype=torch.int32),
                                 z4, torch.tensor([b[-2]], device=device, dtype=torch.int32), pos4, len(pos4),
                                 is_causal=True, sm_scale=1.0 / math.sqrt(head_dim(layer)))
            h4, r4 = finish_layer(layer, o4, r4)
            del q4, k4, v4, o4
        projected = [project(layer, hidden[a:a + query_budget],
                             None if residual is None else residual[a:a + query_budget],
                             positions[a:a + query_budget]) for a in range(0, n_suffix, query_budget)]
        q, k, v, residual = (torch.cat([part[j] for part in projected]) for j in range(4))
        del projected
        layer_scores = torch.zeros_like(scores)
        for a in range(0, len(qp), query_budget):
            rows = qp[a:a + query_budget]
            layer_scores.add_(context_importance(q[rows], ck), alpha=len(rows) / len(qp))
        scores.add_(layer_scores)
        del layer_scores
        full_k = torch.cat((ck, k)); full_v = torch.cat((cv, v))
        next_hidden, next_residual = [], []
        for a in range(0, n_suffix, query_budget):
            z = min(a + query_budget, n_suffix)
            key_end = len(ck) + z
            output = torch.nn.functional.scaled_dot_product_attention(
                q[a:z].transpose(0, 1)[None], full_k[:key_end].transpose(0, 1)[None],
                full_v[:key_end].transpose(0, 1)[None], attn_mask=causal_lower_right(z - a, key_end),
                enable_gqa=True, dropout_p=0.)
            h, r = finish_layer(layer, output[0].transpose(0, 1), residual[a:z])
            next_hidden.append(h); next_residual.append(r)
        hidden = torch.cat(next_hidden); residual = torch.cat(next_residual)
        del ck, cv, full_k, full_v, q, k, v, output, next_hidden, next_residual
    torch.cuda.synchronize()
    # Each rank owns an equal share of the Q heads: average the local head means over the TP group, so every rank
    # repairs the same tokens.
    scores = all_reduce(scores.div_(len(model.layers))) / tp_group().world_size
    extra = {}
    if sparse.method == 'treekv':
        eligible, selected, extra = tree_selection(sparse, scores, b)
    else:
        eligible = scores[b[1]:]
        selected = broadcast(select(eligible, b[1], sparse.ratio))
    return eligible, selected, dict(probe_rows=len(qp), probe_seconds=time.perf_counter() - started,
                                    normalization='all_context_keys', fusion='mean_layers_fp32', **extra)


@torch.inference_mode()
def cacheblend(sparse, query_budget=16384):
    """CacheBlend selection, as the authors' vLLM fork computes it (check_layers=[1]): layer 0 is recomputed for
    every token, so every layer-1 input is fresh; layer-1 K/V are recomputed for every token; the tokens whose fresh
    layer-1 value differs most from the stale one, sum over heads and dims of the squared difference, are selected.
    The fresh layer-0 and layer-1 K/V of every context token are written to the paged cache, as in the fork. The
    fresh suffix is not a candidate (it is always computed). Returns (scores, selected positions, diagnostics)."""
    from vllm.forward_context import get_forward_context
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    context = get_forward_context()
    b = sparse.request.boundaries
    model = sparse.model
    device = model.embed_tokens.weight.device
    started = time.perf_counter()
    # Chunk 0 is exact; its K/V are already correct in the cache, and its hidden states are never needed.
    ids = torch.tensor(sparse.prompt_token_ids[b[1]:b[-2]], device=device)
    n = len(ids)
    positions = torch.arange(b[1], b[-2], device=device)
    cp = torch.arange(b[-2], device=device)
    blocks = sparse.attn_metadata.block_table[0].long()
    slots = blocks[cp // sparse.block_size] * sparse.block_size + cp % sparse.block_size
    page, offset = slots // sparse.block_size, slots % sparse.block_size
    caches = []
    for i in (0, 1):
        name = f'model.layers.{i}.self_attn.attn'
        sparse.connector.wait_for_layer_load(name)
        caches.append(context.no_compile_layers[name].kv_cache[context.virtual_engine])
    tiles = range(0, n, query_budget)
    # Layer 0, every context token: fresh K/V into the cache, then causal attention over chunk 0 + fresh context.
    layer = model.layers[0]
    hidden = torch.cat([model.get_input_embeddings(ids[a:a + query_budget]) for a in tiles])
    projected = [project(layer, hidden[a:a + query_budget], None, positions[a:a + query_budget]) for a in tiles]
    q, k, v, residual = (torch.cat([part[j] for part in projected]) for j in range(4))
    del projected, hidden
    caches[0][0, page[b[1]:], offset[b[1]:]] = k
    caches[0][1, page[b[1]:], offset[b[1]:]] = v
    del k, v
    keys, values = caches[0][0, page, offset], caches[0][1, page, offset]
    next_hidden, next_residual = [], []
    scale = 1.0 / math.sqrt(head_dim(layer))
    for a in tiles:
        z = min(a + query_budget, n)
        end = b[1] + z  # rows a..z (positions b1+a..b1+z-1) are the last rows of keys [0, end): bottom-right causal
        cq = torch.tensor([0, z - a], device=device, dtype=torch.int32)
        ck = torch.tensor([0, end], device=device, dtype=torch.int32)
        out = flash_attn_varlen_func(q[a:z], keys[:end], values[:end], max_seqlen_q=z - a, cu_seqlens_q=cq,
                                     max_seqlen_k=end, cu_seqlens_k=ck, softmax_scale=scale, causal=True)
        h, r = finish_layer(layer, out, residual[a:z])
        next_hidden.append(h); next_residual.append(r)
    hidden, residual = torch.cat(next_hidden), torch.cat(next_residual)
    del q, keys, values, next_hidden, next_residual
    # Layer 1: fresh K/V of every context token; deviation from the stale V; then the fresh K/V replace it.
    layer = model.layers[1]
    projected = [project(layer, hidden[a:a + query_budget], residual[a:a + query_budget],
                         positions[a:a + query_budget]) for a in tiles]
    k = torch.cat([part[1] for part in projected]); v = torch.cat([part[2] for part in projected])
    del projected, hidden, residual
    stale = caches[1][1, page[b[1]:], offset[b[1]:]]
    deviation = all_reduce(((v - stale) ** 2).sum(dim=(1, 2), dtype=torch.float32))
    caches[1][0, page[b[1]:], offset[b[1]:]] = k
    caches[1][1, page[b[1]:], offset[b[1]:]] = v
    del k, v, stale
    torch.cuda.synchronize()
    selected = broadcast(select(deviation, b[1], sparse.ratio))
    return deviation, selected, dict(probe_rows=n, probe_seconds=time.perf_counter() - started,
                                     check_layer=1, fresh_layers=[0, 1], deviation='sum_sq_value')


def record(sparse, scores, selected, **extra):
    meta = sparse.request
    b = meta.boundaries
    sparse.selection_diagnostics.append(dict(kind='selection', method=sparse.method, request_id=meta.request_id,
        ratio=sparse.ratio, scores=scores, selected_positions=selected, eligible_count=len(scores),
        selected_count=len(selected), question_positions=list(meta.question_positions), prefix_tokens=b[1],
        suffix_tokens=b[-1] - b[-2], alignment_count=len(sparse.connector.prophet_aligned), **extra))


def select_positions(sparse):
    """Run the active method's selection, then make sure every layer is loaded and rotated before repair."""
    scores, selected, extra = cacheblend(sparse) if sparse.method == 'cacheblend' else probe(sparse)
    for i in range(len(sparse.model.layers)):
        sparse.connector.wait_for_layer_load(f'model.layers.{i}.self_attn.attn')
    record(sparse, scores, selected, **extra)
    return selected
