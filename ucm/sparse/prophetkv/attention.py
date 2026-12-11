"""Original-position attention for the recomputed (compacted) query rows of a prefill step.

No installed vLLM code is changed. Cache writes use vLLM's own operator; prefill attention of a cached request is
replaced, decode keeps the installed backend. Paged K/V gathers and kernel work are inside TTFT.

All cached methods: a recomputed row at original position p attends every key at positions <= p (fresh where
recomputed, stale elsewhere), through the ragged positional FA2 kernel (causal_fa2_kernel).
TreeKV (treekv, treekv_qc) additionally masks (sparse.masks):
  question mask  prompt-suffix rows attend only chunk 0, the recomputed positions and the causal suffix;
  RMASK          a recomputed context row attends only chunk 0, the recomputed rows of earlier chunks and the
                 causal prefix of its own chunk.
Decode always reads the whole cache, unmasked.
"""
import torch


def tile_config(rows):
    """Tile configuration measured on the RMASK/plain shapes (Hieu, 2026-10-14); rows = query rows per sequence."""
    return (32, 64, 4, 2) if rows <= 256 else (128, 64, 8, 3)


def positional_attention(query, *args, **kwargs):
    """Ragged positional attention (causal_fa2_kernel), tiles chosen by the total query rows."""
    from .causal_fa2_kernel import ragged_positions_attention_fwd
    return ragged_positions_attention_fwd(query, *args, config=tile_config(len(query)), **kwargs)


def dense_reference(q, k, v, positions):
    """Independent float32 GQA reference, for small validation query subsets."""
    groups = q.shape[1] // k.shape[1]
    scores = torch.einsum('qhgd,khd->qhgk', q.float().reshape(len(q), k.shape[1], groups, -1), k.float())
    scores /= q.shape[-1] ** .5
    mask = torch.arange(len(k), device=q.device)[None, :] > positions[:, None]
    scores.masked_fill_(mask[:, None, None, :], float('-inf'))
    return torch.einsum('qhgk,khd->qhgd', scores.softmax(-1), v.float()).reshape_as(q)


def suffix_plan(positions, bounds, allowed):
    """Question-mask plan of one prefill step (identical at every layer): the prompt-suffix rows, their contiguous
    position range and the varlen offsets of the FlashAttention calls. None when the step has no suffix row."""
    ctx = int(bounds[-2])
    rows = torch.nonzero(positions >= ctx)[:, 0]
    if len(rows) == 0:
        return None
    a, z = int(positions[rows[0]]), int(positions[rows[-1]]) + 1
    if z - a != len(rows):
        raise RuntimeError('Masked suffix rows must be contiguous')
    dev = positions.device
    i32 = lambda x: torch.tensor(x, device=dev, dtype=torch.int32)
    return dict(rows=rows, ctx=ctx, z=z, allowed=allowed, cq=i32([0, len(rows)]), ckA=i32([0, len(allowed)]),
                ckB=i32([0, z - ctx]))


def masked_suffix_attention(query, k, v, plan, scale, out):
    """Question mask: prompt-suffix rows (positions >= ctx) attend only the context keys in `allowed` (chunk 0 and
    the recomputed positions) and the causal suffix; reused stale keys are hidden. Rows < ctx keep the output already
    in `out`. Two varlen FlashAttention calls merged by log-sum-exp. k/v: [step_end, Hkv, D] in original positions."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    if plan is None:
        return
    rows, ctx, z, allowed = plan['rows'], plan['ctx'], plan['z'], plan['allowed']
    q = query[rows]

    def run(kk, vv, ck, causal):
        return flash_attn_varlen_func(q, kk, vv, max_seqlen_q=len(q), cu_seqlens_q=plan['cq'], max_seqlen_k=len(kk),
                                      cu_seqlens_k=ck, softmax_scale=scale, causal=causal, return_softmax_lse=True)
    oA, lA = run(k[allowed], v[allowed], plan['ckA'], False)
    oB, lB = run(k[ctx:z], v[ctx:z], plan['ckB'], True)
    lA = lA.transpose(0, 1)[..., None].float(); lB = lB.transpose(0, 1)[..., None].float()
    m = torch.maximum(lA, lB); wA = (lA - m).exp(); wB = (lB - m).exp()
    merged = ((oA.float() * wA + oB.float() * wB) / (wA + wB)).to(out.dtype)
    out.view(len(query), *q.shape[1:])[rows] = merged


def rmask_plan(positions, bounds, recomputed, kv_rows):
    """RMASK plan of one prefill step (identical at every layer, so built once per step). A recomputed context row
    at position p of chunk c (start bc) attends chunk 0, the recomputed positions of earlier chunks and the causal
    prefix [bc, p] of its own chunk. These are two disjoint key sets, attended in two kernel calls merged by
    log-sum-exp (rmask_attention), with no per-chunk copy of K/V:
      A  keys [chunk 0 | recomputed positions < kv_rows], gathered once per layer; row p sees the first
         b1 + #(recomputed < bc) of them (its query position is remapped to the last visible index);
      B  the original K/V of chunk c read in place (kv_start = bc), causal on p - bc.
    Suffix rows are left to the question mask. None when no context row is computed."""
    dev = positions.device; b = torch.as_tensor(bounds, device=dev); ctx = int(b[-2]); b1 = int(b[1])
    rows = torch.nonzero(positions < ctx)[:, 0]
    if len(rows) == 0:
        return None
    p = positions[rows].long()
    if not bool((p[1:] > p[:-1]).all()):
        raise RuntimeError('RMASK: recomputed rows must be sorted by position')
    if bool((p < b1).any()):
        raise RuntimeError('RMASK: chunk 0 is the exact prefix and is never recomputed')
    rec = recomputed.to(dev).long().unique(sorted=True)
    if bool((rec < b1).any()) or bool((rec >= ctx).any()):
        raise RuntimeError('RMASK: recomputed positions must lie in the reused context')
    rec = rec[rec < kv_rows]
    c = torch.searchsorted(b, p, right=True) - 1
    bc = b[c]
    compact = torch.cat((torch.arange(b1, device=dev), rec))
    q_pos_a = b1 + torch.searchsorted(rec, bc) - 1  # index of the last visible key in `compact`
    cs, counts = torch.unique_consecutive(c, return_counts=True)
    q_start = torch.cumsum(counts, 0) - counts
    kv_start = b[cs]
    kv_len = p[q_start + counts - 1] - kv_start + 1
    i32 = lambda x: torch.as_tensor(x, device=dev).to(torch.int32)
    n = len(rows)
    # Positions are sorted, so the context rows are normally the first n rows of
    # the step and can be read and written as slices instead of copies.
    prefix = int(rows[-1]) == n - 1
    return dict(rows=slice(0, n) if prefix else rows, compact=compact, n=n, max_rows=int(counts.max()),
                a=(i32([0]), i32([n]), i32([0]), i32([len(compact)]), q_pos_a),
                b=(i32(q_start), i32(counts), i32(kv_start), i32(kv_len), p - bc))


MERGE_ROWS = 1024


def rmask_attention(query, k, v, plan, scale, out):
    """RMASK attention of the context rows of one step from its precomputed plan (two calls, log-sum-exp merge)."""
    from .causal_fa2_kernel import ragged_positions_attention_fwd as fwd
    if plan is None:
        return
    rows, n = plan['rows'], plan['n']
    q = query[rows].contiguous()  # a view when rows is a slice
    o_a = torch.empty_like(q)
    l_a = torch.empty(n, q.shape[1], device=q.device, dtype=torch.float32); l_b = torch.empty_like(l_a)
    idx = plan['compact']
    fwd(q, k[idx], v[idx], o_a, *plan['a'], n, is_causal=True, sm_scale=scale, config=tile_config(n), lse=l_a)
    o_b = torch.empty_like(q)  # after pass A has released its K/V gather
    fwd(q, k, v, o_b, *plan['b'], plan['max_rows'], is_causal=True, sm_scale=scale,
        config=tile_config(plan['max_rows']), lse=l_b)
    del q
    m = torch.maximum(l_a, l_b); w_a = (l_a - m).exp(); w_b = (l_b - m).exp()
    view = out.view(len(query), *o_a.shape[1:])
    # Element-wise, so merging in row blocks is bit-identical to one merge; it
    # bounds the FP32 temporaries (a whole 16K-row step is 256 MiB each).
    for s in range(0, n, MERGE_ROWS):
        e = min(s + MERGE_ROWS, n)
        a, b = w_a[s:e, :, None], w_b[s:e, :, None]
        view[slice(s, e) if isinstance(rows, slice) else rows[s:e]] = (
            (o_a[s:e].float() * a + o_b[s:e].float() * b) / (a + b)).to(out.dtype)


def is_contiguous_suffix(positions, length):
    return torch.equal(positions, torch.arange(length - len(positions), length, device=positions.device))


def install(layer, sparse):
    """Install once per attention instance; the active request state is read from `sparse` at call time."""
    impl = layer.impl
    if hasattr(impl, '_treekv_original_forward'):
        return
    if impl.__class__.__name__ != 'FlashAttentionImpl':
        raise RuntimeError('Unvalidated attention backend')
    original = impl.forward
    impl._treekv_original_forward = original

    def forward(layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None):
        if not sparse.active:
            return original(layer, query, key, value, kv_cache, attn_metadata, output, output_scale)
        from vllm.v1.attention.backends.flash_attn import reshape_and_cache_flash
        if (output is None or output_scale is not None or impl.kv_cache_dtype != 'auto'
                or impl.kv_sharing_target_layer_name is not None or attn_metadata.use_cascade
                or impl.sliding_window != (-1, -1) or impl.logits_soft_cap != 0):
            raise RuntimeError('Unsupported positional fusion configuration')
        contiguous = is_contiguous_suffix(sparse.fusion_positions, len(sparse.fusion_slots))
        k_cache, v_cache = kv_cache.unbind(0)
        if contiguous and not sparse.masks:
            # Native bottom-right causality is exact for a contiguous suffix in original positions
            # (a step with no recomputed context row).
            original(layer, query, key, value, kv_cache, attn_metadata, output, output_scale)
        else:
            reshape_and_cache_flash(key, value, k_cache, v_cache, attn_metadata.slot_mapping,
                                    impl.kv_cache_dtype, layer._k_scale, layer._v_scale)
        if not contiguous or sparse.masks or sparse.audit:
            slots = sparse.fusion_slots
            k = k_cache[slots // sparse.block_size, slots % sparse.block_size]
            v = v_cache[slots // sparse.block_size, slots % sparse.block_size]
        if sparse.masks:
            rplan, splan = sparse.mask_plans(query.device, len(k))
            rmask_attention(query, k, v, rplan, impl.scale, output)
            masked_suffix_attention(query, k, v, splan, impl.scale, output)
        elif not contiguous:
            positional_attention(query, k, v, output, sparse.fusion_zero, sparse.fusion_q_len, sparse.fusion_zero,
                                 sparse.fusion_k_len, sparse.fusion_positions, len(query), is_causal=True,
                                 sm_scale=impl.scale)
        if sparse.audit and not sparse.masks:  # the masks deviate from the dense reference by design
            indices = torch.tensor(sorted({0, len(query) // 2, max(0, len(query) - 257), len(query) - 1}),
                                   device=query.device)
            reference = dense_reference(query[indices], k, v, sparse.fusion_positions[indices])
            error = (output[indices].float() - reference).abs()
            passed = torch.all(error <= .03 + .03 * reference.abs())
            sparse.pending_audit[-1].update(causal_attention_verified=passed, causal_audit_queries=len(indices),
                causal_attention_max_abs_error=error.max(),
                attention_backend='native_contiguous_suffix' if contiguous else 'positional_fa2')
            if not passed:
                raise RuntimeError('Original-position causal attention numerical audit failed')
        return output
    impl.forward = forward
