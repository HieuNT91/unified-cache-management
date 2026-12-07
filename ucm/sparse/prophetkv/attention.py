"""Original-position attention for the recomputed (compacted) query rows of a prefill step.

No installed vLLM code is changed. Cache writes use vLLM's own operator; prefill attention of a cached request is
replaced, decode keeps the installed backend. Paged K/V gathers and kernel work are inside TTFT.

All cached methods: a recomputed row at original position p attends every key at positions <= p (fresh where
recomputed, stale elsewhere), through the ragged positional FA2 kernel (causal_fa2_kernel).
TreeKV (and the diagnostic prophetkv_mask; not treekv_nomask) additionally masks (sparse.masks):
  question mask  prompt-suffix rows attend only chunk 0, the recomputed positions and the causal suffix;
  RMASK          a recomputed context row attends only chunk 0, the recomputed rows of earlier chunks and the
                 causal prefix of its own chunk.
Decode always reads the whole cache, unmasked.
"""
import torch


def positional_attention(query, *args, **kwargs):
    """Ragged positional attention; tile configuration measured on the RMASK/plain shapes (Hieu, 2026-10-14)."""
    from .causal_fa2_kernel import ragged_positions_attention_fwd
    config = (32, 64, 4, 2) if len(query) <= 256 else (128, 64, 8, 3)
    return ragged_positions_attention_fwd(query, *args, config=config, **kwargs)


def dense_reference(q, k, v, positions):
    """Independent float32 GQA reference, for small validation query subsets."""
    groups = q.shape[1] // k.shape[1]
    scores = torch.einsum('qhgd,khd->qhgk', q.float().reshape(len(q), k.shape[1], groups, -1), k.float())
    scores /= q.shape[-1] ** .5
    mask = torch.arange(len(k), device=q.device)[None, :] > positions[:, None]
    scores.masked_fill_(mask[:, None, None, :], float('-inf'))
    return torch.einsum('qhgk,khd->qhgd', scores.softmax(-1), v.float()).reshape_as(q)


def suffix_plan(positions, bounds, allowed, soft=False, last_free=False):
    """Question-mask plan of one prefill step (identical at every layer): the prompt-suffix rows, their contiguous
    position range and the varlen offsets of the FlashAttention calls; with soft, also the stale context positions
    (context minus `allowed`); with last_free, the last prompt row is left out of the mask. None when the step has
    no masked row."""
    ctx = int(bounds[-2])
    masked = (positions >= ctx) & (positions < int(bounds[-1]) - 1) if last_free else positions >= ctx
    rows = torch.nonzero(masked)[:, 0]
    if len(rows) == 0:
        return None
    a, z = int(positions[rows[0]]), int(positions[rows[-1]]) + 1
    if z - a != len(rows):
        raise RuntimeError('Masked suffix rows must be contiguous')
    dev = positions.device
    i32 = lambda x: torch.tensor(x, device=dev, dtype=torch.int32)
    plan = dict(rows=rows, ctx=ctx, z=z, allowed=allowed, cq=i32([0, len(rows)]), ckA=i32([0, len(allowed)]),
                ckB=i32([0, z - ctx]), stale=None)
    if soft:
        keep = torch.ones(ctx, dtype=torch.bool, device=dev); keep[allowed.to(dev)] = False
        stale = torch.nonzero(keep)[:, 0]
        if len(stale):
            plan.update(stale=stale, ckC=i32([0, len(stale)]))
    return plan


def masked_suffix_attention(query, k, v, plan, scale, out, penalty=None, record=None):
    """Question mask: prompt-suffix rows (positions >= ctx) attend only the context keys in `allowed` (chunk 0 and
    the recomputed positions) and the causal suffix; reused stale keys are hidden. Rows < ctx keep the output already
    in `out`. Two varlen FlashAttention calls merged by log-sum-exp. k/v: [step_end, Hkv, D] in original positions.
    Soft mask (penalty in nats, treekv_sqm*): the stale keys stay visible with every logit lowered by `penalty`, a third
    call whose log-sum-exp is shifted by -penalty before the merge. record (treekv_qmstat; output unchanged) receives
    lse_stale - lse_allowed per head, for the last masked row and averaged over the masked rows."""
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
    if record is not None and plan['stale'] is not None:
        stale = plan['stale']
        d = (run(k[stale], v[stale], plan['ckC'], False)[1].transpose(0, 1).float() - lA[..., 0])
        record(dict(last_row=d[-1].tolist(), mean_rows=d.mean(0).tolist(), rows=len(d), stale_keys=len(stale),
                    allowed_keys=len(allowed)))
    if penalty is None or plan['stale'] is None:
        m = torch.maximum(lA, lB); wA = (lA - m).exp(); wB = (lB - m).exp()
        merged = ((oA.float() * wA + oB.float() * wB) / (wA + wB)).to(out.dtype)
    else:
        stale = plan['stale']
        oC, lC = run(k[stale], v[stale], plan['ckC'], False)
        lC = lC.transpose(0, 1)[..., None].float() - penalty
        m = torch.maximum(torch.maximum(lA, lB), lC); wA = (lA - m).exp(); wB = (lB - m).exp(); wC = (lC - m).exp()
        merged = ((oA.float() * wA + oB.float() * wB + oC.float() * wC) / (wA + wB + wC)).to(out.dtype)
    out.view(len(query), *q.shape[1:])[rows] = merged


def rmask_plan(positions, bounds, recomputed, kv_rows):
    """RMASK plan of one prefill step (identical at every layer, so built once per step): one ragged sequence per
    chunk. The allowed keys of chunk c (chunk 0, earlier recomputed positions, own causal prefix) are gathered in
    position order and each query's position is remapped to its index in that gather, so positional causality is
    exactly 'allowed and earlier'. Kernel calls pack at most kv_rows (= len(k)) gathered rows, bounding the temporary
    K/V copies to one prompt's K/V. Suffix rows are left to the question mask. None when no context row is computed."""
    dev = positions.device; b = torch.as_tensor(bounds, device=dev); ctx = int(b[-2]); b1 = int(b[1])
    rows = torch.nonzero(positions < ctx)[:, 0]
    if len(rows) == 0:
        return None
    p = positions[rows]
    if not bool((p[1:] > p[:-1]).all()):
        raise RuntimeError('RMASK: recomputed rows must be sorted by position')
    if bool((p < b1).any()):
        raise RuntimeError('RMASK: chunk 0 is the exact prefix and is never recomputed')
    rec = recomputed.to(dev).long()
    c = torch.searchsorted(b, p, right=True) - 1
    cs, counts = torch.unique_consecutive(c, return_counts=True)
    kv_idx, kv_start, kv_len, q_start, q_len = [], [], [], [], []
    qpos = torch.empty_like(p); off = 0; r0 = 0
    for ci, n in zip(cs.tolist(), counts.tolist()):
        bc = int(b[ci]); pmax = int(p[r0 + n - 1])
        earlier = rec[(rec >= b1) & (rec < bc)]
        idx = torch.cat((torch.arange(b1, device=dev), earlier, torch.arange(bc, pmax + 1, device=dev)))
        kv_idx.append(idx); kv_start.append(off); kv_len.append(len(idx)); q_start.append(r0); q_len.append(n)
        qpos[r0:r0 + n] = p[r0:r0 + n] - bc + b1 + len(earlier)
        off += len(idx); r0 += n
    i32 = lambda x: torch.tensor(x, device=dev, dtype=torch.int32)
    qs, qn, ks, kn = i32(q_start), i32(q_len), i32(kv_start), i32(kv_len)
    packs, first = [], 0
    while first < len(kv_len):
        last = first
        while last < len(kv_len) and kv_start[last] + kv_len[last] - kv_start[first] <= kv_rows:
            last += 1
        if last == first:
            raise RuntimeError('RMASK: a chunk gather exceeds the available KV rows')
        # Full Q/O and global query offsets keep each chunk's query tiles identical to a single call; only the
        # KV offsets are rebased.
        packs.append((torch.cat(kv_idx[first:last]), qs[first:last], qn[first:last],
                      ks[first:last] - kv_start[first], kn[first:last]))
        first = last
    return dict(rows=rows, qpos=qpos.to(torch.int64), maxq=max(q_len), packs=packs)


def rmask_attention(query, k, v, plan, scale, out):
    """RMASK attention of the context rows of one step from its precomputed plan; each gather is released before
    the next."""
    if plan is None:
        return
    rows = plan['rows']
    q = query[rows].contiguous(); o = torch.empty_like(q)
    for idx, qs, qn, ks, kn in plan['packs']:
        positional_attention(q, k[idx].contiguous(), v[idx].contiguous(), o, qs, qn, ks, kn, plan['qpos'],
                             plan['maxq'], is_causal=True, sm_scale=scale)
    out.view(len(query), *q.shape[1:])[rows] = o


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
            if not sparse.question_mask or sparse.last_row_free:
                # treekv_noqm: every row first gets plain positional attention; RMASK then overwrites the context rows
                # (treekv_qmlast: and the question mask the suffix rows but the last).
                positional_attention(query, k, v, output, sparse.fusion_zero, sparse.fusion_q_len, sparse.fusion_zero,
                                     sparse.fusion_k_len, sparse.fusion_positions, len(query), is_causal=True,
                                     sm_scale=impl.scale)
            rmask_attention(query, k, v, rplan, impl.scale, output)
            if sparse.question_mask:
                record = None
                if sparse.method == 'treekv_qmstat':
                    record = lambda d: sparse.selection_diagnostics.append(dict(kind='question_mass',
                        layer=sparse.layer_index, request_id=sparse.request.request_id, **d))
                masked_suffix_attention(query, k, v, splan, impl.scale, output, sparse.question_penalty, record)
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
