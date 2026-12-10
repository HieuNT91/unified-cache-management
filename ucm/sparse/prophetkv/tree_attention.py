"""TreeKV-QC prefill masks from treekv-qc 8f2c46d. Decode uses native attention."""
import torch

from .attention import tile_config


def suffix_plan(positions, bounds, recomputed):
    """Question-mask plan of one prefill step (identical at every layer): the prompt-suffix rows, their contiguous
    position range and the varlen offsets of the FlashAttention calls. None when the step has no suffix row."""
    ctx = int(bounds[-2])
    rows = torch.nonzero(positions >= ctx)[:, 0]
    if len(rows) == 0:
        return None
    allowed = torch.cat((torch.arange(bounds[1], device=positions.device), recomputed))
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
    return dict(rows=rows, compact=compact, n=n, max_rows=int(counts.max()),
                a=(i32([0]), i32([n]), i32([0]), i32([len(compact)]), q_pos_a),
                b=(i32(q_start), i32(counts), i32(kv_start), i32(kv_len), p - bc))


def rmask_attention(query, k, v, plan, scale, out):
    """RMASK attention of the context rows of one step from its precomputed plan (two calls, log-sum-exp merge)."""
    from .causal_fa2_kernel import ragged_positions_attention_fwd as fwd
    if plan is None:
        return
    rows, n = plan['rows'], plan['n']
    q = query[rows].contiguous()
    o_a, o_b = torch.empty_like(q), torch.empty_like(q)
    l_a = torch.empty(n, q.shape[1], device=q.device, dtype=torch.float32); l_b = torch.empty_like(l_a)
    idx = plan['compact']
    fwd(q, k[idx], v[idx], o_a, *plan['a'], n, is_causal=True, sm_scale=scale, config=tile_config(n), lse=l_a)
    fwd(q, k, v, o_b, *plan['b'], plan['max_rows'], is_causal=True, sm_scale=scale,
        config=tile_config(plan['max_rows']), lse=l_b)
    m = torch.maximum(l_a, l_b); w_a = (l_a - m).exp()[..., None]; w_b = (l_b - m).exp()[..., None]
    out.view(len(query), *q.shape[1:])[rows] = ((o_a.float() * w_a + o_b.float() * w_b) / (w_a + w_b)).to(out.dtype)


def dense_reference(query, key, value, positions, bounds, recomputed):
    """Independent masked GQA reference for a small sample of audit rows."""
    prefix, suffix = bounds[1], bounds[-2]
    keys = torch.arange(len(key), device=query.device)
    fresh = (keys < prefix) | torch.isin(keys, recomputed)
    masks = []
    for position in positions.tolist():
        if position >= suffix:
            allowed = fresh | (keys >= suffix)
        else:
            chunk = next(i for i in range(len(bounds)-1) if bounds[i] <= position < bounds[i+1])
            allowed = fresh | ((keys >= bounds[chunk]) & (keys < bounds[chunk+1]))
        masks.append(allowed & (keys <= position))
    groups = query.shape[1] // key.shape[1]
    logits = torch.einsum('qhgd,khd->qhgk',
        query.float().reshape(len(query), key.shape[1], groups, -1), key.float()) / query.shape[-1]**.5
    logits.masked_fill_(~torch.stack(masks)[:, None, None, :], -float('inf'))
    return torch.einsum('qhgk,khd->qhgd', logits.softmax(-1), value.float()).reshape_as(query)
