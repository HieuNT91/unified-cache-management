"""All-layer probing using the loaded Qwen3 model and once-aligned paged KV."""
import time
import torch
from .selection import context_importance, select, LayerAlignment


def delta_rotation_table(table):
    """Remove only YaRN's common magnitude multiplier from delta rotations."""
    if (not isinstance(table, torch.Tensor) or table.ndim != 2 or
            not table.shape[0] or not table.shape[1] or table.shape[1] % 2):
        raise RuntimeError('Expected an initialized two-dimensional RoPE cos/sin cache')
    amplitude = table[0, :table.shape[-1] // 2].float().mean()
    if not torch.isfinite(amplitude) or amplitude <= 0:
        raise RuntimeError('Invalid RoPE magnitude scale')
    return (table.float() / amplitude).to(table.dtype)


def global_selection(scores, prefix, ratio, *, sparse=None, layers=(), heads=()):
    from vllm.distributed import tensor_model_parallel_all_reduce, get_tp_group
    group = get_tp_group()
    scores = tensor_model_parallel_all_reduce(scores) / group.world_size
    eligible = scores[prefix:]
    if sparse is not None and getattr(sparse, 'gpu_router', None) is not None:
        from .gpu_router import route
        selected = route(sparse, layers, heads, eligible, prefix)
    else:
        selected = select(eligible, prefix, ratio)
    if group.world_size > 1 and selected.numel():
        selected = group.broadcast(selected, src=0)
    return eligible, selected


def project(layer,hidden,residual,positions):
    if residual is None:
        residual=hidden
        hidden=layer.input_layernorm(hidden)
    else:
        hidden,residual=layer.input_layernorm(hidden,residual)
    a=layer.self_attn
    qkv,_=a.qkv_proj(hidden)
    q,k,v=qkv.split([a.q_size,a.kv_size,a.kv_size],dim=-1)
    q=a.q_norm(q.reshape(-1,a.num_heads,a.head_dim)).reshape(-1,a.q_size)
    k=a.k_norm(k.reshape(-1,a.num_kv_heads,a.head_dim)).reshape(-1,a.kv_size)
    q,k=a.rotary_emb(positions,q,k)
    return q.reshape(-1,a.num_heads,a.head_dim),k.reshape(-1,a.num_kv_heads,a.head_dim),v.reshape(-1,a.num_kv_heads,a.head_dim),residual


def setup(worker):
    from ucm.sparse.state import get_ucm_sparse,has_ucm_sparse
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    if not has_ucm_sparse():return {'baseline':True}
    sparse=get_ucm_sparse()
    model=worker.model_runner.model.model
    if model.__class__.__name__!='Qwen3Model' or len(model.layers)!=64:
        raise RuntimeError('Model must be an unpartitioned Qwen3 decoder (TP supported; PP unsupported)')
    sparse.model=model
    if getattr(sparse, 'tree_f3_config', None) is not None:
        # Compile the source tree outside measured answer TTFT.
        from .tree_selection import tree_need
        tree_need([0.], [1.])
    sparse.lm=worker.model_runner.model
    group=get_kv_transfer_group()
    connector=getattr(group,"connector",group)
    sparse.connector=connector
    # YaRN embeds a magnitude scale in Q/K. Delta rotation must not apply it
    # twice to keys that were already rotated during chunk construction.
    if not hasattr(connector, 'prophet_delta_normalized'):
        # vLLM 0.9.2 does not always call the connector's model setup hook.
        # Register the loaded model before deriving the separate delta table.
        if getattr(connector, 'cos_sin_cache', None) is None:
            connector.setup_model(worker.model_runner.model)
        connector.cos_sin_cache = delta_rotation_table(connector.cos_sin_cache)
        connector.prophet_delta_normalized = True
    if hasattr(connector,'prophet_aligned'):return {'installed':True}
    guard=LayerAlignment()
    connector.prophet_aligned=guard.layers
    wait=connector.wait_for_layer_load
    def wait_once(name):
        guard.apply(name,wait)
    connector.wait_for_layer_load=wait_once
    return {'installed':True,'layers':len(model.layers)}


def set_request(worker,request_id,boundaries,question_positions):
    from ucm.sparse.state import get_ucm_sparse
    from .selection import RequestMetadata
    sparse=get_ucm_sparse()
    sparse.request_state.arm(RequestMetadata(request_id,tuple(boundaries),tuple(question_positions)))


@torch.inference_mode()
def probe(sparse,positions,embeddings,query_budget=16384):
    if not 0 < query_budget <= 16384:
        raise ValueError('Probe query batches must be at most 16384 tokens')
    from vllm.forward_context import get_forward_context
    from .attention import suffix_attention
    context=get_forward_context()
    meta=sparse.request
    b=meta.boundaries
    suffix_tokens=b[-1]-b[-2]
    device=positions.device
    trajectory = sparse.method in ('last_traj_4', 'last_traj_4f', 'query_traj_4f')
    query_trajectory = sparse.method == 'query_traj_4f'
    probe_positions = (b[-1] - 1,) if trajectory and not query_trajectory else meta.question_positions
    from runner.tree_prophetkv import QC_METHOD, TREE_METHODS
    tree = sparse.method in TREE_METHODS
    if tree:
        if getattr(sparse, 'router_capture', False) or getattr(sparse, 'gpu_router', None) is not None:
            raise RuntimeError('tree-prophetkv does not use router capture or routing')
        probe_positions = tuple(range(min(meta.question_positions), b[-1]))
    qp=torch.tensor(probe_positions,device=device)-b[-2]
    suffix_positions=positions[-suffix_tokens:]
    if not torch.equal(suffix_positions,torch.arange(b[-2],b[-1],device=device)):
        raise RuntimeError('Fresh suffix positions changed')
    hidden=embeddings[-suffix_tokens:].clone();residual=None
    if tree:
        from .tree_runtime import prepare_sinks, probe_sinks
        pos4, h4, r4 = prepare_sinks(sparse, b, device)
    scores=torch.zeros(b[-2],device=device,dtype=torch.float32)
    null_scores = torch.zeros_like(scores) if sparse.method == QC_METHOD else None
    blocks=sparse.attn_metadata.block_table[0].long()
    cp=torch.arange(b[-2],device=device)
    slots=blocks[cp//64]*64+cp%64
    started=time.perf_counter()
    scoring_layers = sparse.scoring_layers
    capture = getattr(sparse, 'router_capture', False)
    gpu_router = getattr(sparse, 'gpu_router', None)
    if trajectory and (capture or gpu_router is not None or list(scoring_layers) != list(range(64))):
        raise RuntimeError('last_traj_4 requires all layers without router capture')
    suffix_kv = []
    capture_layers = capture or (gpu_router is not None and any(
        name != 'head_top1_global_jaccard_mean' for name in gpu_router['names']))
    captured = []
    head_layers = getattr(sparse, 'router_head_layers', ()) if capture else ()
    if gpu_router is not None and 'head_top1_global_jaccard_mean' in gpu_router['names']:
        from .gpu_router import HEAD_LAYERS
        head_layers = HEAD_LAYERS
    captured_heads = []
    for i,layer in enumerate(sparse.model.layers):
        name=f'model.layers.{i}.self_attn.attn'
        sparse.connector.wait_for_layer_load(name)
        cache=context.no_compile_layers[name].kv_cache[context.virtual_engine]
        ck=cache[0,slots//64,slots%64];cv=cache[1,slots//64,slots%64]
        if tree:
            h4, r4 = probe_sinks(sparse, layer, h4, r4, pos4, ck, cv)
        # Project the complete saved suffix in bounded batches. No context KV
        # is changed by the probe; attention uses all context keys per query.
        projected = [project(layer, hidden[a:a+query_budget],
            None if residual is None else residual[a:a+query_budget],
            suffix_positions[a:a+query_budget])
            for a in range(0, suffix_tokens, query_budget)]
        q,k,v,residual = (torch.cat([part[j] for part in projected]) for j in range(4))
        del projected
        if i in head_layers:
            from .selection import context_head_importance
            head_scores = torch.zeros((q.shape[1], len(ck)), device=device, dtype=torch.float32)
            for a in range(0, len(qp), query_budget):
                indices = qp[a:a+query_budget]
                head_scores.add_(context_head_importance(q[indices], ck), alpha=len(indices)/len(qp))
            captured_heads.append(head_scores)
        if i in scoring_layers:
            # Tile means must be weighted by their question-query counts.
            layer_scores=torch.zeros_like(scores)
            for a in range(0, len(qp), query_budget):
                indices = qp[a:a+query_budget]
                layer_scores.add_(context_importance(q[indices],ck), alpha=len(indices)/len(qp))
            scores.add_(layer_scores)
            if null_scores is not None:
                null_scores.add_(context_importance(q[qp[:1]], ck))
            if capture_layers:
                captured.append(layer_scores.detach().clone())
            del layer_scores
        if sparse.method == "selective_prophetkv" and i == scoring_layers[-1]:
            del ck,cv,q,k,v
            break
        if trajectory:
            suffix_kv.append((k, v))
        full_k=torch.cat((ck,k));full_v=torch.cat((cv,v))
        next_hidden, next_residual = [], []
        for a in range(0, suffix_tokens, query_budget):
            z = min(a + query_budget, suffix_tokens)
            key_end = len(ck) + z
            output=suffix_attention(sparse,q[a:z],full_k[:key_end],full_v[:key_end],suffix_positions[a:z])
            h,_=layer.self_attn.o_proj(output.reshape(z-a,-1))
            h,r=layer.post_attention_layernorm(h,residual[a:z])
            next_hidden.append(layer.mlp(h));next_residual.append(r)
        hidden=torch.cat(next_hidden);residual=torch.cat(next_residual)
        del ck,cv,full_k,full_v,q,k,v,output,next_hidden,next_residual
    # All remaining cached layers must be loaded and rotated before recomputation.
    for i in range(len(sparse.model.layers)):
        sparse.connector.wait_for_layer_load(f"model.layers.{i}.self_attn.attn")
    torch.cuda.synchronize()
    # Each rank owns an equal number of Q heads. Average local head means
    # across the TP group before ranking, so every rank repairs the same tokens.
    scores.div_(len(scoring_layers))
    local_mean = scores.detach().clone() if capture else None
    native_probe_seconds = time.perf_counter()-started
    extra = {}
    if trajectory:
        from .draft_readers import draft_readers
        from .trajectory import gated_selection
        from vllm.distributed import tensor_model_parallel_all_reduce, get_tp_group
        rows, tokens = draft_readers(sparse, context, slots, hidden, residual, suffix_kv, b, 4)
        del suffix_kv
        group = get_tp_group()
        rows = tensor_model_parallel_all_reduce(rows) / group.world_size
        scores = tensor_model_parallel_all_reduce(scores) / group.world_size
        fixed = sparse.method in ('last_traj_4f', 'query_traj_4f')
        # query_traj_4f replaces row 0 with the question-query mean for both
        # the copy gate/chain and non-copy top-k; draft generation is unchanged.
        selected, z, copying = gated_selection(torch.cat((scores[None], rows)), b[1], sparse.ratio,
            unbiased=fixed, lam_rel=1.0 if fixed else 0.0)
        # Every rank consumes one identical original-position repair set.
        if group.world_size > 1 and selected.numel():
            selected = group.broadcast(selected, src=0)
        eligible = scores[b[1]:]
        extra = dict(selection_method=sparse.method, drafts=4, draft_tokens=tokens,
            copy_z=float(z), copying=bool(copying), copy_z_threshold=2.0,
            trajectory_lambda=16384.0, trajectory_lam_rel=1.0 if fixed else 0.0, traj_unbiased=fixed,
            probe_question_positions=list(probe_positions),
            selection_validation='budget-gate-range-tp-and-all-layer-coverage-v1')
        if query_trajectory:
            extra['trajectory_head_positions'] = list(meta.question_positions)
            extra['trajectory_head_fusion'] = 'mean_query_tokens'
    elif tree:
        from .tree_runtime import tree_selection
        if null_scores is not None:
            null_scores.div_(len(scoring_layers))
        eligible, selected, extra = tree_selection(sparse, scores, b, null_scores)
    elif gpu_router is None:
        eligible, selected = global_selection(scores, b[1], sparse.ratio)
    else:
        eligible, selected = global_selection(scores, b[1], sparse.ratio,
            sparse=sparse, layers=captured, heads=captured_heads)
    sparse.selection_diagnostics.append(dict(kind='prophetkv_selection',request_id=meta.request_id,
        scores=eligible,selected_positions=selected,eligible_count=len(eligible),selected_count=len(selected),
        question_positions=list(meta.question_positions),prefix_tokens=b[1],suffix_tokens=suffix_tokens,
        probe_layers=len(scoring_layers),scoring_layers=list(scoring_layers),sequential_project_layers=scoring_layers[-1]+1,
        suffix_forward_layers=scoring_layers[-1] if sparse.method == "selective_prophetkv" else len(sparse.model.layers),probe_tokens_per_layer=suffix_tokens,probe_query_budget=query_budget,probe_seconds=time.perf_counter()-started,
        normalization='all_context_keys',fusion='mean_layers_fp32',ratio=sparse.ratio,
        selection_stage='before_layer_0_qkv',alignment_count=len(sparse.connector.prophet_aligned),**extra))
    if gpu_router is not None:
        sparse.selection_diagnostics[-1]['native_probe_seconds'] = native_probe_seconds
    if capture:
        sparse.router_arrays = (torch.stack(captured), eligible.detach().clone(), local_mean)
        sparse.router_head_arrays = torch.stack(captured_heads) if head_layers else None
    return selected
