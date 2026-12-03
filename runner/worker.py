"""vLLM worker: process-local patches, RoPE table audit, and the RPCs the sweep driver calls."""
from ucm.integration.vllm.patch.apply_patch import apply_all_patches
apply_all_patches()

from vllm.v1.worker.gpu_worker import Worker as BaseWorker


class Worker(BaseWorker):
    def load_model(self):
        super().load_model()
        from runner.profiles import profile_of
        from runner.rope_window import ensure_rope_window, ensure_native_rope
        model = self.model_runner.model.model
        _, spec = profile_of(self.vllm_config.model_config.hf_config)
        if model.__class__.__name__ != spec['model_class'] or len(model.layers) != spec['num_hidden_layers']:
            raise RuntimeError(f"Expected {spec['model_class']} with {spec['num_hidden_layers']} decoder layers")
        if spec['rope'] is None:
            self.rope_audits = [ensure_native_rope(layer.self_attn.rotary_emb, spec['max_position_embeddings'])
                                for layer in model.layers]
        else:
            self.rope_audits = [ensure_rope_window(layer.self_attn.rotary_emb, 131072) for layer in model.layers]


def setup(worker):
    from ucm.sparse.prophetkv.runtime import setup as install
    return dict(sparse=install(worker), rope=worker.rope_audits,
                kv_tokens=worker.vllm_config.model_config.max_model_len,
                kv_blocks=worker.vllm_config.cache_config.num_gpu_blocks,
                block_size=worker.vllm_config.cache_config.block_size)


def arm(worker, **kwargs):
    from ucm.sparse.prophetkv.runtime import set_request
    return set_request(worker, **kwargs)


def drain(worker):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from ucm.sparse.state import has_ucm_sparse, get_ucm_sparse
    entries = list(get_ucm_sparse().selection_diagnostics) if has_ucm_sparse() else []
    entries.extend(getattr(worker.model_runner, 'prefill_diagnostics', []))
    if has_ucm_sparse():
        get_ucm_sparse().selection_diagnostics.clear()
    if hasattr(worker.model_runner, 'prefill_diagnostics'):
        worker.model_runner.prefill_diagnostics.clear()
    result = [{k: v.detach().cpu().tolist() if torch.is_tensor(v) else v for k, v in entry.items()}
              for entry in entries]
    return dict(rank=get_tensor_model_parallel_rank(), diagnostics=result)


def retire(worker):
    from ucm.sparse.prophetkv.lifecycle import retire as finish
    return finish(worker)


def configure(worker, method, ratio):
    """Set the cached method and ratio of the next request; only between retired requests."""
    from ucm.sparse.state import get_ucm_sparse
    from vllm.distributed import get_tensor_model_parallel_rank
    sparse = get_ucm_sparse()
    if worker.model_runner.requests or worker.model_runner.input_batch.req_id_to_index:
        raise RuntimeError('Worker request bookkeeping remains before a policy change')
    if (sparse.request_state.pending is not None or getattr(sparse, 'request', None) is not None
            or getattr(sparse, 'prefill_state', None) is not None or sparse.active
            or sparse.connector.worker_request_id is not None or sparse.connector.store.pending):
        raise RuntimeError('Retire the request before changing the method')
    sparse.configure(method, ratio)
    return dict(rank=get_tensor_model_parallel_rank(), method=sparse.method, ratio=sparse.ratio)
