"""Method registry and engine configuration; importable without CUDA.

Six methods, each a fixed published (or our) algorithm with one knob, the recompute ratio:
  full        dense prefill of the whole prompt, no KV reuse, no connector.
  prophetkv   ProphetKV: the question probes the stale cache through every layer; top-k by mean attention.
  cacheblend  CacheBlend (paper code): layers 0-1 recomputed for every token; top-k by the layer-1 value deviation.
  treekv      ours: probe from the question to the end of the prompt (first 4 tokens of every reused chunk
              recomputed in the probe), min-Cartesian tree over construction-time link strength, need-based top-k
              with those 4 tokens counted inside the budget; question mask and RMASK during recomputation.
  epic        EPIC / LegoLink (ICML'25) at a matched budget: the first tokens of every reused chunk, in proportion to
              its length (InfoFlow's 'EPIC (15%)' rule).
  infoflow    InfoFlow KV (ICML'26): the question probes the stale cache up to layer 25; top-k by the per-key L2 norm
              over question rows of the head-mean attention at layers 22-25 (the authors' code).
Every cached method recomputes floor(ratio * eligible) context tokens, eligible = all reused context tokens
(chunk 0, the exact prefix, is never reused). The fresh suffix is always computed.
"""
from runner.profiles import PROFILES

METHODS = ('full', 'prophetkv', 'cacheblend', 'treekv', 'epic', 'infoflow', 'treekv_noqm', 'treekv_nomask',
           'prophetkv_mask', 'treekv_qread', 'treekv_nos4', 'treekv_topk', 'treekv_sqm2', 'treekv_sqm4',
           'treekv_sqm8', 'treekv_link', 'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl')
# Tree selection (TreeKV probe + selection). Diagnostic variants: treekv_noqm (no question mask), treekv_nomask (no
# mask); prophetkv_mask is ProphetKV's selection with TreeKV's RMASK and question mask; treekv_qread / treekv_nos4 /
# treekv_topk change one part of treekv_nomask's selection (ucm/sparse/prophetkv/selection.py); treekv_sqm{2,4,8} is
# treekv with a soft question mask (stale keys visible to the suffix rows at a logit penalty); treekv_link is treekv
# whose selection diagnostics also carry the link strength (offline ranking studies); treekv_qmlast is treekv whose
# question mask spares the last prompt row (the row that produces the first answer token); treekv_qmstat is treekv
# that also records, per layer and head, the log attention mass the masked suffix rows would give the hidden stale
# keys relative to the visible context keys (lse_stale - lse_allowed); treekv_rows is treekv_link that also records
# the probe scores per reader row and per KV-head group (query-specific vs query-independent attention); treekv_qc is
# treekv whose probe score is contrasted against the first reader row (max(mean over rows - row q[0], 0)); treekv_qcl
# is treekv_qc with treekv_qmlast's question mask (last prompt row free).
TREEKV = ('treekv', 'treekv_noqm', 'treekv_nomask', 'treekv_qread', 'treekv_nos4', 'treekv_topk', 'treekv_sqm2',
          'treekv_sqm4', 'treekv_sqm8', 'treekv_link', 'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl')
CACHED = METHODS[1:]
BLOCK = 64
# vLLM max_num_batched_tokens: scheduled positions per prefill step (chunked prefill, all methods).
PREFILL_BUDGET = 16384
VERSIONS = {'vllm': '0.9.2', 'torch': '2.7.0', 'transformers': '4.53.2', 'uc-manager': '0.3.0'}


def configurations(methods=METHODS, percentages=(10, 20, 30)):
    """full once, then every cached method at every ratio, named '<method>-<percent>'."""
    if not methods or any(m not in METHODS for m in methods) or len(set(methods)) != len(methods):
        raise ValueError(f'Methods must be distinct names from {METHODS}')
    if not percentages or len(set(percentages)) != len(percentages) or any(
            type(p) is not int or not 0 < p <= 100 for p in percentages):
        raise ValueError('Ratios must be distinct integer percentages in [1, 100]')
    result = [dict(name='full', method='full', ratio=None)] if 'full' in methods else []
    return result + [dict(name=f'{m}-{p}', method=m, ratio=p / 100)
                     for m in methods if m != 'full' for p in percentages]


def engine_config(model, profile, cached, tp=1, memory=.9, cache_dir=None, window=None, transfer_buffers=None,
                  record_link_strength=False):
    """vLLM engine options. One cached engine serves every cached method; the method and ratio of each
    request are set by runner.worker.configure. record_link_strength: compute TreeKV's construction-time
    link strength while chunks are built (outside TTFT)."""
    spec = PROFILES[profile]
    if tp not in (1, 2, 4, 8) or not 0 < memory < 1:
        raise ValueError('Invalid tensor parallel size or memory utilization')
    cfg = dict(model=str(model), tokenizer=str(model), dtype='bfloat16',
               max_model_len=window or spec['window'], max_num_batched_tokens=PREFILL_BUDGET,
               enable_chunked_prefill=True, enable_prefix_caching=False,
               enforce_eager=True, max_num_seqs=1, block_size=BLOCK,
               tensor_parallel_size=tp, distributed_executor_backend='mp',
               disable_custom_all_reduce=True, gpu_memory_utilization=memory,
               generation_config='vllm', seed=0, quantization=None,
               cpu_offload_gb=0, swap_space=0, worker_cls='runner.worker.Worker')
    if spec['rope'] is not None:
        cfg['rope_scaling'] = dict(spec['rope'])
    if cached:
        if cache_dir is None:
            raise ValueError('Cached methods require a cache directory')
        # chunk_end_token_id=-1: no delimiter; chunks are located by the boundaries of each prompt's layout.
        sparse = dict(method='prophetkv', ratio=.1, record_link_strength=bool(record_link_strength),
                      chunk_end_token_id=-1, component_audit=False, compute_meta={})
        cfg['kv_transfer_config'] = dict(kv_connector='TemporaryBlendConnector',
            kv_connector_module_path='ucm.integration.vllm.temporary_connector',
            kv_role='kv_both', kv_connector_extra_config=dict(
                ucm_connectors=[dict(ucm_connector_name='UcmNfsStore',
                    ucm_connector_config=dict(storage_backends=str(cache_dir), use_direct=False, timeout_ms=120000,
                                              buffer_number=transfer_buffers or spec['transfer_buffers']))],
                ucm_sparse_config={'ProphetKV': sparse, 'Blend': sparse}))
    return cfg


def validate_sample(sample, window, chunk_size=None):
    """A prepared prompt: plain token IDs; chunk boundaries are metadata (multiples of 64, no delimiter)."""
    ids, bounds, question = sample['token_ids'], sample['boundaries'], sample['question_positions']
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError('Invalid token IDs')
    if len(bounds) < 4 or bounds[0] != 0 or bounds[-1] != len(ids):
        raise ValueError('Need at least two context chunks and a fresh suffix')
    if any(type(b) is not int for b in bounds) or any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError('Invalid boundaries')
    if any(b % BLOCK for b in bounds[:-1]) or bounds[-1] - bounds[-2] < 256:
        raise ValueError('Context must be block aligned with at least 256 fresh tokens')
    sizes = [b - a for a, b in zip(bounds[:-2], bounds[1:-1])]
    if chunk_size == 0:  # document layout: one chunk per retrieved passage (variable sizes, block aligned)
        if sample.get('chunk_size') != 0 or sample.get('layout') != 'document':
            raise ValueError('Chunk size 0 is the document layout')
    elif chunk_size is not None and (sample.get('chunk_size') != chunk_size or any(s != chunk_size for s in sizes[:-1])
                                     or sizes[-1] > chunk_size):
        raise ValueError(f'Context chunks must be {chunk_size} tokens (the last one at most)')
    if max(sizes) > PREFILL_BUDGET:
        raise ValueError('A context chunk exceeds the prefill step budget')
    if not question or question != sorted(set(question)) or any(
            type(q) is not int or not bounds[-2] <= q < bounds[-1] for q in question):
        raise ValueError('Question must be entirely in the fresh suffix')
    budget = sample['max_output_tokens']
    if type(budget) is not int or not 1 <= budget <= 32768 or len(ids) + budget > window:
        raise ValueError(f'Prompt plus output exceeds the {window}-token window')
    if type(sample['thinking']) is not bool:
        raise ValueError('thinking must be boolean')
    if any(k in sample for k in ('references', 'answer', 'answers', 'outputs', 'gold')):
        raise ValueError('References leaked into the inference input')
    return sample
