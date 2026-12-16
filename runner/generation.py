"""Shared request generation and native attention diagnostic validation."""
import time


def generate(engine, tokens, budget, request_id, thinking=False, *, sample=None, phase=None, seed=0, progress=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    if engine.has_unfinished_requests():
        raise RuntimeError('Concurrent requests are unsupported')
    started = time.perf_counter()
    from runner.layout import request_metadata, METADATA_KEY
    metadata = request_metadata(request_id, tokens, phase or 'read', sample) if (sample is not None or phase is not None) else None
    from runner.thinking_budget import KEY, PROTOCOL, BudgetState, validate_sample_policy
    policy = None
    if sample is not None and (KEY in sample or sample.get('evaluation_protocol')==PROTOCOL) and budget != 1 and phase != 'populate':
        policy = validate_sample_policy(sample)
        if not thinking or budget != policy['output_reserve']:
            raise ValueError('Thinking answer requires its complete frozen generation policy')
    extra = {METADATA_KEY: metadata} if metadata is not None else {}
    if policy is not None:
        extra[KEY] = policy
    state = BudgetState(policy) if policy is not None else None
    answer_first = None
    temperature = policy['sampling']['temperature'] if policy else (.6 if thinking else 0.)
    params = SamplingParams(temperature=temperature, top_p=.95 if thinking else 1.,
                            top_k=20 if thinking else 32, min_p=0., seed=seed, max_tokens=budget,
                            extra_args=extra or None, ignore_eos=policy is not None)
    # vLLM normalizes greedy top_k to zero in __post_init__. Preserve the
    # requested RULER parameter on the wire; temperature zero remains greedy.
    if not thinking:
        params.top_k = 32
    engine.add_request(request_id, TokensPrompt(prompt_token_ids=tokens), params)
    first, result = None, None
    last_progress = None
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.request_id != request_id:
                raise RuntimeError('Unexpected request')
            if output.outputs and output.outputs[0].token_ids and first is None:
                first = time.perf_counter() - started
            if state is not None and output.outputs:
                state.consume(output.outputs[0].token_ids)
                if state.first_answer_index is not None and answer_first is None:
                    answer_first = time.perf_counter() - started
            if progress is not None and output.outputs:
                now = time.perf_counter()
                if last_progress is None or now-last_progress >= 30 or output.finished:
                    progress(dict(request_id=request_id, output_tokens=len(output.outputs[0].token_ids),
                                  elapsed_seconds=now-started, phase=state.phase if state else 'generation',
                                  finished=output.finished))
                    last_progress = now
            if output.finished:
                result = output
    if result is None or first is None:
        raise RuntimeError('Generation did not return a token-bearing result')
    if state is not None:
        if state.phase != 'done':
            raise ValueError('Thinking request finished before answer phase completion')
        result.ruler_thinking_state = state
        result.first_answer_content_seconds = answer_first
    return result, first, time.perf_counter() - started


def verify_diagnostics(workers, sample, method, ratio, tp, expected_layers, *, gpu_scores=False,
                       verify_layer_positions=True):
    """Check global selection and, where recorded, per-layer position lists."""
    import math
    if method in ('last_traj_4', 'last_traj_4f', 'query_traj_4f', 'tree-prophetkv') and gpu_scores:
        raise ValueError('Trajectory controls require their native trajectory evidence')
    if sorted(w['rank'] for w in workers) != list(range(tp)):
        raise RuntimeError('Missing tensor-parallel rank')
    common = None
    common_scores = None
    common_trajectory = None
    for worker in workers:
        events = worker['diagnostics']
        steps = [e for e in events if e['kind'] == 'prefill_step']
        cursor = 0 if method == 'baseline' else sample['boundaries'][1]
        for step in steps:
            if (step['start'] != cursor or step['end'] - cursor != step['scheduled_tokens']
                    or not 0 < step['scheduled_tokens'] <= 16384
                    or step['end'] > sample['boundaries'][-1]
                    or step['prefill_complete'] != (step['end'] == sample['boundaries'][-1])
                    or step['no_forward'] != (step['recomputed_tokens'] == 0)):
                raise RuntimeError('Invalid prefill progress or scheduling budget')
            cursor = step['end']
        if not steps or cursor != sample['boundaries'][-1]:
            raise RuntimeError('Incomplete prefill progress')
        if method == 'baseline':
            if len(events) != len(steps) or any(e['scheduled_tokens'] != e['recomputed_tokens'] for e in steps):
                raise RuntimeError('Baseline used a sparse method')
            continue
        if method == 'naive_reuse':
            selections = [e for e in events if e['kind'] == 'naive_reuse_selection']
            if ratio != 0 or len(selections) != 1 or any(
                    e['kind'] not in ('naive_reuse_selection', 'prefill_step', 'layer_counts') for e in events):
                raise RuntimeError('Naive reuse performed scoring or had a cache miss')
            event = selections[0]
            if (event.get('selected_positions') != [] or event.get('ratio') != 0
                    or event.get('scoring_layers') != [] or event.get('probe_layers') != 0
                    or event.get('suffix_forward_layers') != 0 or event.get('alignment_count') != 64):
                raise RuntimeError('Naive reuse repaired context or missed alignment')
            end = sample['boundaries'][-2]
            reference = []
        else:
            selections = [e for e in events if e['kind'] == 'prophetkv_selection']
            if len(selections) != 1 or any(e['kind'] == 'cache_miss' for e in events):
                raise RuntimeError('Expected exactly one successful cache selection')
            event = selections[0]
            if method != 'tree-prophetkv' and event.get('selection_method') == 'tree-prophetkv':
                raise RuntimeError('Unexpected tree-prophetkv evidence for another method')
            prefix, end = sample['boundaries'][1], sample['boundaries'][-2]
            if gpu_scores:
                reference = event['selected_positions']
                if ('scores' in event or event.get('gpu_score_verification') != 'finite-stable-selection-tp-equal-v1'
                        or event['ratio'] != ratio or event['eligible_count'] != end-prefix
                        or len(reference) != math.floor((end-prefix)*ratio)
                        or reference != sorted(set(reference))
                        or any(p < prefix or p >= end for p in reference)):
                    raise RuntimeError('Invalid GPU score validation evidence')
            else:
                scores = event['scores']
                if len(scores) != end - prefix or not all(math.isfinite(s) for s in scores):
                    raise RuntimeError('Invalid selection scores')
                if common_scores is not None and scores != common_scores:
                    raise RuntimeError('TP ranks disagree on native attention scores')
                common_scores = scores
                count = math.floor(len(scores) * ratio)
                if method == 'tree-prophetkv':
                    from runner.tree_prophetkv import validate_selection
                    reference = validate_selection(event, sample, ratio)
                    tree_evidence = event['f3_links']
                    if common_trajectory is not None and tree_evidence != common_trajectory:
                        raise RuntimeError('TP ranks disagree on F3 evidence')
                    common_trajectory = tree_evidence
                elif method in ('last_traj_4', 'last_traj_4f', 'query_traj_4f'):
                    from runner.last_traj_4 import validate_selection
                    reference = validate_selection(event, sample, ratio, method)
                    trajectory = (event['draft_tokens'], event['copy_z'], event['copying'])
                    if common_trajectory is not None and trajectory != common_trajectory:
                        raise RuntimeError('TP ranks disagree on trajectory evidence')
                    common_trajectory = trajectory
                else:
                    if event.get('selection_method') in ('last_traj_4', 'last_traj_4f', 'query_traj_4f'):
                        raise RuntimeError('Unexpected trajectory selection for another method')
                    reference = sorted(i + prefix for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:count])
            if (event['selected_positions'] != reference or event['scoring_layers'] != list(expected_layers)
                    or event['fusion'] != 'mean_layers_fp32' or event['alignment_count'] != 64):
                raise RuntimeError('Selection replay, mean or cache alignment mismatch')
        if common is not None and common != reference:
            raise RuntimeError('TP ranks disagree on selected positions')
        common = reference
        if not verify_layer_positions:
            if method != 'tree-prophetkv' or any(e['kind'] == 'layer_counts' for e in events):
                raise RuntimeError('Unexpected layer evidence for sampled tree run')
            if sum(s['recomputed_tokens'] for s in steps) != len(reference) + sample['boundaries'][-1] - end:
                raise RuntimeError('Incorrect prefill token count')
            continue
        layers = [e for e in events if e['kind'] == 'layer_counts']
        expected = {f'model.layers.{i}.self_attn.attn' for i in range(64)}
        required = reference + list(range(end, sample['boundaries'][-1]))
        if len(layers) != 64 * len(steps):
            raise RuntimeError('Missing all-layer selected-set verification')
        for step in steps:
            subset = [p for p in required if step['start'] <= p < step['end']]
            entries = [e for e in layers if (e['start'], e['end']) == (step['start'], step['end'])]
            if (len(entries) != 64 or {e['layer'] for e in entries} != expected
                    or step['recomputed_tokens'] != len(subset)):
                raise RuntimeError('Missing layer or incorrect per-step token count')
            for entry in entries:
                if (not entry['selected_set_verified'] or entry['selected_positions'] != subset
                        or any(entry[k] != len(subset) for k in
                               ('projection_tokens', 'attention_tokens', 'ffn_tokens'))):
                    raise RuntimeError('Per-layer selection coverage mismatch or duplicate positions')
