"""Independent CPU replay of each TP rank's prefill progress, selection and per-layer recomputed sets."""
import math

from runner.config import PREFILL_BUDGET, TREEKV


def stable_topk(scores, prefix, count):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(i + prefix for i in order[:count])


def verify_diagnostics(workers, sample, method, ratio, tp, num_layers):
    b = sample['boundaries']
    if sorted(w['rank'] for w in workers) != list(range(tp)):
        raise RuntimeError('Missing tensor-parallel rank')
    common, common_scores = None, None
    for worker in workers:
        events = worker['diagnostics']
        steps = [e for e in events if e['kind'] == 'prefill_step']
        cursor = 0 if method == 'full' else b[1]
        for step in steps:
            if (step['start'] != cursor or step['end'] - cursor != step['scheduled_tokens']
                    or not 0 < step['scheduled_tokens'] <= PREFILL_BUDGET or step['end'] > b[-1]
                    or step['prefill_complete'] != (step['end'] == b[-1])
                    or step['no_forward'] != (step['recomputed_tokens'] == 0)):
                raise RuntimeError('Invalid prefill progress or scheduling budget')
            cursor = step['end']
        if not steps or cursor != b[-1]:
            raise RuntimeError('Incomplete prefill progress')
        if method == 'full':
            if len(events) != len(steps) or any(e['scheduled_tokens'] != e['recomputed_tokens'] for e in steps):
                raise RuntimeError('Full prefill used a sparse method')
            continue
        selections = [e for e in events if e['kind'] == 'selection']
        if len(selections) != 1 or selections[0]['method'] != method or selections[0]['ratio'] != ratio:
            raise RuntimeError('Expected exactly one selection by the configured method and ratio')
        event = selections[0]
        scores, selected = event['scores'], event['selected_positions']
        prefix, end = b[1], b[-2]
        if len(scores) != end - prefix or not all(math.isfinite(s) for s in scores):
            raise RuntimeError('Invalid selection scores')
        if common_scores is not None and scores != common_scores:
            raise RuntimeError('TP ranks disagree on selection scores')
        common_scores = scores
        count = math.floor(len(scores) * ratio)
        if method in TREEKV:
            # The tree is built from construction-time link strength (not exported): check the budget, the range
            # and the forced chunk-start tokens, which are counted inside the budget.
            forced = [] if method == 'treekv_nos4' else [x + i for x in b[1:-2] for i in range(4) if x + i < end]
            if (event['forced'] != forced or len(selected) != count or event['budget'] != count
                    or selected != sorted(set(selected)) or selected[0] < prefix or selected[-1] >= end
                    or not set(forced) <= set(selected)):
                raise RuntimeError('Invalid TreeKV selection')
            reference = selected
        elif method == 'epic':
            from ucm.sparse.prophetkv.selection import epic_positions
            reference = epic_positions(b, ratio)
            if len(reference) != count:
                raise RuntimeError('Invalid EPIC budget')
        else:
            reference = stable_topk(scores, prefix, count)
        if selected != reference or event['alignment_count'] != num_layers:
            raise RuntimeError('Selection replay or cache alignment mismatch')
        if common is not None and common != reference:
            raise RuntimeError('TP ranks disagree on selected positions')
        common = reference
        layers = [e for e in events if e['kind'] == 'layer_counts']
        expected = {f'model.layers.{i}.self_attn.attn' for i in range(num_layers)}
        required = reference + list(range(end, b[-1]))
        if len(layers) != num_layers * len(steps):
            raise RuntimeError('Missing all-layer selected-set verification')
        for step in steps:
            subset = [p for p in required if step['start'] <= p < step['end']]
            entries = [e for e in layers if (e['start'], e['end']) == (step['start'], step['end'])]
            if (len(entries) != num_layers or {e['layer'] for e in entries} != expected
                    or step['recomputed_tokens'] != len(subset)):
                raise RuntimeError('Missing layer or incorrect per-step token count')
            for entry in entries:
                if (not entry['selected_set_verified'] or entry['selected_positions'] != subset
                        or any(entry[k] != len(subset) for k in ('projection_tokens', 'attention_tokens', 'ffn_tokens'))):
                    raise RuntimeError('Per-layer selection coverage mismatch or duplicate positions')
    return common
