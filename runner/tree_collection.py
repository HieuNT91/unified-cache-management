"""Tree-only collection identity; separate from router action inventories."""
from runner.tree_prophetkv import METHOD, PROTOCOL

SCHEMA = 'tree-prophetkv-thinking-collection-v1'
RATIOS = (5, 20, 40, 60)
SAMPLED_TRAVERSAL = 'round-robin-subtask-sequence-seed-method-v1'


def chunk_size(protocol):
    value = protocol.get('kv_chunk_size')
    if value is not None and (type(value) is not int or value not in (512, 1024, 2048, 4096)):
        raise ValueError('Tree kv_chunk_size must be 512, 1024, 2048 or 4096')
    return value


def runtime_sample(sample, protocol):
    """Derive chunk metadata without modifying the prepared input or its hash."""
    size = chunk_size(protocol)
    if size is None:
        return sample  # Preserve existing experiments' exact prepared layout.
    from runner.layout import boundaries_for, validate_layout, token_hash
    validate_layout(sample['token_ids'], sample['boundaries'], sample['question_positions'], sparse=True)
    if sample.get('token_sha256') != token_hash(sample['token_ids']):
        raise ValueError('Prepared token identity changed')
    result = dict(sample, boundaries=boundaries_for(len(sample['token_ids']),
                  min(sample['question_positions']), size))
    validate_layout(result['token_ids'], result['boundaries'], result['question_positions'], sparse=True)
    return result


def actions(percentages):
    if (not percentages or len(set(percentages)) != len(percentages)
            or any(type(p) is not int or not 0 < p <= 100 for p in percentages)):
        raise ValueError('Expected distinct integer percentages in [1, 100]')
    return [dict(id=f'{METHOD}-{p}', method=METHOD, ratio=p/100) for p in percentages]


def phases(protocol):
    from runner.output_budget import TREE_OVERRIDES, GREEDY_PROTOCOL
    generation = protocol.get('generation_protocol')
    if 'baseline_source' in protocol:
        if generation != GREEDY_PROTOCOL:
            raise ValueError('An external baseline requires the 2048-token greedy protocol')
        return ['cached']
    return ['baseline', 'cached'] if generation in TREE_OVERRIDES else ['cached']


def scheduled_actions(protocol):
    if protocol.get('tree_method', METHOD) != METHOD:
        raise ValueError('Expected a Tree-ProphetKV run')
    definitions = actions(protocol['percentages'])
    if 'baseline' in protocol['phase_order']:
        definitions.insert(0, dict(id='nocache', method='baseline', ratio=None))
    return definitions


def inventory(protocol):
    from runner.output_budget import SAMPLED_PROTOCOL
    chunk_size(protocol)
    expected = scheduled_actions(protocol)
    checks_required = protocol.get('generation_protocol') != SAMPLED_PROTOCOL
    if protocol.get('verify_layer_positions', True) is not checks_required:
        raise ValueError('Layer position verification differs from the tree profile')
    if not checks_required and protocol.get('traversal') != SAMPLED_TRAVERSAL:
        raise ValueError('Invalid sampled tree traversal')
    if (protocol.get('schema') != SCHEMA or protocol.get('tree_protocol') != PROTOCOL
            or protocol.get('actions') != expected
            or protocol.get('scheduled_actions') != [a['id'] for a in expected]
            or protocol.get('phase_order') != phases(protocol)
            or protocol.get('answer_validation') != 'native-answer-diagnostics-v1'):
        raise ValueError('Invalid tree-prophetkv collection protocol')
    return {a['id']: a for a in expected}


def configure_engine(config, cache, protocol):
    """Opt in only this collection's cached engines, including F3 warmup."""
    inventory(protocol)
    extra = config['kv_transfer_config']['kv_connector_extra_config']
    if protocol.get('hardware_profile') == 'l20-tp2' and protocol.get('tp') == 2:
        # Qwen3-32B TP2: each buffer holds one 8 MiB all-layer KV block.
        # 1152 covers the <=1024 context blocks while reserving 9 GiB/rank,
        # instead of the native default's 32 GiB/rank (320 GiB for five pairs).
        for connector in extra['ucm_connectors']:
            connector['ucm_connector_config']['buffer_number'] = 1152
    extra['tree_f3'] = dict(protocol=PROTOCOL, cache_dir=str(cache), namespace=str(cache), readonly=False)
    for sparse in extra['ucm_sparse_config'].values():
        sparse.update(method=METHOD, ratio=min(protocol['percentages'])/100)
        if protocol.get('verify_layer_positions') is False:
            sparse['verify_layer_positions'] = False


def f3_snapshot(cache, samples):
    from runner.tree_prophetkv import snapshot_f3
    result = snapshot_f3(cache, str(cache), samples)
    folder = cache/'tree-f3'
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(result):
        raise RuntimeError('Unexpected F3 files in owned prompt cache')
    return result


def retire_warmup(cache, tokens):
    """Called after all TP ranks retire the known construction warmup."""
    from runner.tree_prophetkv import f3_path, read_f3
    read_f3(cache, str(cache), tokens)
    path = f3_path(cache, tokens)
    if set(path.parent.iterdir()) != {path}:
        raise RuntimeError('Unexpected warmup F3 files')
    path.unlink()


from runner.sweep import PromptCache


class TreePromptCache(PromptCache):
    """Bound F3 lifetime to the same owned, retired prompt as its immutable KV."""
    def __init__(self, cache, model, tp, namespace, sample):
        super().__init__(cache, model, tp, namespace, sample)
        self.sample = sample
        self.f3_before = None

    def ready(self):
        result = super().ready()
        self.f3_before = f3_snapshot(self.cache, [self.sample])
        return dict(result, tree_f3=self.f3_before)

    def unchanged(self):
        super().unchanged()
        if self.f3_before is None or self.f3_before != f3_snapshot(self.cache, [self.sample]):
            raise RuntimeError('Original F3 changed during inference')

    def delete(self):
        # The shared worker calls end only after answer retirement/publication.
        result = super().delete()
        for name in self.f3_before:
            (self.cache/'tree-f3'/name).unlink()
        return dict(result, deleted_f3_records=len(self.f3_before))
