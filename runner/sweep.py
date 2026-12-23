"""Prompt-major sweep: for each prompt, build its chunk cache once, run every method/ratio on it, delete it.

Phase 1 (if 'full' is requested): one engine without a connector, dense prefill of every prompt.
Phase 2 (cached methods): one engine with the chunk connector. Per prompt: every unique context chunk is prefilled
alone from position 0 and stored (construction, outside TTFT); then each configuration reads the whole prompt,
selects, repairs and decodes. The chunk files are deleted after the prompt.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import uuid

from runner.common import (atomic_json, check_environment, file_hash, fingerprint, generate, manifest_entries,
                           retirement, runtime_identity, start_engine)
from runner.config import CACHED, METHODS, TREEKV, VERSIONS, configurations, engine_config, null_mu_file, validate_sample
from runner.profiles import PROFILES, model_profile
from runner.reporting import AggregationReporter, OutputAnalyzer, evaluation_metadata, score_answer


class SharedReporter:
    """Serialize two CPU writers; finalize only after all engines have exited."""
    def __init__(self, output, expected, context, shard, shards):
        self.output, self.expected, self.context = Path(output), expected, context
        self.shard, self.shards = shard, shards
        self.output.mkdir(parents=True, exist_ok=True)
        self.update()

    def update(self, record=None, finished=False, error=None):
        with (self.output / '.report.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.output / 'aggregation_state.json'
            identity = fingerprint(dict(expected=self.expected, context=self.context, shards=self.shards))
            state = json.loads(path.read_text()) if path.exists() else dict(
                identity=identity, records=[], finished=[], errors={})
            if state['identity'] != identity:
                raise RuntimeError('Sweep report identity changed; use a new output directory')
            if record is not None:
                # Keep the ledger small; raw output/diagnostics live in per-prompt files.
                keys = ('prompt_id','subtask','accuracy','thinking_tokens','answer_tokens','control_tokens',
                        'output_tokens','output_cap_reached','unfinished_thinking','timings')
                state['records'].append({key:record[key] for key in keys})
            if finished:
                if self.shard in state['finished']:
                    raise RuntimeError('Duplicate engine completion')
                state['finished'].append(self.shard)
            if error is not None and self.shard not in state['finished']:
                state['errors'][str(self.shard)] = str(error)
            reporter = object.__new__(AggregationReporter)
            reporter.output, reporter.expected, reporter.context = self.output, self.expected, self.context
            reporter.records = state['records']
            complete = sorted(state['finished']) == list(range(self.shards)) and not state['errors']
            if complete:
                report = reporter.finish()  # rejects missing/duplicate/unexpected results
            else:
                report = reporter.publish('live', 'failed' if state['errors'] else 'running',
                                          state['errors'] or None)
            atomic_json(path, state)
            return report

    def accept(self, record):
        return self.update(record=record)

    def finish(self):
        return self.update(finished=True)


class PromptCache:
    """One owned namespace; verify committed TP shards before reusing or deleting."""
    def __init__(self, cache, model, tp, namespace, sample):
        from runner.identity import BlockHasher, block_keys, shard_name
        from ucm.sparse.prophetkv.lifecycle import seed_value
        self.cache, self.tp = Path(cache), tp
        # Every chunk position is populated and keyed separately, identical chunks included (see seed_value).
        self.chunks = [tuple(sample['token_ids'][a:b]) for a, b in
                       zip(sample['boundaries'][:-2], sample['boundaries'][1:-1])]
        self.seeded = [(seed_value(namespace, i), chunk) for i, chunk in enumerate(self.chunks)]
        self.args = SimpleNamespace(model_path=model, tensor_parallel_size=tp, cache_dir=self.cache,
            cache_ready_timeout_seconds=600)
        hasher = BlockHasher(str(model), tp, 0)
        keys = {key for seed, chunk in self.seeded for key in block_keys(hasher, chunk, seed)}
        names = [shard_name(key, str(model), tp, rank) for key in keys for rank in range(tp)]
        self.files = {f'kv/{name[:8]}/{name}' for name in names}
        self.before = None

    def ready(self):
        from runner.cache import wait_for_cache
        result = wait_for_cache(self.args, self.seeded)
        self.before = self.snapshot()
        actual = {str(p.relative_to(self.cache)) for p in (self.cache/'kv').rglob('*') if p.is_file()}
        if actual != self.files:
            raise RuntimeError('Unexpected files in temporary prompt cache')
        return result

    def snapshot(self):
        result = {}
        for name in self.files:
            path = self.cache/name
            if path.is_symlink() or path.parent.is_symlink():
                raise RuntimeError('Symlink in temporary cache')
            stat = path.stat()
            result[name] = [stat.st_size, stat.st_mtime_ns]
        return result

    def unchanged(self):
        if self.before is None or self.before != self.snapshot():
            raise RuntimeError('Original KV changed during inference')

    def delete(self):
        from ucm.sparse.prophetkv.lifecycle import delete_retired_files
        self.unchanged()
        delete_retired_files(self.cache, self.files)
        return dict(deleted_shards=len(self.files), deleted_bytes=sum(s[0] for s in self.before.values()),
                    remaining_shards=0)


def load_inputs(args):
    args.profile, spec = model_profile(args.model)
    args.num_layers = spec['num_hidden_layers']
    args.window = args.max_model_len or spec['window']
    rows = manifest_entries(args.manifest)
    expected, selected, hashes = [], [], []
    config_hash = file_hash(args.model / 'config.json')
    for index, row in enumerate(rows):
        path = Path(row['prepared'])
        hashes.append(file_hash(path))
        # Evaluation metadata belongs to the manifest, not the inference input.
        evaluation = evaluation_metadata({}, row)
        expected.append(dict(prompt_id=row['id'], subtask=evaluation['subtask']))
        if index % args.shards != args.shard:
            continue
        sample = json.loads(path.read_text())
        validate_sample(sample, args.window, args.chunk_size)
        if sample['model_config_sha256'] != config_hash:
            raise ValueError('Prepared input belongs to another model configuration')
        selected.append((index, dict(id=row['id'], evaluation=evaluation, sha256=hashes[-1]), sample))
    if not selected:
        raise ValueError('Empty prompt shard')
    args.configs = configurations(args.methods, args.percentages)
    args.identity_spec = dict(inputs=hashes, manifest=file_hash(args.manifest), model=config_hash,
                              runtime=runtime_identity(), tp=args.tp, configs=args.configs, window=args.window,
                              chunk_size=args.chunk_size, shards=args.shards)
    if any(c['method'] == 'treekv_qc' for c in args.configs):
        args.identity_spec['null_mu'] = file_hash(null_mu_file(args.profile))
    return expected, selected, fingerprint(args.identity_spec)


def execute_phase(args, selected, configs, reporters, group, cache, devices):
    from runner.verify import verify_diagnostics
    from runner.worker import setup, arm, drain, configure
    cached = configs[0]['method'] != 'full'
    cfg = engine_config(args.model, args.profile, cached, tp=args.tp, memory=args.memory, cache_dir=cache,
                        window=args.window, transfer_buffers=args.transfer_buffers,
                        record_link_strength=any(c['method'] in TREEKV for c in configs))
    if cached:
        cfg['kv_transfer_config']['kv_connector_extra_config']['temporary_layouts'] = {
            f'prompt-{index}': sample['boundaries'] for index, _, sample in selected}
    phase = 'cached' if cached else 'full'
    atomic_json(group / f'{phase}-config.json', cfg)
    started = time.perf_counter()
    llm = start_engine(cfg)
    session = dict(model_load_seconds=time.perf_counter() - started)
    warmed = set()
    try:
        session['setup'] = llm.collective_rpc(setup)
        analyzer = OutputAnalyzer(llm.get_tokenizer())
        if not cached:
            started = time.perf_counter()
            generate(llm.llm_engine, [100, 200, 300, 400] * 32, 1, uuid.uuid4().hex + ':warmup')
            retirement(llm, args.tp)
            session['warmup_seconds'] = time.perf_counter() - started
        for index, entry, sample in selected:
            namespace, tag = uuid.uuid4().hex, f'prompt-{index}'
            bounds, ids = sample['boundaries'], sample['token_ids']
            prompt_cache, construction = None, None
            if cached:
                started = time.perf_counter()
                prompt_cache = PromptCache(cache, args.model, args.tp, namespace, sample)
                for chunk_index, chunk in enumerate(prompt_cache.chunks):
                    generate(llm.llm_engine, list(chunk), 1, f'{namespace}:{tag}:populate:{chunk_index}')
                    retirement(llm, args.tp)
                readiness = prompt_cache.ready()
                construction = dict(prompt_id=entry['id'], namespace=namespace, seconds=time.perf_counter() - started,
                                    readiness=readiness, unique_chunks=len(prompt_cache.chunks))
                atomic_json(group / 'construction' / f'{index:06d}.json', construction)
            for config in configs:
                method, ratio = config['method'], config['ratio']
                if cached:
                    replies = llm.collective_rpc(configure, kwargs=dict(method=method, ratio=ratio))
                    if sorted(r['rank'] for r in replies) != list(range(args.tp)) or any(
                            (r['method'], r['ratio']) != (method, ratio) for r in replies):
                        raise RuntimeError('TP workers disagree on the configuration')

                def infer(purpose, budget, thinking=False):
                    rid = f'{namespace}:{tag}:read:{config["name"]}-{purpose}'
                    if cached:
                        llm.collective_rpc(arm, kwargs=dict(request_id=rid, boundaries=bounds,
                                                            question_positions=sample['question_positions']))
                    return rid, generate(llm.llm_engine, ids, budget, rid, thinking)

                timings = {}
                # Warm each configuration once per engine, and prime every measured request separately.
                if cached and config['name'] not in warmed:
                    started = time.perf_counter()
                    infer('warmup', 1)
                    llm.collective_rpc(drain)
                    retirement(llm, args.tp)
                    session.setdefault('policy_warmup_seconds', {})[config['name']] = time.perf_counter() - started
                    warmed.add(config['name'])
                if cached:
                    prompt_cache.unchanged()
                started = time.perf_counter()
                infer('prime', 1)
                llm.collective_rpc(drain)
                retirement(llm, args.tp)
                timings['priming_seconds'] = time.perf_counter() - started
                rid, (result, ttft, elapsed) = infer('measured', sample['max_output_tokens'], sample['thinking'])
                timings.update(ttft_seconds=ttft, generation_seconds=elapsed)
                diagnostics = llm.collective_rpc(drain)
                selection = verify_diagnostics(diagnostics, sample, method, ratio, args.tp, args.num_layers)
                if not cached and result.num_cached_tokens != 0:
                    raise RuntimeError('Full prefill reused cached tokens')
                output_dir = args.output / config['name'] / f'{index:06d}'
                output_dir.mkdir(parents=True, exist_ok=False)
                atomic_json(output_dir / 'diagnostics.json', diagnostics)
                retired = retirement(llm, args.tp)
                if cached:
                    receipt = json.loads((group / 'scheduler.json').read_text())
                    if receipt != dict(request_id=rid, requests_blend_meta=0, requests_meta=0):
                        raise RuntimeError('Scheduler request not retired')
                    prompt_cache.unchanged()
                output = result.outputs[0]
                lengths = analyzer.analyze(list(output.token_ids), ids, sample['thinking'])
                evaluation = entry['evaluation']
                accuracy = score_answer(lengths['answer_text'], evaluation)
                record = dict(prompt_id=entry['id'], config=config['name'], method=method, ratio=ratio,
                    chunk_size=sample.get('chunk_size'), request_id=rid, input_sha256=entry['sha256'],
                    model=str(args.model), profile=args.profile, gpu_uuids=devices, runtime_versions=VERSIONS,
                    prompt_tokens=len(ids), recomputed_context_tokens=None if selection is None else len(selection),
                    output_token_ids=list(output.token_ids), prediction=output.text,
                    max_output_tokens=sample['max_output_tokens'], thinking=sample['thinking'],
                    finish_reason=output.finish_reason, num_cached_tokens=result.num_cached_tokens,
                    timings=timings, retirement=retired, construction=construction, **lengths, **evaluation,
                    accuracy=accuracy, output_cap_reached=len(output.token_ids) >= sample['max_output_tokens'])
                atomic_json(output_dir / 'result.json', record)
                reporters[config['name']].accept(record)
                print(f"{entry['id']} {config['name']}: TTFT {ttft:.3f}s acc {accuracy}", flush=True)
            if cached:
                started = time.perf_counter()
                cleanup = prompt_cache.delete()
                cleanup['seconds'] = time.perf_counter() - started
                atomic_json(group / 'cleanup' / f'{index:06d}.json', cleanup)
    finally:
        # Never remove cache files while an owned engine can still be using them.
        llm.llm_engine.engine_core.shutdown()
        if cached:
            shutil.rmtree(cache)
    atomic_json(group / f'{phase}-session.json', dict(**session, engine_shutdown=True))
    for config in configs:
        reporters[config['name']].finish()


def run_sweep(args):
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        raise ValueError('Invalid prompt shard')
    args.model, args.output = args.model.resolve(), args.output.resolve()
    expected, selected, identity = load_inputs(args)
    cache = args.cache_root.resolve() / f'sweep-{uuid.uuid4().hex}'
    configs = args.configs
    if args.dry_run:
        print(json.dumps(dict(prompts=len(expected), shard_prompts=len(selected), shard=args.shard,
            configs=configs, measurements=len(selected) * len(configs), window=args.window,
            max_context_tokens=max(s['boundaries'][-2] for _, _, s in selected)), indent=2))
        return
    devices = check_environment(args.tp)
    group = args.output / f'group-{args.shard}'
    group.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=False)
    os.environ['TREEKV_SCHEDULER_RECEIPT'] = str(group / 'scheduler.json')
    atomic_json(group / 'plan.json', dict(identity=identity, identity_spec=args.identity_spec, gpu_uuids=devices,
        cache=str(cache), prompt_ids=[e['id'] for _, e, _ in selected], configurations=configs,
        shard=args.shard, shards=args.shards))
    reporters = {c['name']: SharedReporter(args.output / c['name'], expected,
        dict(method=c['method'], ratio=c['ratio'], chunk_size=args.chunk_size, sweep_fingerprint=identity,
             cache_policy='temporary per prompt; construction excluded from TTFT'), args.shard, args.shards)
        for c in configs}
    try:
        full = [c for c in configs if c['method'] == 'full']
        rest = [c for c in configs if c['method'] != 'full']
        if full:
            execute_phase(args, selected, full, reporters, group, cache, devices)
        if rest:
            execute_phase(args, selected, rest, reporters, group, cache, devices)
        if cache.exists():
            cache.rmdir()
        atomic_json(group / 'complete.json', dict(engine_shutdown=True, cache_deleted=not cache.exists(),
                                                  measurements=len(selected) * len(configs)))
    except BaseException as error:
        atomic_json(group / 'failure.json', dict(error=repr(error), cache=str(cache)))
        for reporter in reporters.values():
            if not (reporter.output / 'final_aggregation.json').exists():
                reporter.update(error=error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True, help='a local disk directory for chunk files')
    parser.add_argument('--chunk-size', type=int, required=True, help='must equal the prepared inputs\' chunk size')
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    parser.add_argument('--percentages', type=int, nargs='+', default=[10, 20, 30])
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--memory', type=float, default=.9)
    parser.add_argument('--max-model-len', type=int, help='engine window (default: the model profile\'s)')
    parser.add_argument('--transfer-buffers', type=int, help='pinned UCM transfer buffers (default: profile)')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true')
    run_sweep(parser.parse_args())


if __name__ == '__main__':
    main()
