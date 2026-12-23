#!/usr/bin/env python3
"""Run Tree-ProphetKV on immutable prepared thinking inputs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.corpus import relative
from runner.corpus_records import accepted, NATIVE_ANSWER_VALIDATION
from runner.setups import atomic_json, file_hash, fingerprint
from runner.tree_collection import SCHEMA, RATIOS, SAMPLED_TRAVERSAL, actions, inventory, phases, scheduled_actions
from runner.tree_prophetkv import METHOD, PROTOCOL, budget
from runner.tree_profiles import validate
from runner.thinking_budget import KEY
from runner.output_budget import (TREE_OVERRIDES, GREEDY_PROTOCOL, GREEDY_4096_PROTOCOL,
    SAMPLED_PROTOCOL, PROTOCOL as PREPARED_PROTOCOL, tree_policy, RULER_PROTOCOL,
    LONGBENCH_PROTOCOL, validate_sample_policy, validate_policy)
from scripts.collection_v3 import declaration, seeds, answer_metrics
from scripts import longbench_a800_control as control
from scripts.longbench_a800_data import read, freeze
from scripts.ruler import TASKS

ROLE = 'tree'


def validate_rows(settings, rows):
    if settings.get('local_subset'):
        from scripts.tree_prophetkv_local import validate_rows as validate_local
        return validate_local(settings, rows)
    ruler = settings['dataset'] == 'ruler'
    local = settings.get('local_validation', False)
    selected = settings.get('validation_prompt_ids', [])
    count = len(TASKS)*settings['samples_per_task'] if ruler else 503
    if local:
        if (settings['tp'] != 4 or len(settings['groups']) != 1
                or settings['hardware_profile'] != 'rtx4500ada-tree-validation'
                or not selected or len(set(selected)) != len(selected)
                or {r['id'] for r in rows} != set(selected)):
            raise ValueError('Invalid explicit local validation selection/profile')
        count = len(selected)
    if len(rows) != count or len({r['id'] for r in rows}) != count:
        raise ValueError('Incomplete or duplicate prepared cohort')
    if ruler and not local:
        if (set(r['subtask'] for r in rows) != set(TASKS)
                or any(sorted(r['ordinal'] for r in rows if r['subtask'] == task)
                       != list(range(settings['samples_per_task'])) for task in TASKS)):
            raise ValueError('Expected all original RULER task ordinals')
    elif not ruler and not local and (len({r['source_id'] for r in rows}) != 503
          or sorted(r['ordinal'] for r in rows) != list(range(503))):
        raise ValueError('Expected all 503 distinct LongBench v2 source rows')
    for row in rows:
        if (not re.fullmatch('[a-zA-Z0-9_-]+', row['id'])
                or row['evaluation_protocol'] != settings['evaluation_protocol']):
            raise ValueError('Invalid prompt identity or thinking protocol')
        if validate_policy(row[KEY])['protocol'] != settings['generation_protocol']:
            raise ValueError('Row generation policy differs from settings')


def protect_paths(root, prepared, cache, model):
    """Allow a manually copied root/prepared, but never write inside inputs."""
    def overlaps(a, b):
        return a == b or a in b.parents or b in a.parents
    if (any(overlaps(cache, p) for p in (root, prepared, model))
            or overlaps(root, model) or overlaps(prepared, model)
            or root == prepared or prepared in root.parents):
        raise ValueError('Result/cache/model paths must be separate from prepared inputs')
    if root in prepared.parents and prepared != root/'prepared':
        raise ValueError('Nested inputs must live at EXPERIMENT_DIR/prepared')
    if root.exists() and any(p != prepared for p in root.iterdir()):
        raise ValueError('Use a fresh experiment directory containing only your copied prepared folder')
    if cache.exists() and any(cache.iterdir()):
        raise ValueError('Use a fresh empty tree cache root')


def protocol_for(settings, plan):
    definitions = scheduled_actions(settings)
    result = dict(settings, actions=definitions,
                  scheduled_actions=[a['id'] for a in definitions],
                  answer_validation=NATIVE_ANSWER_VALIDATION, plan_sha256=fingerprint(plan),
                  prepared_receipt_sha256=plan['preparation_sha256'])
    result.pop('code', None)
    inventory(result)
    return result


def completed_seed_zero_sweep(settings, original, samples):
    """Check the source's completion receipts after baseline_metadata matched every input."""
    keys = ('schema', 'tree_protocol', 'model', 'tp', 'groups', 'hardware_profile',
            'kv_chunk_size', 'percentages')
    if (seeds(settings) != [0] or any(original.get(k) != settings.get(k) for k in keys)
            or original.get('tree_method', METHOD) != METHOD):
        return False
    expected = scheduled_actions(dict(settings, phase_order=['baseline', 'cached']))
    if (original.get('actions') != expected
            or original.get('scheduled_actions') != [a['id'] for a in expected]):
        return False
    stage_dir = Path(settings['baseline_source'])/ROLE
    for name, evidence in (
            ('complete.json', dict(complete=True, baseline_answers=samples*len(seeds(original)))),
            ('complete-seed-0.json', dict(seed=0, answers=samples*len(expected)))):
        path = stage_dir/name
        if path.is_file():
            receipt = read(path)
            if (receipt.get('plan_sha256') == settings['baseline_plan_sha256']
                    and receipt.get('owned_engines_exited') is True
                    and all(receipt.get(k) == v for k, v in evidence.items())):
                return True
    return False


def adopt(args):
    from scripts.router_control import code_hashes
    ruler = args.dataset == 'ruler'
    local = getattr(args, 'local_validation', False)
    selected = getattr(args, 'validation_prompt_ids', None)
    if local != bool(selected) or (selected and len(set(selected)) != len(selected)):
        raise ValueError('Local validation requires explicit distinct --validation-prompt-ids')
    tp = 4 if local else 2
    if args.dataset not in ('ruler', 'longbench-v2') or args.tp != tp or args.seed != 42:
        raise ValueError('Expected RULER/LongBench v2, TP2 and preparation seed42')
    if type(args.samples_per_task) is not int or args.samples_per_task < 1:
        raise ValueError('Expected a positive RULER sample count')
    if getattr(args, 'tree_method', METHOD) != METHOD:
        raise ValueError('Expected tree-prophetkv')
    definitions = actions(args.percentages)
    groups = control.resolve_groups(args.devices, 4 if local else 10 if ruler else 4, tp=tp, query_inventory=False)
    settings = dict(schema=SCHEMA, dataset=args.dataset, tree_protocol=PROTOCOL,
        execution_profile='ruler-thinking' if ruler else 'longbench-v2',
        evaluation_protocol=RULER_PROTOCOL if ruler else LONGBENCH_PROTOCOL,
        model=str(args.model), prepared=str(args.prepared), cache_root=str(args.cache_root),
        tp=tp, hardware_profile='rtx4500ada-tree-validation' if local else 'l20-tp2' if ruler else 'server', groups=groups,
        samples_per_task=args.samples_per_task if ruler else None, seed=42,
        percentages=args.percentages, watchdog_seconds=7200,
        **declaration(args.dataset, args.answers_per_question, thinking=True))
    baseline_source = getattr(args, 'baseline_source', None)
    if baseline_source is not None:
        for path in (args.root, args.cache_root):
            if path == baseline_source or path in baseline_source.parents or baseline_source in path.parents:
                raise ValueError('Result and cache directories must be separate from the baseline source')
        settings['baseline_source'] = str(baseline_source)
        settings['baseline_plan_sha256'] = file_hash(baseline_source/'plan.json')
    selected_seeds = getattr(args, 'answer_seeds', None)
    if selected_seeds is not None:
        if ruler:
            raise ValueError('Explicit answer seeds are supported only for LongBench v2 tree runs')
        settings['answer_seeds'] = list(selected_seeds)
    seeds(settings)  # Validate before adopting inputs or creating any run files.
    from runner.tree_collection import chunk_size, runtime_sample
    if getattr(args, 'kv_chunk_size', None) is not None:
        settings['kv_chunk_size'] = args.kv_chunk_size
    chunk_size(settings)
    if getattr(args, 'greedy_2048', False):
        settings['generation_protocol'] = GREEDY_PROTOCOL
    elif getattr(args, 'greedy_4096', False):
        settings['generation_protocol'] = GREEDY_4096_PROTOCOL
    elif getattr(args, 'sampled_4096', False):
        if (seeds(settings) != ([0] if ruler else list(range(8)))
                or args.percentages != [5, 10, 20, 40, 60, 80] or chunk_size(settings) != 4096):
            raise ValueError('Sampled profile requires chunk 4096, 5/10/20/40/60/80% and the fixed rollout seeds')
        settings.update(generation_protocol=SAMPLED_PROTOCOL, traversal=SAMPLED_TRAVERSAL,
                        verify_layer_positions=False)
        if not ruler:
            # The existing v3 manifest describes the original answer schedule.
            # It contains one immutable token sequence per question, independent of seed.
            settings['prepared_answer_seeds'] = list(range(4))
    settings['phase_order'] = phases(settings)
    if local:
        settings.update(local_validation=True, validation_prompt_ids=selected)
    if (args.root/'settings.json').exists():
        old, _, _ = load(args.root)
        if (any(old.get(k) != v for k, v in settings.items())
                or any(old.get(k) != settings.get(k) for k in ('kv_chunk_size', 'baseline_source'))):
            raise ValueError('Existing run parameters differ; use its original env or fresh paths')
        return
    protect_paths(args.root, args.prepared, args.cache_root, args.model)
    receipt_path = args.prepared/'preparation.json'
    if not receipt_path.is_file():
        raise ValueError('Missing prepared/preparation.json; manually copy the complete prepared folder first')
    receipt_hash = file_hash(receipt_path)
    receipt = read(receipt_path); spec = receipt['spec']
    if ruler:
        if (spec.get('protocol') != RULER_PROTOCOL or spec.get('execution_profile') != 'ruler-thinking'
                or spec.get('samples') != args.samples_per_task or spec.get('seed') != 42
                or set(spec.get('tasks', ())) != set(TASKS)):
            raise ValueError('Expected original complete thinking RULER v3 preparation')
        model_hashes = spec.get('tokenizer_hashes', {})
    else:
        if (spec.get('collection_protocol') != settings['collection_protocol']
                or spec.get('generation_protocol') != PREPARED_PROTOCOL
                or type(spec.get('answers_per_question')) is not int
                or spec.get('answer_seeds') != list(range(spec['answers_per_question']))
                or any(type(seed) is not int for seed in spec['answer_seeds'])):
            raise ValueError('Invalid LongBench prepared generation/answer seeds')
        if settings['generation_protocol'] == SAMPLED_PROTOCOL:
            if spec['answer_seeds'] != settings['prepared_answer_seeds']:
                raise ValueError('Expected original four-seed LongBench v3 preparation')
        elif not set(seeds(settings)).issubset(spec['answer_seeds']):
            raise ValueError('LongBench prepared generation/answer seeds differ from this run')
        model_hashes = spec.get('tokenizer_files', {})
        if spec.get('model_config_sha256') != file_hash(args.model/'config.json'):
            raise ValueError('Prepared LongBench model differs')
    if 'config.json' not in model_hashes or not any(k.startswith('tokenizer') for k in model_hashes):
        raise ValueError('Prepared model/tokenizer hashes are missing')
    for name, digest in model_hashes.items():
        if Path(name).name != name or file_hash(args.model/name) != digest:
            raise ValueError('Model/tokenizer differs from prepared inputs: ' + name)
    manifest_hash = file_hash(args.prepared/'manifest.jsonl')
    if receipt['files'].get('manifest.jsonl') != manifest_hash:
        raise ValueError('Prepared manifest changed')
    rows = []
    print('Adopting manually copied prepared inputs; no copying, tokenization or preparation.', flush=True)
    for line in (args.prepared/'manifest.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if local and row['id'] not in selected:
            continue
        path = relative(args.prepared, row['prepared'])
        digest = file_hash(path)
        if receipt['files'].get(row['prepared']) != digest:
            raise ValueError('Prepared sample changed: ' + row['prepared'])
        sample = validate(read(path), settings['execution_profile'])
        validate_sample_policy(sample)
        if (sample.get('model_config_sha256') != model_hashes['config.json']
                or sample.get('evaluation_protocol') != settings['evaluation_protocol']):
            raise ValueError('Prepared sample model or thinking policy differs')
        if ruler and (sample.get('generator_config_sha256') != fingerprint(spec)
                      or sample.get('task') != row['subtask']):
            raise ValueError('RULER generation/task provenance differs')
        effective = runtime_sample(sample, settings)
        for definition in definitions:
            try:
                budget(effective['boundaries'], definition['ratio'])
            except ValueError as error:
                raise ValueError(f'{row["id"]} at {definition["id"]}: {error}') from error
        value = dict(row, ordinal=sample['source_row'], sha256=digest, dataset=args.dataset,
                     input_tokens=len(sample['token_ids']), evaluation_protocol=sample['evaluation_protocol'],
                     **{KEY: tree_policy(sample[KEY], settings['generation_protocol']) if settings['generation_protocol'] in TREE_OVERRIDES else sample[KEY]})
        if not ruler:
            metadata = sample['source_metadata']
            if (metadata['length'] not in ('short', 'medium', 'long')
                    or row['subtask'] != metadata['domain']+' / '+metadata['sub_domain']):
                raise ValueError('LongBench source metadata differs')
            value.update(source_id=sample['source_id'], **metadata)
        rows.append(value)
    validate_rows(settings, rows)
    rows.sort(key=lambda r: (r['ordinal'], r['subtask']))
    if baseline_source is not None:
        from scripts.experiment_task_breakdown import baseline_metadata
        # Check the existing no-cache cohort before scheduling any tree answers.
        role, original_rows, original = baseline_metadata(baseline_source, settings, rows, settings, {})
        if (role == ROLE and len(original_rows) == len(rows)
                and os.environ.get('TREE_RERUN_COMPLETED') != '1'
                and completed_seed_zero_sweep(settings, original, len(rows))):
            raise ValueError(f'Tree-ProphetKV seed 0 already completed for these inputs and rates at '
                             f'{baseline_source}. Set TREE_RERUN_COMPLETED=1 to measure a fresh run.')
    if file_hash(receipt_path) != receipt_hash or file_hash(args.prepared/'manifest.jsonl') != manifest_hash:
        raise ValueError('Prepared receipts changed during adoption')
    settings['code'] = code_hashes()  # provenance; resume accepts source updates
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/'adopt.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(args.root/'settings.json', settings)
        freeze(args.root/'rows.json', rows)
        definitions = scheduled_actions(settings)
        baseline_count = len(rows)*len(seeds(settings)) if 'baseline' in settings['phase_order'] else 0
        plan = dict(schema=SCHEMA, settings_sha256=file_hash(args.root/'settings.json'),
            rows_sha256=file_hash(args.root/'rows.json'), preparation_sha256=receipt_hash,
            manifest_sha256=manifest_hash, samples=len(rows), probes=0, baseline_answers=baseline_count,
            answers=len(rows)*len(definitions)*args.answers_per_question,
            actions=definitions, phase_order=settings['phase_order'])
        freeze(args.root/'plan.json', plan)
        freeze(args.root/ROLE/'protocol.json', protocol_for(settings, plan))
        freeze(args.root/ROLE/'devices.json', dict(tp=tp, groups=groups))
    print(f'Adopted {len(rows)} prompts; {plan["answers"]} answers including {baseline_count} no-cache; zero feature probes.', flush=True)


def load(base):
    base = Path(base); settings = read(base/'settings.json'); plan = read(base/'plan.json')
    if settings.get('schema') != SCHEMA or plan.get('schema') != SCHEMA:
        raise ValueError('Not a tree-prophetkv collection')
    if (file_hash(base/'settings.json') != plan['settings_sha256']
            or file_hash(base/'rows.json') != plan['rows_sha256']
            or file_hash(Path(settings['prepared'])/'preparation.json') != plan['preparation_sha256']
            or file_hash(Path(settings['prepared'])/'manifest.jsonl') != plan['manifest_sha256']):
        raise ValueError('Run metadata or prepared receipts changed')
    rows = read(base/'rows.json'); validate_rows(settings, rows)
    expected = scheduled_actions(settings)
    baseline_count = len(rows)*len(seeds(settings)) if 'baseline' in phases(settings) else 0
    if (plan['actions'] != expected or plan['answers'] != len(rows)*len(expected)*len(seeds(settings))
            or plan['probes'] != 0 or plan['baseline_answers'] != baseline_count or plan['samples'] != len(rows)
            or plan['phase_order'] != phases(settings) or settings['phase_order'] != phases(settings)):
        raise ValueError('Tree collection scope changed')
    return settings, plan, rows


def stage(base, role):
    if role != ROLE:
        raise ValueError('Tree collection has no baseline or feature stage')
    settings, plan, rows = load(base)
    protocol = read(Path(base)/ROLE/'protocol.json')
    if (protocol != protocol_for(settings, plan)
            or read(Path(base)/ROLE/'devices.json') != dict(tp=settings['tp'], groups=settings['groups'])):
        raise ValueError('Stage/device metadata changed')
    return protocol, rows


def report(base, final=False):
    from scripts.experiment_task_breakdown import rollout_summary
    base = Path(base); settings, plan, _ = load(base); protocol, rows = stage(base, ROLE)
    methods = {}
    expected = [dict(prompt_id=f'{r["id"]}/seed-{seed}', subtask=r['subtask'])
                for r in rows for seed in seeds(protocol)]
    for case in protocol['scheduled_actions']:
        values = []
        for row in rows:
            for seed in seeds(protocol):
                result = accepted(base/ROLE, case, row, protocol, seed=seed)
                if result is not None:
                    values.append(dict(answer_metrics(result), prompt_id=f'{row["id"]}/seed-{seed}'))
        methods[case] = rollout_summary(values, expected, protocol, 'completed' if final else 'running')
    answers = sum(m['overall']['completed'] for m in methods.values())
    if final and answers != plan['answers']:
        raise ValueError('Cannot finalize incomplete tree collection')
    result = dict(final=final, samples=plan['samples'], expected_answers=plan['answers'],
        available_answers=answers, baseline_answers=methods.get('nocache', {}).get('overall', {}).get('completed', 0), feature_probes=0, methods=methods,
        answer_seeds=settings['answer_seeds'], report_validation='committed-results-only-v1')
    supervisor = base/ROLE/'supervisor.json'
    if supervisor.exists():
        saved = read(supervisor); result['supervisor'] = dict(saved, alive=control.alive(saved))
    atomic_json(base/('final.json' if final else 'status.json'), result)
    lines = [f'Answers {answers}/{plan["answers"]}; no-cache {result["baseline_answers"]}; feature probes 0.', '',
             '| Method | Done | Accuracy % | TTFT s |', '|---|---:|---:|---:|']
    for name, summary in methods.items():
        entries = [(name, summary['overall'])]
        entries.extend((f'{name} seed {seed}', value) for seed, value in summary.get('by_seed', {}).items())
        for label, value in entries:
            fmt = lambda v: 'N/A' if v is None else f'{v:.3f}'
            lines.append(f'| {label} | {value["completed"]}/{value["expected"]} | {fmt(value["accuracy_percent"])} | {fmt(value["mean_ttft_seconds"])} |')
    text = '\n'.join(lines)+'\n'; (base/('final.md' if final else 'status.md')).write_text(text)
    print(text, flush=True)
    return result


def seed0_scope(settings):
    if (settings.get('dataset') != 'longbench-v2'
            or settings.get('generation_protocol') != GREEDY_PROTOCOL or 0 not in seeds(settings)):
        raise ValueError('resume-seed0 requires an existing greedy LongBench v2 run containing seed 0')


def expanded_groups(settings, extra_devices):
    """Only extend this sampled A800 run. Its original protocol owns groups 0 and 1."""
    if (settings.get('schema') != SCHEMA or settings.get('dataset') != 'longbench-v2'
            or settings.get('generation_protocol') != SAMPLED_PROTOCOL
            or settings.get('hardware_profile') != 'server' or settings.get('tp') != 2
            or settings.get('local_validation') or settings.get('local_subset')
            or len(settings['groups']) != 2 or settings.get('answer_seeds') != list(range(8))
            or settings.get('phase_order') != ['baseline', 'cached']):
        raise ValueError('resume8 requires an existing four-GPU sampled LongBench v2 A800 run')
    devices = ','.join(sum(settings['groups'], [])) + ',' + extra_devices
    return control.resolve_groups(devices, 8, tp=2, query_inventory=False)


def supervise(base, only_seed=None, extra_devices=None):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with (base/ROLE/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(pid=os.getpid(), identity=control.identity(os.getpid()), state='running', role=ROLE, started_at=time.time())
        if extra_devices is not None:
            state['requested_gpus'] = 8
        atomic_json(base/ROLE/'supervisor.json', state)
        try:
            settings, plan, _ = load(base)
            tree_groups = expanded_groups(settings, extra_devices) if extra_devices is not None else None
            if only_seed is not None:
                seed0_scope(settings)
                state['only_seed'] = only_seed
            for phase in settings['phase_order']:
                control.execute_phase(base, ROLE, phase, state, run_loader=load, stage_loader=stage,
                                      entrypoint=__file__, only_seed=only_seed, tree_groups=tree_groups)
            if only_seed is not None:
                # execute_phase verified every selected record and owned-engine exit.
                freeze(base/ROLE/'complete-seed-0.json', dict(seed=0, owned_engines_exited=True,
                       plan_sha256=file_hash(base/'plan.json'), answers=plan['samples']*len(plan['actions'])))
                state.update(state='seed-0-complete', finished_at=time.time())
                return
            report(base, final=True)
            freeze(base/ROLE/'complete.json', dict(complete=True, owned_engines_exited=True,
                   plan_sha256=file_hash(base/'plan.json'), baseline_answers=plan['baseline_answers'], feature_probes=0))
            state.update(state='complete', finished_at=time.time())
        except BaseException as error:
            state.update(state='failed', error=str(error), finished_at=time.time()); raise
        finally:
            atomic_json(base/ROLE/'supervisor.json', state)


def check_requested_profile(args):
    requested = {}
    if args.dataset is not None:
        requested['dataset'] = args.dataset
    if args.greedy_2048:
        requested['generation_protocol'] = GREEDY_PROTOCOL
    elif args.greedy_4096:
        requested['generation_protocol'] = GREEDY_4096_PROTOCOL
    elif args.sampled_4096:
        requested['generation_protocol'] = SAMPLED_PROTOCOL
    if requested:
        settings = read(args.root/'settings.json')
        for key, value in requested.items():
            if value != settings.get(key):
                raise ValueError(f'{args.root} has {key}={settings.get(key)!r}, requested {value!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('configure', 'start', 'detach', 'resume', 'resume-seed0', 'stop', 'status',
                                       'status-breakdown', 'status_same_count', 'report', 'supervise', 'worker'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--only-seed', type=int, choices=(0,), help=argparse.SUPPRESS)
    for name in ('model', 'prepared', 'cache-root'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--dataset', choices=('ruler', 'longbench-v2'))
    p.add_argument('--devices', default='')
    p.add_argument('--extra-devices', help='Four additional A800 UUIDs for sampled Tree resume only')
    p.add_argument('--tree-assignment', help=argparse.SUPPRESS)
    p.add_argument('--tp', type=int, default=2)
    p.add_argument('--local-validation', action='store_true', help='Explicit TP4 RTX 4500 Ada test only; never a server default')
    p.add_argument('--validation-prompt-ids', nargs='+')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--samples-per-task', type=int, default=500)
    p.add_argument('--answers-per-question', type=int, default=1)
    p.add_argument('--answer-seeds', type=int, nargs='+',
                   help='LongBench tree rollout seeds in ascending order. Sampled 4096 uses seeds 0 through 7.')
    generation = p.add_mutually_exclusive_group()
    generation.add_argument('--sampled-4096', action='store_true',
                            help='Fresh no-cache and Tree answers, 4096 thinking and 512 answer content tokens')
    generation.add_argument('--greedy-4096', action='store_true', help='Fresh no-cache and tree answers, greedy decoding, 4096 thinking / 5120 total')
    generation.add_argument('--greedy-2048', action='store_true', help='Measure fresh baseline and tree answers, greedy decoding, 2048 thinking / 3000 total')
    p.add_argument('--tree-method', choices=(METHOD,), default=METHOD)
    p.add_argument('--baseline-source', type=Path, help='Existing greedy run to read for no-cache comparisons')
    p.add_argument('--kv-chunk-size', type=int, choices=(512, 1024, 2048, 4096),
                   help='Derive runtime chunk boundaries from unchanged prepared tokens; requires a new experiment')
    p.add_argument('--percentages', type=int, nargs='+', default=list(RATIOS))
    p.add_argument('--role', choices=(ROLE,), default=ROLE)
    p.add_argument('--phase', choices=('baseline', 'cached'))
    p.add_argument('--attempt'); p.add_argument('--group', type=int, default=0)
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if args.command != 'worker' and os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise ValueError('Coordinator must be CPU-only')
    if args.only_seed is not None and args.command not in ('worker', 'supervise'):
        p.error('Use resume-seed0 to select seed 0')
    if args.extra_devices is not None and (args.command not in ('resume', 'supervise') or args.only_seed is not None):
        p.error('Extra A800 devices are restricted to resume8')
    if args.tree_assignment is not None and (args.command != 'worker' or args.phase != 'cached' or args.only_seed is not None):
        p.error('Tree assignment requires a cached worker')
    if args.command in ('stop', 'resume-seed0', 'status', 'report', 'status-breakdown', 'status_same_count'):
        try:
            check_requested_profile(args)
        except (OSError, ValueError) as error:
            p.exit(1, f'Cannot {args.command}: {error}\n')
    if args.command == 'resume-seed0':
        settings, _, _ = load(args.root)
        seed0_scope(settings)
        control.detach(args.root, ROLE, resume=True, stage_loader=stage, entrypoint=__file__, only_seed=0)
    elif args.command in ('configure', 'start', 'detach', 'resume'):
        if any(getattr(args, k) is None for k in ('dataset', 'model', 'prepared', 'cache_root')):
            p.error('Launch requires dataset/model/prepared/cache-root (loaded from the launcher env)')
        if args.extra_devices is not None:
            if not args.sampled_4096 or args.dataset != 'longbench-v2' or not (args.root/'plan.json').is_file():
                p.error('resume8 requires an existing sampled A800 experiment')
            expanded_groups(read(args.root/'settings.json'), args.extra_devices)
        adopt(args)
        if args.command != 'configure':
            control.detach(args.root, ROLE, resume=args.command == 'resume', stage_loader=stage, entrypoint=__file__,
                           tree_extra=args.extra_devices)
    elif args.command == 'worker':
        if args.phase not in read(args.root/'settings.json')['phase_order'] or args.attempt is None:
            p.error('worker requires a scheduled --phase and --attempt')
        control.worker(args.root, ROLE, args.phase, args.attempt, args.group, stage_loader=stage,
                       only_seed=args.only_seed, tree_assignment=args.tree_assignment)
    elif args.command == 'supervise':
        supervise(args.root, only_seed=args.only_seed, extra_devices=args.extra_devices)
    elif args.command == 'stop':
        from scripts.launcher_stop import stop
        stage(args.root, ROLE)
        stop(args.root, Path(__file__).name, args.root/ROLE)
    elif args.command in ('status-breakdown', 'status_same_count'):
        from scripts.experiment_task_breakdown import report as task_breakdown
        try:
            text, _, _ = task_breakdown(args.root, same_count=args.command == 'status_same_count')
        except (OSError, ValueError, KeyError) as error:
            p.exit(1, f'Cannot report {args.root}: {error}\n')
        supervisor = args.root/ROLE/'supervisor.json'
        if args.sampled_4096 and args.dataset == 'longbench-v2' and supervisor.is_file():
            saved = read(supervisor)
            state = saved['state']
            if state == 'running' and not control.alive(saved):
                state = 'not running'
            print(f"A800 supervisor {state} | requested {saved.get('requested_gpus', 4)} GPUs (TP2)")
            if state == 'failed':
                print(str(saved.get('error', 'See tree/supervisor.log')).split('\n', 1)[0])
        print(text, end='')
    else:
        report(args.root)


if __name__ == '__main__':
    main()
