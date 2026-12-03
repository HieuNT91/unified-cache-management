#!/usr/bin/env python3
"""Collect the shards of one table (model x benchmark x chunk size) into accuracy and TTFT tables.

    python scripts/collect.py TABLE_DIR --manifest MANIFEST [--final]

TABLE_DIR holds one directory per shard (each written by `run.sh sweep --shard k --shards N --output
TABLE_DIR/<shard>`, directory names are free; directories under a name containing _quarantine are ignored). Shards
may split the configurations (e.g. full and the cached methods as separate shard sets) but must agree on everything
else (inputs, manifest, model, runtime code, window, chunk size, TP), and each (configuration, prompt) must be
measured exactly once. Without --final the tables cover the prompts measured so far, and the paired columns cover only the
prompts every configuration has finished; --final requires every shard complete and every prompt measured.
--full-from TABLE --full-manifest M takes `full` from a sibling table (another chunk size of the same prompts on
the same machine) after checking that every prompt's token IDs agree. Writes TABLE_DIR/tables.{md,json}.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.common import atomic_json, manifest_entries  # noqa: E402
from runner.reporting import aggregate, evaluation_metadata  # noqa: E402


def token_hashes(manifest):
    """Prompt ID -> hash of the prepared token IDs (the only input full prefill depends on)."""
    return {r['id']: hashlib.sha256(json.dumps(json.loads(r['prepared'].read_text())['token_ids']).encode()).hexdigest()
            for r in manifest_entries(manifest)}


def load(table, manifest, final):
    """Shards may split the configurations (full and the cached methods run as separate shards); they must agree on
    everything else (inputs, manifest, model, runtime code, window, chunk size, TP)."""
    rows = manifest_entries(manifest)
    expected = [dict(prompt_id=r['id'], subtask=evaluation_metadata({}, r)['subtask']) for r in rows]
    common, groups, complete = set(), {}, 0
    for plan_path in sorted(table.glob('*/group-*/plan.json')):
        if '_quarantine' in str(plan_path.relative_to(table)):
            continue
        plan = json.loads(plan_path.read_text())
        spec = {k: v for k, v in plan['identity_spec'].items() if k not in ('configs', 'shards')}
        common.add(json.dumps(spec, sort_keys=True))
        names = tuple(c['name'] for c in plan['configurations'])
        shards = groups.setdefault(names, dict(count=plan['shards'], seen=set(), complete=0))
        if plan['shards'] != shards['count'] or plan['shard'] in shards['seen']:
            raise RuntimeError(f'Shard {plan["shard"]} of {names} repeated or shard counts differ ({plan_path})')
        shards['seen'].add(plan['shard'])
        shards['complete'] += (plan_path.parent / 'complete.json').exists()
    if len(common) != 1:
        raise RuntimeError(f'{len(common)} different sweep identities (inputs/model/code/window/chunk/TP) in {table}')
    order = ['full'] + [f'{m}-{p}' for m in ('prophetkv', 'cacheblend', 'treekv') for p in range(1, 101)]
    configs = sorted({n for names in groups for n in names}, key=order.index)
    if len(configs) != sum(len(names) for names in groups):
        raise RuntimeError('A configuration appears in two shard groups')
    done = sum(g['complete'] for g in groups.values())
    count = sum(g['count'] for g in groups.values())
    if final and (done != count or any(g['seen'] != set(range(g['count'])) for g in groups.values())):
        raise RuntimeError(f'{done}/{count} shards complete')
    records = {name: {} for name in configs}
    for path in sorted(table.glob('*/*/*/result.json')):
        rel = path.relative_to(table)
        if '_quarantine' in str(rel) or rel.parts[1] not in records:
            continue
        record = json.loads(path.read_text())
        if record['config'] != rel.parts[1] or record['prompt_id'] in records[rel.parts[1]]:
            raise RuntimeError(f'Duplicate or misplaced result: {path}')
        records[rel.parts[1]][record['prompt_id']] = record
    return expected, configs, records, done, count


def summarize(expected, configs, records, final):
    status = 'completed' if final else 'running'
    reports = {name: aggregate(list(records[name].values()), expected, dict(method=name), status) for name in configs}
    common = set.intersection(*(set(records[name]) for name in configs))
    paired = {}
    for name in configs:
        rows = [records[name][p] for p in sorted(common)]
        paired[name] = dict(prompts=len(rows),
            accuracy_percent=100 * statistics.mean(r['accuracy'] for r in rows) if rows else None,
            mean_ttft_seconds=statistics.mean(r['timings']['ttft_seconds'] for r in rows) if rows else None)
    if 'full' in paired and paired['full']['prompts']:
        for name in configs:
            paired[name]['speedup_vs_full'] = paired['full']['mean_ttft_seconds'] / paired[name]['mean_ttft_seconds']
    return reports, paired


def markdown(table, reports, paired, configs, done, count, final):
    subtasks = sorted(next(iter(reports.values()))['subtasks'])
    fmt = lambda v: '—' if v is None else f'{v:.1f}'
    lines = [f'# {table.name}', '', f"Status: {'final' if final else 'live'} | shards complete {done}/{count}", '',
             '## Accuracy (%) per subtask, all measured prompts', '',
             '| Config | done | ' + ' | '.join(subtasks) + ' | Overall | Mean TTFT (s) |',
             '|---|---:|' + '---:|' * (len(subtasks) + 2)]
    for name in configs:
        r = reports[name]
        lines.append(f"| {name} | {r['overall']['completed']}/{r['overall']['expected']} | "
                     + ' | '.join(fmt(r['subtasks'][t]['accuracy_percent']) for t in subtasks)
                     + f" | {fmt(r['overall']['accuracy_percent'])} | "
                     + ('—' if r['overall']['mean_ttft_seconds'] is None else f"{r['overall']['mean_ttft_seconds']:.2f}")
                     + ' |')
    n = next(iter(paired.values()))['prompts']
    lines += ['', f'## Paired over the {n} prompts every configuration has measured', '',
              '| Config | Accuracy (%) | Mean TTFT (s) | Speedup vs full |', '|---|---:|---:|---:|']
    for name in configs:
        p = paired[name]
        lines.append(f"| {name} | {fmt(p['accuracy_percent'])} | "
                     + ('—' if p['mean_ttft_seconds'] is None else f"{p['mean_ttft_seconds']:.2f}") + ' | '
                     + ('—' if p.get('speedup_vs_full') is None else f"{p['speedup_vs_full']:.2f}×") + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('table', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--full-from', type=Path, help='take full from this table (same machine, same token IDs)')
    parser.add_argument('--full-manifest', type=Path, help='manifest of the --full-from table')
    args = parser.parse_args()
    expected, configs, records, done, count = load(args.table, args.manifest, args.final)
    if args.full_from:
        # Full prefill does not depend on the chunk size: reuse the sibling table's full after checking that
        # every prompt has the same token IDs in both preparations.
        if 'full' in configs or not args.full_manifest:
            raise ValueError('--full-from needs --full-manifest and a table without its own full')
        mine, theirs = token_hashes(args.manifest), token_hashes(args.full_manifest)
        if mine != theirs:
            raise RuntimeError('--full-from table was prepared from different prompts')
        _, other, full, d, c = load(args.full_from, args.full_manifest, args.final)
        if 'full' not in other:
            raise RuntimeError('--full-from table has no full results')
        configs, records = ['full'] + configs, dict(full=full['full'], **records)
        done, count = done + d, count + c
    reports, paired = summarize(expected, configs, records, args.final)
    text = markdown(args.table, reports, paired, configs, done, count, args.final)
    (args.table / 'tables.md').write_text(text)
    atomic_json(args.table / 'tables.json', dict(final=args.final, shards_complete=done, shards=count,
                                                  reports=reports, paired=paired))
    print(text)


if __name__ == '__main__':
    main()
