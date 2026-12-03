#!/usr/bin/env python3
"""Collect the shards of one table (model x benchmark x chunk size) into accuracy and TTFT tables.

    python scripts/collect.py TABLE_DIR --manifest MANIFEST [--final]

TABLE_DIR holds one directory per shard (each written by `run.sh sweep --shard k --shards N --output
TABLE_DIR/<shard>`, directory names are free). Shards must agree on the sweep identity (inputs, manifest, model,
runtime versions, configurations, window, chunk size, shard count) and each (configuration, prompt) must be measured
exactly once. Without --final the tables cover the prompts measured so far, and the paired columns cover only the
prompts every configuration has finished; --final requires every shard complete and every prompt measured.
Writes TABLE_DIR/tables.{md,json}.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner.common import atomic_json, manifest_entries  # noqa: E402
from runner.reporting import aggregate, evaluation_metadata  # noqa: E402


def load(table, manifest, final):
    rows = manifest_entries(manifest)
    expected = [dict(prompt_id=r['id'], subtask=evaluation_metadata({}, r)['subtask']) for r in rows]
    plans, shards = {}, set()
    for plan_path in sorted(table.glob('*/group-*/plan.json')):
        if '_quarantine' in str(plan_path.relative_to(table)):
            continue
        plan = json.loads(plan_path.read_text())
        plans.setdefault(plan['identity'], []).append(plan_path)
        if plan['shard'] in shards:
            raise RuntimeError(f'Shard {plan["shard"]} appears twice ({plan_path})')
        shards.add(plan['shard'])
        count, configs = plan['shards'], [c['name'] for c in plan['configurations']]
    if len(plans) != 1:
        raise RuntimeError(f'Shards disagree on the sweep identity: {list(plans.values())}')
    complete = [p for p in next(iter(plans.values())) if (p.parent / 'complete.json').exists()]
    if final and (shards != set(range(count)) or len(complete) != count):
        raise RuntimeError(f'{len(complete)}/{count} shards complete')
    records = {name: {} for name in configs}
    for path in sorted(table.glob('*/*/*/result.json')):
        rel = path.relative_to(table)
        if '_quarantine' in str(rel) or rel.parts[1] not in records:
            continue
        record = json.loads(path.read_text())
        if record['config'] != rel.parts[1] or record['prompt_id'] in records[rel.parts[1]]:
            raise RuntimeError(f'Duplicate or misplaced result: {path}')
        records[rel.parts[1]][record['prompt_id']] = record
    return expected, configs, records, len(complete), count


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
    args = parser.parse_args()
    expected, configs, records, done, count = load(args.table, args.manifest, args.final)
    reports, paired = summarize(expected, configs, records, args.final)
    text = markdown(args.table, reports, paired, configs, done, count, args.final)
    (args.table / 'tables.md').write_text(text)
    atomic_json(args.table / 'tables.json', dict(final=args.final, shards_complete=done, shards=count,
                                                  reports=reports, paired=paired))
    print(text)


if __name__ == '__main__':
    main()
