#!/usr/bin/env python3
"""Collect the shards of one table (model x benchmark x chunk size) into accuracy and TTFT tables.

    python scripts/collect.py TABLE_DIR --manifest MANIFEST [--machines MACHINES.json] [--final]

TABLE_DIR holds one directory per shard (each written by `run.sh sweep --shard k --shards N --output
TABLE_DIR/<shard>`, directory names are free; directories under a name containing _quarantine are ignored). Shards
may split the configurations (e.g. full and the cached methods as separate shard sets) and may run on different
machines with different tensor parallelism, but must agree on everything else (inputs, manifest, model, runtime code,
window, chunk size), and each (configuration, prompt) must be measured exactly once. Accuracy pools every prompt.
TTFT is only comparable on one machine: --machines maps GPU UUIDs to machine names (a shard's machine is the one its
GPUs belong to), and the paired TTFT/speedup table is computed per machine over the prompts every configuration has
measured there. Without --final the tables cover the prompts measured so far; --final requires every shard complete
and every prompt measured. --full-from TABLE --full-manifest M takes `full` from a sibling table (another chunk size
of the same prompts) after checking that every prompt's token IDs agree. --longbench-v1 replaces each result's
accuracy (the runner's placeholder) by the official LongBench v1 score of its prediction (scripts/longbench_v1_metrics,
classes from classes.json next to the manifest). Writes TABLE_DIR/tables.{md,json}.
--fill-single-chunk (with --full-from, the full table being prepared at a smaller chunk size) also scores the
prompts this preparation left out as single-chunk (single_chunk.json next to the manifest) from full, since a cached
method reuses nothing on them, and reports accuracy both filled and over measured prompts only; TTFT and the paired
tables always cover measured prompts only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner.common import atomic_json, manifest_entries  # noqa: E402
from runner.reporting import aggregate, evaluation_metadata  # noqa: E402


def token_hashes(manifest):
    """Prompt ID -> hash of the prepared token IDs (the only input full prefill depends on)."""
    return {r['id']: hashlib.sha256(json.dumps(json.loads(r['prepared'].read_text())['token_ids']).encode()).hexdigest()
            for r in manifest_entries(manifest)}


def machine_of(uuids, machines):
    """The machine a shard ran on: every one of its GPUs must map to the same machine (one group without a map)."""
    if machines is None:
        return 'all'
    names = {machines.get(u) for u in uuids}
    if len(names) != 1 or None in names:
        raise RuntimeError(f'GPUs {uuids} do not map to one machine')
    return names.pop()


def load(table, manifest, final, machines=None):
    """Shards may split the configurations (full and the cached methods run as separate shards) and the machines
    (with different TP); they must agree on everything else (inputs, manifest, model, runtime code, window, chunk
    size). Every result is returned with the machine its shard ran on."""
    rows = manifest_entries(manifest)
    expected = [dict(prompt_id=r['id'], subtask=evaluation_metadata({}, r)['subtask']) for r in rows]
    common, groups, where = set(), {}, {}
    for plan_path in sorted(table.glob('*/group-*/plan.json')):
        if '_quarantine' in str(plan_path.relative_to(table)):
            continue
        plan = json.loads(plan_path.read_text())
        spec = {k: v for k, v in plan['identity_spec'].items() if k not in ('configs', 'shards', 'tp')}
        common.add(json.dumps(spec, sort_keys=True))
        where[plan_path.parent.parent.name] = machine_of(plan['gpu_uuids'], machines)
        names = tuple(c['name'] for c in plan['configurations'])
        shards = groups.setdefault(names, dict(count=plan['shards'], seen=set(), complete=0))
        if plan['shards'] != shards['count'] or plan['shard'] in shards['seen']:
            raise RuntimeError(f'Shard {plan["shard"]} of {names} repeated or shard counts differ ({plan_path})')
        shards['seen'].add(plan['shard'])
        shards['complete'] += (plan_path.parent / 'complete.json').exists()
    if len(common) != 1:
        raise RuntimeError(f'{len(common)} different sweep identities (inputs/model/code/window/chunk) in {table}')
    order = ['full'] + [f'{m}-{p}' for m in ('prophetkv', 'cacheblend', 'treekv', 'epic', 'infoflow', 'treekv_noqm',
                                           'treekv_nomask', 'prophetkv_mask', 'treekv_qread',
                                           'treekv_nos4', 'treekv_topk', 'treekv_sqm2', 'treekv_sqm4',
                                           'treekv_sqm8', 'treekv_link',
                                           'treekv_qmlast', 'treekv_qmstat', 'treekv_rows', 'treekv_qc', 'treekv_qcl') for p in range(1, 101)]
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
        records[rel.parts[1]][record['prompt_id']] = dict(record, machine=where[rel.parts[0]])
    return expected, configs, records, done, count


def rescore_longbench_v1(records, manifests):
    """Score every prediction with the official LongBench v1 metric of its task (0-1, max over the references)."""
    import longbench_v1_metrics
    classes = json.loads((manifests[0].parent / 'classes.json').read_text())
    rows = {r['id']: r for manifest in manifests for r in manifest_entries(manifest)}
    for results in records.values():
        for prompt_id, record in results.items():
            task = rows[prompt_id]['subtask']
            record['accuracy'] = longbench_v1_metrics.score(task, record['prediction'], rows[prompt_id]['references'],
                                                            classes[task])


def summarize(expected, configs, records, final):
    """Accuracy over every measured prompt; paired TTFT per machine over the prompts every configuration has
    measured on that machine (a prompt whose configurations ran on different machines is not paired)."""
    status = 'completed' if final else 'running'
    clean = {name: [{k: v for k, v in r.items() if k != 'machine'} for r in records[name].values()] for name in configs}
    reports = {name: aggregate(clean[name], expected, dict(method=name), status) for name in configs}
    paired = {}
    for machine in sorted({r['machine'] for name in configs for r in records[name].values()}):
        common = set.intersection(*({p for p, r in records[name].items() if r['machine'] == machine}
                                    for name in configs))
        table = {}
        for name in configs:
            rows = [records[name][p] for p in sorted(common)]
            table[name] = dict(prompts=len(rows),
                accuracy_percent=100 * statistics.mean(r['accuracy'] for r in rows) if rows else None,
                mean_ttft_seconds=statistics.mean(r['timings']['ttft_seconds'] for r in rows) if rows else None)
        if 'full' in table and table['full']['prompts']:
            for name in configs:
                table[name]['speedup_vs_full'] = table['full']['mean_ttft_seconds'] / table[name]['mean_ttft_seconds']
        paired[machine] = table
    return reports, paired


def macro(report):
    """LongBench's average: the unweighted mean of the task scores (tasks without results are left out)."""
    values = [t['accuracy_percent'] for t in report['subtasks'].values() if t['accuracy_percent'] is not None]
    return statistics.mean(values) if values else None


def markdown(table, reports, paired, configs, done, count, final, task_mean=False):
    subtasks = sorted(next(iter(reports.values()))['subtasks'])
    fmt = lambda v: '—' if v is None else f'{v:.1f}'
    lines = [f'# {table.name}', '', f"Status: {'final' if final else 'live'} | shards complete {done}/{count}", '',
             '## Accuracy (%) per subtask, all measured prompts', '',
             '| Config | done | ' + ' | '.join(subtasks) + ' | Overall |' + (' Task mean |' if task_mean else '')
             + ' Mean TTFT (s) |', '|---|---:|' + '---:|' * (len(subtasks) + 2 + task_mean)]
    for name in configs:
        r = reports[name]
        lines.append(f"| {name} | {r['overall']['completed']}/{r['overall']['expected']} | "
                     + ' | '.join(fmt(r['subtasks'][t]['accuracy_percent']) for t in subtasks)
                     + f" | {fmt(r['overall']['accuracy_percent'])} | "
                     + (f'{fmt(macro(r))} | ' if task_mean else '')
                     + ('—' if r['overall']['mean_ttft_seconds'] is None else f"{r['overall']['mean_ttft_seconds']:.2f}")
                     + ' |')
    for machine, table in paired.items():
        n = next(iter(table.values()))['prompts']
        lines += ['', f'## Machine {machine}: paired over the {n} prompts every configuration has measured there', '',
                  '| Config | Accuracy (%) | Mean TTFT (s) | Speedup vs full |', '|---|---:|---:|---:|']
        for name in configs:
            p = table[name]
            lines.append(f"| {name} | {fmt(p['accuracy_percent'])} | "
                         + ('—' if p['mean_ttft_seconds'] is None else f"{p['mean_ttft_seconds']:.2f}") + ' | '
                         + ('—' if p.get('speedup_vs_full') is None else f"{p['speedup_vs_full']:.2f}×") + ' |')
    return '\n'.join(lines) + '\n'


def filled_markdown(filled, measured, configs, count, task_mean):
    fmt = lambda v: '—' if v is None else f'{v:.1f}'
    lines = ['', f'## Accuracy (%) with the {count} single-chunk prompts scored from full', '',
             '| Config | done | Overall (filled) | Overall (measured only) |'
             + (' Task mean (filled) | Task mean (measured only) |' if task_mean else ''),
             '|---|---:|---:|---:|' + ('---:|---:|' if task_mean else '')]
    for name in configs:
        f, m = filled[name], measured[name]
        lines.append(f"| {name} | {f['overall']['completed']}/{f['overall']['expected']} | "
                     f"{fmt(f['overall']['accuracy_percent'])} | {fmt(m['overall']['accuracy_percent'])} |"
                     + (f' {fmt(macro(f))} | {fmt(macro(m))} |' if task_mean else ''))
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('table', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--full-from', type=Path, help='take full from this table (same machine, same token IDs)')
    parser.add_argument('--full-manifest', type=Path, help='manifest of the --full-from table')
    parser.add_argument('--fill-single-chunk', action='store_true',
                        help="with --full-from: score this preparation's single-chunk prompts from full")
    parser.add_argument('--machines', type=Path, help='JSON object mapping GPU UUIDs to machine names')
    parser.add_argument('--longbench-v1', action='store_true', help='score with the official LongBench v1 metrics')
    args = parser.parse_args()
    machines = json.loads(args.machines.read_text()) if args.machines else None
    expected, configs, records, done, count = load(args.table, args.manifest, args.final, machines)
    manifests, filled = [args.manifest], set()
    if args.fill_single_chunk and not args.full_from:
        raise ValueError('--fill-single-chunk needs --full-from')
    if args.full_from:
        # Full prefill does not depend on the chunk size: reuse the sibling table's full after checking that
        # every prompt has the same token IDs in both preparations.
        if 'full' in configs or not args.full_manifest:
            raise ValueError('--full-from needs --full-manifest and a table without its own full')
        mine, theirs = token_hashes(args.manifest), token_hashes(args.full_manifest)
        if args.fill_single_chunk:
            single = {r['id'] for r in json.loads((args.manifest.parent / 'single_chunk.json').read_text())}
            filled = single & set(theirs)
            if set(mine) & filled or set(mine) | filled != set(theirs):
                raise RuntimeError('--full-from prompts are not this table\'s prompts plus its single-chunk prompts')
        elif set(mine) != set(theirs):
            raise RuntimeError('--full-from table was prepared from different prompts')
        if any(mine[p] != theirs[p] for p in mine):
            raise RuntimeError('--full-from table was prepared from different token IDs')
        full_expected, other, full, d, c = load(args.full_from, args.full_manifest, args.final, machines)
        if 'full' not in other:
            raise RuntimeError('--full-from table has no full results')
        manifests.append(args.full_manifest)
        configs, records = ['full'] + configs, dict(full=full['full'], **records)
        done, count = done + d, count + c
    if args.longbench_v1:
        rescore_longbench_v1(records, manifests)
    measured = dict(records, full={p: r for p, r in records['full'].items() if p not in filled}) if filled else records
    reports, paired = summarize(expected, configs, measured, args.final)
    text = markdown(args.table, reports, paired, configs, done, count, args.final, args.longbench_v1)
    result = dict(final=args.final, shards_complete=done, shards=count, reports=reports, paired=paired)
    if filled:
        # A single-chunk prompt reuses nothing (chunk 0 is the exact prefix), so every cached method equals full
        # prefill on it: its accuracy is full's. TTFT stays over measured prompts only.
        complete = {name: dict(records[name], **{p: dict(records['full'][p], config=name) for p in filled
                                                  if p in records['full']}) for name in configs}
        result['filled'], _ = summarize(full_expected, configs, complete, args.final)
        text += filled_markdown(result['filled'], reports, configs, len(filled), args.longbench_v1)
    (args.table / 'tables.md').write_text(text)
    atomic_json(args.table / 'tables.json', result)
    print(text)


if __name__ == '__main__':
    main()
