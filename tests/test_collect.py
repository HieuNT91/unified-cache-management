import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('collect', ROOT / 'scripts' / 'collect.py')
collect = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT))
spec.loader.exec_module(collect)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CollectTests(unittest.TestCase):
    """Shards of one table may run on different machines with different TP: accuracy pools every prompt, TTFT is
    paired per machine."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rows = []
        for i in range(4):
            write(self.tmp / 'prep' / f'{i}.json', dict(token_ids=[i, i + 1]))
            rows.append(json.dumps(dict(id=f'p{i}', prepared=f'{i}.json', subtask='t', references=['x'])))
        self.manifest = self.tmp / 'prep' / 'manifest.jsonl'
        self.manifest.write_text('\n'.join(rows) + '\n')
        self.table = self.tmp / 'table'
        self.machines = {'GPU-a': 'm1', 'GPU-b': 'm2', 'GPU-c': 'm2'}

    def shard(self, name, shard, configs, gpus, tp, ttft, extra=None):
        identity = dict(dict(inputs=['h'], manifest='m', model='c', runtime={'x': 'y'}, window=10, chunk_size=512,
                             tp=tp, shards=2, configs=configs), **(extra or {}))
        write(self.table / name / f'group-{shard}' / 'plan.json', dict(identity_spec=identity, gpu_uuids=gpus,
              shard=shard, shards=2, configurations=[dict(name=c) for c in configs]))
        (self.table / name / f'group-{shard}' / 'complete.json').write_text('{}')
        for i in range(shard, 4, 2):
            for config in configs:
                write(self.table / name / config / f'{i:06d}' / 'result.json', dict(
                    config=config, prompt_id=f'p{i}', subtask='t', accuracy=float(config == 'full' or i < 2),
                    timings=dict(ttft_seconds=ttft[config]), thinking_tokens=0, answer_tokens=1,
                    control_tokens=0, output_tokens=1, output_cap_reached=False, unfinished_thinking=False))

    def test_machines_with_different_tp_pool_accuracy_and_pair_ttft_per_machine(self):
        self.shard('f0', 0, ['full'], ['GPU-a'], 1, dict(full=10.0))
        self.shard('c0', 0, ['treekv-10'], ['GPU-a'], 1, {'treekv-10': 2.0})
        self.shard('f1', 1, ['full'], ['GPU-b', 'GPU-c'], 2, dict(full=6.0))
        self.shard('c1', 1, ['treekv-10'], ['GPU-b', 'GPU-c'], 2, {'treekv-10': 3.0})
        expected, configs, records, done, count = collect.load(self.table, self.manifest, True, self.machines)
        self.assertEqual((configs, done, count), (['full', 'treekv-10'], 4, 4))
        reports, paired = collect.summarize(expected, configs, records, True)
        self.assertEqual(reports['treekv-10']['overall']['accuracy_percent'], 50.0)
        self.assertEqual(sorted(paired), ['m1', 'm2'])
        self.assertEqual(paired['m1']['treekv-10']['speedup_vs_full'], 5.0)
        self.assertEqual(paired['m2']['treekv-10']['speedup_vs_full'], 2.0)
        self.assertEqual(paired['m2']['full']['prompts'], 2)

    def test_other_identity_differences_and_unmapped_gpus_are_refused(self):
        self.shard('f0', 0, ['full'], ['GPU-a'], 1, dict(full=10.0))
        self.shard('f1', 1, ['full'], ['GPU-b'], 1, dict(full=10.0), extra=dict(window=20))
        with self.assertRaisesRegex(RuntimeError, 'different sweep identities'):
            collect.load(self.table, self.manifest, False, self.machines)
        with self.assertRaisesRegex(RuntimeError, 'one machine'):
            collect.machine_of(['GPU-a', 'GPU-b'], self.machines)
        with self.assertRaisesRegex(RuntimeError, 'one machine'):
            collect.machine_of(['GPU-z'], self.machines)
        self.assertEqual(collect.machine_of(['GPU-z'], None), 'all')

    def test_longbench_v1_rescoring_uses_the_official_metric_of_each_task(self):
        rows = [dict(id='trec-000', prepared='0.json', subtask='trec', references=['Location']),
                dict(id='hotpotqa-000', prepared='1.json', subtask='hotpotqa', references=['the Eiffel Tower', 'Eiffel'])]
        self.manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        write(self.tmp / 'prep' / 'classes.json', dict(trec=['Location', 'Other location', 'City'], hotpotqa=None))
        records = {'full': {'trec-000': dict(prediction='\nOther location\nLocation', accuracy=1.0),
                            'hotpotqa-000': dict(prediction='The Eiffel tower.', accuracy=0.0)}}
        collect.rescore_longbench_v1(records, [self.manifest])
        # trec: first line only, and 'Location' inside the matched 'Other location' does not count.
        self.assertEqual(records['full']['trec-000']['accuracy'], 0.0)
        self.assertEqual(records['full']['hotpotqa-000']['accuracy'], 1.0)

    def test_single_chunk_prompts_are_filled_from_full_but_ttft_stays_measured(self):
        # Full table over p0..p3 (self.manifest); the larger-chunk table measured p0, p1 and left p2, p3 out.
        self.shard('f0', 0, ['full'], ['GPU-a'], 1, dict(full=10.0))
        self.shard('f1', 1, ['full'], ['GPU-a'], 1, dict(full=10.0))
        big = self.tmp / 'big'
        rows = [dict(id=f'p{i}', prepared=f'../prep/{i}.json', subtask='t', references=['x']) for i in (0, 1)]
        write(big / 'prep' / 'manifest.jsonl', 0)
        (big / 'prep' / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        write(big / 'prep' / 'single_chunk.json', [dict(id='p2', reason='too short'), dict(id='p3', reason='x')])
        for i in (0, 1):
            write(big / 'prep' / '..' / 'prep' / f'{i}.json', dict(token_ids=[i, i + 1]))
        table = big / 'table'
        identity = dict(inputs=['h'], manifest='m2', model='c', runtime={'x': 'y'}, window=10, chunk_size=4096,
                        tp=1, shards=1, configs=['treekv-10'])
        write(table / 'c0' / 'group-0' / 'plan.json', dict(identity_spec=identity, gpu_uuids=['GPU-a'], shard=0,
              shards=1, configurations=[dict(name='treekv-10')]))
        (table / 'c0' / 'group-0' / 'complete.json').write_text('{}')
        for i in (0, 1):
            write(table / 'c0' / 'treekv-10' / f'{i:06d}' / 'result.json', dict(
                config='treekv-10', prompt_id=f'p{i}', subtask='t', accuracy=float(i == 0),
                timings=dict(ttft_seconds=2.0), thinking_tokens=0, answer_tokens=1, control_tokens=0,
                output_tokens=1, output_cap_reached=False, unfinished_thinking=False))
        argv = sys.argv
        sys.argv = ['collect', str(table), '--manifest', str(big / 'prep' / 'manifest.jsonl'), '--full-from',
                    str(self.table), '--full-manifest', str(self.manifest), '--fill-single-chunk', '--final']
        try:
            collect.main()
        finally:
            sys.argv = argv
        result = json.loads((table / 'tables.json').read_text())
        # Measured: p0 right, p1 wrong. Filled: plus full's p2 and p3, both right.
        self.assertEqual(result['reports']['treekv-10']['overall']['accuracy_percent'], 50.0)
        self.assertEqual(result['filled']['treekv-10']['overall']['accuracy_percent'], 75.0)
        self.assertEqual(result['filled']['treekv-10']['overall']['completed'], 4)
        self.assertEqual(result['reports']['full']['overall']['completed'], 2)
        self.assertEqual(result['paired']['all']['treekv-10']['prompts'], 2)
        self.assertEqual(result['paired']['all']['treekv-10']['speedup_vs_full'], 5.0)


if __name__ == '__main__':
    unittest.main()
