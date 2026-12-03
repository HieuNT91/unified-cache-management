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
        collect.rescore_longbench_v1(records, self.manifest)
        # trec: first line only, and 'Location' inside the matched 'Other location' does not count.
        self.assertEqual(records['full']['trec-000']['accuracy'], 0.0)
        self.assertEqual(records['full']['hotpotqa-000']['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
