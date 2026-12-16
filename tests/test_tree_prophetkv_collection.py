import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from runner.tree_collection import configure_engine, inventory
from runner.tree_profiles import config
from runner.tree_prophetkv import METHOD, PROTOCOL
from scripts import tree_prophetkv_data as collection
from scripts.experiment_task_breakdown import report
from test_tree_collection import fixture


class TreeGreedyCollectionTests(unittest.TestCase):
    def test_seed_zero_adoption_identity_engine_and_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp), 'longbench-v2')
            args.greedy_2048 = True
            args.percentages = [5, 10, 20, 40, 60, 70]
            with patch('scripts.router_control.code_hashes', return_value={}):
                collection.adopt(args)
            args.baseline_source = args.root
            args.root = Path(tmp)/'tree-seed0'
            args.cache_root = Path(tmp)/'tree-seed0-cache'
            args.tree_method = METHOD
            args.answers_per_question = 1
            args.answer_seeds = [0]
            with patch('scripts.router_control.code_hashes', return_value={}):
                collection.adopt(args)
            protocol, rows = collection.stage(args.root, 'tree')
            self.assertEqual(protocol['tree_protocol'], PROTOCOL)
            self.assertEqual(protocol['answer_seeds'], [0])
            self.assertEqual(protocol['baseline_source'], str(args.baseline_source))
            self.assertEqual(protocol['phase_order'], ['cached'])
            cases = [f'tree-prophetkv-{ratio}' for ratio in args.percentages]
            self.assertEqual(list(inventory(protocol)), cases)
            self.assertEqual(collection.load(args.root)[1]['answers'], len(rows)*len(cases))
            cfg = config(args.model, 'longbench-v2', True, args.cache_root, hardware='server', tp=2)
            configure_engine(cfg, args.cache_root, protocol)
            extra = cfg['kv_transfer_config']['kv_connector_extra_config']
            self.assertEqual(extra['tree_f3']['protocol'], PROTOCOL)
            for sparse in extra['ucm_sparse_config'].values():
                self.assertEqual(sparse['method'], METHOD)
            for matched in (False, True):
                self.assertEqual(list(report(args.root, matched)[1]['overall']), ['nocache', *cases])
            args.baseline_source = None
            with self.assertRaisesRegex(ValueError, 'parameters differ'):
                collection.adopt(args)
            args.tree_method = 'treekv_qc'
            with self.assertRaisesRegex(ValueError, 'Expected tree-prophetkv'):
                collection.adopt(args)
            with self.assertRaisesRegex(ValueError, 'Expected a Tree-ProphetKV run'):
                inventory(dict(protocol, tree_method='treekv_qc'))

    def test_4096_runs_fresh_baseline_then_all_tree_rates(self):
        from runner.output_budget import GREEDY_4096_PROTOCOL
        from runner.thinking_budget import BudgetState, KEY
        for dataset in ('ruler', 'longbench-v2'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                args = fixture(Path(tmp), dataset)
                args.tree_method = METHOD
                args.greedy_4096 = True
                args.answers_per_question = 1
                args.percentages = [5, 10, 20, 40, 60, 70]
                with patch('scripts.router_control.code_hashes', return_value={}):
                    collection.adopt(args)
                protocol, rows = collection.stage(args.root, 'tree')
                cases = ['nocache', *[f'tree-prophetkv-{p}' for p in args.percentages]]
                self.assertEqual(list(inventory(protocol)), cases)
                self.assertEqual(protocol['phase_order'], ['baseline', 'cached'])
                self.assertEqual(protocol['answer_seeds'], [0])
                self.assertNotIn('baseline_source', protocol)
                plan = collection.load(args.root)[1]
                self.assertEqual((plan['baseline_answers'], plan['answers']), (len(rows), 7*len(rows)))
                from runner.setups import atomic_json
                from test_baseline_breakdown import commit
                stage = args.root/'tree'
                atomic_json(stage/'sessions/init/initialization.json', dict(validated=True, engine_config={}))
                for case in cases:
                    commit((stage, protocol, rows), case)
                for matched in (True, False):
                    overall = report(args.root, matched)[1]['overall']
                    self.assertEqual(list(overall), cases)
                    self.assertTrue(all(summary['completed'] == 1 for summary in overall.values()))
                policy = rows[0][KEY]
                self.assertEqual(policy['protocol'], GREEDY_4096_PROTOCOL)
                self.assertEqual((policy['thinking_cap'], policy['output_reserve'], policy['sampling']['temperature']),
                                 (4096, 5120, 0.0))
                prepared = json.loads((args.prepared/rows[0]['prepared']).read_text())
                self.assertEqual(prepared[KEY]['thinking_cap'], 15000)
                state = BudgetState(policy)
                output = [65]*4095
                self.assertIsNone(state.consume(output).forced_next())
                output.append(65)
                self.assertEqual(state.consume(output).forced_next(), policy['close_id'])
                output.extend([policy['close_id'], *policy['transition_ids'], *policy['prefix_ids']])
                output.extend([65]*(5120-len(output)))
                self.assertEqual(state.consume(output).phase, 'done')
                args.greedy_4096 = False
                args.greedy_2048 = True
                with self.assertRaisesRegex(ValueError, 'parameters differ'):
                    collection.adopt(args)

    def test_server_entry_points(self):
        script = Path(__file__).resolve().parents[1]/'scripts/launcher/tree_prophetkv_greedy.sh'
        for server in ('a800', 'l20'):
            def call(*command, flags=()):
                return subprocess.check_output(
                    ['bash', str(script), *flags, server, *command],
                    env=dict(PATH=os.environ['PATH'], PYTHON_BIN='/bin/echo',
                             PREPARED_DIR='/test-prepared'), text=True).split()
            with self.subTest(server=server):
                flags = ('--thinking-4096',)
                longer = call('start', flags=flags)
                self.assertEqual(longer[longer.index('--tree-method')+1], METHOD)
                self.assertIn('--greedy-4096', longer)
                self.assertNotIn('--baseline-source', longer)
                for key in ('--root', '--cache-root'):
                    self.assertIn('greedy4096-total5120', longer[longer.index(key)+1])
                for command in [('status',), ('status','same','count')]:
                    self.assertEqual(call(*command, flags=flags)[1], longer[longer.index('--root')+1])
                args = call('start')
                self.assertEqual(args[1], 'start')
                self.assertEqual(args[args.index('--tree-method')+1], METHOD)
                self.assertIn('--greedy-2048', args)
                self.assertEqual(args[args.index('--answers-per-question')+1], '1')
                self.assertEqual(args[args.index('--prepared')+1], '/test-prepared')
                self.assertIn('tree-prophetkv-chunk4096-greedy2048',
                              args[args.index('--baseline-source')+1])
                self.assertEqual(args[args.index('--kv-chunk-size')+1], '4096')
                start = args.index('--percentages')+1
                self.assertEqual(args[start:start+6], ['5','10','20','40','60','70'])
                result_dir = args[args.index('--root')+1]
                self.assertIn('tree-prophetkv-', result_dir)
                self.assertNotEqual(result_dir, args[args.index('--baseline-source')+1])
                self.assertIn('tree-prophetkv-', args[args.index('--cache-root')+1])
                for command, filename in [(('status',), 'experiment_task_breakdown.py'),
                                          (('status_same_count',), 'experiment_same_count.py'),
                                          (('status','same','count'), 'experiment_same_count.py')]:
                    target, path = call(*command)
                    self.assertEqual(Path(target).name, filename)
                    self.assertEqual(path, result_dir)
