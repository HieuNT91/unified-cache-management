import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runner.output_budget import GREEDY_PROTOCOL, GREEDY_4096_PROTOCOL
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
                for option, start_args in [((), args), (flags, longer)]:
                    for command, action in [(('status',), 'status-breakdown'),
                                            (('status_same_count',), 'status_same_count'),
                                            (('status','same','count'), 'status_same_count'),
                                            (('stop',), 'stop')]:
                        report_args = call(*command, flags=option)
                        self.assertEqual(Path(report_args[0]).name, 'tree_prophetkv_data.py')
                        self.assertEqual(report_args[1], action)
                        for key in ('--root', '--dataset'):
                            self.assertEqual(report_args[report_args.index(key)+1],
                                             start_args[start_args.index(key)+1])
                        self.assertIn('--greedy-4096' if option else '--greedy-2048', report_args)
                    if server == 'a800':
                        self.assertEqual(call('resume-seed0', flags=option)[2:], call('stop', flags=option)[2:])

    def test_4096_resume_finds_its_frozen_prepared_path(self):
        script = Path(collection.__file__).parent/'launcher/tree_prophetkv_greedy.sh'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_python = root/'python'
            fake_python.write_text(f'#!/bin/sh\nif [ "$1" = "-c" ]; then exec {shlex.quote(sys.executable)} "$@"; fi\nprintf "%s\\n" "$@"\n')
            fake_python.chmod(0o755)
            original = root/'original'
            original.mkdir()
            (original/'settings.json').write_text(json.dumps({'prepared': str(root/'prepared inputs')}))
            for server in ('a800', 'l20'):
                with self.subTest(server=server):
                    result = root/server
                    env = dict(PATH=os.environ['PATH'], PYTHON_BIN=str(fake_python),
                               EXPERIMENT_DIR=str(result), PREPARED_FROM=str(original))
                    def prepared(command, **overrides):
                        args = subprocess.check_output(
                            ['bash', str(script), '--thinking-4096', server, command],
                            env=dict(env, **overrides), text=True).splitlines()
                        self.assertNotIn('--baseline-source', args)
                        return args[args.index('--prepared')+1]

                    self.assertEqual(prepared('configure'), str(root/'prepared inputs'))
                    result.mkdir()
                    (result/'settings.json').write_text(json.dumps({'prepared': str(root/'frozen inputs')}))
                    self.assertEqual(prepared('resume', PREPARED_FROM=str(root/'unavailable')),
                                     str(root/'frozen inputs'))
                    self.assertEqual(prepared('resume', PREPARED_DIR=str(root/'explicit')), str(root/'explicit'))

    def test_stop_and_status_match_the_requested_run_before_access(self):
        commands = ('stop', 'status-breakdown', 'status_same_count', 'status', 'report')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'settings.json').write_text(json.dumps(
                {'dataset': 'longbench-v2', 'generation_protocol': GREEDY_PROTOCOL}))
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), \
                    patch.object(collection, 'stage') as stage, patch('scripts.launcher_stop.stop') as stop, \
                    patch('scripts.experiment_task_breakdown.report', return_value=('', {}, {})) as breakdown, \
                    patch.object(collection, 'report') as report_status, patch('sys.stderr'), patch('sys.stdout'):
                for command in (*commands, 'resume-seed0'):
                    for flags in [('--dataset', 'longbench-v2', '--greedy-4096'),
                                  ('--dataset', 'ruler', '--greedy-2048')]:
                        with self.subTest(command=command, flags=flags), \
                                patch.object(sys, 'argv', ['tree', command, '--root', str(root), *flags]), \
                                self.assertRaises(SystemExit):
                            collection.main()
                for target in (stage, stop, breakdown, report_status):
                    target.assert_not_called()
                for command in commands:
                    with patch.object(sys, 'argv', ['tree', command, '--root', str(root),
                                                    '--dataset', 'longbench-v2', '--greedy-2048']):
                        collection.main()
                stage.assert_called_once_with(root, collection.ROLE)
                stop.assert_called_once_with(root, Path(collection.__file__).name, root/collection.ROLE)
                self.assertEqual([call.kwargs['same_count'] for call in breakdown.call_args_list], [False, True])
                self.assertEqual(report_status.call_count, 2)

    def test_4096_cannot_resume_seed0_using_an_old_env_file(self):
        script = Path(collection.__file__).parent/'launcher/tree_prophetkv_greedy.sh'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root/'stale.env'
            env_file.write_text(f'EXPERIMENT_DIR={root}\nPYTHON_BIN={sys.executable}\n')
            (root/'settings.json').write_text(json.dumps(
                {'dataset': 'longbench-v2', 'generation_protocol': GREEDY_PROTOCOL}))
            for command in [('stop',), ('status',), ('status','same','count'), ('resume-seed0',)]:
                result = subprocess.run(['bash', str(script), '--thinking-4096', 'a800', *command],
                                        env=dict(PATH=os.environ['PATH'], UCM_ENV_FILE=str(env_file),
                                                 OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'),
                                        text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f'requested {GREEDY_4096_PROTOCOL!r}', result.stderr)
                self.assertEqual(result.stdout, '')
