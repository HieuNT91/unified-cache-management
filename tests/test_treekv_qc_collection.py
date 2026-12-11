import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from runner.tree_collection import configure_engine, inventory
from runner.tree_profiles import config
from runner.tree_prophetkv import METHOD, PROTOCOL, QC_METHOD, QC_PROTOCOL
from scripts import tree_prophetkv_data as collection
from scripts.experiment_task_breakdown import report
from test_tree_collection import fixture


class TreeQCCollectionTests(unittest.TestCase):
    def test_qc_adoption_identity_engine_and_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp), 'longbench-v2')
            args.greedy_2048 = True
            args.percentages = [5, 10, 20, 40, 60, 70]
            with patch('scripts.router_control.code_hashes', return_value={}):
                collection.adopt(args)
            args.baseline_source = args.root
            args.root = Path(tmp)/'qc'
            args.cache_root = Path(tmp)/'qc-cache'
            args.tree_method = QC_METHOD
            args.answers_per_question = 1
            args.answer_seeds = [0]
            with patch('scripts.router_control.code_hashes', return_value={}):
                collection.adopt(args)
            protocol, rows = collection.stage(args.root, 'tree')
            self.assertEqual(protocol['tree_protocol'], QC_PROTOCOL)
            self.assertEqual(protocol['answer_seeds'], [0])
            self.assertEqual(protocol['baseline_source'], str(args.baseline_source))
            self.assertEqual(protocol['phase_order'], ['cached'])
            cases = [f'treekv_qc-{ratio}' for ratio in args.percentages]
            self.assertEqual(list(inventory(protocol)), cases)
            self.assertEqual(collection.load(args.root)[1]['answers'], len(rows)*len(cases))
            cfg = config(args.model, 'longbench-v2', True, args.cache_root, hardware='server', tp=2)
            configure_engine(cfg, args.cache_root, protocol)
            extra = cfg['kv_transfer_config']['kv_connector_extra_config']
            self.assertEqual(extra['tree_f3']['protocol'], PROTOCOL)
            for sparse in extra['ucm_sparse_config'].values():
                self.assertEqual(sparse['method'], QC_METHOD)
            for matched in (False, True):
                self.assertEqual(list(report(args.root, matched)[1]['overall']), ['nocache', *cases])
            args.baseline_source = None
            with self.assertRaisesRegex(ValueError, 'parameters differ'):
                collection.adopt(args)
            args.tree_method = METHOD
            with self.assertRaisesRegex(ValueError, 'parameters differ'):
                collection.adopt(args)

    def test_server_entry_points(self):
        script = Path(__file__).resolve().parents[1]/'scripts/launcher/treekv_qc_greedy.sh'
        for server in ('a800', 'l20'):
            def call(*command):
                return subprocess.check_output(
                    ['bash', str(script), server, *command],
                    env=dict(PATH=os.environ['PATH'], PYTHON_BIN='/bin/echo',
                             PREPARED_DIR='/test-prepared'), text=True).split()
            with self.subTest(server=server):
                args = call('start')
                self.assertEqual(args[1], 'start')
                self.assertEqual(args[args.index('--tree-method')+1], QC_METHOD)
                self.assertIn('--greedy-2048', args)
                self.assertEqual(args[args.index('--answers-per-question')+1], '1')
                self.assertEqual(args[args.index('--prepared')+1], '/test-prepared')
                self.assertIn('tree-prophetkv-chunk4096-greedy2048',
                              args[args.index('--baseline-source')+1])
                self.assertEqual(args[args.index('--kv-chunk-size')+1], '4096')
                start = args.index('--percentages')+1
                self.assertEqual(args[start:start+6], ['5','10','20','40','60','70'])
                result_dir = args[args.index('--root')+1]
                self.assertIn('treekv-qc-', result_dir)
                self.assertIn('treekv-qc-', args[args.index('--cache-root')+1])
                for command, filename in [(('status',), 'experiment_task_breakdown.py'),
                                          (('status_same_count',), 'experiment_same_count.py'),
                                          (('status','same','count'), 'experiment_same_count.py')]:
                    target, path = call(*command)
                    self.assertEqual(Path(target).name, filename)
                    self.assertEqual(path, result_dir)
