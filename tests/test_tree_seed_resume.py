"""Resume seed 0 without changing a multi-seed run or replaying accepted answers."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from runner.setups import file_hash
from scripts import longbench_a800_control as control
from scripts import tree_prophetkv_data as tree
from test_tree_collection import GPUS, fixture


class SeedResumeTests(unittest.TestCase):
    def test_only_missing_seed_zero_answers_are_submitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp), 'longbench-v2')
            args.greedy_2048 = True
            args.answers_per_question = 4
            with patch('scripts.router_control.code_hashes', return_value={}):
                tree.adopt(args)
            protocol, rows = tree.stage(args.root, 'tree')
            row = rows[0]
            def accepted(root, case, source, saved, *, seed):
                self.assertEqual(seed, 0)
                self.assertEqual(saved['answer_seeds'], [0, 1, 2, 3])
                return None if case == 'tree-prophetkv-20' else {'complete': True}

            engine = Mock()
            engine.answer.return_value = ({}, [])
            engine.end.return_value = {}
            with patch.object(control, 'accepted', side_effect=accepted), \
                    patch('runner.corpus_runtime.Engine', return_value=engine) as ctor, \
                    patch('runner.setups.check_environment', return_value=GPUS[:2]), \
                    patch.object(control, 'publish') as publish:
                for phase in ('baseline', 'cached'):
                    control.worker(args.root, 'tree', phase, 'fixture', 0,
                                   stage_loader=lambda *_: (protocol, [row]), only_seed=0)
            ctor.assert_called_once()
            self.assertEqual(ctor.call_args.args[3], 'cached')
            engine.answer.assert_called_once_with(protocol['actions'][-1], 'tree-prophetkv-20', seed=0)
            self.assertEqual(publish.call_args.kwargs, {'seed': 0})

    def test_seed_completion_is_separate_from_four_seed_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp), 'longbench-v2')
            args.greedy_2048 = True
            args.answers_per_question = 4
            with patch('scripts.router_control.code_hashes', return_value={}):
                tree.adopt(args)
            paths = [args.root/name for name in ('settings.json', 'plan.json', 'rows.json', 'tree/protocol.json')]
            original = [file_hash(path) for path in paths]
            with patch.object(tree.signal, 'signal'), patch.object(control, 'execute_phase') as phase:
                tree.supervise(args.root, only_seed=0)
            self.assertEqual([(call.args[2], call.kwargs['only_seed']) for call in phase.call_args_list],
                             [('baseline', 0), ('cached', 0)])
            receipt = json.loads((args.root/'tree/complete-seed-0.json').read_text())
            self.assertEqual(receipt['answers'], 503*3)  # fixture uses no-cache and two repair rates
            self.assertFalse((args.root/'tree/complete.json').exists())
            self.assertEqual(original, [file_hash(path) for path in paths])
