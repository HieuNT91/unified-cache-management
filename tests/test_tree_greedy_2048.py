import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from runner.output_budget import greedy_policy, make_policy
from runner.setups import atomic_json, file_hash
from runner.thinking_budget import BudgetState, KEY
from scripts import tree_prophetkv_data as collection
from scripts.experiment_task_breakdown import report
from test_tree_collection import fixture
from test_ruler_thinking import Tokenizer


class GreedyTreeTests(unittest.TestCase):
    def test_new_sweep_checks_pinned_full_and_seed_zero_completion_only(self):
        for dataset in ('ruler', 'longbench-v2'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp, \
                    patch('scripts.router_control.code_hashes', return_value={}), \
                    patch.dict(os.environ, TREE_RERUN_COMPLETED='0'):
                args = fixture(Path(tmp), dataset)
                args.greedy_2048 = True
                args.percentages = [5, 10, 20, 40, 60, 70]
                args.answers_per_question = 1 if dataset == 'ruler' else 4
                collection.adopt(args)
                old = args.root
                protocol, rows = collection.stage(old, 'tree')
                digest = file_hash(old/'plan.json')
                if dataset == 'ruler':
                    path = old/'tree/complete.json'
                    receipt = dict(complete=True, baseline_answers=len(rows), feature_probes=0)
                else:
                    path = old/'tree/complete-seed-0.json'
                    receipt = dict(seed=0, answers=7*len(rows))
                receipt.update(plan_sha256=digest, owned_engines_exited=True)
                atomic_json(path, receipt)
                args.answers_per_question = 1
                args.baseline_source = old
                args.root = Path(tmp)/'fresh'
                args.cache_root = Path(tmp)/'fresh-cache'
                with self.assertRaisesRegex(ValueError, 'TREE_RERUN_COMPLETED=1'):
                    collection.adopt(args)
                self.assertFalse(args.root.exists())
                with patch.dict(os.environ, TREE_RERUN_COMPLETED='1'):
                    collection.adopt(args)
                collection.adopt(args)  # Existing results remain resumable.
                settings, plan, _ = collection.load(args.root)
                self.assertEqual(plan['answers'], 6*len(rows))
                self.assertEqual(settings['answer_seeds'], [0])
                self.assertEqual(settings['generation_protocol'], protocol['generation_protocol'])
                for changes in (dict(kv_chunk_size=512), dict(percentages=[5]), dict(tree_method='treekv_qc')):
                    self.assertFalse(collection.completed_seed_zero_sweep(
                        settings, dict(protocol, **changes), len(rows)))
                self.assertFalse(collection.completed_seed_zero_sweep(
                    dict(settings, baseline_plan_sha256='0'*64), protocol, len(rows)))
                self.assertEqual(file_hash(old/'plan.json'), digest)
                self.assertEqual(json.loads(path.read_text()), receipt)

    def test_generation_submits_greedy_and_enforces_both_caps(self):
        import sys
        from runner.generation import generate
        from runner.output_budget import LONGBENCH_PROTOCOL
        policy = greedy_policy(make_policy(Tokenizer()))
        sample = {KEY: policy, 'max_output_tokens': 3000, 'thinking': True,
                  'evaluation_protocol': LONGBENCH_PROTOCOL, 'token_ids': [65]}
        tokens = list(range(1000, 3048))
        state = BudgetState(policy).consume(tokens)
        self.assertEqual(state.forced_next(), policy['close_id'])
        tokens += [policy['close_id'], *policy['transition_ids']]
        tokens += [65] * (3000 - len(tokens))

        class FakeEngine:
            active = False

            def has_unfinished_requests(self):
                return self.active

            def add_request(self, rid, prompt, params):
                self.active = True
                self.params = params

            def step(self):
                self.active = False
                return [NS(request_id='test', outputs=[NS(token_ids=tokens)], finished=True)]

        engine = FakeEngine()
        with patch.dict(sys.modules, {'vllm': NS(SamplingParams=lambda **kw: NS(**kw)),
                                      'vllm.inputs': NS(TokensPrompt=lambda **kw: kw)}), \
                patch('runner.layout.request_metadata', return_value={}):
            output, _, _ = generate(engine, [65], 3000, 'test', True, sample=sample)
        self.assertEqual((engine.params.temperature, engine.params.max_tokens), (0, 3000))
        self.assertEqual(output.ruler_thinking_state.phase, 'done')
        metrics = output.ruler_thinking_state.metrics(Tokenizer())
        self.assertTrue(metrics['thinking_cap_reached'] and metrics['answer_cap_reached'])

    def test_adopt_baseline_and_six_rates_on_unchanged_prepared_inputs(self):
        for dataset in ('ruler', 'longbench-v2'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                args = fixture(Path(tmp), dataset)
                args.greedy_2048 = True
                args.percentages = [5, 10, 20, 40, 60, 70]
                with patch('scripts.router_control.code_hashes', return_value={}):
                    collection.adopt(args)
                protocol, rows = collection.stage(args.root, 'tree')
                self.assertEqual(protocol['phase_order'], ['baseline', 'cached'])
                cases = ['nocache'] + [f'tree-prophetkv-{n}' for n in args.percentages]
                self.assertEqual(protocol['scheduled_actions'], cases)
                plan = collection.load(args.root)[1]
                self.assertEqual(plan['baseline_answers'], len(rows)*args.answers_per_question)
                self.assertEqual(plan['answers'], plan['baseline_answers']*7)
                old = json.loads((args.prepared/rows[0]['prepared']).read_text())
                self.assertEqual(old[KEY]['thinking_cap'], 15000)
                self.assertEqual(rows[0][KEY], greedy_policy(old[KEY]))
                for same in (False, True):
                    self.assertEqual(list(report(args.root, same)[1]['overall']), cases)
                args.greedy_2048 = False
                with self.assertRaisesRegex(ValueError, 'parameters differ'):
                    collection.adopt(args)
