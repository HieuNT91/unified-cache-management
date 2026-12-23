"""CPU regressions for sampled Tree-ProphetKV on immutable v3 prompts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from runner import output_budget as budget
from runner.corpus_runtime import Engine
from runner.generation import generate
from runner.layout import stamp_sample
from runner.reporting import OutputAnalyzer
from runner.setups import atomic_json, file_hash
from runner.thinking_budget import KEY, BudgetState, stopping_hook, validate_thinking_outcome
from scripts import longbench_a800_control as control, tree_prophetkv_data as tree
from scripts.experiment_task_breakdown import report
from test_baseline_breakdown import commit
from test_ruler_thinking import Tokenizer
from test_tree_collection import fixture, ROOT


RATES = [5, 10, 20, 40, 60, 80]
CASES = [f'tree-prophetkv-{p}' for p in RATES]


def sampled_inputs(base, dataset):
    args = fixture(base, dataset)
    args.sampled_4096 = True
    args.kv_chunk_size = 4096
    args.percentages = RATES
    args.answers_per_question = 8 if dataset == 'longbench-v2' else 1
    receipt = json.loads((args.prepared/'preparation.json').read_text())
    for path in (args.prepared/'samples').glob('*.json'):
        sample = json.loads(path.read_text())
        sample.update(token_ids=list(range(4928)), boundaries=[0, 4096, 4672, 4928],
                      question_positions=[4672, 4673])
        atomic_json(path, stamp_sample(sample, 'native-template'))
        receipt['files'][str(path.relative_to(args.prepared))] = file_hash(path)
    atomic_json(args.prepared/'preparation.json', receipt)
    return args


class SampledTests(unittest.TestCase):
    def test_skip_layer_lists_preserves_global_selection_and_prefill_checks(self):
        import torch
        from runner.generation import verify_diagnostics
        from test_prophetkv_audit_slots import AuditSlotTests
        from test_tree_prophetkv import EvidenceTests

        sparse = AuditSlotTests().setup_step(False)
        sparse.verify_layer_positions = False
        names = [f'model.layers.{i}.self_attn.attn' for i in range(64)]
        ctx = NS(no_compile_layers={name: NS() for name in names})
        with patch('ucm.sparse.prophetkv.attention.install'), \
                patch.object(sparse, 'record_layer', side_effect=AssertionError):
            for name in names:
                sparse.attention_begin(torch.zeros(2, 1, 1), None, None, name, ctx)
        self.assertEqual(sparse.selection_diagnostics, [])

        sample, workers = EvidenceTests().fixture()
        for worker in workers:
            worker['diagnostics'] = [e for e in worker['diagnostics'] if e['kind'] != 'layer_counts']
        args = workers, sample, 'tree-prophetkv', .2, 2, range(64)
        verify_diagnostics(*args, verify_layer_positions=False)
        with self.assertRaisesRegex(RuntimeError, 'Missing all-layer'):
            verify_diagnostics(*args)
        workers[1]['diagnostics'][1]['recomputed_tokens'] += 1
        with self.assertRaisesRegex(RuntimeError, 'prefill token count'):
            verify_diagnostics(*args, verify_layer_positions=False)
        workers[1]['diagnostics'][1]['recomputed_tokens'] -= 1
        workers[1]['diagnostics'][0]['alignment_count'] = 63
        with self.assertRaisesRegex(RuntimeError, 'alignment mismatch'):
            verify_diagnostics(*args, verify_layer_positions=False)

    def test_independent_content_caps_and_native_eos(self):
        tok = Tokenizer()
        for prefix, opened in [('', True), (' Answer:', False)]:
            original = budget.make_policy(tok, prefix, opening_in_prompt=opened)
            p = budget.tree_policy(original, budget.SAMPLED_PROTOCOL)
            transition = p['transition_ids'] + p['prefix_ids']
            start = [] if opened else [p['open_id']]
            self.assertEqual(p['output_reserve'], len(start) + 4096 + 1 + len(transition) + 512)
            self.assertNotIn('answer_cap', original)
            self.assertEqual(original['output_reserve'], 16384)
            for changes in (dict(answer_cap=513), dict(output_reserve=4608),
                            dict(thinking_cap=4095), dict(sampling=dict(p['sampling'], temperature=0.))):
                with self.assertRaises(ValueError):
                    budget.validate_policy(dict(p, **changes))
            for n, m in [(4096, 512), (12, 512), (4096, 1), (1, 0)]:
                state = BudgetState(p)
                tokens = start + [65]*n
                self.assertEqual(state.consume(tokens).forced_next(), p['close_id'] if n == 4096 else None)
                tokens += [p['close_id'], *transition] + [66]*m
                if m < 512:
                    tokens.append(tok.eos_token_id)
                state.consume(tokens)
                self.assertEqual(state.phase, 'done')
                self.assertEqual(state.answer_ids, [66]*m)
                self.assertEqual(state.answer_eos, m < 512)
                with self.assertRaisesRegex(ValueError, 'after answer termination'):
                    state.consume(tokens+[67])
                metrics = OutputAnalyzer(tok).analyze(tokens, [], True)
                metrics.update(state.metrics(tok), ttft_seconds=0.1, first_answer_content_seconds=0.2 if m else None,
                               output_cap_reached=n == 4096 or m == 512)
                validate_thinking_outcome(metrics, p)
                self.assertEqual(metrics['scored_text'], 'B'*m)
                request = NS(sampling_params=NS(extra_args={KEY:p}), output_token_ids=tokens)
                stop = stopping_hook(Mock(), NS(FINISHED_STOPPED='eos', FINISHED_LENGTH_CAPPED='cap'))
                self.assertTrue(stop(request, 131072))
                self.assertEqual(request.status, 'cap' if m == 512 else 'eos')

    def test_longbench_seed_order_resume_and_per_seed_metrics(self):
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.router_control.code_hashes', return_value={}):
            args = sampled_inputs(Path(tmp), 'longbench-v2')
            args.answer_seeds = list(range(8))
            before = file_hash(args.prepared/'preparation.json')
            tree.adopt(args)
            protocol, rows = tree.stage(args.root, 'tree')
            root = args.root/'tree'
            self.assertEqual(protocol['answer_seeds'], list(range(8)))
            self.assertEqual(protocol['prepared_answer_seeds'], list(range(4)))
            self.assertEqual(protocol['scheduled_actions'], ['nocache', *CASES])
            self.assertEqual(protocol['phase_order'], ['baseline', 'cached'])
            from runner.tree_collection import configure_engine, inventory
            from runner.tree_profiles import config
            cfg = config(args.model, 'longbench-v2', True, args.cache_root, hardware='server', tp=2)
            configure_engine(cfg, args.cache_root, protocol)
            for sparse in cfg['kv_transfer_config']['kv_connector_extra_config']['ucm_sparse_config'].values():
                self.assertIs(sparse['verify_layer_positions'], False)
                self.assertEqual(sparse['method'], 'tree-prophetkv')
            with self.assertRaisesRegex(ValueError, 'verification'):
                inventory(dict(protocol, verify_layer_positions=True))
            self.assertEqual(tree.load(args.root)[1]['answers'], 28168)
            self.check_request(protocol, rows[0], 7)
            stage = (root, protocol, rows)
            atomic_json(root/'sessions/init/initialization.json', dict(validated=True, engine_config={}))
            for case in protocol['scheduled_actions']:
                commit(stage, case, seed=0, score=1.)
                commit(stage, case, seed=7, score=0.)
            commit(stage, 'nocache', seed=4)
            commit(stage, CASES[2], seed=2)
            for same in (True, False):
                text, tables, matching = report(args.root, same)
                self.assertEqual(matching['matched_samples'], 2)
                self.assertEqual(tables['overall']['nocache']['expected'], 4024)
                self.assertAlmostEqual(tables['overall']['nocache']['accuracy_percent'], 50 if same else 200/3)
                self.assertEqual(tables['seed/0']['nocache']['expected'], 503)
                self.assertEqual(tables['seed/0']['nocache']['accuracy_percent'], 100.)
                self.assertEqual(tables['seed/7']['nocache']['accuracy_percent'], 0.)
                self.assertEqual(tables['seed/4']['nocache']['completed'], 0 if same else 1)
                self.assertIn('seed/7', text)
            engine = Mock()
            engine.answer.return_value = ({}, [])
            engine.end.return_value = {}
            with patch('runner.corpus_runtime.Engine', return_value=engine), \
                    patch('runner.setups.check_environment', return_value=protocol['groups'][0]), \
                    patch.object(control, 'publish'), patch.object(control, 'progress'):
                control.worker(args.root, 'tree', 'cached', 'cpu', 0,
                               stage_loader=lambda *_: (protocol, rows[:1]))
            self.assertEqual([(c.args[1], c.kwargs['seed']) for c in engine.answer.call_args_list],
                             [(case, seed) for seed in range(1, 7) for case in CASES
                              if (case, seed) != (CASES[2], 2)])
            engine.begin.assert_called_once()
            engine.end.assert_called_once()
            tree.adopt(args)
            self.assertEqual(file_hash(args.prepared/'preparation.json'), before)
            args.answer_seeds[-1] = 9
            with self.assertRaisesRegex(ValueError, 'rollout seeds'):
                tree.adopt(args)

    def test_ruler_one_rollout_per_sample_with_forced_prefix(self):
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.router_control.code_hashes', return_value={}):
            args = sampled_inputs(Path(tmp), 'ruler')
            tree.adopt(args)
            protocol, rows = tree.stage(args.root, 'tree')
            self.assertEqual(protocol['answer_seeds'], [0])
            self.assertIs(protocol['verify_layer_positions'], False)
            self.assertEqual(protocol['scheduled_actions'], ['nocache', *CASES])
            self.assertEqual(tree.load(args.root)[1]['answers'], len(rows)*7)
            self.assertTrue(rows[0][KEY]['prefix_ids'])
            self.check_request(protocol, rows[0], 0)

    def check_request(self, protocol, row, seed):
        path = Path(protocol['prepared'])/row['prepared']
        original = json.loads(path.read_text())
        engine = Engine.__new__(Engine)
        engine.protocol, engine.cached = protocol, False
        engine.begin(row)
        sample = engine.sample
        p = sample[KEY]
        self.assertEqual(sample['token_ids'], original['token_ids'])
        self.assertEqual(p, row[KEY])
        self.assertEqual(sample['max_output_tokens'], p['output_reserve'])
        self.assertEqual(original[KEY]['thinking_cap'], 15000)
        fake = Mock()
        fake.has_unfinished_requests.side_effect = [False, True, False]
        tokens = [65]*4096 + [2] + p['transition_ids'] + p['prefix_ids'] + [66]*512
        fake.step.return_value = [NS(request_id='r', outputs=[NS(token_ids=tokens)], finished=True)]
        with patch.dict(sys.modules, {'vllm': NS(SamplingParams=lambda **kw: NS(**kw)),
                                      'vllm.inputs': NS(TokensPrompt=lambda **kw: kw)}):
            result, _, _ = generate(fake, sample['token_ids'], p['output_reserve'], 'r', True,
                                    sample=sample, seed=seed)
        params = fake.add_request.call_args.args[2]
        self.assertEqual((params.seed, params.temperature, params.top_p, params.top_k, params.min_p),
                         (seed, .6, .95, 20, 0.))
        self.assertEqual(params.max_tokens, p['output_reserve'])
        self.assertEqual(result.ruler_thinking_state.answer, 512)
        self.assertEqual(file_hash(path), row['sha256'])

    def test_launcher_targets_and_commands_ignore_old_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root/'scripts/launcher'
            launcher.mkdir(parents=True)
            (root/'config').mkdir()
            for name in ('tree_prophetkv_sampled.sh', 'server_env.sh', 'a800_longbench_tree_prophetkv.sh',
                         'l20_ruler_thinking_tree_prophetkv.sh'):
                shutil.copyfile(ROOT/'scripts/launcher'/name, launcher/name)
            for server in ('a800', 'l20'):
                config = f'config/.env.{server}.tree-prophetkv-sampled.example'
                lines = (ROOT/config).read_text().splitlines()
                (root/config).write_text('\n'.join('PYTHON_BIN=/bin/echo' if line.startswith('PYTHON_BIN=')
                                                   else line for line in lines))
                for cmd in ('configure', 'start', 'resume', 'resume4', 'resume8', 'stop', 'status', 'status_same_count'):
                    if server == 'l20' and cmd in ('resume4', 'resume8'):
                        rejected = subprocess.run(['bash', str(launcher/'tree_prophetkv_sampled.sh'), server, cmd],
                                                  capture_output=True)
                        self.assertEqual(rejected.returncode, 2)
                        continue
                    args = subprocess.check_output(['bash', str(launcher/'tree_prophetkv_sampled.sh'), server, cmd],
                        env=dict(PATH=os.environ['PATH'], EXPERIMENT_DIR='/stale', UCM_ENV_FILE='/missing',
                                 GPU_DEVICES='wrong', GPU_PRIMARY='wrong', GPU_EXTRA='wrong', ANSWER_SEEDS='42'), text=True).split()
                    def value(key):
                        return args[args.index(key)+1]
                    expected = {'status':'status-breakdown', 'resume4':'resume', 'resume8':'resume'}
                    self.assertEqual(args[1], expected.get(cmd, cmd))
                    if cmd == 'resume8':
                        devices = value('--devices') + ',' + value('--extra-devices')
                        self.assertEqual(len(control.resolve_groups(devices, 8, query_inventory=False)), 4)
                        self.assertTrue(value('--extra-devices').startswith('GPU-1d441d83-'))
                    else:
                        self.assertNotIn('--extra-devices', args)
                    self.assertIn('--sampled-4096', args)
                    self.assertIn('sampled4096-answer512', value('--root'))
                    self.assertIn('sampled4096-answer512', value('--cache-root'))
                    self.assertEqual(value('--tp'), '2')
                    self.assertEqual(value('--kv-chunk-size'), '4096')
                    start = args.index('--percentages')+1
                    self.assertEqual(args[start:start+6], list(map(str, RATES)))
                    self.assertEqual(len(set(value('--devices').split(','))), 4 if server=='a800' else 10)
                    if server == 'a800':
                        self.assertEqual(value('--answers-per-question'), '8')
                        self.assertEqual(args[args.index('--answer-seeds')+1:][:8], list('01234567'))
                        self.assertTrue(value('--prepared').endswith('/longbench-v2-a800-tp2-4seed-v3'))
                    else:
                        self.assertEqual(value('--samples-per-task'), '500')
                        self.assertEqual(value('--answers-per-question'), '1')
                        self.assertTrue(value('--prepared').endswith('/ruler-l20-tp2-thinking-tree-prophetkv-500-v1/prepared'))
