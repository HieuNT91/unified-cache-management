"""CPU simulations of a partially complete sampled A800 run across TP2 pair changes."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from runner.corpus_records import accepted
from runner.corpus_runtime import Engine
from runner.setups import atomic_json, file_hash
from runner.tree_prophetkv import write_f3
from scripts import export_decode_analysis as decode
from scripts import longbench_a800_control as control, tree_prophetkv_data as tree
from scripts.experiment_task_breakdown import report
from test_baseline_breakdown import commit
from test_l20_traj4f import GPUS
from test_tree_sampled import CASES, sampled_inputs


class A800ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = sampled_inputs(Path(tmp.name), 'longbench-v2')
        self.base = self.args.root
        self.root = self.base/'tree'
        with patch('scripts.router_control.code_hashes', return_value={}):
            tree.adopt(self.args)
        self.protocol, self.rows = tree.stage(self.base, 'tree')
        self.extra = ','.join(GPUS[4:8])
        self.groups = tree.expanded_groups(self.protocol, self.extra)
        atomic_json(self.root/'sessions/init/initialization.json', dict(validated=True, engine_config={}))
        self.stage = self.root, self.protocol, self.rows

    def launch(self, pending_rows):
        children = []
        def spawn(command, **kwargs):
            group = int(command[command.index('--group')+1])
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], ','.join(self.groups[group]))
            child = Mock(pid=20000+group, returncode=0)
            child.poll.return_value = 0
            children.append(command)
            return child
        with patch.object(control, 'pending', side_effect=[pending_rows, []]), \
                patch.object(control, 'engines_idle'), patch.object(control, 'hardware', return_value={}) as hw, \
                patch.object(control, 'cleanup_caches'), patch.object(control, 'identity', return_value={}), \
                patch.object(control, 'group_alive', return_value=False), patch.object(control.subprocess, 'Popen', side_effect=spawn):
            control.execute_phase(self.base, 'tree', 'cached', {}, run_loader=tree.load,
                                  stage_loader=tree.stage, entrypoint=tree.__file__, tree_groups=self.groups)
        self.assertEqual(hw.call_args.args[0]['groups'], self.groups)
        self.assertEqual(len(children), min(4, len(pending_rows)))
        self.assertEqual(len({cmd[cmd.index('--tree-assignment')+1] for cmd in children}), 1)
        return (children[0][children[0].index('--attempt')+1],
                children[0][children[0].index('--tree-assignment')+1])

    def test_switch_to_eight_then_four_then_eight_without_replaying_rollouts(self):
        # Non-contiguous pending rows would all land on just one pair under ordinal % 4.
        pending = [self.rows[i] for i in (4, 8, 12, 16, 20)]
        row = pending[2]
        for seed in range(8):
            commit(self.stage, 'nocache', i=12, seed=seed)
        commit(self.stage, CASES[0], i=12)
        paths = [self.base/p for p in ('settings.json', 'rows.json', 'plan.json', 'tree/protocol.json', 'tree/devices.json')]
        paths += list((self.root/'records').rglob('*.json'))
        pins = {p:file_hash(p) for p in paths}
        attempt, digest = self.launch(pending)
        execution = control.tree_execution(self.root, self.protocol, attempt, 2, digest)
        self.assertEqual([sorted(r['ordinal'] for r in control.ordered_rows(self.rows, execution, g))
                          for g in range(4)], [[4,20], [8], [12], [16]])
        # One worker resumes the interrupted question on GPUs 4-5. Interrupt it
        # just after five more answers, leaving the other seven seeds pending.
        session = f'sessions/cached-group2-{attempt}/initialization.json'
        llm = Mock()
        llm.collective_rpc.return_value = []
        def warmup(_engine, tokens, *_args, **_kwargs):
            f3 = start.call_args.args[0]['kv_transfer_config']['kv_connector_extra_config']['tree_f3']
            write_f3(Path(f3['cache_dir']), f3['namespace'], tokens, [0.]*len(tokens))
        with patch.dict(sys.modules, {'runner.worker':Mock()}), \
                patch('runner.corpus_runtime.start_engine', return_value=llm) as start, \
                patch('runner.corpus_runtime.validate_initialization'), \
                patch('scripts.router_control.code_hashes', return_value={}), \
                patch('runner.reporting.OutputAnalyzer'), patch('runner.corpus_runtime.retirement'), \
                patch('runner.generation.generate', side_effect=warmup), \
                patch('runner.cache.wait_for_cache', return_value={'verified_shards':4}):
            Engine(self.root, execution, 2, 'cached', attempt, [row]).close()
        self.assertEqual(tree.read(self.root/session)['tree_assignment'], execution['tree_assignment'])
        def answer(definition, case, *, seed):
            if seed == 1:
                raise RuntimeError('simulated pause')
            with patch('test_baseline_breakdown.publish') as capture:
                commit(self.stage, case, i=12, seed=seed)
            result = capture.call_args.args[4]
            result.update(group=2, gpu_uuids=self.groups[2], initialization=session,
                          initialization_sha256=file_hash(self.root/session))
            return result, []
        engine = Mock()
        engine.answer.side_effect = answer
        with patch('runner.setups.check_environment', return_value=self.groups[2]), \
                patch('runner.corpus_runtime.Engine', return_value=engine) as ctor, patch.object(control, 'progress'):
            with self.assertRaisesRegex(RuntimeError, 'simulated pause'):
                control.worker(self.base, 'tree', 'cached', attempt, 2, stage_loader=tree.stage, tree_assignment=digest)
        self.assertEqual(ctor.call_args.args[1], execution)
        engine.begin.assert_called_once_with(row)
        self.assertEqual([c.args[1] for c in engine.answer.call_args_list], CASES[1:] + CASES[:1])
        self.assertEqual(accepted(self.root, CASES[-1], row, self.protocol, seed=0)['gpu_uuids'], GPUS[4:6])
        # The original four-GPU plan, status and standalone export read both sets of results.
        tree.adopt(self.args)
        self.assertEqual(tree.stage(self.base, 'tree')[0], self.protocol)
        for same in (True, False):
            _, tables, matching = report(self.base, same)
            self.assertEqual(matching['matched_samples'], 1)
            self.assertEqual(tables['overall']['nocache']['completed'], 1 if same else 8)
        decode.export(self.base, quiet=True)
        with gzip.open(self.base/'decode-analysis.jsonl.gz', 'rt') as stream:
            self.assertEqual(sum(json.loads(line)['type']=='answer' for line in stream), 14)
        engine = Mock()
        engine.answer.return_value = ({}, [])
        engine.end.return_value = {}
        with patch('runner.setups.check_environment', return_value=GPUS[:2]), \
                patch('runner.corpus_runtime.Engine', return_value=engine) as ctor, \
                patch.object(control, 'progress'), patch.object(control, 'publish'):
            for phase in ('baseline', 'cached'):
                control.worker(self.base, 'tree', phase, 'four', 0, stage_loader=lambda *_:(self.protocol,[row]))
        ctor.assert_called_once()
        self.assertEqual(ctor.call_args.args[1]['groups'], self.groups[:2])
        self.assertEqual([(c.args[1],c.kwargs['seed']) for c in engine.answer.call_args_list],
                         [(case,seed) for seed in range(1,8) for case in CASES])
        second, second_digest = self.launch([row])
        self.assertNotEqual(second, attempt)
        self.assertEqual(control.tree_execution(self.root, self.protocol, second, 0, second_digest)
                         ['tree_assignment']['ordinals'], [12])
        self.assertEqual(accepted(self.root, CASES[2], row, self.protocol, seed=0)['group'], 2)
        self.assertEqual(pins, {p:file_hash(p) for p in pins})

    def test_reject_wrong_scope_duplicate_devices_incomplete_baseline_and_corruption(self):
        for invalid in (dict(dataset='ruler'), dict(tp=4), dict(generation_protocol='greedy')):
            with self.assertRaises(ValueError):
                tree.expanded_groups(dict(self.protocol, **invalid), self.extra)
        with self.assertRaises(ValueError):
            tree.expanded_groups(self.protocol, ','.join(GPUS[:4]))
        with patch.object(control, 'hardware') as hw, patch.object(control.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(ValueError, 'completed no-cache'):
                control.execute_phase(self.base, 'tree', 'baseline', {}, run_loader=tree.load,
                                      stage_loader=tree.stage, entrypoint=tree.__file__, tree_groups=self.groups)
            hw.assert_not_called()
            spawn.assert_not_called()
        attempt, digest = self.launch(self.rows[:4])
        execution = control.tree_execution(self.root, self.protocol, attempt, 3, digest)
        assignment = execution['tree_assignment']
        for invalid in (dict(ordinals=[0,0]), dict(groups=self.groups[:2]*2), dict(plan_sha256='x')):
            with self.assertRaises(ValueError):
                decode.validate_tree_assignment(self.protocol, dict(assignment, **invalid))
        with patch('runner.setups.check_environment', return_value=GPUS[:2]), \
                patch('runner.corpus_runtime.Engine') as engine:
            with self.assertRaisesRegex(ValueError, 'GPU UUIDs'):
                control.worker(self.base, 'tree', 'cached', attempt, 3, stage_loader=tree.stage, tree_assignment=digest)
            engine.assert_not_called()
        initial = dict(tree_assignment=assignment)
        for method, group in (('nocache',3), (CASES[0],1)):
            result = dict(method=method, initialization=f'sessions/cached-group{group}-{attempt}/initialization.json')
            with self.assertRaises(ValueError):
                decode.expected_worker(self.protocol, self.rows[3], result, initial)
        atomic_json(self.root/'assignments'/f'{attempt}.json', dict(assignment, ordinals=[1]))
        with self.assertRaisesRegex(ValueError, 'assignment changed'):
            control.tree_execution(self.root, self.protocol, attempt, 3, digest)

    def test_only_eight_gpu_detach_passes_extra_devices(self):
        def inspect(*args, **kwargs):
            command = json.loads(kwargs['input'])['command']
            self.assertIn('supervise', command)
            if extra:
                self.assertEqual(command[command.index('--extra-devices')+1], extra)
            else:
                self.assertNotIn('--extra-devices', command)
            raise RuntimeError('inspected')
        for extra in (self.extra, None):
            with patch.object(control.subprocess, 'run', side_effect=inspect), self.assertRaisesRegex(RuntimeError, 'inspected'):
                control.detach(self.base, 'tree', resume=True, stage_loader=tree.stage, entrypoint=tree.__file__,
                               tree_extra=extra)
