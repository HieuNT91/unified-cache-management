"""CPU replay of repeating-token generation through scheduler and worker hooks."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from runner.runtime.output_budget import KEY
from runner.runtime.thinking_budget import request_state, enforce_logits, stopping_hook
from test_ruler_thinking import sample


class ThinkingLoopTests(unittest.TestCase):
    def test_scheduler_worker_and_generation_continue_same_request(self):
        import torch
        from runner.runtime.generation import generate
        s = sample(); p = s[KEY]
        statuses = NS(FINISHED_STOPPED='stop', FINISHED_LENGTH_CAPPED='length')
        stop = stopping_hook(Mock(side_effect=AssertionError('unmanaged request')), statuses)

        class Engine:
            def has_unfinished_requests(self): return getattr(self, 'active', False)
            def add_request(self, rid, prompt, params):
                self.params = params
                self.prompt = prompt
                self.active = True
                self.rid = rid
                self.tokens = []
                self.worker = NS(sampling_params=params, output_token_ids=self.tokens)
                self.request = NS(sampling_params=params, output_token_ids=self.tokens,
                                  num_tokens=len(s['token_ids']), num_output_tokens=0,
                                  max_tokens=params.max_tokens, stop_reason=None)
                self.runner = NS(requests={rid: self.worker},
                                 input_batch=NS(req_id_to_index={rid: 0}), speculative_config=None)
            def step(self):
                state = request_state(self.worker)
                suggested = (100 + len(self.tokens) % 8 if state.phase == 'thinking'
                             else 65 if state.answer < 2 else 3)
                logits = torch.zeros((1, 256)); logits[0, suggested] = 10.
                enforce_logits(self.runner, logits)
                self.tokens.append(int(logits.argmax()))
                self.request.num_tokens += 1; self.request.num_output_tokens += 1
                done = stop(self.request, 82304)
                self.active = not done
                if not done:
                    assert self.request.stop_reason is None
                return [NS(request_id=self.rid, finished=done, outputs=[NS(token_ids=list(self.tokens),
                           finish_reason=getattr(self.request, 'status', None), stop_reason=self.request.stop_reason)])]

        with patch.dict(sys.modules, {'vllm': NS(SamplingParams=lambda **kw: NS(**kw)),
                                     'vllm.inputs': NS(TokensPrompt=lambda **kw: kw)}):
            engine = Engine()
            result, ttft, _ = generate(engine, s['token_ids'], 'answer', sample=s)
        self.assertEqual(engine.prompt['prompt_token_ids'], s['token_ids'])
        self.assertEqual(engine.params.extra_args[KEY], p)
        self.assertNotIn('thinking_loop_breaker', engine.params.extra_args)
        self.assertEqual(result.outputs[0].finish_reason, 'stop')
        self.assertIsNone(result.outputs[0].stop_reason)
        self.assertEqual(result.ruler_thinking_state.answer_ids, [65, 65])
        self.assertGreaterEqual(result.first_answer_content_seconds, ttft)
        for state in (request_state(engine.worker), request_state(engine.request), result.ruler_thinking_state):
            self.assertEqual(state.closure, 'forced')
            self.assertEqual(state.thinking, 2048)
            self.assertEqual(state.phase, 'done')
