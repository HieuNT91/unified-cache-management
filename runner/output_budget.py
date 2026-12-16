"""Collection v3 prepared policy and runtime decoding profiles."""
import math

PROTOCOL = 'qwen3-thinking-15000-total16384-v2'
RULER_PROTOCOL = 'nvidia-ruler-c3f5e3b-qwen3-thinking-v2'
LONGBENCH_PROTOCOL = 'longbench-v2-qwen3-thinking-v2'
THINKING_CAP = 15000
OUTPUT_CAP = 16384
GREEDY_PROTOCOL = 'qwen3-thinking-2048-total3000-greedy-v1'
GREEDY_THINKING_CAP = 2048
GREEDY_OUTPUT_CAP = 3000
GREEDY_4096_PROTOCOL = 'qwen3-thinking-4096-total5120-greedy-v1'
GREEDY_CAPS = {
    GREEDY_PROTOCOL: (GREEDY_THINKING_CAP, GREEDY_OUTPUT_CAP),
    GREEDY_4096_PROTOCOL: (4096, 5120),
}
TOTAL_PROTOCOLS = (PROTOCOL, *GREEDY_CAPS)
SAMPLED_PROTOCOL = 'qwen3-thinking-4096-answer512-sampled-v1'
SAMPLED_THINKING_CAP = 4096
SAMPLED_ANSWER_CAP = 512
COLLECTION_PROTOCOLS = (*TOTAL_PROTOCOLS, SAMPLED_PROTOCOL)
TREE_OVERRIDES = (*GREEDY_CAPS, SAMPLED_PROTOCOL)


def sampled_reserve(p):
    # The two content caps exclude the optional opening, closing token,
    # transition and prepared answer prefix. EOS can end the answer early.
    return (SAMPLED_THINKING_CAP + SAMPLED_ANSWER_CAP + int(not p['opening_in_prompt'])
            + 1 + len(p['transition_ids']) + len(p['prefix_ids']))


def tree_policy(prepared, protocol):
    if protocol in GREEDY_CAPS:
        return greedy_policy(prepared, protocol)
    if protocol != SAMPLED_PROTOCOL or validate_policy(prepared)['protocol'] != PROTOCOL:
        raise ValueError('Expected sampled decoding on the original collection v3 policy')
    return validate_policy(dict(prepared, protocol=protocol, thinking_cap=SAMPLED_THINKING_CAP,
                                answer_cap=SAMPLED_ANSWER_CAP, output_reserve=sampled_reserve(prepared)))


def greedy_policy(prepared, protocol=GREEDY_PROTOCOL):
    if validate_policy(prepared)['protocol'] != PROTOCOL:
        raise ValueError('Expected original collection v3 prepared policy')
    thinking_cap, output_cap = GREEDY_CAPS[protocol]
    return validate_policy(dict(prepared, protocol=protocol, thinking_cap=thinking_cap,
                                output_reserve=output_cap, sampling=dict(prepared['sampling'], temperature=0.0)))


def make_policy(tokenizer, prefix='', opening_in_prompt=False):
    from runner.thinking_budget import SAMPLING
    p = dict(protocol=PROTOCOL, thinking_cap=THINKING_CAP, output_reserve=OUTPUT_CAP,
             opening_in_prompt=opening_in_prompt, sampling={k: v for k, v in SAMPLING.items() if k != 'seed'},
             seed_source='answer-record-seed',
             open_id=tokenizer.convert_tokens_to_ids('<think>'),
             close_id=tokenizer.convert_tokens_to_ids('</think>'),
             eos_ids=[tokenizer.eos_token_id],
             transition_ids=tokenizer.encode('\n\n', add_special_tokens=False),
             prefix_ids=tokenizer.encode(prefix, add_special_tokens=False))
    for key, text in (('open_id', '<think>'), ('close_id', '</think>')):
        if tokenizer.convert_ids_to_tokens(p[key]) != text:
            raise ValueError('Expected native Qwen3 thinking delimiters')
    p['control_ids'] = sorted(set(tokenizer.all_special_ids) | {p['open_id'], p['close_id']})
    return validate_policy(p)


def validate_policy(p):
    from runner.thinking_budget import SAMPLING
    sampled = p.get('protocol') == SAMPLED_PROTOCOL
    greedy = p.get('protocol') in GREEDY_CAPS
    cap, reserve = GREEDY_CAPS.get(p.get('protocol'), (THINKING_CAP, OUTPUT_CAP))
    sampling = {k: v for k, v in SAMPLING.items() if k != 'seed'}
    if greedy:
        sampling['temperature'] = 0.0
    if (p.get('protocol') not in COLLECTION_PROTOCOLS
            or type(p.get('thinking_cap')) is not int or type(p.get('output_reserve')) is not int
            or type(p.get('opening_in_prompt')) is not bool
            or p.get('sampling') != sampling
            or p.get('seed_source') != 'answer-record-seed'):
        raise ValueError('Invalid collection output budget protocol')
    for key in ('eos_ids', 'control_ids', 'transition_ids', 'prefix_ids'):
        if (not isinstance(p.get(key), list) or (key != 'prefix_ids' and not p[key])
                or any(type(t) is not int or t < 0 for t in p[key])):
            raise ValueError('Invalid total output policy tokens')
    if sampled:
        cap, reserve = SAMPLED_THINKING_CAP, sampled_reserve(p)
        if type(p.get('answer_cap')) is not int or p['answer_cap'] != SAMPLED_ANSWER_CAP:
            raise ValueError('Invalid sampled answer cap')
    elif 'answer_cap' in p:
        raise ValueError('Unexpected answer cap in total output policy')
    if p['thinking_cap'] != cap or p['output_reserve'] != reserve:
        raise ValueError('Invalid collection token limits')
    controls = set(p['control_ids'])
    if (any(type(p.get(k)) is not int or p[k] < 0 for k in ('open_id', 'close_id'))
            or p['open_id'] == p['close_id']
            or not {p['open_id'], p['close_id'], *p['eos_ids']} <= controls
            or {p['open_id'], p['close_id']} & set(p['eos_ids'])
            or controls & set(p['transition_ids'] + p['prefix_ids'])
            or cap + 2 + len(p['transition_ids']) + len(p['prefix_ids']) >= reserve):
        raise ValueError('Invalid total output transition/reserve')
    return p


def validate_sample_policy(sample):
    from runner.thinking_budget import KEY
    p = validate_policy(sample[KEY])
    ruler = sample.get('evaluation_protocol') == RULER_PROTOCOL
    if (sample.get('evaluation_protocol') not in (RULER_PROTOCOL, LONGBENCH_PROTOCOL)
            or sample.get('thinking') is not True or sample.get('max_output_tokens') != p['output_reserve']
            or len(sample['token_ids']) + p['output_reserve'] > (82304 if ruler else 131072)
            or (ruler and (sample.get('execution_profile') != 'ruler-thinking' or not p['prefix_ids']))
            or (not ruler and p['prefix_ids'])):
        raise ValueError('Invalid total output sample policy')
    return p


class TotalBudgetState:
    """Same logits/scheduler interface as the legacy separately capped decoder."""
    def __init__(self, policy):
        from copy import deepcopy
        self.policy = deepcopy(validate_policy(policy))
        self.seen = self.thinking = self.answer = self.forced = self.opening_tokens = 0
        self.phase = 'thinking'
        self.closure = self.first_answer_index = None
        self.queue = []
        self.answer_ids = []
        self.answer_eos = False

    def forced_next(self):
        if self.phase == 'thinking' and self.thinking == self.policy['thinking_cap']:
            return self.policy['close_id']
        return self.queue[0] if self.queue else None

    def consume(self, tokens):
        if len(tokens) < self.seen:
            raise ValueError('Thinking request output rewound')
        p = self.policy
        for i in range(self.seen, len(tokens)):
            token = tokens[i]
            forced = self.forced_next()
            if self.phase == 'done':
                raise ValueError('Token after answer termination')
            if forced is not None:
                if token != forced:
                    raise ValueError('Thinking forced token mismatch')
                self.forced += 1
            if self.phase == 'thinking':
                if token == p['close_id']:
                    self.closure = 'forced' if forced is not None else 'natural'
                    self.queue = list(p['transition_ids'] + p['prefix_ids'])
                    self.phase = 'transition' if self.queue else 'answer'
                elif token == p['open_id'] and i == 0 and not p['opening_in_prompt']:
                    self.opening_tokens = 1
                elif token in p['control_ids']:
                    raise ValueError('Premature EOS or control token in thinking')
                else:
                    self.thinking += 1
            elif self.phase == 'transition':
                self.queue.pop(0)
                if not self.queue:
                    self.phase = 'answer'
            elif token in p['eos_ids']:
                self.answer_eos = True
                self.phase = 'done'
            elif token in p['control_ids']:
                raise ValueError('Unexpected control token in answer')
            else:
                if self.first_answer_index is None:
                    self.first_answer_index = i
                self.answer_ids.append(token)
                self.answer += 1
            self.seen += 1
            if self.seen == self.policy['output_reserve']:
                self.phase = 'done'
        return self

    def metrics(self, tokenizer):
        return dict(generated_answer_tokens=self.answer, forced_tokens=self.forced,
                    generated_thinking_open_tokens=self.opening_tokens,
                    thinking_cap_reached=self.closure == 'forced',
                    answer_cap_reached=self.seen == self.policy['output_reserve'] and not self.answer_eos,
                    thinking_closure=self.closure,
                    scored_text=tokenizer.decode(self.answer_ids, skip_special_tokens=False))


def validate_outcome(value, policy):
    validate_policy(policy)
    for key in ('generated_answer_tokens', 'generated_thinking_open_tokens', 'forced_tokens',
                'thinking_tokens', 'answer_tokens', 'control_tokens', 'output_tokens'):
        if type(value.get(key)) is not int or value[key] < 0:
            raise ValueError('Invalid thinking token accounting')
    n, opening, closure = value['generated_answer_tokens'], value['generated_thinking_open_tokens'], value.get('thinking_closure')
    transition = len(policy['transition_ids']) + len(policy['prefix_ids'])
    latency = value.get('first_answer_content_seconds')
    capped = value.get('answer_cap_reached')
    if (closure not in ('natural', 'forced') or value['thinking_tokens'] > policy['thinking_cap']
            or value['forced_tokens'] != transition + (closure == 'forced')
            or value['answer_tokens'] != n + transition
            or value['thinking_tokens'] + value['answer_tokens'] + value['control_tokens'] != value['output_tokens']
            or value['output_tokens'] > policy['output_reserve'] or opening not in (0, 1)
            or (policy['opening_in_prompt'] and opening != 0)
            or type(capped) is not bool or (capped and value['output_tokens'] != policy['output_reserve'])
            or value['control_tokens'] != 1 + opening + (not capped)
            or type(value.get('thinking_cap_reached')) is not bool
            or value['thinking_cap_reached'] != (closure == 'forced')
            or (closure == 'forced') != (value['thinking_tokens'] == policy['thinking_cap'])
            or value.get('output_cap_reached') != capped
            or (n == 0 and latency is not None)
            or (n > 0 and (type(latency) not in (int, float) or not math.isfinite(latency) or latency < value['ttft_seconds']))):
        raise ValueError('Inconsistent total output budgets/timing')
