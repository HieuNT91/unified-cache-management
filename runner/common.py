"""Small shared helpers: hashing, atomic JSON, manifests, engine start/stop, one generation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import time

from runner.config import VERSIONS
from runner.reporting import EVALUATION_FIELDS

ROOT = Path(__file__).resolve().parents[1]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as stream:
        stream.write(canonical(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def runtime_identity():
    """Hash of every runtime source file: stamps each run with the exact code that produced it."""
    paths = [ROOT / 'run.sh']
    for directory in ('runner', 'ucm'):
        paths.extend(sorted((ROOT / directory).rglob('*.py')))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def manifest_entries(path):
    """JSONL rows {id, prepared, evaluation fields...}; paths resolve relative to the manifest."""
    entries, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt_id = row.get('id')
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen:
            raise ValueError('Manifest requires unique, nonempty string IDs')
        seen.add(prompt_id)
        if set(row) - EVALUATION_FIELDS != {'id', 'prepared'}:
            raise ValueError('Each manifest row needs id, prepared and only evaluation fields')
        entries.append(dict(id=prompt_id, prepared=(Path(path).parent / row['prepared']).resolve(),
                            **{key: row[key] for key in EVALUATION_FIELDS if key in row}))
    if not entries:
        raise ValueError('Manifest is empty')
    return entries


def check_environment(tp):
    from importlib.metadata import version
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != tp or len(set(devices)) != tp or any(not d.startswith('GPU-') for d in devices):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to exactly --tp distinct GPU UUIDs')
    for package, expected in VERSIONS.items():
        if version(package).split('+')[0] != expected:
            raise RuntimeError(f'{package} must be {expected}')
    return devices


def start_engine(cfg):
    from ucm.integration.vllm.patch.apply_patch import apply_all_patches
    apply_all_patches()
    from vllm import LLM
    from vllm.config import KVTransferConfig
    options = copy.deepcopy(cfg)
    if 'kv_transfer_config' in options:
        options['kv_transfer_config'] = KVTransferConfig(**options['kv_transfer_config'])
    return LLM(**options)


def retirement(llm, tp):
    from runner.worker import retire
    receipts = llm.collective_rpc(retire)
    if sorted(r['rank'] for r in receipts) != list(range(tp)) or not all(
            r['quiescent'] and r['transfers']['pending'] == 0 and r['request_bookkeeping'] == 0 for r in receipts):
        raise RuntimeError('Request retirement failed')
    return receipts


def generate(engine, tokens, budget, request_id, thinking=False):
    """One request, alone on the engine. Returns (output, TTFT seconds, total seconds)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    if engine.has_unfinished_requests():
        raise RuntimeError('Concurrent requests are unsupported')
    params = SamplingParams(temperature=.6 if thinking else 0., top_p=.95 if thinking else 1.,
                            top_k=20 if thinking else -1, min_p=0., seed=0, max_tokens=budget)
    started = time.perf_counter()
    engine.add_request(request_id, TokensPrompt(prompt_token_ids=tokens), params)
    first, result = None, None
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.request_id != request_id:
                raise RuntimeError('Unexpected request')
            if output.outputs and output.outputs[0].token_ids and first is None:
                first = time.perf_counter() - started
            if output.finished:
                result = output
    if result is None or first is None:
        raise RuntimeError('Generation did not return a token-bearing result')
    return result, first, time.perf_counter() - started
