#!/usr/bin/env python3
"""Prepare RULER rows (pre-generated, chat-formatted per model family) for `run.sh sweep`.

Each row's `input` is already chat-formatted and ends with RULER's answer prefix, so it is tokenized verbatim (no
chat template is applied twice). The final question starts at the last '\\nWhat ' (NIAH) or '\\nQuestion:' (CWE, QA,
VT, FWE) and ends at the end of the user turn (<|im_end|> for Qwen3, <|eot_id|> for Llama 3). The plain layout
(runner.layout) inserts nothing into the prompt. Nothing is truncated.

  CUDA_VISIBLE_DEVICES='' python scripts/prepare_ruler.py --data .../ruler/data/<family>/65536 --model M \\
      --chunk-size 4096 --output OUT
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.common import atomic_json, file_hash
from runner.config import validate_sample
from runner.layout import boundaries
from runner.profiles import model_profile

TASKS = ('niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3',
         'niah_multivalue', 'niah_multiquery', 'vt', 'cwe', 'fwe', 'qa_1', 'qa_2')
# RULER generation lengths (ShadowKV/data/dataset.py).
GEN_LEN = {'niah': 128, 'cwe': 120, 'vt': 30, 'fwe': 50, 'qa': 32}
TURN_END = {'qwen3': '<|im_end|>', 'llama': '<|eot_id|>'}


def query_span(content, task, turn_end):
    marker = '\nWhat ' if task.startswith('niah_') else '\nQuestion:'
    begin = content.rfind(marker)
    end = content.find(turn_end, begin)
    if begin < 0 or end < 0:
        raise ValueError(f'Cannot locate the complete final question for {task}')
    return begin + 1, end


def format_sample(tokenizer, row, task, turn_end, chunk_size, window, output):
    content = row['input']
    begin, end = query_span(content, task, turn_end)
    encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    question = [i for i, (a, b) in enumerate(offsets) if b > begin and a < end]
    if not question:
        raise ValueError('Question token span is empty')
    sample = dict(token_ids=ids, boundaries=boundaries(len(ids), question[0], chunk_size), chunk_size=chunk_size,
                  layout='plain', question_positions=question, question=content[begin:end], task=task,
                  thinking=False, max_output_tokens=output)
    return validate_sample(sample, window, chunk_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='.../ruler/data/<qwen|llama-3>/<length>')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, required=True)
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--window', type=int, help='engine window to validate against (default: profile)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("CPU preparation requires CUDA_VISIBLE_DEVICES=''")
    from transformers import AutoTokenizer
    args.model, args.output = args.model.resolve(), args.output.resolve()
    _, spec = model_profile(args.model)
    window = args.window or spec['window']
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config_hash = file_hash(args.model / 'config.json')
    manifest, lengths, files = [], [], {}
    for task in args.tasks:
        source = args.data / task / 'validation.jsonl'
        files[str(source)] = file_hash(source)
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()][:args.samples]
        if len(rows) != args.samples:
            raise ValueError(f'Expected {args.samples} rows in {source}')
        output = GEN_LEN['niah' if task.startswith('niah_') else 'qa' if task.startswith('qa_') else task]
        for ordinal, row in enumerate(rows):
            sample = format_sample(tokenizer, row, task, TURN_END[spec['model_type']], args.chunk_size, window, output)
            sample.update(source_row=ordinal, model_config_sha256=config_hash)
            relative = f'samples/{task}-{ordinal:03d}.json'
            atomic_json(args.output / relative, sample)
            refs = row['outputs'] if isinstance(row['outputs'], list) else [row['outputs']]
            manifest.append(dict(id=f'{task}-{ordinal:03d}', prepared=relative, subtask=task, references=refs,
                                 scoring='ruler_any' if task.startswith('qa_') else 'ruler_all'))
            lengths.append(len(sample['token_ids']))
    # Task-interleaved order, so every index % shards slice holds every task.
    order = sorted(range(len(manifest)), key=lambda i: (i % args.samples, i // args.samples))
    (args.output / 'manifest.jsonl').write_text(''.join(json.dumps(manifest[i]) + '\n' for i in order))
    summary = dict(prompts=len(manifest), subtasks=dict(Counter(r['subtask'] for r in manifest)),
                   min_tokens=min(lengths), max_tokens=max(lengths), window=window, chunk_size=args.chunk_size,
                   layout='plain', sources=files, model=str(args.model), model_config=config_hash,
                   adapter=file_hash(Path(__file__)), layout_code=file_hash(ROOT / 'runner/layout.py'))
    atomic_json(args.output / 'preparation.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
