#!/usr/bin/env python3
"""Prepare LongBench v1 (the 16 English tasks, 3750 rows) for `run.sh sweep`, following the official pred.py.

  CUDA_VISIBLE_DEVICES='' python scripts/prepare_longbench_v1.py --data FILE.jsonl --model M --chunk-size 512 \
      --output OUT

FILE.jsonl holds the rows of the kvpress layout of LongBench (Xnhyacinth/LongBench, one row per line with its `task`;
scripts/longbench_v1_jsonl.py writes it from the parquet files), whose `context + question + answer_prefix` is exactly
the official `dataset2prompt[task].format(context, input)`. As in
pred.py: middle truncation of the prompt to at most 114688 tokens (never needed below 66K), the model's chat template
except for trec, triviaqa, samsum, lcc and repobench-p (raw prompt, tokenizer's own special tokens), greedy decoding
with `dataset2maxlen[task]` new tokens, no thinking. The fresh suffix holds the question and answer prefix (and at
least the last 256 tokens, see runner.layout); the context before it is cut every chunk-size tokens.

A prompt whose context does not reach two chunks at this chunk size cannot be measured by the cached methods: nothing
is reused (chunk 0 is the exact prefix) and the run equals full prefill. It is left out of the manifest and listed in
OUT/single_chunk.json; scripts/collect.py scores it from full. OUT/classes.json keeps trec's label set for scoring.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.common import atomic_json, file_hash, fingerprint
from runner.config import validate_sample
from runner.layout import boundaries
from runner.profiles import model_profile

INPUT = 114688
TASKS = ('narrativeqa', 'qasper', 'multifieldqa_en', 'hotpotqa', '2wikimqa', 'musique', 'gov_report', 'qmsum',
         'multi_news', 'trec', 'triviaqa', 'samsum', 'passage_count', 'passage_retrieval_en', 'lcc', 'repobench-p')
# Official LongBench config/dataset2maxlen.json.
MAXLEN = {'narrativeqa': 128, 'qasper': 128, 'multifieldqa_en': 64, 'hotpotqa': 32, '2wikimqa': 32, 'musique': 32,
          'gov_report': 512, 'qmsum': 512, 'multi_news': 512, 'trec': 64, 'triviaqa': 32, 'samsum': 128,
          'passage_count': 32, 'passage_retrieval_en': 32, 'lcc': 64, 'repobench-p': 64}
RAW = ('trec', 'triviaqa', 'samsum', 'lsht', 'lcc', 'repobench-p')  # pred.py: no chat template for these


def render(tokenizer, task, prompt, tail):
    """Token IDs of the final input and the positions of the tail (question + answer prefix)."""
    if task in RAW:
        text, offset, special, shown = prompt, 0, True, prompt
    else:
        text = tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        # Some chat templates (Llama 3.1) trim the message: locate the trimmed prompt.
        shown = prompt if prompt in text else prompt.strip()
        offset, special = text.index(shown), False
    encoded = tokenizer(text, add_special_tokens=special, return_offsets_mapping=True)
    lead = len(prompt) - len(prompt.lstrip()) if shown is not prompt else 0
    begin, end = offset + len(prompt) - len(tail) - lead, offset + len(shown)
    positions = [i for i, (a, b) in enumerate(encoded['offset_mapping']) if b > begin and a < end]
    if not positions:
        raise ValueError('Empty question')
    return encoded['input_ids'], positions


def prepare(tokenizer, task, row, chunk_size):
    tail = row['question'] + row['answer_prefix']
    prompt = row['context'] + tail
    ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
    truncated = len(ids) > INPUT
    if truncated:  # pred.py: keep equal halves of the tokenized prompt
        half = INPUT // 2
        prompt = tokenizer.decode(ids[:half], skip_special_tokens=True, clean_up_tokenization_spaces=False) + \
            tokenizer.decode(ids[-half:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not prompt.endswith(tail):
            raise ValueError('Truncation removed the question')
    token_ids, positions = render(tokenizer, task, prompt, tail)
    return dict(token_ids=token_ids, question_positions=positions, prompt_sha256=fingerprint(token_ids),
                boundaries=boundaries(len(token_ids), positions[0], chunk_size), truncated=truncated)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, required=True)
    parser.add_argument('--window', type=int, default=INPUT + 2048, help='engine window to validate against')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("CPU preparation requires CUDA_VISIBLE_DEVICES=''")
    from transformers import AutoTokenizer
    args.model, args.output = args.model.resolve(), args.output.resolve()
    model_profile(args.model)
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config_hash = file_hash(args.model / 'config.json')
    manifest, single, classes, lengths = [], [], {}, []
    table = [json.loads(line) for line in args.data.read_text().splitlines()]
    for task in TASKS:
        rows = [r for r in table if r['task'] == task]
        classes[task] = rows[0]['all_classes']
        for index, row in enumerate(rows):
            prompt_id = f'{task}-{index:03d}'
            references = [a for a in row['answers'] if a.strip()]
            if not references:
                raise ValueError(f'{prompt_id} has no reference answer')
            try:
                sample = prepare(tokenizer, task, row, args.chunk_size)
            except ValueError as error:
                if 'too short' not in str(error) and 'No reusable context' not in str(error):
                    raise
                single.append(dict(id=prompt_id, reason=str(error)))
                continue
            sample.update(chunk_size=args.chunk_size, layout='plain', thinking=False, max_output_tokens=MAXLEN[task],
                          model_config_sha256=config_hash, task=task, source_row=index, source_id=row['_id'])
            validate_sample(sample, args.window, args.chunk_size)
            relative = f'samples/{task}/{index:03d}.json'
            atomic_json(args.output / relative, sample)
            manifest.append(dict(id=prompt_id, prepared=relative, subtask=task, references=references,
                                 scoring='contains_any'))
            lengths.append(len(sample['token_ids']))
        print(f'{task}: {len(rows)} rows', flush=True)
    # Interleave tasks so that every shard (rows index % shards) covers every task.
    by_task = [[m for m in manifest if m['subtask'] == t] for t in TASKS]
    order = [m for group in zip(*(g + [None] * (max(map(len, by_task)) - len(g)) for g in by_task))
             for m in group if m is not None]
    (args.output / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in order))
    atomic_json(args.output / 'single_chunk.json', single)
    atomic_json(args.output / 'classes.json', classes)
    atomic_json(args.output / 'preparation.json', dict(
        samples=len(manifest), single_chunk=len(single), chunk_size=args.chunk_size, input_limit=INPUT,
        window=args.window, min_input_tokens=min(lengths), max_input_tokens=max(lengths),
        mean_input_tokens=sum(lengths) / len(lengths), data=file_hash(args.data), model=str(args.model),
        model_config=config_hash, max_output_tokens=MAXLEN, raw_prompt_tasks=list(RAW),
        prepare_code=file_hash(Path(__file__))))
    print(json.dumps(dict(samples=len(manifest), single_chunk=len(single))))


if __name__ == '__main__':
    main()
