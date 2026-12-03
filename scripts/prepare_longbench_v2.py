#!/usr/bin/env python3
"""Prepare LongBench v2 (503 rows) for `run.sh sweep`: official 0-shot template, middle truncation of the rendered
user prompt to at most 114688 formatted tokens (official pred.py), the model's own chat template, no thinking,
plain layout (runner.layout: nothing inserted, boundaries are metadata).

  CUDA_VISIBLE_DEVICES='' python scripts/prepare_longbench_v2.py --data data.json --model M --chunk-size 4096 \
      --output OUT
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.common import atomic_json, file_hash, fingerprint
from runner.config import validate_sample
from runner.layout import boundaries
from runner.profiles import model_profile

INPUT = 114688


def render(row, template):
    before, separator, after = template.partition('$DOC$')
    if not separator:
        raise ValueError('Missing document placeholder')
    fields = {'$Q$': 'question', **{f'$C_{c}$': f'choice_{c}' for c in 'ABCD'}}
    tail = re.sub(r'\$(?:Q|C_[ABCD])\$', lambda m: row[fields[m[0]]].strip(), after)
    context = row['context'].strip()
    text = before + context + tail
    query_begin = len(before) + len(context) + tail.index('What is the correct answer to this question:')
    query_end = len(before) + len(context) + tail.rindex('\n\nFormat your response')
    return text, text[query_begin:query_end], text[query_begin:]


def layout(tokenizer, content, query, protected, chunk_size):
    # Locate the structurally rendered tail, avoiding a duplicate question in the document.
    if not content.endswith(protected):
        raise ValueError('Middle truncation removed protected question/instruction text')
    begin = len(content) - len(protected)
    text = tokenizer.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    offset = text.index(content)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    positions = [i for i, (a, b) in enumerate(encoded['offset_mapping'])
                 if b > offset + begin and a < offset + begin + len(query)]
    if not positions:
        raise ValueError('Empty question')
    return dict(token_ids=ids, tokens=len(ids), boundaries=boundaries(len(ids), positions[0], chunk_size),
                rendered_user_prompt=content, question_positions=positions, prompt_sha256=fingerprint(ids))


def prepare_prompt(tokenizer, row, template, chunk_size, limit=INPUT):
    content, query, protected = render(row, template)
    original = tokenizer.encode(content, add_special_tokens=False)
    encoded = layout(tokenizer, content, query, protected, chunk_size)
    original_formatted = encoded['tokens']
    half = None
    iterations = 0
    while encoded['tokens'] > limit:
        # Equal beginning/end slices of the rendered user prompt, as in official pred.py.
        # Leave fitting inputs intact. Re-decode, reformat and recount on every reduction.
        excess = encoded['tokens'] - limit
        half = min(len(original) // 2 - 1, limit // 2) if half is None else half - max(1, (excess + 1) // 2)
        if half <= 0:
            raise ValueError('Protected tail cannot fit the input budget')
        kept = original[:half] + original[-half:]
        text = tokenizer.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        encoded = layout(tokenizer, text, query, protected, chunk_size)
        iterations += 1
    spans = [[0, len(original)]] if half is None else [[0, half], [len(original)-half, len(original)]]
    retained = sum(b-a for a,b in spans)
    encoded['truncation'] = dict(truncated=half is not None, original_user_tokens=len(original),
        original_formatted_tokens=original_formatted, final_user_tokens=len(tokenizer.encode(encoded['rendered_user_prompt'], add_special_tokens=False)),
        final_formatted_tokens=encoded['tokens'], retained_source_token_spans=spans,
        removed_source_tokens=len(original)-retained, iterations=iterations,
        source_user_sha256=fingerprint(original), protected_tail=protected)
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='LongBench v2 data.json (503 rows)')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, required=True)
    parser.add_argument('--max-output-tokens', type=int, default=2048)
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
    rows = json.loads(args.data.read_text())
    if len(rows) != 503 or len({row['_id'] for row in rows}) != 503:
        raise ValueError('Expected all 503 distinct LongBench v2 source rows')
    template_path = ROOT / 'scripts/longbench_0shot.txt'
    template = template_path.read_text()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config_hash = file_hash(args.model / 'config.json')
    manifest, lengths, truncated = [], [], 0
    for index, row in enumerate(rows):
        sample = prepare_prompt(tokenizer, row, template, args.chunk_size)
        sample.update(chunk_size=args.chunk_size, layout='plain', thinking=False,
                      max_output_tokens=args.max_output_tokens, model_config_sha256=config_hash, source_row=index,
                      source_id=row['_id'], source_row_sha256=fingerprint(row),
                      source_metadata={k: row[k] for k in ('domain', 'sub_domain', 'difficulty', 'length')})
        validate_sample(sample, args.window, args.chunk_size)
        relative = f'samples/{index:03d}.json'
        atomic_json(args.output / relative, sample)
        manifest.append(dict(id=f'longbench-v2-{index:03d}', prepared=relative,
                             subtask=row['domain'] + ' / ' + row['sub_domain'], references=[row['answer']],
                             scoring='longbench_v2'))
        lengths.append(len(sample['token_ids']))
        truncated += sample['truncation']['truncated']
        if (index + 1) % 50 == 0:
            print(f'Prepared {index + 1}/503', flush=True)
    (args.output / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in manifest))
    summary = dict(samples=503, truncated=truncated, min_input_tokens=min(lengths), max_input_tokens=max(lengths),
                   mean_input_tokens=sum(lengths) / 503, chunk_size=args.chunk_size, layout='plain',
                   window=args.window, input_limit=INPUT, max_output_tokens=args.max_output_tokens,
                   data=file_hash(args.data), template=file_hash(template_path), model=str(args.model),
                   model_config=config_hash, adapter=file_hash(Path(__file__)),
                   layout_code=file_hash(ROOT / 'runner/layout.py'),
                   subtasks=dict(Counter(row['subtask'] for row in manifest)))
    atomic_json(args.output / 'preparation.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'subtasks'}, indent=2))


if __name__ == '__main__':
    main()
