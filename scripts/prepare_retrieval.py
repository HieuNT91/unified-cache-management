#!/usr/bin/env python3
"""Prepare retrieval-augmented QA in the document layout (one reusable chunk per retrieved passage) for `run.sh sweep
--chunk-size 0`.

  CUDA_VISIBLE_DEVICES='' python scripts/prepare_retrieval.py BENCH --data D --model M --output OUT [--samples N]

BENCH:
  longbench  LongBench v1 hotpotqa, 2wikimqa, musique (all 200 rows each), the official prompt (pred.py, chat template,
             dataset2maxlen); each 'Passage i:' is a chunk (the KV-reuse setup of CacheBlend, EPIC, InfoFlow KV).
             D = the LongBench v1 JSONL (scripts/longbench_v1_jsonl.py). Scored by collect.py --longbench-v1.
  litm       NQ-Open of Lost in the Middle (nelson-liu/lost-in-the-middle qa_data): Contriever-msmarco top distractors
             with the gold passage inserted at a fixed index. D = the directory of nq-open-*_total_documents_gold_at_*
             .jsonl.gz; the same N questions (seed 0) at every (documents, gold index) file present. The authors'
             qa.prompt and 'Document [i](Title: t) text' lines, wrapped in the model's chat template; 100 new tokens;
             best_subspan_em (answer cut at the first newline).
  helmet     HELMET RAG (princeton-nlp/HELMET data/kilt): NQ, TriviaQA, PopQA (gold at 6 depths) and HotpotQA (3
             permutations), the authors' prompt (no chat template, 2 demonstrations of 3 passages), 20 new tokens,
             substring exact match. D = data/kilt; --length picks k (16K: 105, 32K: 220, 64K: 440 passages). The 100
             questions sampled as eval.py does (random.seed(42) over the sorted keys), all their depths.

Chunk boundaries: KV blocks are 64 tokens, so each passage start is rounded down to a multiple of 64
(runner.layout.document_boundaries); a chunk may begin with up to 63 tokens of the previous passage. Chunk 0, the
exact prefix, holds the instruction (and HELMET's demonstrations); it is at least one block, so a shorter instruction
takes the head of passage 1 (never the whole passage) with it. The fresh suffix holds the question and at least the last 256 tokens, as in the plain layout.
OUT/alignment.json reports how far chunk starts are from passage starts.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.common import atomic_json, file_hash, fingerprint
from runner.config import validate_sample
from runner.layout import BLOCK, document_boundaries
from runner.profiles import model_profile

LONGBENCH = ('hotpotqa', '2wikimqa', 'musique')
LONGBENCH_MAXLEN = 32
LITM_PROMPT = ('Write a high-quality answer for the given question using only the provided search results (some of which '
               'might be irrelevant).\n\n{search_results}\n\nQuestion: {question}\nAnswer:')
HELMET_K = {16384: 105, 32768: 220, 65536: 440}
HELMET_TASKS = {'nq': ('nq-dev-multikilt_1000_k{k}_dep6.jsonl', 'nq-train-multikilt_1000_k3_dep6.jsonl'),
                'triviaqa': ('triviaqa-dev-multikilt_1000_k{k}_dep6.jsonl', 'triviaqa-train-multikilt_1000_k3_dep6.jsonl'),
                'popqa': ('popqa_test_1000_k{k}_dep6.jsonl', 'popqa_test_1000_k3_dep6.jsonl'),
                'hotpotqa': ('hotpotqa-dev-multikilt_1000_k{k}_dep3.jsonl', 'hotpotqa-train-multikilt_1000_k3_dep3.jsonl')}
HELMET_USER = ('Use the given documents to write a concise and short answer to the question. Write your answer in the '
               'following format:\nAnswer: [answer]\n\n{demos}{context}\n\nQuestion: {question}')


def render(tokenizer, chat, prompt, starts, tail):
    """Token IDs of the final input, the positions of the tail and the token index of each passage start (character
    offsets into `prompt`)."""
    if chat:
        text = tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        if prompt not in text:
            raise ValueError('The chat template changed the prompt')
        offset, special = text.index(prompt), False
    else:
        text, offset, special = prompt, 0, True
    encoded = tokenizer(text, add_special_tokens=special, return_offsets_mapping=True)
    spans = encoded['offset_mapping']
    begin, end = offset + len(prompt) - len(tail), offset + len(prompt)
    positions = [i for i, (a, b) in enumerate(spans) if b > begin and a < end]
    tokens = []
    for s in starts:  # the first token that ends after the passage's first character
        c = offset + s
        tokens.append(next(i for i, (a, b) in enumerate(spans) if b > c))
    return encoded['input_ids'], positions, tokens


def build(tokenizer, chat, prompt, starts, tail):
    ids, positions, tokens = render(tokenizer, chat, prompt, starts, tail)
    # Chunk 0 is at least one block: a short instruction takes the head of passage 1 with it, never the whole passage.
    bounds = document_boundaries(len(ids), positions[0], [max(tokens[0], BLOCK)] + tokens[1:])
    return dict(token_ids=ids, question_positions=positions, prompt_sha256=fingerprint(ids), boundaries=bounds,
                passage_starts=tokens), tokens


def longbench_items(args):
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    for task in LONGBENCH:
        for index, row in enumerate(r for r in rows if r['task'] == task):
            if args.samples and index >= args.samples:
                break
            tail = row['question'] + row['answer_prefix']
            prompt = row['context'] + tail
            starts = [m.start(1) for m in re.finditer(r'(?:^|\n)(Passage \d+:\n)', row['context'])]
            yield (f'{task}-{index:03d}', task, prompt, starts, tail, True, LONGBENCH_MAXLEN,
                   [a for a in row['answers'] if a.strip()], 'contains_any', dict(source_row=index, source_id=row['_id']))


def litm_items(args):
    files = sorted(args.data.glob('nq-open-*_total_documents_gold_at_*.jsonl.gz'),
                   key=lambda f: tuple(map(int, re.findall(r'\d+', f.name))))
    if not files:
        raise FileNotFoundError(args.data)
    chosen = None
    for f in files:
        n, g = map(int, re.findall(r'nq-open-(\d+)_total_documents_gold_at_(\d+)', f.name)[0])
        rows = [json.loads(line) for line in gzip.open(f, 'rt')]
        if chosen is None:
            chosen = sorted(random.Random(0).sample(range(len(rows)), args.samples or len(rows)))
            questions = [rows[i]['question'] for i in chosen]
        if [rows[i]['question'] for i in chosen] != questions:
            raise ValueError('Lost in the Middle files disagree on question order')
        for i in chosen:
            row = rows[i]
            if [c.get('isgold', False) for c in row['ctxs']].index(True) != g or len(row['ctxs']) != n:
                raise ValueError(f'{f.name}: gold is not at index {g}')
            lines = [f'Document [{j + 1}](Title: {c["title"]}) {c["text"]}' for j, c in enumerate(row['ctxs'])]
            head = LITM_PROMPT.split('{search_results}')[0]
            starts, cursor = [], len(head)
            for line in lines:
                starts.append(cursor); cursor += len(line) + 1
            tail = f'Question: {row["question"]}\nAnswer:'
            prompt = LITM_PROMPT.format(search_results='\n'.join(lines), question=row['question'])
            if not prompt.endswith(tail):
                raise ValueError('Unexpected Lost in the Middle prompt')
            yield (f'nq{n}g{g:02d}-{i:04d}', f'nq{n}_gold{g:02d}', prompt, starts, tail, True, 100, row['answers'],
                   'subspan_em', dict(source_row=i, documents=n, gold_index=g))


def helmet_items(args):
    k = HELMET_K[args.length]
    for task, (test_name, demo_name) in HELMET_TASKS.items():
        rows = [json.loads(line) for line in (args.data / test_name.format(k=k)).open()]
        demos = [json.loads(line) for line in (args.data / demo_name).open()]
        key = lambda r: r.get('id', r['question'])
        keys = sorted({key(r) for r in rows})
        random.seed(42)  # eval.py: random.sample over the sorted unique keys, then every row of those keys
        picked = set(random.sample(keys, min(args.samples or 100, len(keys))))
        for index, row in enumerate(r for r in rows if key(r) in picked):
            # data.py load_qa: 2 demonstrations, shuffled with a seed from the question key, duplicates dropped,
            # the test question itself excluded (PopQA draws demonstrations from its test file).
            seed = int(hashlib.sha256(str(key(row)).encode()).hexdigest(), 16) % 2 ** 31
            pool = [d for d in demos if d['question'] != row['question']]
            random.Random(seed).shuffle(pool)
            shots, seen = [], set()
            for d in pool:
                if d['question'] in seen:
                    continue
                seen.add(d['question']); shots.append(d)
                if len(shots) == 2:
                    break
            passage = lambda c: f'Document (Title: {c["title"]}): {c["text"]}'
            demo_text = ''.join('\n\n'.join(passage(c) for c in d['ctxs']) + f'\n\nQuestion: {d["question"]}\nAnswer: '
                                f'{d["answers"][0]}' + '\n\n' for d in shots)
            texts = [passage(c) for c in row['ctxs']]
            head = HELMET_USER.split('{demos}')[0] + demo_text
            starts, cursor = [], len(head)
            for t in texts:
                starts.append(cursor); cursor += len(t) + 2
            prompt = HELMET_USER.format(demos=demo_text, context='\n\n'.join(texts), question=row['question']) + \
                '\nAnswer:'
            tail = f'Question: {row["question"]}\nAnswer:'
            yield (f'{task}-{index:03d}', task, prompt, starts, tail, False, 20, row['answers'], 'subspan_em',
                   dict(source_row=index, depth=row.get('depth'), passages=len(texts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bench', choices=('longbench', 'litm', 'helmet'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=0, help='questions per task/file (0: the benchmark default)')
    parser.add_argument('--length', type=int, choices=sorted(HELMET_K), help='HELMET input length')
    parser.add_argument('--window', type=int, default=73728, help='engine window to validate against')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError("CPU preparation requires CUDA_VISIBLE_DEVICES=''")
    if (args.bench == 'helmet') != (args.length is not None):
        raise ValueError('--length is for helmet only, and required there')
    from transformers import AutoTokenizer
    args.model, args.output = args.model.resolve(), args.output.resolve()
    model_profile(args.model)
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config_hash = file_hash(args.model / 'config.json')
    items = dict(longbench=longbench_items, litm=litm_items, helmet=helmet_items)[args.bench](args)
    manifest, lengths, offsets, chunks, skipped = [], [], [], [], []
    for prompt_id, task, prompt, starts, tail, chat, maxlen, references, scoring, extra in items:
        references = [r for r in references if r.strip()]
        if not references:
            raise ValueError(f'{prompt_id} has no reference answer')
        try:
            sample, tokens = build(tokenizer, chat, prompt, starts, tail)
        except ValueError as error:
            if 'too short' not in str(error) and 'No reusable context' not in str(error):
                raise
            skipped.append(dict(id=prompt_id, reason=str(error)))
            continue
        b = sample['boundaries']
        sample.update(chunk_size=0, layout='document', thinking=False, max_output_tokens=maxlen,
                      model_config_sha256=config_hash, task=task, chat_template=chat, **extra)
        validate_sample(sample, args.window, 0)
        relative = f'samples/{task}/{prompt_id}.json'
        atomic_json(args.output / relative, sample)
        manifest.append(dict(id=prompt_id, prepared=relative, subtask=task, references=references, scoring=scoring))
        lengths.append(len(sample['token_ids']))
        chunks.append(len(b) - 3)
        offsets += [t - t // BLOCK * BLOCK for t in tokens if b[1] <= t < b[-2]]
    tasks = list(dict.fromkeys(m['subtask'] for m in manifest))
    by_task = [[m for m in manifest if m['subtask'] == t] for t in tasks]
    order = [m for group in zip(*(g + [None] * (max(map(len, by_task)) - len(g)) for g in by_task))
             for m in group if m is not None]
    (args.output / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in order))
    atomic_json(args.output / 'skipped.json', skipped)
    atomic_json(args.output / 'alignment.json', dict(
        passages=len(offsets), mean_tokens_from_previous_passage=sum(offsets) / max(1, len(offsets)),
        exact_passage_starts=sum(o == 0 for o in offsets), mean_reused_chunks=sum(chunks) / len(chunks)))
    atomic_json(args.output / 'preparation.json', dict(
        bench=args.bench, samples=len(manifest), skipped=len(skipped), tasks=tasks, length=args.length,
        window=args.window, min_input_tokens=min(lengths), max_input_tokens=max(lengths),
        mean_input_tokens=sum(lengths) / len(lengths), data=str(args.data), model=str(args.model),
        model_config=config_hash, prepare_code=file_hash(Path(__file__))))
    print(json.dumps(dict(samples=len(manifest), skipped=len(skipped), mean_tokens=sum(lengths) / len(lengths),
                          mean_chunks=sum(chunks) / len(chunks))))


if __name__ == '__main__':
    main()
