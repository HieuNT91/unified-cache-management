"""Mean query of a model per layer and head: the null reader of treekv_qc. Run once per model, outside any benchmark.

A head's query splits as q = mu + delta: mu is shared by every reader, delta carries what this reader looks for. mu is
the mean query (after q_norm on Qwen3, before RoPE) over about 66k tokens of generic text. The text,
runner/null_mu/calibration_text.jsonl, is the first 1000 task definitions and inputs of our Natural Instructions
extract; it belongs to no benchmark of this repository.

    python -m runner.calibrate_null_mu MODEL_DIR [--device cpu|cuda|auto] [--dtype float32|bfloat16]

writes runner/null_mu/PROFILE.pt = {'mu': float32 [layers, heads, head_dim], 'tokens', 'seq', 'skip', 'source'}.
"""
import argparse
import json
from pathlib import Path

import torch

from runner.config import NULL_MU
from runner.profiles import model_profile

TEXT = NULL_MU / 'calibration_text.jsonl'


def sequences(encode, texts, tokens, seq, skip):
    """The texts joined by blank lines, cut into sequences of seq tokens that hold at least `tokens` counted ones."""
    count = -(-tokens // (seq - skip))
    ids = []
    for text in texts:
        ids += encode(text + '\n\n')
        if len(ids) >= count * seq:
            return [ids[i * seq:(i + 1) * seq] for i in range(count)]
    raise ValueError(f'The text holds {len(ids)} tokens, {count * seq} are needed')


def mean_queries(model, batches, skip):
    """Mean pre-RoPE query [layers, heads, head_dim] over every position but the first `skip` of each sequence, whose
    queries are those of the start of a text."""
    cfg = model.config
    heads = cfg.num_attention_heads
    dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // heads
    total = torch.zeros(cfg.num_hidden_layers, heads, dim, dtype=torch.float64)
    hooks = []
    for i, layer in enumerate(model.model.layers):
        def add(module, inputs, output, i=i):
            total[i] += output.reshape(-1, heads, dim)[skip:].double().sum(0).cpu()
        a = layer.self_attn
        hooks.append((a.q_norm if hasattr(a, 'q_norm') else a.q_proj).register_forward_hook(add))
    count = 0
    with torch.inference_mode():
        for n, ids in enumerate(batches, 1):
            model.model(torch.tensor([ids], device=model.get_input_embeddings().weight.device), use_cache=False)
            count += len(ids) - skip
            print(f'{n}/{len(batches)} sequences', flush=True)
    for hook in hooks:
        hook.remove()
    return (total / count).float(), count


def main():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--text', type=Path, default=TEXT, help='JSON lines with a "text" field')
    parser.add_argument('--output', type=Path, help='default: runner/null_mu/PROFILE.pt')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='cpu',
                        help='auto spreads the model over the visible GPUs (needs the accelerate package)')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    parser.add_argument('--tokens', type=int, default=65536)
    parser.add_argument('--seq', type=int, default=2048)
    parser.add_argument('--skip', type=int, default=32, help='leading positions of each sequence left out')
    args = parser.parse_args()
    profile, spec = model_profile(args.model)
    config = AutoConfig.from_pretrained(args.model)
    if spec['rope'] is not None:  # the RoPE regime the engine runs this checkpoint with
        config.rope_scaling = dict(spec['rope'])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.text) as f:
        texts = [json.loads(line)['text'] for line in f]
    batches = sequences(lambda t: tokenizer.encode(t, add_special_tokens=False), texts, args.tokens, args.seq, args.skip)
    placement = dict(device_map='auto') if args.device == 'auto' else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, torch_dtype=getattr(torch, args.dtype),
                                                 **placement).eval()
    if args.device == 'cuda':
        model.cuda()
    mu, count = mean_queries(model, batches, args.skip)
    if not torch.isfinite(mu).all():
        raise RuntimeError('Non-finite mean query')
    output = args.output or NULL_MU / f'{profile}.pt'
    torch.save(dict(mu=mu, tokens=count, seq=args.seq, skip=args.skip, source=args.text.name), output)
    print(f'saved {output} {tuple(mu.shape)}, {count} tokens')


if __name__ == '__main__':
    main()
