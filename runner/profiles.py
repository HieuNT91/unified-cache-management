"""Supported checkpoints; importable without CUDA.

A profile fixes what must not vary silently between runs of one model: the decoder depth and width (to recognise
the checkpoint), the vLLM model class, the RoPE regime and the default engine window. Qwen3-32B keeps the original
YaRN 4x (32768 -> 131072) setting. Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct run on their native RoPE tables
(262144 and 131072 positions), with no rope override.
"""
import json
from pathlib import Path

PROFILES = {
    'qwen3-32b': dict(model_type='qwen3', model_class='Qwen3Model', num_hidden_layers=64, hidden_size=5120,
                      window=131072, transfer_buffers=2048,
                      rope=dict(rope_type='yarn', factor=4.0, original_max_position_embeddings=32768)),
    # 1152 pinned 9 MiB transfer buffers (10.1 GiB per process) hold one full 64K-context load; the UCM default
    # of 4096 pins 36 GiB per process. Longer prompts: raise --max-model-len and --transfer-buffers together.
    'qwen3-4b-instruct-2507': dict(model_type='qwen3', model_class='Qwen3Model', num_hidden_layers=36,
                                   hidden_size=2560, max_position_embeddings=262144, window=73728,
                                   transfer_buffers=1152, rope=None),
    'llama-3.1-8b-instruct': dict(model_type='llama', model_class='LlamaModel', num_hidden_layers=32,
                                  hidden_size=4096, max_position_embeddings=131072, window=73728,
                                  transfer_buffers=1152, rope=None),
}


def profile_of(config):
    """Match an HF config dict (or object) to exactly one supported profile."""
    get = config.get if isinstance(config, dict) else (lambda k, d=None: getattr(config, k, d))
    if get('quantization_config'):
        raise ValueError('Use an unquantized checkpoint')
    for name, profile in PROFILES.items():
        if (get('model_type'), get('num_hidden_layers'), get('hidden_size')) != (
                profile['model_type'], profile['num_hidden_layers'], profile['hidden_size']):
            continue
        native = profile.get('max_position_embeddings')
        if native is not None and get('max_position_embeddings') != native:
            continue
        return name, profile
    raise ValueError('Unsupported checkpoint; supported profiles: ' + ', '.join(PROFILES))


def model_profile(model):
    return profile_of(json.loads((Path(model) / 'config.json').read_text()))
