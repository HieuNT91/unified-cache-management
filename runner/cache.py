"""UCM 0.3.0 NFS-store readiness checks for one prompt's chunks (outside the measured TTFT)."""
import json
import time


def verify_cache(args, chunks):
    """Check every expected block and TP shard in this UCM 0.3.0 NFS store; chunks are (seed, tokens) pairs.

    UCM's scheduler looks up rank 0 only. File sizes are also checked to catch
    incomplete writes. This verifies availability, not tensor correctness.
    """
    config = json.loads((args.model_path / "config.json").read_text())
    kv_heads = config.get("num_key_value_heads", config["num_attention_heads"])
    head_dim = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    expected_bytes = 64 * max(1, kv_heads // args.tensor_parallel_size) * head_dim * 2 * 2 * config["num_hidden_layers"]
    from runner.identity import BlockHasher, block_keys, shard_name
    identity = str(args.model_path)
    tp = args.tensor_parallel_size
    hasher = BlockHasher(identity, tp, 0)
    keys = {key for seed, tokens in chunks for key in block_keys(hasher, tokens, seed)}
    missing = []
    for key in keys:
        for rank in range(tp):
            name = shard_name(key, identity, tp, rank)
            path = args.cache_dir / "kv" / name[:8] / name
            if not path.is_file() or path.stat().st_size != expected_bytes:
                missing.append((rank, name))
    if missing:
        raise RuntimeError(f"Cache incomplete: {len(missing)}/{len(keys) * tp} shards missing or wrong size; examples={missing[:3]}")
    return {"expected_unique_blocks": len(keys), "verified_shards": len(keys) * tp,
            "bytes_per_shard": expected_bytes, "complete": True}



def wait_for_cache(args, chunks, clock=time.monotonic, sleep=time.sleep):
    """Wait for asynchronous dumps to finish, outside the measured TTFT."""
    started = clock()
    while True:
        try:
            result = verify_cache(args, chunks)
            result['readiness_wait_seconds'] = clock() - started
            return result
        except RuntimeError as error:
            if not str(error).startswith('Cache incomplete:'):
                raise
            remaining = args.cache_ready_timeout_seconds - (clock() - started)
            if remaining <= 0:
                raise RuntimeError(f'Cache readiness timed out: {error}') from error
            sleep(min(0.25, remaining))
