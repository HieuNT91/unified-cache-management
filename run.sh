#!/usr/bin/env bash
# Entry point: run.sh sweep ARGS... (see runner/sweep.py --help).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT"
export ENABLE_SPARSE=TRUE VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN
export PLATFORM=cuda VLLM_USE_REROPE=0
[[ "${1:-}" == sweep ]] || { echo "usage: run.sh sweep ARGS..." >&2; exit 2; }
shift
exec "${PYTHON_BIN:-python3}" -m runner.sweep "$@"
