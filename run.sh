#!/usr/bin/env bash
set -euo pipefail

# Hardware defaults match the L20 RULER and A800 LongBench 0412 runs.
MODEL_NAME="Qwen3-32B"
TP=2                               # Supported: 1, 2 or 4
CHUNK_SIZE=4096                     # 4096 or 2048
GPU_MEMORY_UTILIZATION=0.95         # Increase only if measured KV capacity needs it
RUN_NAME="adatree-v1.3"
RULER_SAMPLES_PER_TASK=500
PREPARATION_SEED=42
LONGBENCH_ANSWER_SEEDS=(0)
# Greedy generation: at most 2048 thinking tokens and 3000 total output tokens.

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$CODE_ROOT/scripts/launcher/server_env.sh"
ucm_load_server_env "$CODE_ROOT"
command="${1:?Usage: run.sh configure|start|resume|stop|status DATASET}"
dataset="${2:?Dataset must be ruler or longbench-v2}"
shift 2
scope=--followup-nocache
if [[ ${1:-} == --cached-only ]]; then
  scope=--cached-only
  shift
fi
[[ $# == 0 ]] || { echo 'Expected command, dataset and optional --cached-only.' >&2; exit 2; }
[[ "$MODEL_NAME" == Qwen3-32B ]] || { echo 'This run supports Qwen3-32B only.' >&2; exit 2; }
[[ "$CHUNK_SIZE" == 4096 || "$CHUNK_SIZE" == 2048 ]] || { echo 'CHUNK_SIZE must be 4096 or 2048.' >&2; exit 2; }
case "$dataset" in
  ruler)
    prepared="${RULER_PREPARED:-}"
    prefix=/data/jh
    reference="$prefix/unified-cache-management/outputs/ruler-l20-tp2-thinking-tree-prophetkv-chunk4096-greedy2048-total3000-500-v1/settings.json"
    number_gpus=${NUMBER_GPUS:-10}
    seeds=() ;;
  longbench-v2)
    prepared="${LONGBENCH_PREPARED:-}"
    prefix=/mnt/sde/jh
    reference="$prefix/projects/unified-cache-management/.results/longbench-v2-a800-tp2-tree-prophetkv-chunk4096-greedy2048-total3000-v1/settings.json"
    number_gpus=${NUMBER_GPUS:-4}
    seeds=(--answer-seeds "${LONGBENCH_ANSWER_SEEDS[@]}") ;;
  *) echo 'Dataset must be ruler or longbench-v2.' >&2; exit 2 ;;
esac
python_command=("${PYTHON_BIN:-$prefix/envs/ucm/bin/python}")
[[ -z "${PYTHON_WRAPPER:-}" ]] || python_command=("$PYTHON_WRAPPER" "${python_command[@]}")
export PYTHONPATH="$CODE_ROOT" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_label="$RUN_NAME/$dataset/chunk$CHUNK_SIZE"
if [[ "$dataset" == longbench-v2 ]]; then
  seed_label="$(IFS=-; echo "${LONGBENCH_ANSWER_SEEDS[*]}")"
  run_label="$run_label-seeds-$seed_label"
fi
result="${RESULTS_DIR:-$CODE_ROOT/results}/$run_label"
if [[ "$command" == status ]]; then
  exec "${python_command[@]}" "$CODE_ROOT/status.py" "$result"
fi
if [[ "$command" == stop ]]; then
  exec "${python_command[@]}" "$CODE_ROOT/scripts/collection/run_controller.py" stop --root "$result"
fi
case "$command" in configure|start|resume|stop) ;; *) echo 'Unknown run command.' >&2; exit 2 ;; esac
if [[ -z "$prepared" || -z "${GPU_UUIDS:-}" || -z "${MODEL_PATH:-}" ]]; then
  reference="${SETTINGS_0412:-$reference}"
  [[ -r "$reference" ]] || { echo "Missing $reference; set the prepared, model and GPU paths in config/.env" >&2; exit 2; }
  saved=$("${python_command[@]}" -c '
import json, sys
with open(sys.argv[1]) as f:
    run = json.load(f)
if run["dataset"] != sys.argv[2]:
    raise SystemExit("0412 settings belong to a different dataset")
print(run["prepared"], run["model"], ",".join(gpu for group in run["groups"] for gpu in group), sep="\n")
' "$reference" "$dataset")
  mapfile -t paths <<< "$saved"
  prepared=${prepared:-${paths[0]}}
  MODEL_PATH=${MODEL_PATH:-${paths[1]}}
  GPU_UUIDS=${GPU_UUIDS:-${paths[2]}}
fi
exec "${python_command[@]}" "$CODE_ROOT/scripts/collection/run_controller.py" "$command" \
  --adatree-v1 "$scope" \
  --dataset "$dataset" --root "$result" --model "${MODEL_PATH:?Set MODEL_PATH in config/.env}" \
  --prepared "${prepared:?Set RULER_PREPARED or LONGBENCH_PREPARED in config/.env}" \
  --cache-root "${CACHE_ROOT:-$CODE_ROOT/.cache/run}/$run_label" \
  --devices "${GPU_UUIDS:?Set explicit GPU_UUIDS in config/.env}" --tp "$TP" --number-gpus "$number_gpus" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --kv-chunk-size "$CHUNK_SIZE" \
  --samples-per-task "$RULER_SAMPLES_PER_TASK" --seed "$PREPARATION_SEED" \
  "${seeds[@]}" --percentages 5 20 60
