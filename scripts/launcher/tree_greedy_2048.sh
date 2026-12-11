#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
profile=tree-greedy2048
generation=--greedy-2048
if [[ $# == 3 && $3 == --treekv-qc ]]; then
  profile=treekv-qc-greedy2048
elif [[ $# == 3 && $3 == --treekv-qc-4096 ]]; then
  profile=treekv-qc-greedy4096
  generation=--greedy-4096
elif [[ $# != 2 ]]; then
  echo "Usage: bash $0 a800|l20 start|configure|detach|resume|resume-seed0|status|status_same_count|stop" >&2
  exit 2
fi
case "$1" in
  a800) launcher=a800_longbench_tree_prophetkv.sh ;;
  l20) launcher=l20_ruler_thinking_tree_prophetkv.sh ;;
  *) echo "Expected a800 or l20" >&2; exit 2 ;;
esac
export UCM_ENV_FILE="${UCM_ENV_FILE:-$root/config/.env.$1.$profile.example}"
source "$root/scripts/launcher/server_env.sh"
ucm_load_server_env "$root"
case "$2" in
  status|status_same_count)
    report=experiment_task_breakdown.py
    [[ "$2" == status ]] || report=experiment_same_count.py
    exec env CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" "$root/scripts/$report" "$EXPERIMENT_DIR"
    ;;
  resume-seed0)
    [[ "$1" == a800 ]] || { echo "resume-seed0 requires A800 LongBench v2" >&2; exit 2; }
    exec env CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" "$root/scripts/tree_prophetkv_data.py" resume-seed0 --root "$EXPERIMENT_DIR"
    ;;
  start|configure|detach|resume|stop)
    method_args=()
    if [[ $profile == treekv-qc-greedy* ]]; then
      method_args=(--tree-method treekv_qc)
      if [[ $generation == --greedy-2048 ]]; then
        method_args+=(--baseline-source "${BASELINE_DIR:?Set the original greedy run directory}")
        PREPARED_FROM=$BASELINE_DIR
      fi
      if [[ $2 != stop && -z ${PREPARED_DIR:-} ]]; then
        PREPARED_DIR=$("$PYTHON_BIN" -c 'import json, sys; from pathlib import Path; print(json.loads((Path(sys.argv[1])/"settings.json").read_text())["prepared"])' "${PREPARED_FROM:?Set the run containing the prepared input path}")
        export PREPARED_DIR
      fi
    fi
    exec bash "$root/scripts/launcher/$launcher" "$2" "$generation" "${method_args[@]}"
    ;;
  *) echo "Unknown command: $2" >&2; exit 2 ;;
esac
