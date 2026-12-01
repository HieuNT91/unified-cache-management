#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# != 2 ]]; then
  echo "Usage: bash $0 a800|l20 configure|detach|resume|resume-seed0|status|status_same_count|stop" >&2
  exit 2
fi
case "$1" in
  a800) launcher=a800_longbench_tree_prophetkv.sh ;;
  l20) launcher=l20_ruler_thinking_tree_prophetkv.sh ;;
  *) echo "Expected a800 or l20" >&2; exit 2 ;;
esac
export UCM_ENV_FILE="${UCM_ENV_FILE:-$root/config/.env.$1.tree-greedy2048.example}"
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
  configure|detach|resume|stop)
    exec bash "$root/scripts/launcher/$launcher" "$2" --greedy-2048
    ;;
  *) echo "Unknown command: $2" >&2; exit 2 ;;
esac
