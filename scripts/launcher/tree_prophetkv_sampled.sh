#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
usage() {
  echo "Usage: bash $0 a800|l20 start|configure|status|status_same_count|stop|resume" >&2
  exit 2
}
[[ $# == 2 ]] || usage
case "$1" in
  a800) launcher=a800_longbench_tree_prophetkv.sh ;;
  l20) launcher=l20_ruler_thinking_tree_prophetkv.sh ;;
  *) usage ;;
esac
case "$2" in
  status) command=status-breakdown ;;
  configure|start|status_same_count|stop|resume) command=$2 ;;
  *) usage ;;
esac

# Use the same fixed targets for launch, reporting and stop even if a shell
# still exports another experiment's environment.
export UCM_ENV_FILE="$root/config/.env.$1.tree-prophetkv-sampled.example"
set -a
source "$UCM_ENV_FILE"
set +a
exec bash "$root/scripts/launcher/$launcher" "$command" --sampled-4096 --tree-method tree-prophetkv
