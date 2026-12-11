#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 4 && $2 == status && $3 == same && $4 == count ]]; then
  set -- "$1" status_same_count
fi
if [[ $# != 2 ]]; then
  echo "Usage: bash $0 a800|l20 start|status|status_same_count|resume|stop" >&2
  exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/tree_greedy_2048.sh" "$@" --treekv-qc
