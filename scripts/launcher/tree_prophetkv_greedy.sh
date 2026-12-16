#!/usr/bin/env bash
set -euo pipefail
generation=--greedy-2048
if [[ ${1:-} == --thinking-4096 ]]; then
  generation=--greedy-4096
  shift
fi
if [[ $# == 4 && $2 == status && $3 == same && $4 == count ]]; then
  set -- "$1" status_same_count
fi
if [[ $# != 2 ]]; then
  echo "Usage: bash $0 [--thinking-4096] a800|l20 start|status|status_same_count|resume|stop" >&2
  exit 2
fi
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/tree_greedy_2048.sh" "$@" "$generation"
