#!/usr/bin/env bash
# One GPU worker over a shared queue of sweep shards.
#
#   scripts/queue_worker.sh QUEUE ROOT GPU_UUID [TP]
#
# QUEUE has one shard per line: "<name> <sweep arguments>" (blank lines and # comments are skipped); the
# arguments may use shell variables exported by the launcher ($QWEN, $LLAMA, $PREP, ...). Every shard writes to
# ROOT/<name>. A worker claims a shard by creating ROOT/.claims/<name> (atomic mkdir), so several workers can share
# one queue; a claimed shard is never started twice. The outcome goes to ROOT/.state/{done,failed}/<name> and the
# log to ROOT/_logs/<name>.log. A failed shard keeps its output: inspect it, move it to ROOT/_quarantine_*, remove
# its claim and marker, and a worker will run it again.
set -u
queue=$1 root=$2 gpu=$3 tp=${4:-1}
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/.claims" "$root/.state/done" "$root/.state/failed" "$root/_logs"
while true; do
    claimed=
    while read -r name rest; do
        [[ -z "$name" || "$name" == \#* ]] && continue
        mkdir -p "$root/.claims/$(dirname "$name")"
        if mkdir "$root/.claims/$name" 2>/dev/null; then claimed=$name; args=$rest; break; fi
    done < "$queue"
    [[ -z "$claimed" ]] && { echo "$(date '+%F %T') queue empty"; exit 0; }
    log="$root/_logs/$claimed.log"; mkdir -p "$(dirname "$log")" "$root/.state/done/$(dirname "$claimed")" \
        "$root/.state/failed/$(dirname "$claimed")"
    echo "$gpu $(hostname) $$ $(date '+%F %T')" > "$root/.claims/$claimed/owner"
    echo "$(date '+%F %T') start $claimed on $gpu"
    eval "set -- $args"
    if CUDA_VISIBLE_DEVICES=$gpu bash "$here/run.sh" sweep "$@" --tp "$tp" --output "$root/$claimed" > "$log" 2>&1; then
        touch "$root/.state/done/$claimed"; echo "$(date '+%F %T') done $claimed"
    else
        touch "$root/.state/failed/$claimed"; echo "$(date '+%F %T') FAILED $claimed"
    fi
done
