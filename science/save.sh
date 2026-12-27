#!/usr/bin/env bash
set -eu
cd "$1"
printf '%s' "${GPUQ_CHECKPOINT:?}" > checkpoint.pending
mv checkpoint.pending checkpoint.request
for ((i=0;i<150;i++)); do
    if [[ -s "$GPUQ_CHECKPOINT" && ! -f checkpoint.request ]] &&
        [[ $(cat checkpoint.served) == "$GPUQ_CHECKPOINT" ]]; then
        exit 0
    fi
    sleep 2
done
exit 1
