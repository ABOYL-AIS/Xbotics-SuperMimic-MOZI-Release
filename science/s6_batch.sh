#!/usr/bin/env bash
# Run inside a foreground tmux pane, wait for every child even after a failure.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -u
cd "$(dirname "$0")/.."
D=${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench/s6
[[ $# -ge 1 && $# -le 3 ]]
declare -A seen=()
for key in "$@"; do
    [[ $key =~ ^((combo|smooth|gain|rate)_(rev-)?sm|train_(slip|dual)-sm)-(42|123|456)$ ]]
    [[ ! ${seen[$key]+x} ]]
    seen[$key]=1
    p=$D/eval-$key
    [[ ! -e $p && ! -e $p.log && ! -e $p.git_commit.txt && ! -e $p.rc ]]
    if [[ $key == train_* ]]; then
        (cd "$D/jobs/${key#train_}" && sha256sum -c done.sha256)
        python3 -B -c 'import sys; sys.path.insert(0,"science"); import s6_endpoint as e; e.endpoint(sys.argv[1])' "${key#train_}"
    fi
done
pids=()
for key in "$@"; do
    bash science/s6_pair.sh "$key" &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
