#!/usr/bin/env bash
# One batch, no retries. All three workers finish before the script returns.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -uC
cd "$(dirname "$0")/.."
d="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
export HOME="$d/home" TMPDIR="$d/tmp" TMP="$d/tmp" TEMP="$d/tmp" MPLCONFIGDIR="$d/tmp/mpl"
[[ $# == 0 && $(stat -f -c %T "$d") == nfs* && -z $(git status --porcelain) ]]
rev=$(git rev-parse HEAD)
entry=science/s7_sm512_eval.py
bash science/s7_cpu.sh "$entry" preflight
mkdir "$d/eval-sm512.once"
run_seed() (
    p="$d/eval-sm512-$1"
    echo "$rev" > "$p.git_commit.txt"
    trap 'echo $? > "$p.rc"' EXIT
    {
        time bash science/s7_cpu.sh "$entry" evaluate "$1"
        time bash science/s7_cpu.sh "$entry" verify "$1"
    } > "$p.log" 2>&1
)
pids=()
for seed in 42 123 456; do
    run_seed "$seed" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
