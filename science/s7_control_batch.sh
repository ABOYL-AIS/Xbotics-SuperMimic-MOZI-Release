#!/usr/bin/env bash
# Single foreground arm after all three successful receipts. Never retry evaluation.
set -eo pipefail
source "${LAB_ENV_FILE:?}"
set -uC
cd "$(dirname "$0")/.."
d="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
export HOME="$d/home" TMPDIR="$d/tmp" TMP="$d/tmp" TEMP="$d/tmp"
arm=${1:?ppo or sm}
[[ $arm == ppo || $arm == sm ]]
[[ $(stat -f -c %T "$d") == nfs* && -z $(git status --porcelain) ]]
rev=$(git rev-parse HEAD)
for seed in 42 123 456; do
    p="$d/eval-control_$arm-$seed"
    if [[ -e $p ]] || compgen -G "$p.*" >/dev/null; then
        echo "existing evidence for $arm-$seed" >&2
        exit 1
    fi
    bash science/s7_cpu.sh science/s7_control.py "$arm-$seed" preflight
done
run_key() (
    p="$d/eval-control_$1"
    echo "$rev" > "$p.git_commit.txt" || exit 1
    trap 'echo $? > "$p.rc"' EXIT
    {
        time bash science/s7_cpu.sh science/s7_control.py "$1" evaluate
        time bash science/s7_cpu.sh science/s7_control.py "$1" verify
    } > "$p.log" 2>&1
)
pids=()
for seed in 42 123 456; do
    run_key "$arm-$seed" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
