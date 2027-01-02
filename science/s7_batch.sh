#!/usr/bin/env bash
# Foreground, three endpoints per seed. Never overwrite or automatically retry.
set -eo pipefail
source "$LAB_ENV_FILE"
set -u
cd "$(dirname "$0")/.."
D="$LAB_OUT_ROOT/xbotics-supermimic/sci-bench/s7"
[[ -z $(git status --porcelain) ]]
set -C
run_key() (
    p="$D/eval-$1"
    git rev-parse HEAD > "$p.git_commit.txt"
    trap 'echo $? > "$p.rc"' EXIT
    {
        time bash science/s7_cpu.sh science/s7_eval.py "$1"
        time bash science/s7_cpu.sh science/s7_eval.py "$1" --verify
    } > "$p.log" 2>&1
)
for seed in 42 123 456; do
    keys=("sm-$seed" "rev-sm-$seed" "train_dual-sm-$seed")
    for key in "${keys[@]}"; do
        if compgen -G "$D/eval-$key" >/dev/null || compgen -G "$D/eval-$key.*" >/dev/null; then
            echo "refuse existing $key" >&2
            exit 1
        fi
    done
    pids=()
    for key in "${keys[@]}"; do
        run_key "$key" &
        pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    echo "$seed rc=$rc"
    [[ $rc == 0 ]]
done
