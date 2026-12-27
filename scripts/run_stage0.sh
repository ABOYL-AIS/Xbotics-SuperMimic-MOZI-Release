#!/usr/bin/env bash
# Run from a shell with the NFS environment loaded and the stage0 venv active.
set -euo pipefail
: "${MOZI_ROOT:?set MOZI_ROOT to the pinned mozi_rl checkout}"
: "${MOTRIXLAB_ROOT:?set MOTRIXLAB_ROOT to the pinned MotrixLab checkout}"
: "${1:?usage: run_stage0.sh NEW_OUTPUT_DIRECTORY}"

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
mozi_sha=db66e771ed8fef0f0d43f0baf0d59b09a45539a8
motrix_sha=d72338a0da1c877b754a4688b49d59917bd8a731
for tree in "$repo" "$MOZI_ROOT" "$MOTRIXLAB_ROOT"; do
    if [[ -n $(git -C "$tree" status --porcelain --untracked-files=normal) ]]; then
        echo "A source checkout contains local changes." >&2
        exit 1
    fi
done
[[ $(git -C "$MOZI_ROOT" rev-parse HEAD) == "$mozi_sha" ]]
[[ $(git -C "$MOTRIXLAB_ROOT" rev-parse HEAD) == "$motrix_sha" ]]
# Import both backend packages from the checked sources, including for replays.
export PYTHONPATH="$MOZI_ROOT:$MOTRIXLAB_ROOT/motrix_env_core/src:$MOTRIXLAB_ROOT/motrix_env_motrixsim/src"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
python "$repo/eval/open_loop_parity.py" --out "$1"
if [[ ${2:-} == --diagnose-shoulder ]]; then
    python "$repo/eval/shoulder_ablation.py" "$1"
fi
{
    date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
    echo "backend_host=linux-cpu"
    echo "project=$(git -C "$repo" rev-parse HEAD)"
    echo "branch=$(git -C "$repo" branch --show-current)"
    echo "mozi_rl=$mozi_sha"
    echo "MotrixLab=$motrix_sha"
    python --version
} > "$1/git_commit.txt"
