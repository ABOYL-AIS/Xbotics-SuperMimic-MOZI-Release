#!/usr/bin/env bash
# Inside a tmux session after sourcing the lab environment.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
E=$LAB_ENV_ROOT/xbotics-supermimic
O=$LAB_OUT_ROOT/xbotics-supermimic/e3
U=$LAB_REPO_ROOT/xbotics-supermimic-upstream
for dir in "$E" "$O" "$U" "$repo" "$LAB_DATA_ROOT/xbotics-supermimic"; do
    [[ $(findmnt -T "$dir" -no FSTYPE) == nfs* ]]
done
export GIT_OPTIONAL_LOCKS=0
for dir in "$repo" "$U/mozi-stage1" "$U/MotrixLab-stage0"; do
    test -z "$(git -C "$dir" status --porcelain)"
done
[[ $(git -C "$U/mozi-stage1" rev-parse HEAD) == db66e771ed8fef0f0d43f0baf0d59b09a45539a8 ]]
[[ $(git -C "$U/MotrixLab-stage0" rev-parse HEAD) == d72338a0da1c877b754a4688b49d59917bd8a731 ]]
ulimit -c 0
export HOME="$O/home" TMPDIR="$O/tmp" TEMP="$O/tmp" TMP="$O/tmp" XDG_RUNTIME_DIR="$O/runtime"
mkdir -p -m 700 "$HOME" "$TMPDIR" "$XDG_RUNTIME_DIR"
export XDG_CACHE_HOME="$E/cache" XDG_CONFIG_HOME="$E/config" XDG_DATA_HOME="$E/data" XDG_STATE_HOME="$E/state"
export CUDA_CACHE_PATH="$E/cache/cuda" WARP_CACHE_PATH="$E/cache/warp" TRITON_CACHE_DIR="$E/cache/triton"
export TORCH_HOME="$E/cache/torch" NUMBA_CACHE_DIR="$E/cache/numba" MPLCONFIGDIR="$E/cache/mpl"
export TORCHINDUCTOR_CACHE_DIR="$E/cache/inductor" TORCH_EXTENSIONS_DIR="$E/cache/extensions"
export HF_HOME="$E/cache/hf" UV_CACHE_DIR="$E/cache/uv" PIP_CACHE_DIR="$E/cache/pip"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export MUJOCO_GL=egl WANDB_MODE=disabled TORCH_COMPILE_DISABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$repo/eval:$U/mozi-stage1:$U/MotrixLab-stage0/motrix_env_core/src:$U/MotrixLab-stage0/motrix_env_motrixsim/src"
export MTX_SITE="$E/stage0/lib/python3.12/site-packages"
ro=()
if [[ -d "$O/refs" ]]; then ro+=(--ro-bind "$O/refs" "$O/refs"); fi
if [[ -f "$O/split.json" ]]; then ro+=(--ro-bind "$O/split.json" "$O/split.json"); fi
wrap=(bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$E" "$E" --bind "$O" "$O"
      --bind "$TMPDIR" /tmp "${ro[@]}" -- "$E/baseline/bin/python" -Bu)
case "$1" in
    build|check) "${wrap[@]}" scripts/e2_library.py "$1" e3 ;;
    probe) "${wrap[@]}" scripts/e3_probe.py ;;
    diagnose) "${wrap[@]}" eval/records/e3/heading.py "$O" e2 ;;
    report)
        "${wrap[@]}" eval/records/e3/heading.py "$O" e3
        "${wrap[@]}" eval/records/e3/verify.py export "$O"
        "${wrap[@]}" eval/records/e3/plot.py "$O/report" ;;
    cold)
        "${wrap[@]}" scripts/e2_cold.py "$O"
        "${wrap[@]}" eval/records/e3/verify.py "$O/report" ;;
    train|evaluate|ledger)
        "${wrap[@]}" scripts/e2_library.py check e3
        "${wrap[@]}" scripts/e3_matrix.py "$1" ;;
    *) exit 2 ;;
esac
