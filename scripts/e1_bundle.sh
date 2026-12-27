#!/usr/bin/env bash
# Run on the lab filesystem. Write only the allowlisted training archive to stdout.
set -euo pipefail
export TMPDIR="$LAB_ENV_ROOT/xbotics-supermimic/tmp"
for dir in "$TMPDIR" "$LAB_OUT_ROOT/xbotics-supermimic"; do
    [[ $(findmnt -T "$dir" -no FSTYPE) == nfs* ]]
done
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
up="$LAB_REPO_ROOT/xbotics-supermimic-upstream"
base="$LAB_DATA_ROOT/xbotics-supermimic/stage1-fdc2717"
rev=59487e0191e07849ecfedf99666d30c117555957
mozi=db66e771ed8fef0f0d43f0baf0d59b09a45539a8
bam=62bd8ce12154340be97e06f7f41a0ca8f116d967
dest=$(mktemp -d "$LAB_OUT_ROOT/xbotics-supermimic/e1-input-XXXXXX")
cd "$dest"
copy_tree() {
    local src=$1 sha=$2 folder=$3
    shift 3
    [[ $(git -C "$src" rev-parse HEAD) == "$sha" ]]
    mkdir "$folder"
    git -C "$src" ls-files -z -- "$@" | tar -C "$src" --null -T - -cf - | tar -C "$folder" -xf -
    (cd "$folder" && git -C "$src" ls-files -s -- "$@" |
        while read -r mode digest stage path; do
            [[ $mode == 100* && $(git hash-object --no-filters "$path") == "$digest" ]] || exit 1
        done)
}
copy_tree "$up/mozi-stage1" "$mozi" mozi LICENSE 'rl/*.py' 'tools/*.py' \
    'rl/tasks/walk/training/latency*.txt' 'bam/*.json' 'model/mjcf/*.xml' 'model/meshes/*.STL' \
    ':!**/motion_reference/**' ':!tools/sample_motion/**'
copy_tree "$up/bam-stage1" "$bam" vendor LICENSE README.md pyproject.toml 'bam/*.py' 'bam/*.json'
git -C "$repo" archive "$rev" scripts/patches/{cuda-reward-indices,wp4-snapshots}.patch \
    scripts/e1_{forward,patch}.py eval/stage3_actor.py configs/stage1-requirements.txt | tar xf -
mkdir refs
for clip in 01_stand 02_slow_walk 03_left_turn 04_arm_gesture 05_upper_body_dance; do
    cp "$base/$clip.npz" refs/
done
git -C "$repo" show "$rev:eval/records/stage1-fdc2717/quality.json" |
    jq -er '.[] | "\(.sha256)  refs/\(.clip).npz"' > motions.sha256
[[ $(wc -l < motions.sha256) == 5 ]]
sha256sum -c motions.sha256 >&2
printf 'project=%s\nmozi_rl=%s\nbam=%s\n' "$rev" "$mozi" "$bam" > revisions.txt
[[ -z $(find . ! -type d ! -type f -print) ]]
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > ../"$(basename "$dest")".sha256
cp ../"$(basename "$dest")".sha256 files.sha256
echo '34f96139e0c5e6e54e97f8d866d52dacc804327d647ec37289e31a1b2fad5c8e  files.sha256' | sha256sum -c - >&2
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u+rwX,go+rX,go-w' \
    -cf - mozi vendor scripts eval configs refs revisions.txt motions.sha256 files.sha256 | gzip -n
