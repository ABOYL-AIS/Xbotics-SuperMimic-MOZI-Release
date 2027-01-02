#!/usr/bin/env bash
# Local, standard-library-only replay of compact score tables.
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python3 -m unittest discover -s science
E=science/evidence
python3 science/s2.py | cmp - "$E/s2/scores.csv"
python3 science/s2.py --vs-parent | cmp - "$E/s2/mx_vs_sm.csv"
python3 science/s2.py --across-seeds | cmp - "$E/s2/seed_summary.csv"
python3 science/s2.py --s3 | cmp - "$E/s3/scores.csv"
python3 science/s2.py --s3 --across-seeds | cmp - "$E/s3/seed_summary.csv"
for a in dr short kl; do python3 science/s3_pairs.py "$a" | cmp - "$E/s3/${a}_pairs.csv"; done
python3 science/s4_tables.py --complete | cmp - "$E/s4/scores.csv"
python3 science/s4_tables.py --complete --scale | cmp - "$E/s4/scaling_curve.csv"
python3 science/s4_tables.py --complete --transfer | cmp - "$E/s4/transfer.csv"
for n in 5 6; do
    opts=("$@")
    if [[ $n == 5 ]]; then opts=(--complete); fi
    python3 science/s${n}_tables.py "${opts[@]}" | cmp - "$E/s$n/scores.csv"
    python3 science/s${n}_tables.py "${opts[@]}" --pairs | cmp - "$E/s$n/pairs.csv"
    if [[ -e "$E/s$n/transfer.csv" || ${1:-} == --complete ]]; then
        python3 science/s${n}_tables.py "${opts[@]}" --transfer | cmp - "$E/s$n/transfer.csv"
    fi
done
echo 'Tables match'
