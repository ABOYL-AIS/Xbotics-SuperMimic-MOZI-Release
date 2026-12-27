#!/usr/bin/env bash
# Offline release checks. No scheduler, private history, model download or simulator needed.
set -eo pipefail
cd "$(dirname "$0")"
python3 -B -c 'import sys; assert sys.version_info >= (3, 12), "use Python 3.12"'
python3 -B -m unittest discover -s eval
python3 -B -m unittest discover -s scripts > /dev/null
python3 -B science/report.py | cmp - science/evidence/paired.csv
python3 -B eval/wp3_table.py | diff - eval/records/wp3-df3f1fd/v1.csv
for check in eval/e1_checks.py eval/e1_evidence.py eval/e2_report.py eval/records/e{3..7}/verify.py eval/records/final-e7/verify.py; do echo "$check"; python3 -B "$check"; done
python3 -B -m unittest discover -s science
python3 -B science/s2.py | cmp - science/evidence/s2/scores.csv
python3 -B science/s2.py --vs-parent | cmp - science/evidence/s2/mx_vs_sm.csv
python3 -B science/s2.py --across-seeds | cmp - science/evidence/s2/seed_summary.csv
python3 -B science/s2.py --s3 | cmp - science/evidence/s3/scores.csv
python3 -B science/s2.py --s3 --across-seeds | cmp - science/evidence/s3/seed_summary.csv
for arm in kl dr short; do python3 -B science/s3_pairs.py "$arm" | cmp - "science/evidence/s3/${arm}_pairs.csv"; done
python3 -B science/s4_tables.py --complete | cmp - science/evidence/s4/scores.csv
python3 -B science/s4_tables.py --scale --complete | cmp - science/evidence/s4/scaling_curve.csv
python3 -B science/s4_tables.py --transfer | cmp - science/evidence/s4/transfer.csv
echo 'PASS V1, E1-E7, presentation metadata, S1 and 11 S2-S4 tables'
