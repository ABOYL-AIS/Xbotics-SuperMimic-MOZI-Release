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
bash science/s7_check.sh
python3 -B science/release_counts.py
echo 'PASS V1, E1-E7, presentation metadata and S1-S7'
