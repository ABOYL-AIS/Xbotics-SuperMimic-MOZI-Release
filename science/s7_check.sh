#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == --raw ]]; then
    source "${LAB_ENV_FILE:?set LAB_ENV_FILE}"
    S="${LAB_OUT_ROOT:?}/xbotics-supermimic/sci-bench/s7"
    [[ $(findmnt -T "$S" -no FSTYPE) == nfs* ]]
    export HOME="$S/home" TMPDIR="$S/tmp" TMP="$S/tmp" TEMP="$S/tmp"
    # The cleanup regression tests reject any path containing sci-bench.
    # Map the NFS scratch directory inside a read-only mount namespace.
    bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$TMPDIR" /tmp \
      --setenv TMPDIR /tmp --setenv TMP /tmp --setenv TEMP /tmp \
      -- bash science/s6_check.sh --complete
    bash science/s7_cpu.sh science/s7_prepare.py verify
    python3 -B science/s7_lock.py --raw
else
    bash science/s6_check.sh --complete
    python3 -B science/s7_lock.py
fi
python3 -B science/s7_tables.py
if [[ ${1:-} == --raw ]]; then
    python3 -B science/s7_control_tables.py ppo --raw
    python3 -B science/s7_control_tables.py sm --raw
    bash science/s7_cpu.sh science/s7_control_diagnostics.py | cmp - science/evidence/s7/ppo-numerics.json
    for arm in ppo sm; do
        bash science/s7_cpu.sh science/s7_control_diagnostics.py "$arm" mx | cmp - "science/evidence/s7/$arm-mx-numerics.json"
    done
    bash science/s7_cpu.sh science/s7_control_diagnostics.py sm mj | cmp - science/evidence/s7/sm-numerics.json
    MPLCONFIGDIR="$S/tmp/mpl" bash science/s7_cpu.sh science/s7_control_shapes.py --collect | cmp - science/evidence/s7/control/architecture.json
else
    python3 -B science/s7_control_tables.py ppo
    python3 -B science/s7_control_tables.py sm
fi
python3 -B science/s7_control_shapes.py
python3 -B science/s7_sm512_receipt.py
python3 -B science/s7_sm512_final.py
if [[ ${1:-} == --raw ]]; then
    bash science/s7_cpu.sh science/s7_sm512_tables.py --raw
    bash science/s7_cpu.sh science/s7_uni_tables.py --raw
    MPLCONFIGDIR="$S/tmp/mpl" bash science/s7_cpu.sh science/s7_sm512_final.py --collect |
        cmp - science/evidence/s7/sm512-final.json
    MPLCONFIGDIR="$S/tmp/mpl" bash science/s7_cpu.sh science/s7_sm512_receipt.py --collect |
        python3 -B -c 'import json, sys
line, = [s for s in sys.stdin if s.startswith("SM512 RECEIPT ")]
if json.loads(line.split(" ",2)[2]) != json.load(open("science/evidence/s7/sm512-gpu.json")):
    raise ValueError("SM-512 raw receipt")'
else
    python3 -B science/s7_sm512_tables.py
    python3 -B science/s7_uni_tables.py
fi
python3 -B science/s7_control_pairs.py | cmp - science/evidence/s7/control/paired.csv
python3 -B science/s7_external.py
python3 -B science/s7_mjlab.py
if [[ ${1:-} == --raw ]]; then
    MPLCONFIGDIR="$S/tmp/mpl" bash science/s7_cpu.sh science/s7_mjlab.py --collect |
        cmp - science/evidence/s7/mjlab-cpu.json
fi
python3 -B science/s7_uni_receipt.py
if [[ ${1:-} == --raw ]]; then
    python3 -B science/s7_uni_final.py --raw
else
    python3 -B science/s7_uni_final.py
fi
python3 -B science/s7_device.py
python3 -B science/s7_device.py --fixed
if [[ ${1:-} == --raw ]]; then
    python3 -B science/s7_uni_receipt.py --collect | cmp - science/evidence/s7/uni-gpu.json
    python3 -B science/s7_uni_receipt.py --cold | cmp - science/evidence/s7/uni-resume.json
    python3 -B science/s7_uni_receipt.py --a100 | cmp - science/evidence/s7/uni-a100.json
    python3 -B science/s7_device.py --collect | cmp - science/evidence/s7/device.json
    python3 -B science/s7_device.py --fixed --collect | cmp - science/evidence/s7/resume.json
    MPLCONFIGDIR="$S/tmp/mpl" bash science/s7_cpu.sh science/s7_seam.py
    python3 -B science/s7_tables.py --ppo-receipt | cmp - science/evidence/s7/ppo-accept.json
    python3 -B - <<'PY'
import sys
sys.path.insert(0, "science")
from s7_tables import BASE, collect, read_plan
plan = read_plan()
for key in plan["lafan1_endpoints"]:
    for name, text in collect(key, plan).items():
        if (BASE/key/name).read_bytes() != text.encode():
            raise ValueError((key, name))
print("9 raw legacy bundles match")
PY
fi
python3 -B science/s7_b2_audit.py
python3 -B science/s7_b2_capacity.py
python3 -B science/s7_b2_final.py
if [[ ${1:-} == --raw ]]; then
    python3 -B science/s7_b2_tables.py --raw
else
    python3 -B science/s7_b2_tables.py
fi
python3 -B science/s7_b2_kl_check.py
python3 -B science/s7_b2_gpu_audit.py --check science/evidence/s7/b2-gpu.json
if [[ ${1:-} == --raw ]]; then
    bash science/s7_cpu.sh science/s7_b2_kl_check.py --collect | cmp - science/evidence/s7/b2-kl.json
    python3 -B science/s7_b2_audit.py --collect | cmp - science/evidence/s7/b2-physics.json
    python3 -B science/s7_b2_final.py --collect | cmp - science/evidence/s7/b2-final.json
    python3 -B science/s7_b2_capacity.py --collect | cmp - science/evidence/s7/b2-4080.json
    python3 -B science/s7_b2_gpu_audit.py --collect | cmp - science/evidence/s7/b2-gpu.json
fi
