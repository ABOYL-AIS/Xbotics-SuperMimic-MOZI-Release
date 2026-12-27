"""Recompute the 36 V1 rows from reviewed per-step errors. Use the six pinned files from this snapshot."""
import csv
import gzip
import io
import json
import math
import hashlib
from pathlib import Path
import sys
from collections import defaultdict

PINNED = {
    "stage2-2bc2d70/paired.json": "1491db6f9e150c03d284b2fe362baa194170bb31d451e009f09ac8e5ee85b2e0",
    "stage2-2bc2d70/errors.csv.gz": "d96b15314c95639950b58e29adaceff228661919d0422fae877682468773f481",
    "stage4-1ae55bd/paired.json": "c5333f0a597508b5c5e2436cfd5503c673eed6f485cf25a1766729e699e617ff",
    "stage4-1ae55bd/errors.csv.gz": "d8716fced3d0a949da8f55efc853c9f16d917ad24c067d81829da6a0609551e9",
    "wp1-009d456/paired.json": "963e9c378a3e5b9f9df201d6744530c6264e449fadf81852a6518cbc0fe5f292",
    "wp1-009d456/errors.csv.gz": "38264b9f0229c8ca0e1e5fd337f77bfde48c9ad6028858a6768051d9ed8c60b0"
}
INPUTS = [
    ("base", "13e13936c1cbd20c56ac87f4863b86371d721a3f", "stage2-2bc2d70", 15),
    ("held", "13e13936c1cbd20c56ac87f4863b86371d721a3f", "stage4-1ae55bd", 12),
    ("video", "264ae30c92f20120e3c81d7ddc6738c769a57a7d", "wp1-009d456", 9),
]


def table():
    for suite, sha, folder, count in INPUTS:
        def read(name):
            key = f"{folder}/{name}"
            data = (Path(__file__).parent / "records" / key).read_bytes()
            if hashlib.sha256(data).hexdigest() != PINNED[key]:
                raise ValueError(f"Frozen input changed: {key} ({sha})")
            return data
        report = json.loads(read("paired.json"))
        if (report["policy_sha256"] != "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"
                or len(report["trials"]) != count):
            raise ValueError(suite)
        errors = defaultdict(list)
        for r in csv.DictReader(io.StringIO(gzip.decompress(read("errors.csv.gz")).decode())):
            errors[r["clip"], int(r["delay_ms"]), r["backend"]].append(r)
        for trial in report["trials"]:
            clip, delay = trial["clip"], trial["delay_ms"]
            result = dict(suite=suite, clip=clip, delay_ms=delay)
            for bk in ("mj", "mx"):
                rows = errors.pop((clip, delay, bk))
                if [int(r["step"]) for r in rows] != list(range(1, 201)):
                    raise ValueError("Incomplete trial")
                fall = next((int(r["step"]) for r in rows if float(r["height_m"]) < .12
                             or float(r["upright_cos"]) < .5), None)
                q = math.sqrt(math.fsum(float(r["joint_mse"]) for r in rows)/200)
                xyz = math.sqrt(math.fsum(float(r["root_xy_sq"])+float(r["root_z_sq"]) for r in rows)/200)
                ok = fall is None and q <= .30 and xyz <= .08
                ref = trial[bk]
                if (not math.isclose(q, ref["joint_rmse_rad"], abs_tol=1e-8)
                        or not math.isclose(xyz, ref["root_rmse_m"], abs_tol=1e-8)
                        or fall != (None if ref["survived"] else round(ref["first_fall_s"]*50))
                        or ok != ref["success"]):
                    raise ValueError((clip, delay, bk))
                result[bk+"_first_fall_step"] = fall
                result[bk+"_joint_rmse_rad"] = f"{q:.9f}"
                result[bk+"_root_rmse_m"] = f"{xyz:.9f}"
                result[bk+"_success"] = int(ok)
            yield result
        if errors:
            raise ValueError("Extra endpoints")


if __name__ == "__main__":
    data = list(table())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
