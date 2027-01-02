"""One sealed CPU batch against three controls. No policy selection or reruns."""
import argparse
import io
import json
import os
from pathlib import Path
import sys

import s7_sm512_tables as sm
from s7_tables import BASE, FILES, SEEDS, aggregate, encode, read_plan, sha, validate_eval, write_csv
from s7_uni_eval import POLICIES, TEST, approved, endpoints, check

REV = "8dd0468175026d39ed2e57f7dd70a902c05b04d0"
ARCHIVE_SHA = "ecbb0c06ca87df3662d74a60de5cc9c94328252cd1fd2b37f2b0f600015f7f99"
ROOT = BASE / "uni"
KEYS = [f"uni-{seed}" for seed in SEEDS]
ARMS = {**sm.ARMS, "uni": "Uni"}


def collect(plan):
    root = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7"
    endpoints(root)
    check(TEST == sm.TEST == plan["locks"]["test.json"], "different test locks")
    return sm.collect_batch(plan, root, "uni", KEYS, POLICIES, REV)


def load(root, keys):
    return {key: {p.name: p.read_text() for p in (root/key).iterdir()} for key in keys}


def explain_flags(rows, bundles):
    paths = {(key, case, engine, clip): metrics for key, bundle in bundles.items()
             for clip, case, engine, *metrics in json.loads(bundle["survivors.json"])}
    for r in rows:
        ref, xy, avg, peak = paths[r["key"], r["case"], r["engine"], r["clip"]]
        r.update(reference_xy_m=ref, actual_xy_m=xy, mean_drift_m=avg, max_drift_m=peak,
                 short_path=int(ref > 1 and xy < ref / 2),
                 large_error=int(float(r["g_mpjpe_mm"]) > 500))
        check(r["short_path"] or r["large_error"], "unexplained flag")


def render(plan, bundles):
    approved()
    check(set(bundles) == set(KEYS), "three seeds required")
    check(sha(encode(bundles)) == ARCHIVE_SHA, "changed Uni evaluation archive")
    controls, numerics = sm.validated_controls(plan, load(sm.ROOT, sm.KEYS))
    data = {}
    for seed, key in zip(SEEDS, KEYS, strict=True):
        bundle = bundles[key]
        check(set(bundle) == {*FILES, "receipt.json", "numerics.json"}, "unexpected files")
        evaluation = {k: v for k, v in bundle.items() if k != "numerics.json"}
        data[key] = validate_eval(key, plan, evaluation, POLICIES[seed], REV)
        diag = json.loads(bundle["numerics.json"])
        for engine in plan["engines"]:
            numerics.append(sm.numeric_row("uni", engine, seed, diag[engine], data[key], ARMS))
    tables = aggregate(plan, data, arms=["uni"], comparisons=[])
    explain_flags(tables["deviations"], bundles)
    data.update(controls)
    contrasts = [(arm, "uni", e, e) for e in plan["engines"] for arm in sm.ARMS]
    contrasts.append(("uni", "uni", "mj", "mx"))
    tables["paired"] = list(sm.grouped_pairs(plan, data, ARMS, contrasts))
    tables["matches"] = list(sm.matches(data, ARMS, ("mpjpe_mm", "vel_mm_s", "acc_mm_s2")))
    tables["numerics"] = numerics
    del tables["pairs"]  # empty legacy contrasts, superseded by paired.csv
    files = {f"{key}/{name}": text.encode() for key, item in bundles.items() for name, text in item.items()}
    for name, rows in tables.items():
        stream = io.StringIO()
        check(rows, "empty table in sealed batch")
        write_csv(stream, rows)
        files[name + ".csv"] = stream.getvalue().encode()
    return files


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    for option in ("collect", "ingest", "raw"):
        mode.add_argument("--" + option, action="store_true")
    args = cli.parse_args()
    plan = read_plan()
    if args.collect or args.raw:
        bundles = collect(plan)
    elif args.ingest:
        bundles = json.load(sys.stdin)
    else:
        bundles = load(ROOT, KEYS)
    if args.collect:
        sys.stdout.buffer.write(encode(bundles))
        return
    files = render(plan, bundles)
    if args.ingest:
        ROOT.mkdir()
        for name, raw in files.items():
            out = ROOT / name
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as f:
                f.write(raw)
    sm.control.check(ROOT, files)
    print("Uni: 1965 pairs, 3930 trials, three matched contrasts and transfer OK")


if __name__ == "__main__":
    main()
