"""Read-only B2 evidence collection and offline seed-42 paired analysis."""
import argparse
import io
import json
import os
from pathlib import Path
from statistics import mean
import sys

import s7_sm512_tables as sm
import s7_uni_tables as uni
from s7_b2_eval import KEY, POLICIES, TEST, endpoint
from s7_b2_ledger import check
from s7_tables import BASE, FILES, METRICS, encode, read_plan, sha, validate_eval, write_csv

REV = "a1553b407a4b1f00ae90c0f502d0bceedcc27c75"
ARCHIVE_SHA = "b65a431aaf274bf465296a4b94d2a8e6d901227a9b38819f49bd413b80bdc809"
ROOT = BASE/"b2"
ARMS = {**uni.ARMS, "b2": "B2"}


def collect(plan):
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    endpoint(root)
    check(TEST == plan["locks"]["test.json"], "test manifest")
    return sm.collect_batch(plan, root, "b2", [KEY], POLICIES, REV, report_finiteness=True)


def decode(key, bundle, plan, policy, revision):
    check(set(bundle) == {*FILES, "receipt.json", "numerics.json"}, "bundle membership")
    evaluation = {k: v for k, v in bundle.items() if k != "numerics.json"}
    return validate_eval(key, plan, evaluation, policy, revision)


def controls(plan):
    # Validate the original seals in full, then select only the overlapping seed.
    sm_bundles = uni.load(sm.ROOT, sm.KEYS)
    data, numerics = sm.validated_controls(plan, sm_bundles)
    data = {k: data[k] for k in ("ppo-42", "sm-42", "sm512-42")}
    numerics = [r for r in numerics if r["seed"] == 42]
    uni.approved()
    bundles = uni.load(uni.ROOT, uni.KEYS)
    check(sha(encode(bundles)) == uni.ARCHIVE_SHA, "Uni seal")
    data["uni-42"] = decode("uni-42", bundles["uni-42"], plan, uni.POLICIES[42], uni.REV)
    diag = json.loads(bundles["uni-42"]["numerics.json"])
    for engine in plan["engines"]:
        numerics.append(sm.numeric_row("uni", engine, 42, diag[engine], data["uni-42"], ARMS))
    return data, numerics


def compare(left, right):
    result = sm.paired_stats(left, right)
    # Complete the same two survivor subsets for the other tracking metrics.
    common = [(a, right[k]) for k, a in left.items() if a["failed"] == right[k]["failed"] == "0"]
    clean = [(a, b) for a, b in common if not (a["flag"] or b["flag"])]
    for group, rows in (("both_survived", common), ("both_unflagged", clean)):
        check(result[group] == len(rows), "subset mismatch")
        for metric in ("mpjpe_mm", "vel_mm_s", "acc_mm_s2"):
            result[group+"_delta_"+metric] = mean(float(b[metric])-float(a[metric]) for a, b in rows) if rows else ""
    return result


def grouped(plan, data):
    check(set(data) == {arm+"-42" for arm in ARMS}, "only seed 42")
    scores, paired, transfer = [], [], []
    for group in [*plan["cases"], "perturbed", "all"]:
        cases = {"perturbed": plan["cases"][1:], "all": plan["cases"]}.get(group, [group])
        by = {}
        for engine in plan["engines"]:
            for arm, label in ARMS.items():
                rows = {(c, clip): r for (c, e, clip), r in data[arm+"-42"].items()
                        if e == engine and c in cases}
                check(len(rows) == 131*len(cases) and all(t["seed"] == "42" for t in rows.values()),
                      "mixed seed or missing observation")
                by[arm, engine] = rows
                failed = sum(int(t["failed"]) for t in rows.values())
                flags = sum(t["flag"] for t in rows.values())
                scores.append(dict(seed=42, case=group, arm=label, engine=engine, n=len(rows),
                                   failures=failed, survivors=len(rows)-failed, flags=flags,
                                   unflagged_survivors=len(rows)-failed-flags,
                                   **{m: mean(float(t[m]) for t in rows.values()) for m in METRICS}))
            for arm, label in uni.ARMS.items():
                paired.append(dict(seed=42, case=group, before=label, after="B2", engine=engine,
                                   **compare(by[arm, engine], by["b2", engine])))
        transfer.append(dict(seed=42, case=group, before="mj", after="mx",
                             **compare(by["b2", "mj"], by["b2", "mx"])))
    return dict(scores=scores, paired=paired, transfer=transfer)


def render(plan, bundles):
    check(set(bundles) == {KEY} and sha(encode(bundles)) == ARCHIVE_SHA, "changed B2 evaluation archive")
    bundle = bundles[KEY]
    trials = decode(KEY, bundle, plan, POLICIES[42], REV)
    data, numerics = controls(plan)
    data[KEY] = trials
    diag = json.loads(bundle["numerics.json"])
    for engine in plan["engines"]:
        d = diag[engine]
        check(d["states"] == 2659130 and d["nonfinite_qpos"] == d["nonfinite_xyz"] == 0, "full state scan")
        numerics.append(sm.numeric_row("b2", engine, 42, d, trials, ARMS))
    tables = grouped(plan, data)
    tables["matches"] = list(sm.matches(data, ARMS, ("mpjpe_mm", "vel_mm_s", "acc_mm_s2"), seeds=(42,)))
    tables["numerics"] = numerics
    flags = [dict(key=KEY, case=c, engine=e, clip=clip, g_mpjpe_mm=t["g_mpjpe_mm"])
             for (c, e, clip), t in trials.items() if t["flag"]]
    uni.explain_flags(flags, bundles)
    tables["deviations"] = flags
    files = {f"{KEY}/{name}": text.encode() for name, text in bundle.items()}
    for name, rows in tables.items():
        stream = io.StringIO()
        if rows:
            write_csv(stream, rows)
        else:
            check(name == "deviations", "empty table")
            stream.write("key,case,engine,clip,g_mpjpe_mm,reference_xy_m,actual_xy_m,"
                         "mean_drift_m,max_drift_m,short_path,large_error\n")
        files[name+".csv"] = stream.getvalue().encode()
    return files


def main():
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    for mode in ("collect", "ingest", "raw"):
        group.add_argument("--"+mode, action="store_true")
    args = cli.parse_args()
    plan = read_plan()
    if args.collect or args.raw:
        bundles = collect(plan)
    elif args.ingest:
        bundles = json.load(sys.stdin)
    else:
        bundles = uni.load(ROOT, [KEY])
    if args.collect:
        sys.stdout.buffer.write(encode(bundles))
        return
    files = render(plan, bundles)
    if args.ingest:
        ROOT.mkdir()
        for name, raw in files.items():
            out = ROOT/name
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as stream:
                stream.write(raw)
    sm.control.check(ROOT, files)
    print("B2: seed 42, 655 pairs, 1310 trials, 4 matched contrasts and transfer OK")


if __name__ == "__main__":
    main()
