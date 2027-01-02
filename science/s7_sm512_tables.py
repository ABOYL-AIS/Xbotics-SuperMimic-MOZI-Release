"""Read-only SM-512 collection and deterministic replay of matched S7-A results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from itertools import product
from pathlib import Path
from statistics import mean
import sys

import s7_control_tables as control
from s7_control_pairs import contrast
from s7_sm512_eval import POLICIES, TEST, approved, endpoints, require
from s7_tables import (BASE, FILES, SEEDS, aggregate, collect_eval, encode, read_plan,
                       sha, validate_eval, write_csv)

REV = "993ca547ff766864bebfde6a5ed7daae19040ed1"
# Canonical three-seed bundle from the one approved batch, before table generation.
ARCHIVE_SHA = "612e9b52bd9b14770afc18868f1b2fec5c1343069a1f149129a9a708f45c3fde"
ROOT = BASE / "sm512"
KEYS = [f"sm512-{s}" for s in SEEDS]
ARMS = {"ppo": "PPO-512", "sm512": "SM-512", "sm": "SM-768"}


def scan(folder, seed, trials, log, *, report_finiteness=False):
    """Check every saved state, including the suffix after the first failure."""
    import numpy as np
    result = {}
    for engine in ("mj", "mx"):
        jumps = []
        prefix_max = 0.
        count = 0
        states = bad_q = bad_xyz = 0
        for (case, e, clip), row in trials.items():
            if e != engine:
                continue
            count += 1
            path = folder / f"{seed}-{clip}-{case}-{e}.npz"
            require(path.resolve() == path, "aliased trace")
            raw = path.read_bytes()
            require(sha(raw) == row["trace"], "trace digest")
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                q, xyz = z["qpos"], z["xyz"]
                states += len(q)
                bad_q += int(np.count_nonzero(~np.isfinite(q)))
                bad_xyz += int(np.count_nonzero(~np.isfinite(xyz)))
                require(q.shape == (int(row["n_steps"]), 26) and xyz.shape[0] == len(q)
                        and not (bad_q or bad_xyz), "invalid state or position")
            first = int(row["first"]) if row["first"] else None
            dist = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)
            prefix_max = max(prefix_max, float(dist[:(first or len(q))-1].max(initial=0)))
            ids = np.flatnonzero(dist > 1.) + 2  # 1-based endpoint of each displacement
            if len(ids):
                jumps.append(dict(case=case, clip=clip, first_failure=first,
                                  endpoints=ids.tolist(), max_m=round(float(dist.max()), 6)))
        result[engine] = dict(seed=seed, jumps_over_one_m=jumps,
                              max_m_through_first_failure_or_end=round(prefix_max, 6),
                              **{engine + "_trials": count})
        if report_finiteness:
            result[engine].update(states=states, nonfinite_qpos=bad_q, nonfinite_xyz=bad_xyz)
    result["mj"]["qacc_warnings"] = log.count(b"WARNING: Nan, Inf or huge value in QACC")
    return result


def collect(plan):
    root = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7"
    endpoints(root)
    return collect_batch(plan, root, "sm512", KEYS, POLICIES, REV)


def collect_batch(plan, root, arm, keys, policies, revision, *, report_finiteness=False):
    attempt = root / f"eval-{arm}.once"
    require(attempt.resolve() == attempt, "aliased attempt")
    require({p.name for p in attempt.iterdir()} == set(keys), "attempt keys")
    stamp = json.dumps(dict(test=TEST, policies=policies), sort_keys=True)

    def collect_seed(seed, key):
        d = root / ("eval-" + key)
        require(d.resolve() == d and (attempt / key).is_dir() and not (attempt / key).is_symlink(), "attempt marker")
        bundle = collect_eval(key, policies[seed], revision)
        trials = validate_eval(key, plan, bundle, policies[seed], revision)
        log = d.with_suffix(".log").read_bytes()
        require(sha(log) == json.loads(bundle["receipt.json"])["log_sha256"]
                and log.decode().splitlines().count(stamp) == 2, "policy or test lock stamp")
        # Parallel MX warnings can interrupt a line between the filename and step count.
        require(log.count(b".npz") == len(trials) and all(
            log.count(f"{seed}-{clip}-{case}-{engine}.npz".encode()) == 1
            for case, engine, clip in trials), "missing or repeated trace in run log")
        bundle["numerics.json"] = encode(scan(d, seed, trials, log, report_finiteness=report_finiteness)).decode()
        return key, bundle

    seeds = sorted(policies)
    require(keys == [f"{arm}-{s}" for s in seeds], "batch keys and endpoints")
    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        return dict(pool.map(collect_seed, seeds, keys))


def paired_stats(left, right):
    stats = contrast(left, right)
    clean = [(a, right[k]) for k, a in left.items()
             if a["failed"] == right[k]["failed"] == "0" and not (a["flag"] or right[k]["flag"])]
    stats["both_unflagged"] = len(clean)
    for i, label in enumerate(("before", "after")):
        values = [float(pair[i]["g_mpjpe_mm"]) for pair in clean]
        stats[label + "_unflagged_mm"] = mean(values) if values else ""
    stats["delta_unflagged_mm"] = (mean(float(b["g_mpjpe_mm"]) - float(a["g_mpjpe_mm"])
                                         for a, b in clean) if clean else "")
    return stats


def comparisons(plan, data):
    pairs = [(a, b, e, e) for e in plan["engines"] for a, b in (("ppo", "sm512"), ("sm512", "sm"))]
    pairs.append(("sm512", "sm512", "mj", "mx"))
    yield from grouped_pairs(plan, data, ARMS, pairs)


def grouped_pairs(plan, data, arms, pairs):
    for seed, case in product([*SEEDS, "all"], [*plan["cases"], "perturbed", "all"]):
        seeds = SEEDS if seed == "all" else [seed]
        cases = {"perturbed": plan["cases"][1:], "all": plan["cases"]}.get(case, [case])
        by = {}
        for arm, engine in product(arms, plan["engines"]):
            rows = {(s, c, clip): t for s in seeds for (c, e, clip), t in data[f"{arm}-{s}"].items()
                    if e == engine and c in cases}
            require(len(rows) == len(seeds)*len(cases)*131, "incomplete pairs")
            by[arm, engine] = rows
        for a, b, e, f in pairs:
            yield dict(seed=seed, case=case, before=arms[a], after=arms[b],
                       from_engine=e, to_engine=f, **paired_stats(by[a, e], by[b, f]))


def matches(data, arms=ARMS, extra=(), *, seeds=SEEDS):
    # A single wide row keeps all contrasts on exactly the same seed, clip and case.
    for seed in seeds:
        for (case, engine, clip), t in data[f"sm512-{seed}"].items():
            out = dict(seed=seed, clip=clip, case=case, engine=engine, n_steps=t["n_steps"])
            for arm, name in arms.items():
                r = data[f"{arm}-{seed}"][case, engine, clip]
                require(r["n_steps"] == t["n_steps"], "different clip length")
                for field in ("failed", "first", "survival_s", "flag", "g_mpjpe_mm", *extra):
                    out[name + "_" + field] = r[field]
            yield out


def numeric_row(arm, engine, seed, diag, trials, arms=ARMS):
    jumps = diag["jumps_over_one_m"]
    require(diag["seed"] == seed and diag[engine + "_trials"] == 655, "numerics population")
    seen = set()
    early = total = 0
    for j in jumps:
        key = j["case"], engine, j["clip"]
        row = trials[key]
        first = int(row["first"]) if row["first"] else None
        ids = j["endpoints"]
        require(key not in seen and first == j["first_failure"] and ids and ids == sorted(set(ids))
                and 2 <= ids[0] <= ids[-1] <= int(row["n_steps"]), "jump identity or endpoints")
        seen.add(key)
        total += len(ids)
        early += sum(i <= (first or int(row["n_steps"])) for i in ids)
    return dict(arm=arms[arm], seed=seed, engine=engine, n=655,
                qacc_warnings=diag["qacc_warnings"] if engine == "mj" else "",
                jump_traces=len(jumps), jumps=total, through_first_or_end=early,
                max_m_through_first_or_end=diag["max_m_through_first_failure_or_end"])


def validated_controls(plan, bundles):
    approved()
    require(set(bundles) == set(KEYS), "three seeds required")
    require(sha(encode(bundles)) == ARCHIVE_SHA, "changed SM-512 evaluation archive")
    data, numerics = {}, []
    for seed, key in zip(SEEDS, KEYS, strict=True):
        bundle = bundles[key]
        require(set(bundle) == {*FILES, "receipt.json", "numerics.json"}, "unexpected files")
        evaluation = {k: v for k, v in bundle.items() if k != "numerics.json"}
        data[key] = validate_eval(key, plan, evaluation, POLICIES[seed], REV)
        diag = json.loads(bundle["numerics.json"])
        for engine in plan["engines"]:
            numerics.append(numeric_row("sm512", engine, seed, diag[engine], data[key]))
    for arm in ("ppo", "sm"):
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            prior = {p.name: p.read_text() for p in (control.ROOT / arm / key).iterdir()}
            data[key] = control.validate(key, prior, plan)[1]
            for e in plan["engines"]:
                suffix = "-mx" if e == "mx" else ""
                old = json.loads((BASE / f"{arm}{suffix}-numerics.json").read_bytes())
                diag, = [r for r in old if r["seed"] == seed]
                numerics.append(numeric_row(arm, e, seed, diag, data[key]))
    return data, numerics


def render(plan, bundles):
    data, numerics = validated_controls(plan, bundles)
    tables = aggregate(plan, {key: data[key] for key in KEYS}, arms=["sm512"], comparisons=[])
    files = {f"{key}/{name}": text.encode() for key in KEYS for name, text in bundles[key].items()}
    for name, rows in dict(scores=tables["scores"], deviations=tables["deviations"],
                           matches=list(matches(data)), paired=list(comparisons(plan, data)),
                           numerics=numerics).items():
        stream = io.StringIO()
        if rows:
            write_csv(stream, rows)
        else:
            stream.write("key,case,engine,clip,g_mpjpe_mm\n")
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
        bundles = {key: {p.name: p.read_text() for p in (ROOT / key).iterdir()} for key in KEYS}
    files = render(plan, bundles)
    if args.collect:
        print(json.dumps(bundles, allow_nan=False))
        return
    if args.ingest:
        ROOT.mkdir()
        for name, raw in files.items():
            out = ROOT / name
            out.parent.mkdir(exist_ok=True)
            with out.open("xb") as f:
                f.write(raw)
    control.check(ROOT, files)
    print("SM-512 1965 pairs, 3930 trials, matched tables and numerics OK")


if __name__ == "__main__":
    main()
