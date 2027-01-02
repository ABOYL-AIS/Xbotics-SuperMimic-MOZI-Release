"""Compact, auditable results for the nine preregistered LAFAN1 endpoints."""
import argparse
import csv
import io
import json
import math
import os
import re
import sys
from itertools import product
from pathlib import Path
from statistics import mean

from s2 import write_csv
from s5_tables import flags
from s7_lock import DEST, HERE, ORIGINS, SEEDS, encode, sha, verify

PLAN = "996a8fec9b6f9cf0c07715e9fd57558fcd3904fbd1597e3f75e415be95d833c4"
REV = "188920e5b252f23291493eabd3f89d139f503a9e"
PASS = "PASS 655 pairs 5318260 endpoints"
FILES = ("trials.csv", "summary.json", "survivors.json")
BASE = HERE/"evidence/s7"
METRICS = ("survival_s", "g_mpjpe_mm", "mpjpe_mm", "vel_mm_s", "acc_mm_s2")


def read_plan():
    plan = verify()
    if sha(encode(plan)) != PLAN:
        raise ValueError("unreviewed plan")
    return plan


def ppo_check(plan, receipt):
    result = receipt["result"]
    p = plan["from_scratch"]["ppo"]
    options = dict(num_learning_epochs=p["epochs"], num_mini_batches=p["minibatches"],
                   learning_rate=p["lr"], schedule=p["schedule"], gamma=p["gamma"],
                   lam=p["lam"], entropy_coef=p["entropy"], desired_kl=p["desired_kl"],
                   max_grad_norm=p["grad_norm"], value_loss_coef=p["value_coef"],
                   use_clipped_value_loss=p["clipped_value"], clip_param=p["clip"],
                   normalize_advantage_per_mini_batch=False, optimizer=p["optimizer"])
    if (receipt["rc"] != 0
            or receipt.get("git_commit") != "519a5355ba527c30af2b554feacaa3b74050bf3c"
            or receipt.get("log_sha256") != "7e75ed79fe2a7514613d8664a0bf87f5814f05a5fc387f824763486c4bbb1d62"
            or result.get("onnx_sha256") != "8a514a8d49b531ce8ef3c57674e7a68f007f587e7abeda15a3bd12a05d5a94fb"
            or encode(result.get("options")) != encode(options)
            or not re.fullmatch(r"\d+m\d+\.\d+s", receipt["real"])
            or result["plan"] != PLAN or result["spec"] != plan["from_scratch"]["ppo"]
            or result["optimizer_steps"] != 20 or result["normalizer_count"] != 98304
            or result["terminals"] != 12288 or result["timeouts"] != 12288
            or result["player_steps"] != 24 or result["stress_probes"] != 24
            or result["saturated"] <= 0 or result["clipped_values"] <= 0
            or not 0 <= result["aligned_input_max_abs"] <= 1e-5
            or not 0 <= result["gae_max_abs"] < 2e-5
            or not 0 <= result["onnx_max_abs"] <= 1e-4
            or result["train_ref"] != json.loads((DEST/"train.json").read_bytes())[0]["name"]
            or not all(math.isfinite(x) for x in result["losses"].values())):
        raise ValueError("PPO contract")


def ppo_receipt(plan):
    prefix = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7/ppo-accept"
    log = prefix.with_suffix(".log").read_bytes()
    lines = log.decode().splitlines()
    result, = [json.loads(s.removeprefix("S7 PPO PASS ")) for s in lines
               if s.startswith("S7 PPO PASS ")]
    real, = [s.split()[-1] for s in lines if s.startswith("real\t")]
    receipt = dict(rc=int(prefix.with_suffix(".rc").read_text()), log_sha256=sha(log),
                   git_commit=prefix.with_suffix(".git_commit.txt").read_text().strip(),
                   real=real, result=result)
    ppo_check(plan, receipt)
    return receipt


def collect(key, plan):
    return collect_eval(key, plan["lafan1_endpoints"][key], REV)


def collect_eval(key, policy, revision):
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    d = root/("eval-"+key)
    log = d.with_suffix(".log").read_bytes()
    lines = log.decode().splitlines()
    verified = f"S7 VERIFIED {key} {PLAN}"
    timings = [line.split()[-1] for line in lines if re.fullmatch(r"real\s+\d+m\d+\.\d+s", line)]
    if (d.with_suffix(".rc").read_bytes() != b"0\n" or
            d.with_suffix(".git_commit.txt").read_text().strip() != revision or
            lines.count(PASS) != 1 or lines.count(verified) != 1 or
            lines.index(PASS) >= lines.index(verified) or len(timings) != 2 or
            len(list(d.glob("*.npz"))) != 1310):
        raise ValueError("incomplete evaluation "+key)
    raw = {name:(d/name).read_bytes() for name in FILES}
    receipt = dict(key=key, plan=PLAN, policy=policy, git_commit=revision, rc=0,
                   fk=PASS, verified=verified, real=timings, log_sha256=sha(log),
                   sha256={name:sha(data) for name, data in raw.items()})
    return {**{k:v.decode().replace("\r\n", "\n") for k,v in raw.items()},
            "receipt.json":encode(receipt).decode()}


def validate(key, plan, bundle):
    return validate_eval(key, plan, bundle, plan["lafan1_endpoints"][key], REV)


def validate_eval(key, plan, bundle, policy, revision):
    seed = int(key.rsplit("-", 1)[1])
    if set(bundle) != {*FILES, "receipt.json"}:
        raise ValueError("unexpected files")
    receipt = json.loads(bundle["receipt.json"])
    for name, expected in dict(key=key, plan=PLAN, policy=policy, git_commit=revision, rc=0,
                               fk=PASS, verified=f"S7 VERIFIED {key} {PLAN}").items():
        if receipt[name] != expected:
            raise ValueError(name)
    if (not re.fullmatch("[a-f0-9]{64}", receipt["log_sha256"]) or len(receipt["real"]) != 2
            or not all(re.fullmatch(r"\d+m\d+\.\d+s", s) for s in receipt["real"])):
        raise ValueError("log")
    for name in FILES:
        raw = bundle[name].encode()
        if name == "trials.csv":  # csv.DictWriter's original CRLF on the server
            raw = raw.replace(b"\n", b"\r\n")
        if sha(raw) != receipt["sha256"][name]:
            raise ValueError(name)
    lock = {r["name"][:-4]:r["steps"] for r in json.loads((DEST/"test.json").read_bytes())}
    trials = {}
    for t in csv.DictReader(io.StringIO(bundle["trials.csv"])):
        k = t["case"], t["engine"], t["clip"]
        if t["clip"] not in lock:
            raise ValueError("outside S7 test lock")
        n = lock[t["clip"]]
        first = int(t["first"]) if t["first"] else None
        if (k in trials or int(t["n_steps"]) != n or t["policy"] != policy
                or t["overlap"] != "0" or t["seed"] != str(seed)
                or not re.fullmatch("[a-f0-9]{64}", t["trace"])
                or t["failed"] != str(int(first is not None))
                or (first is not None and not 1 <= first <= n)
                or float(t["survival_s"]) != .02*(first or n)
                or not all(math.isfinite(float(t[m])) and float(t[m]) >= 0 for m in METRICS)):
            raise ValueError((key, k))
        trials[k] = t
    groups = set(product(plan["cases"], plan["engines"]))
    if set(trials) != set(product(plan["cases"], plan["engines"], lock)):
        raise ValueError("coverage")
    for s in json.loads(bundle["summary.json"]):
        g = s["case"], s["engine"]
        groups.remove(g)
        rows = [t for k,t in trials.items() if k[:2] == g]
        if s["n"] != 131 or s["seed"] != seed or any(
                not math.isclose(mean(float(t[m]) for t in rows), s[m], rel_tol=1e-12)
                for m in ("failed", *METRICS)):
            raise ValueError("summary")
    if groups:
        raise ValueError("missing summary")
    marked = flags(trials, json.loads(bundle["survivors.json"]))
    for k,t in trials.items():
        t["flag"] = int(k in marked)
    return trials


def paired(before, after):
    if before.keys() != after.keys() or not before:
        raise ValueError("unpaired")
    pairs = [(before[k], after[k]) for k in before]
    both = [(float(a["g_mpjpe_mm"]), float(b["g_mpjpe_mm"])) for a,b in pairs
            if a["failed"] == b["failed"] == "0"]
    return dict(n=len(pairs),
                before_fail=sum(int(a["failed"]) for a,b in pairs),
                after_fail=sum(int(b["failed"]) for a,b in pairs),
                recovered=sum(a["failed"] > b["failed"] for a,b in pairs),
                new_failures=sum(a["failed"] < b["failed"] for a,b in pairs),
                both_survived=len(both),
                before_mm=mean(a for a,b in both) if both else "",
                after_mm=mean(b for a,b in both) if both else "",
                delta_mm=mean(b-a for a,b in both) if both else "")


def aggregate(plan, data, *, arms=tuple(ORIGINS.values()),
              comparisons=(("sm","rev-sm"), ("sm","train_dual-sm"), ("rev-sm","train_dual-sm"))):
    scores, pairs, transfer, deviations = [], [], [], []
    for key, trials in data.items():
        for k,t in trials.items():
            if t["flag"]:
                deviations.append(dict(key=key, case=k[0], engine=k[1], clip=k[2],
                                       g_mpjpe_mm=t["g_mpjpe_mm"]))
    for seed, case in product([*SEEDS, "all"], [*plan["cases"], "perturbed"]):
        ids = SEEDS if seed == "all" else [seed]
        cases = plan["cases"][1:] if case == "perturbed" else [case]
        by = {}
        for arm, engine in product(arms, plan["engines"]):
            rows = {(s,c,clip):t for s in ids for (c,e,clip),t in data[f"{arm}-{s}"].items()
                    if e == engine and c in cases}
            by[arm,engine] = rows
            failed = sum(int(t["failed"]) for t in rows.values())
            scores.append(dict(seed=seed, case=case, arm=arm, engine=engine, n=len(rows),
                               failures=failed, survivors=len(rows)-failed,
                               flags=sum(t["flag"] for t in rows.values()),
                               **{m:mean(float(t[m]) for t in rows.values()) for m in METRICS}))
        for engine in plan["engines"]:
            for a,b in comparisons:
                pairs.append(dict(seed=seed, case=case, engine=engine, before=a, after=b,
                                  **paired(by[a,engine], by[b,engine])))
        for arm in arms:
            a,b = ("mx","mj") if arm == "rev-sm" else ("mj","mx")
            transfer.append(dict(seed=seed, case=case, arm=arm, before=a, after=b,
                                 **paired(by[arm,a], by[arm,b])))
    return dict(scores=scores, pairs=pairs, transfer=transfer, deviations=deviations)


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect")
    mode.add_argument("--ingest")
    mode.add_argument("--refresh", action="store_true")
    mode.add_argument("--ppo-receipt", action="store_true")
    args = cli.parse_args()
    plan = read_plan()
    if args.ppo_receipt:
        print(encode(ppo_receipt(plan)).decode(), end="")
        return
    if args.collect or args.ingest:
        key = args.collect or args.ingest
        bundle = collect(key, plan) if args.collect else json.load(sys.stdin)
        validate(key, plan, bundle)
        if args.collect:
            print(json.dumps(bundle, allow_nan=False))
        else:
            dest = BASE/key
            dest.mkdir(parents=True)
            for name, text in bundle.items():
                with (dest/name).open("xb") as f:
                    f.write(text.encode())
        return
    ppo_check(plan, json.loads((BASE/"ppo-accept.json").read_bytes()))
    data = {}
    for key in sorted(plan["lafan1_endpoints"]):
        bundle = {p.name:p.read_bytes().decode() for p in (BASE/key).iterdir()}
        data[key] = validate(key, plan, bundle)
    for name, rows in aggregate(plan, data).items():
        dest = BASE/(name+".csv")
        buf = io.StringIO()
        if rows:
            write_csv(buf, rows)
        else:
            buf.write("key,case,engine,clip,g_mpjpe_mm\n")
        raw = buf.getvalue().encode()
        if args.refresh:
            dest.write_bytes(raw)
        elif dest.read_bytes() != raw:
            raise ValueError(name)
        print(name, len(rows))


if __name__ == "__main__":
    main()
