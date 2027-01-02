"""Matched S7-A comparisons. Never use full-trial error means to rank policies."""
from itertools import product
from statistics import mean
import sys

from s7_control_tables import ROOT, validate
from s7_tables import BASE, SEEDS, paired, read_plan, validate as legacy, write_csv


def contrast(before, after):
    result = paired(before, after)
    recovered = [k for k in before if before[k]["failed"] == "1" and after[k]["failed"] == "0"]
    result["recovered_unflagged"] = sum(after[k]["flag"] == 0 for k in recovered)
    result["recovered_flagged"] = sum(after[k]["flag"] == 1 for k in recovered)
    for label, rows in (("before", before), ("after", after)):
        result[label+"_survival_s"] = mean(float(t["survival_s"]) for t in rows.values())
        result[label+"_survivors"] = sum(t["failed"] == "0" for t in rows.values())
        result[label+"_flags"] = sum(t["flag"] for t in rows.values())
    return result


def read_trials(plan):
    data = {}
    for seed, arm in product(SEEDS, ("ppo", "sm", "lafan1_sm")):
        old = arm == "lafan1_sm"
        key = f"{'sm' if old else arm}-{seed}"
        folder = BASE/key if old else ROOT/arm/key
        bundle = {p.name:p.read_text() for p in folder.iterdir()}
        data[arm, seed] = legacy(key, plan, bundle) if old else validate(key, bundle, plan)[1]
    return data


def comparisons(plan, data):
    for seed, case in product([*SEEDS, "all"], [*plan["cases"], "perturbed"]):
        seeds = SEEDS if seed == "all" else [seed]
        cases = plan["cases"][1:] if case == "perturbed" else [case]
        by = {}
        for arm, engine in product(("ppo", "sm", "lafan1_sm"), plan["engines"]):
            rows = {(s, c, clip): t for s in seeds for (c, e, clip), t in data[arm, s].items()
                    if e == engine and c in cases}
            if len(rows) != len(seeds)*len(cases)*131:
                raise ValueError("incomplete paired population")
            by[arm, engine] = rows
        for engine in plan["engines"]:
            for arm in ("ppo", "lafan1_sm"):
                yield dict(seed=seed, case=case, before=arm, after="sm",
                           from_engine=engine, to_engine=engine,
                           **contrast(by[arm, engine], by["sm", engine]))
        for arm in ("ppo", "sm"):
            yield dict(seed=seed, case=case, before=arm, after=arm,
                       from_engine="mj", to_engine="mx",
                       **contrast(by[arm, "mj"], by[arm, "mx"]))


if __name__ == "__main__":
    plan = read_plan()
    write_csv(sys.stdout, list(comparisons(plan, read_trials(plan))))
