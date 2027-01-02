"""Evaluate only the nine frozen LAFAN1 endpoints on the S7 test lock."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import benchmark as b
from s7_lock import DEST, verify
from verify import verify_trials

PLAN = "996a8fec9b6f9cf0c07715e9fd57558fcd3904fbd1597e3f75e415be95d833c4"
D = b.ROOT / "s7"


def inputs():
    if b.sha(DEST/"plan.json") != PLAN:
        raise ValueError("unreviewed S7 plan")
    plan = verify()
    base = D/"refs-v1"
    test = base/"test"
    manifest = base/"test.json"
    if (b.sha(manifest) != plan["locks"]["test.json"] or
            test.resolve() != test or manifest.resolve() != manifest):
        raise ValueError("wrong test lock or directory")
    rows = json.loads(manifest.read_bytes())
    if (len(rows) != 131 or sum(r["steps"] for r in rows) != 531826 or
            {base/r["file"] for r in rows} != set(test.iterdir()) or
            set(plan["styles"]["test"]) & set(plan["styles"]["train"]) or
            list(b.CASES) != plan["cases"] or plan["engines"] != ["mj","mx"]):
        raise ValueError("S7 population")
    adapted = []
    for r in rows:
        path = base/r["file"]
        if (r["split"] != "test" or r["style"] not in plan["styles"]["test"]
                or path != test/(Path(r["name"]).stem+".npz")
                or path.resolve() != path or b.sha(path) != r["npz"]):
            raise ValueError("invalid S7 reference "+r["name"])
        # Both benchmark.trial and verify_trials resolve against the science root.
        # E7 used LAFAN1 only; no S7 clip was one of its benchmark windows.
        adapted.append(dict(r, file=str(path.relative_to(b.ROOT)), e7_windows=[]))
    return plan, adapted


def policy(key, plan):
    if key not in plan["lafan1_endpoints"]:
        raise ValueError("unregistered actor")
    seed = int(key.split("-")[-1])
    if key.startswith("train_"):
        from s6_endpoint import endpoint
        p = endpoint(key.removeprefix("train_"))
    elif key.startswith("rev-"):
        from s5_eval import endpoint
        p = endpoint(key)[seed]
    else:
        p = b.final_policy(key)[seed]
    if b.sha(p) != plan["lafan1_endpoints"][key]:
        raise ValueError("wrong policy")
    return seed, p


def diagnostics(dest, rows, seed):
    with (dest/"trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    result = []
    refs = {}
    for t in trials:
        if t["failed"] != "0":
            continue
        clip, case, engine = (t[k] for k in ("clip","case","engine"))
        if clip not in refs:
            r, = [r for r in rows if r["name"][:-4] == clip]
            with np.load(b.ROOT/r["file"]) as data:
                refs[clip] = data["body_pos_w"][1:,0,:2].astype(float)
        ref = refs[clip]
        trace = dest/f"{seed}-{clip}-{case}-{engine}.npz"
        if b.sha(trace) != t["trace"]:
            raise ValueError("trace changed")
        with np.load(trace) as data:
            xy = data["xyz"][:,0,:2]
        lengths = [float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) for p in (ref,xy)]
        drift = np.linalg.norm(xy-ref,axis=1)
        result.append([clip,case,engine,*lengths,float(drift.mean()),float(drift.max())])
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("key")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    plan, rows = inputs()
    if args.key == "preflight":
        for k in plan["lafan1_endpoints"]:
            seed, p = policy(k, plan)
            bundle = b.SuperMimicOnnxBundle(p, b.ROOT/rows[0]["file"])
            b.contract(bundle, "PGA")
            if bundle.num_frames != rows[0]["steps"]+1:
                raise ValueError(k)
            print(k, seed, b.sha(p))
        print("LOCK OK", len(rows), len({r["style"] for r in rows}), sum(r["steps"] for r in rows))
        return
    seed, p = policy(args.key, plan)
    dest = D/("eval-"+args.key)
    if args.verify:
        verify_trials(rows,dest,{seed:p},531826)
        if diagnostics(dest,rows,seed) != json.loads((dest/"survivors.json").read_bytes()):
            raise ValueError("survivor disagreement")
        print("S7 VERIFIED", args.key, PLAN)
    else:
        b.run(dest,{seed:p},rows=rows)
        b.save(dest/"survivors.json",diagnostics(dest,rows,seed))


if __name__ == "__main__":
    main()
