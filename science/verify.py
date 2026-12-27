"""Verify exact paired coverage and re-score archived integrated states using FK."""

import argparse
import csv
import json
from itertools import product

import mujoco as mj
import numpy as np
from benchmark import ROOT, final_policy, frozen, locked, output, robot, sha
from metrics import CASES, schedule, score, summarize


def verify(name="e7full", job=None):
    rows = locked("test")
    root = output(name)
    policies = final_policy(job) if job else {s: frozen(s) for s in (42, 123)}
    verify_trials(rows, root, policies, 149732)


def verify_trials(rows, root, policies, steps):
    actors = {s: sha(p) for s, p in policies.items()}
    pairs = len(rows) * len(actors) * len(CASES)
    with (root / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    ids = {(int(t["seed"]), t["clip"], t["case"], t["engine"]): t for t in trials}
    if len(ids) != len(trials) or len(ids) != 2 * pairs:
        raise ValueError("duplicate or missing")
    model = mj.MjModel.from_xml_path(str(robot.XML))
    scratch = mj.MjData(model)
    total = 0
    results = {}
    for r in rows:
        with np.load(ROOT / r["file"]) as data:
            ref = data["body_pos_w"]
            quat = data["body_quat_w"][:, 0]
            bodies = list(data["body_names"])
        bid = [model.body(n).id for n in bodies]
        n = r["steps"]
        for seed, case, engine in product(actors, CASES, ("mj", "mx")):
            clip = r["name"][:-4]
            t = ids[seed, clip, case, engine]
            path = root / f"{seed}-{clip}-{case}-{engine}.npz"
            if (
                t["trace"] != sha(path)
                or t["policy"] != actors[seed]
                or int(t["n_steps"]) != n
                or int(t["overlap"]) != len(r["e7_windows"])
            ):
                raise ValueError(path)
            with np.load(path) as d:
                np.testing.assert_array_equal(d["lag"], schedule(case, n))
                np.testing.assert_array_equal(d["bodies"], bodies)
                q = d["qpos"]
                xyz = d["xyz"]
            if q.shape != (n, 26) or xyz.shape != ref[1:].shape:
                raise ValueError(path)
            fk = np.empty_like(xyz)
            for i, pose in enumerate(q):
                scratch.qpos[:] = pose
                mj.mj_kinematics(model, scratch)
                fk[i] = scratch.xpos[bid]
            np.testing.assert_allclose(fk, xyz, atol=1e-8)
            row = score(fk, ref[1:], q[:, 3:7], quat[1:])
            for k, v in row.items():
                if v is None:
                    if t[k] != "":
                        raise ValueError(k)
                else:
                    np.testing.assert_allclose(v, float(t[k]), atol=1e-8)
            results.setdefault((seed, case, engine), []).append(row)
            total += n
        print(clip, n)
    summary = json.loads((root / "summary.json").read_text())
    for entry in summary:
        key = entry["seed"], entry["case"], entry["engine"]
        for k, v in summarize(results.pop(key)).items():
            np.testing.assert_allclose(v, entry[k], atol=1e-8)
    if results or total != steps * len(actors) * len(CASES) * 2:
        raise ValueError("incomplete")
    print("PASS", pairs, "pairs", total, "endpoints")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", nargs="?", default="e7full")
    cli.add_argument("--job")
    args = cli.parse_args()
    verify(args.name, args.job)
