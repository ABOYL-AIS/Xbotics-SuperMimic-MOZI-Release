"""Cross-engine replay of fixed ONNX checkpoints, one independent trial per engine."""

import argparse
import csv
import json
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from action_lag import Lag
from data import REPO, ROOT, save, sha
from e1_player import XYPlayer, contract
from metrics import CASES, schedule, score, summarize
from stage2_backend import SOLES, MotrixStepper, compile_scene, robot
from tools.sim2sim import SuperMimicOnnxBundle


def locked(split):
    manifest = REPO / "science/locks" / (split + ".json")
    rows = json.loads(manifest.read_text())
    if sha(ROOT / manifest.name) != sha(manifest):
        raise ValueError("manifest changed")
    if {p.name for p in (ROOT / split).iterdir()} != {
        Path(r["file"]).name for r in rows
    }:
        raise ValueError("unexpected library membership")
    for r in rows:
        if (
            r["split"] != split
            or (r["subject"] == 5) != (split == "test")
            or sha(ROOT / r["file"]) != r["npz"]
        ):
            raise ValueError(r)
    return rows


def frozen(seed):
    run = f"PGA-{seed}"
    p = ROOT.parent / "e7/evaluation" / run / "selection.json"
    locks = dict(
        line.split()[::-1]
        for line in (REPO / "eval/records/e7/locked.sha256").read_text().splitlines()
    )
    if sha(p) != locks[run + "/selection.json"]:
        raise ValueError("selection changed")
    pick = json.loads(p.read_text())["selected"]
    policy = (
        ROOT.parent
        / "e7"
        / run
        / "train/checkpoints"
        / f"iter{pick['step']}"
        / "policy.onnx"
    )
    if sha(policy) != pick["sha256"]:
        raise ValueError("actor changed")
    return policy


def setup(sim, case, mx):
    m, d = sim.model, sim.data
    if case == "load":
        mass = m.body("trunk").mass[0] + 0.25
        m.body("trunk").mass[0] = mass
        mj.mj_setConst(m, mj.MjData(m))
        if mx:
            mx.root.set_mass_override(mx.data, np.array([mass], np.float32))
            np.testing.assert_allclose(
                mx.root.get_mass_override(mx.data), mass, rtol=1e-5
            )
    if case == "slip":
        for name in ("floor", *SOLES):
            friction = m.geom(name).friction
            friction[0] = 0.15
            if mx:
                geom = mx.model.get_geom(name)
                geom.set_friction_override(mx.data, friction.astype(np.float32))
                np.testing.assert_allclose(
                    geom.get_friction_override(mx.data)[0], friction, rtol=1e-5
                )
    if case == "push":
        step = sim._mujoco.mj_step

        class Push:
            def mj_step(self, model, data):
                active = 10 <= sim.time_step < 15
                if mx and active:
                    mx.root.add_external_force(
                        mx.data, np.array([[0, 5, 0]], np.float32), local=False
                    )
                elif not mx:
                    data.xfrc_applied[sim.trunk_id, 1] = 5 if active else 0
                step(model, data)

        sim._mujoco = Push()
    sim.delay_queue = Lag([d.qpos[sim.tree_qids].copy()] * 14, maxlen=14)


def trial(job):
    dest, seed, path, r, case, engine, limit = job
    b = SuperMimicOnnxBundle(path, ROOT / r["file"])
    contract(b, "PGA")
    if (
        tuple(b.tree_joint_names) != tuple(robot.TREE_JOINTS)
        or len(set(b.action_joint_names)) != 19
        or b.num_frames != r["steps"] + 1
    ):
        raise ValueError("actor or reference")
    sim = XYPlayer(b, robot.XML, robot.BAM_JSON, delay_ms=24, loop_mode="hold")
    sim.reset(frame=0)
    mx = None
    if engine == "mx":
        with tempfile.TemporaryDirectory() as d:
            mx = MotrixStepper(sim, compile_scene(Path(d)))
    setup(sim, case, mx)
    n = limit or r["steps"]
    lags = schedule(case, n)
    q = np.empty((n, sim.model.nq))
    positions = np.empty((n, len(b.body_names), 3))
    bodies = [sim.model.body(name).id for name in b.body_names]
    scratch = mj.MjData(sim.model)
    for i, lag in enumerate(lags):
        sim.delay_queue.lag = lag
        if sim.step()["frame"] != i:
            raise ValueError("frame mismatch")
        q[i] = scratch.qpos[:] = sim.data.qpos
        mj.mj_kinematics(sim.model, scratch)
        positions[i] = scratch.xpos[bodies]
    metrics = score(
        positions,
        b.motion["body_pos_w"][1 : n + 1],
        q[:, 3:7],
        b.ref_anchor_quat_w[1 : n + 1],
    )
    name = Path(r["file"]).stem
    trace = dest / f"{seed}-{name}-{case}-{engine}.npz"
    with trace.open("xb") as f:
        np.savez_compressed(
            f, qpos=q, xyz=positions, lag=lags, bodies=np.array(b.body_names)
        )
    out = dict(
        seed=seed,
        clip=name,
        case=case,
        engine=engine,
        n_steps=n,
        overlap=len(r["e7_windows"]),
        policy=sha(path),
        trace=sha(trace),
        **metrics,
    )
    print(trace.name, n, flush=True)
    return out


def init_worker():
    import motrixsim

    motrixsim.init_thread_pool(1)


def run(dest, policies, smoke=False, *, rows=None):
    if rows is None:
        rows = locked("train" if smoke else "test")
    dest.mkdir()
    jobs = [
        (dest, seed, p, r, c, e, 25 if smoke else None)
        for seed, p in policies.items()
        for r in (rows[:1] if smoke else rows)
        for c in CASES
        for e in ("mj", "mx")
    ]
    with ProcessPoolExecutor(4 if smoke else 24, initializer=init_worker) as pool:
        results = list(pool.map(trial, jobs))
    with (dest / "trials.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    summary = []
    for seed in policies:
        for case in CASES:
            for engine in ("mj", "mx"):
                rs = [
                    r
                    for r in results
                    if (r["seed"], r["case"], r["engine"]) == (seed, case, engine)
                ]
                summary.append(
                    dict(seed=seed, case=case, engine=engine, **summarize(rs))
                )
    save(dest / "summary.json", summary)


def final_policy(job):
    if not re.fullmatch(r"(sm|ppo|mx|dr|kl|short)-(42|123|456)", job):
        raise ValueError("expected arm-seed")
    arm, seed = job.split("-")
    base = ROOT / "s3" if arm in ("dr", "kl", "short") else ROOT
    root = base / "jobs" / job
    files = ["latest.pt", "policy.onnx", "train.jsonl", "git_commit.txt"]
    expected = [f"{sha(root / name)}  {name}" for name in files]
    if (root / "done.sha256").read_text().splitlines() != expected:
        raise ValueError("unfinished or altered training output")
    rows = (root / "git_commit.txt").read_text().splitlines()
    if not rows or any(line.split()[1:3] != [arm, seed] for line in rows):
        raise ValueError("wrong training job")
    last = json.loads((root / "train.jsonl").read_text().splitlines()[-1])
    if last["transitions"] != {"mx": 131072, "kl": 524288}.get(arm, 50331648):
        raise ValueError("incomplete budget")
    return {int(seed): root / "policy.onnx"}


def output(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("expected a new run name")
    if re.match(r"eval-(dr|short|kl)-", name):
        return ROOT / "s3" / name
    return ROOT / name


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--job", help="completed S2 arm-seed, e.g. sm-42")
    args = cli.parse_args()
    policies = (
        final_policy(args.job)
        if args.job
        else {s: frozen(s) for s in ([42] if args.smoke else [42, 123])}
    )
    run(output(args.name), policies, args.smoke)
