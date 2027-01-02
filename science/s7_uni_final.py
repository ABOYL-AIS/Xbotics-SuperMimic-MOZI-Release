"""Offline final-only Uni EMA export and replay. Never train or evaluate held-out clips."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REV = "6cab11f5f195e9a27cb5b3b1541cd4664c6394f4"
JOBS = {42: "j30b956d95ebe4b72", 123: "j2660495140104aed", 456: "j8c354ca5b4c246d6"}
SCALE = 0.051172214688845225
EVIDENCE = HERE/"evidence/s7/uni-final.json"
EVIDENCE_SHA256 = "7b68f058e9b1a4f1047211c1926bbeb7fa731fd4a89061c7765190b7c7679381"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    with p.open("x") as f:
        print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), file=f)


def validate(row, seed, axes):
    verified = row["verified"]
    start, endpoint = verified["start"], verified["endpoint"]
    check(verified["job"] == JOBS[seed] and type(verified["rc"]) is int and verified["rc"] == 0
          and start["git_commit"] == REV and start["seed"] == seed and start["dry_run"] is False
          and start["key"] == f"uni-{seed}" and start["parent"] is None and start["start_step"] == 0
          and start["envs"] == 4096 and start["iterations"] == 4000 and start["clips"] == 579
          and start["ema"] == .995 and set(start["seeds"].values()) == {seed}, "training identity")
    check([(x["iteration"], x["ema_updates"], x["transitions"]) for x in endpoint["saves"]]
          == [(2000, 2000, 20520960), (4000, 4000, 41000960)], "training counts")
    export = row["export"]
    check(endpoint["file"] == endpoint["saves"][-1]["file"] == "ckpt_004000.pt"
          and export["checkpoint"] == endpoint["saves"][-1]["sha256"]
          and export["iteration"] == 4000 and export["source"] == endpoint["source"] == "models.policy"
          and export["scale"] == SCALE and export["seed"] == seed and export["tensors"] == 42
          and export["different_live"] > 0, "EMA binding")
    check(row["reference"] == "Aeroplane_BR.bvh" and row["order_A"] == axes["policy_joints"]
          and row["order_C"] == axes["tree_joints"] and set(row["engines"]) == {"mj", "mx"},
          "deployment identity")
    for result in row["engines"].values():
        check(result["steps"] == 64, "short replay")
        for k, limit in (("action_A", 1e-4), ("target_C", SCALE*1e-4+1e-7)):
            check(len(result[k]) == 19 and all(type(v) in (int, float) and math.isfinite(v)
                  and 0 <= v <= limit for v in result[k]), k)
    for digest in [verified["manifest"], verified["receipt"], verified["log"], export["checkpoint"],
                   export["goals.npy"], export["ema.onnx"], *(r["capture"] for r in row["engines"].values())]:
        check(re.fullmatch("[0-9a-f]{64}", digest), "missing hash")
    json.dumps(row, allow_nan=False)


def validate_all(rows, axes):
    check(len(rows) == 3, "seed count")
    for row, seed in zip(rows, JOBS):
        validate(row, seed, axes)
    for k in ("checkpoint", "ema.onnx"):
        check(len({r["export"][k] for r in rows}) == 3, "duplicate weights")
    check(len({r["export"]["goals.npy"] for r in rows}) == 1, "different goals")


def replay(actor, goals, folder, captures, u):
    import numpy as np
    import torch
    limits = u.robot.policy_hard_limits()
    lo, hi = np.array([limits[j] for j in u.A]).T
    home = np.array([u.robot.HOME[j] for j in u.A])
    order = [u.A.index(j) for j in u.C]
    results = {}
    for engine in ("mj", "mx"):
        p = folder/(engine+".npz")
        check(u.digest(p) == captures[engine], "capture changed")
        with np.load(p, allow_pickle=False) as z:
            check(z["order_A"].tolist() == u.A and z["order_C"].tolist() == u.C, "capture axes")
            obs, actions, targets = z["obs"], z["action"], z["target"]
        check(obs.shape == (64,10,63) and actions.shape == targets.shape == (64,19)
              and np.isfinite(obs).all(), "capture shape")
        with torch.no_grad():
            native = torch.cat([actor(torch.from_numpy(obs[i:i+1]), goals[i:i+1])
                                for i in range(64)]).numpy().astype(float)
        check(native.shape == actions.shape, "action shape")
        expected = np.clip(home + SCALE*np.clip(native, -20., 20.), lo, hi)[:, order]
        results[engine] = dict(steps=64, capture=captures[engine],
                action_A=np.max(abs(native-actions), axis=0).tolist(),
                target_C=np.max(abs(expected-targets), axis=0).tolist())
    return results


def export(seed, folder, d, src):
    # A fresh interpreter per seed keeps the upstream task registry isolated.
    import torch
    import numpy as np
    sys.path.insert(0, str(src))
    import s7_uni as u
    import s7_uni_train as gate
    check(not torch.cuda.is_available() and __debug__, "CPU only")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    job = d/"jobs"/f"uni-{seed}"
    verified = read(folder/"verified.json")
    check(verified == gate.verify_job(d, job, seed, REV, JOBS[seed], False), "changed receipt")
    ckpt = job/"ckpt_004000.pt"
    check(u.digest(d/"external/train.pt") == gate.PACK, "train pack")
    rows = u.verify()
    check(len(rows) == 579 and all(r["split"] == "train" for r in rows), "training only")
    check(rows[0]["name"] == "Aeroplane_BR.bvh", "first reference")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    gate.checkpoint(state, 4000, False)
    ema = state["models"]["policy"]
    check(all(torch.isfinite(v).all() for v in ema.values()), "nonfinite EMA")
    different = sum(not torch.equal(v, state["models"]["policy_live"][k]) for k,v in ema.items())
    learner, scale = u.make(folder)
    check(scale == SCALE and learner.mdp.motion._ref.shape == (2528373,51), "policy contract")
    actor = learner.actor_module.cpu().eval()
    actor.load_state_dict(ema, strict=True)
    check(all(torch.equal(v, ema[k]) for k,v in actor.state_dict().items()), "native load")
    goals = learner.mdp.motion.goal(torch.arange(64),10).cpu()
    check(goals.shape == (64,530) and torch.isfinite(goals).all(), "goals")
    with (folder/"goals.npy").open("xb") as out:
        np.save(out, goals.numpy(), allow_pickle=False)
    with torch.no_grad():
        torch.onnx.export(actor, (torch.zeros(1,10,63), goals[:1]), str(folder/"ema.onnx"),
                          opset_version=18, input_names=["obs","goal"], output_names=["action"], dynamo=False)
    meta = dict(seed=seed, iteration=4000, source="models.policy", checkpoint=u.digest(ckpt),
                scale=scale, tensors=len(ema), different_live=different)
    for name in ("goals.npy", "ema.onnx"):
        meta[name] = u.digest(folder/name)
    write(folder/"export.json", meta)
    # Use the scoring runtime for both simulators, separate from UniLab/MuJoCo 4.
    out = subprocess.check_output(["bash", "science/s7_cpu.sh", str(HERE/"s7_uni_parity.py"),
                                   str(folder), "--capture"], text=True)
    capture, = [json.loads(line.removeprefix("UNI CAPTURE ")) for line in out.splitlines()
                if line.startswith("UNI CAPTURE ")]
    results = replay(actor, goals, folder, capture["captures"], u)
    if hasattr(learner.env, "close"):
        learner.env.close()
    check(all(u.digest(folder/n) == meta[n] for n in ("ema.onnx", "goals.npy"))
          and u.digest(job/"done.sha256") == verified["manifest"]
          and gate.manifest(job) == (job/"done.sha256").read_text(), "changed during replay")
    row = dict(verified=verified, export=meta, reference=capture["reference"],
               order_A=u.A, order_C=u.C, engines=results)
    validate(row, seed, u.P)
    write(folder/"parity.json", row)


def verify_archive(d, rows):
    root = d / "uni-final-d68f79d"
    check(read(root / "uni-final.json") == rows, "summary changed")
    for seed, row in zip(JOBS, rows):
        folder = root / str(seed)
        entry = d / "external" / REV / "science/s7_uni_train.sh"
        raw = subprocess.check_output(["bash", entry, REV, str(seed), "--verify", JOBS[seed]])
        check(json.loads(raw) == row["verified"] == read(folder / "verified.json")
              and read(folder / "parity.json") == row
              and read(folder / "export.json") == row["export"], "raw receipts")
        hashes = {name: row["export"][name] for name in ("ema.onnx", "goals.npy")}
        hashes.update({engine + ".npz": data["capture"] for engine, data in row["engines"].items()})
        for name, expected in hashes.items():
            check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name)


def collect(dest, d, src):
    dest.mkdir(mode=0o700)
    env = os.environ.copy()
    e = Path(env["LAB_ENV_ROOT"])/"xbotics-supermimic"
    uni = Path(env["LAB_REPO_ROOT"])/"xbotics-supermimic-upstream/uni-s7"
    env.update(PYTHONPATH=os.pathsep.join(map(str, [e/"uni-s7", uni/"src", uni/"tasks/src"])),
               WANDB_MODE="disabled", MUJOCO_GL="disable", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", XDG_CACHE_HOME=str(d/"home/cache"), WARP_CACHE_PATH=str(d/"tmp/warp"))
    for seed, jid in JOBS.items():
        folder = dest/str(seed)
        folder.mkdir()
        out = subprocess.check_output(["bash", src/"s7_uni_train.sh", REV, str(seed), "--verify", jid])
        write(folder/"verified.json", json.loads(out))
        print("VERIFIED", seed, jid, flush=True)
    rows = []
    for seed in JOBS:
        folder = dest/str(seed)
        with (folder/"run.log").open("x") as log:
            subprocess.run([e/"baseline/bin/python", "-Bu", Path(__file__).resolve(), "--export",
                            str(folder), "--seed", str(seed)], check=True, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
        rows.append(read(folder/"parity.json"))
        print("REPLAY", seed, flush=True)
    validate_all(rows, read(src/"s7_uni.json"))
    write(dest/"uni-final.json", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--raw", action="store_true")
    cli.add_argument("--seed", type=int, choices=JOBS)
    args = cli.parse_args()
    if args.collect or args.export:
        check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "explicitly disable CUDA")
        d = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
        src = d/"external"/REV/"science"
        dest = (args.collect or args.export.parent).resolve()
        check(dest.parent == d and dest.name.startswith("uni-final-"), "fresh S7 export directory")
        if args.collect:
            collect(dest, d, src)
        else:
            check(args.export == dest/str(args.seed), "seed directory")
            export(args.seed, args.export, d, src)
    else:
        data = EVIDENCE.read_bytes()
        check(hashlib.sha256(data).hexdigest() == EVIDENCE_SHA256, "archive digest")
        rows = json.loads(data)
        validate_all(rows, read(HERE/"s7_uni.json"))
        if args.raw:
            verify_archive(Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7", rows)
        print("Uni final EMA, 3 seeds, 64 training frames per engine OK")
