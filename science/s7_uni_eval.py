"""Single-use CPU evaluation of the three approved Uni EMA exports."""
import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import s7_uni_final as final
from s7_uni_final import check

TEST = "3ab897713584f445add71734b9552231a4ed09e6116d5be0dae955133dccccd2"
POLICIES = {
    42: "7d6e9684ca0cee33878ec73c3945d5c10948be4c01eb5cdb1422cb2488fe3edf",
    123: "ef130f9873a7809e840e489a535cf3b1e0b170c86bc54fed4a533851f0fd138e",
    456: "a8feda12aa60fa2691e5878ca11904e6a4eedd1ded081b00a4a0b0aefa4fea98",
}
GEOMETRY = "bb4a091afa2ce7b3897dd0fad507424607c42da11975d8e7aa6c11bb80fd6d53"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved():
    check(sha(final.EVIDENCE) == final.EVIDENCE_SHA256, "abf0895 archive")
    rows = final.read(final.EVIDENCE)
    final.validate_all(rows, final.read(final.HERE/"s7_uni.json"))
    check({r["export"]["seed"]: r["export"]["ema.onnx"] for r in rows} == POLICIES,
          "released EMA set")
    check(sha(final.HERE/"s7locks/test.json") == TEST, "test lock")
    return rows


def endpoints(root):
    paths = {}
    for row in approved():
        seed = row["export"]["seed"]
        p = root/"uni-final-d68f79d"/str(seed)/"ema.onnx"
        check(p.resolve() == p and sha(p) == POLICIES[seed]
              and final.read(p.parent/"parity.json") == row, "wrong endpoint")
        paths[seed] = p
    return paths


def fresh(root):
    check(not any(root.glob("eval-uni*")), "prior Uni attempt or output")


@lru_cache(maxsize=1)
def geometry():
    p = Path(os.environ["LAB_REPO_ROOT"])/"xbotics-supermimic-upstream/uni-s7/src/unisupermimic/contracts/geometry.py"
    check(sha(p) == GEOMETRY, "upstream geometry")
    spec = importlib.util.spec_from_file_location("uni_geometry", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def goals(x):
    """MotionLib.goal for one 50 Hz clip, float32 compact layout and local clamp."""
    import numpy as np
    import torch
    from benchmark import robot
    g = geometry()
    a, c = robot.JOINTS, robot.TREE_JOINTS
    check(tuple(x["joint_names"]) == c and x["body_names"][0] == "trunk"
          and x["fps"].item() == 50, "reference axes")
    at = [c.index(j) for j in a]
    ref = torch.tensor(np.column_stack((x["root_pos_w"], x["root_quat_w"], x["joint_pos"][:, at],
                       x["root_lin_vel_w"], x["root_ang_vel_w"], x["joint_vel"][:, at])), dtype=torch.float32)
    n = len(ref)
    check(ref.shape == (n, 51) and torch.isfinite(ref).all(), "compact reference")
    ids = (torch.arange(n)[:, None] + torch.arange(1, 11)).clamp(max=n-1)
    r = ref[ids]
    rot = g.quat_to_mat(r[..., 3:7])
    heading = g.yaw_mat(g.quat_to_mat(ref[:, 3:7])).transpose(-1, -2).unsqueeze(1)
    features = torch.cat((g.matvec(heading, r[..., :3] - ref[:, None, :3]),
                          g.mat_to_6d(g.matmul(heading, rot)),
                          g.matvec(rot.transpose(-1, -2), r[..., 26:29]),
                          g.matvec(rot.transpose(-1, -2), r[..., 29:32]),
                          r[..., 7:26], r[..., 32:51] * .1), -1)
    check(torch.isfinite(features).all(), "nonfinite goals")
    return features.reshape(n, 530).numpy()


@lru_cache(maxsize=1)
def session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == POLICIES[int(path.parent.name)], "policy bytes")
    return ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])


def bundle(path, ref):
    import numpy as np
    from s7_uni_parity import make_bundle
    with np.load(ref, allow_pickle=False) as f:
        x = dict(f)
    return make_bundle(x, final.SCALE, goals(x), session(path))


def contract(actor, _):
    from benchmark import robot
    check(actor.action_joint_names == robot.JOINTS and actor.history_length == 10
          and actor.action_dim == 19 and actor.joint_vel_source == "simulation"
          and actor.anchor_body_idx == 0, "Uni adapter")


def player(*args, **kwargs):
    from s7_uni_parity import Player
    return Player(*args, gyro_frame="trunk", action_clip=20., **kwargs)


def preflight(root, paths, b):
    import numpy as np
    row = final.read(final.HERE/"s7locks/train.json")[0]
    ref = root/"refs-v1"/row["file"]
    check(row["name"] == "Aeroplane_BR.bvh" and sha(ref) == row["npz"], "training fixture")
    with np.load(ref, allow_pickle=False) as f:
        target = goals(dict(f))
    b.init_worker()
    for seed, path in paths.items():
        folder = path.parent
        check(sha(folder/"goals.npy") == final.read(folder/"export.json")["goals.npy"], "goals")
        np.testing.assert_array_equal(target[:64], np.load(folder/"goals.npy", allow_pickle=False))
        # Only replay the archived training-side observations here.
        actor = bundle(path, ref)
        contract(actor, None)
        for engine in ("mj", "mx"):
            with np.load(folder/(engine+".npz"), allow_pickle=False) as sample:
                actions = np.stack([actor.act(obs[None], i) for i, obs in enumerate(sample["obs"])])
                np.testing.assert_allclose(actions, sample["action"], atol=1e-6, rtol=0)
    with tempfile.TemporaryDirectory() as tmp:
        fixture = dict(row, file=str(ref.relative_to(b.ROOT)), e7_windows=[])
        for engine in ("mj", "mx"):
            b.trial((Path(tmp), 42, paths[42], fixture, "nominal", engine, 64))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("preflight", "evaluate", "verify"))
    cli.add_argument("seed", nargs="?", type=int, choices=POLICIES)
    args = cli.parse_args()
    seed = args.seed
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and multiprocessing.get_start_method() == "fork", "CPU fork runtime required")
    check((seed is None) == (args.mode == "preflight"), "seed")
    from s7_eval import D, PLAN, b, inputs, diagnostics, verify_trials
    import torch
    torch.set_num_threads(1)
    paths = endpoints(D)
    plan, rows = inputs()
    check(plan["locks"]["test.json"] == TEST and list(paths) == plan["seeds"], "population")
    print(json.dumps(dict(test=TEST, policies=POLICIES), sort_keys=True), flush=True)
    # Only substitute the actor interface. Frozen trial, setup, lag, FK and scoring stay intact.
    with patch.object(b, "SuperMimicOnnxBundle", bundle), patch.object(b, "contract", contract), \
            patch.object(b, "XYPlayer", player):
        if seed is None:
            fresh(D)
            preflight(D, paths, b)
            return
        key = f"uni-{seed}"
        dest = D/("eval-"+key)
        policies = {seed: paths[seed]}
        if args.mode == "evaluate":
            (D/"eval-uni.once"/key).mkdir()
            b.run(dest, policies, rows=rows)
            b.save(dest/"survivors.json", diagnostics(dest, rows, seed))
        else:
            verify_trials(rows, dest, policies, 531826)
            check(diagnostics(dest, rows, seed) == final.read(dest/"survivors.json"), "survivors")
            print("S7 VERIFIED", key, PLAN)


if __name__ == "__main__":
    main()
