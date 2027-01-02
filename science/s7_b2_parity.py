"""Independent process verification of B2 snapshots on one training reference."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

import benchmark as b
from rl.tasks.supermimic.configs.actuator_cfg import ActuatorCfg
from tools.sim2sim import MoziSuperMimicSim2Sim, quat_to_mat
from s7_b2_env import A, C, ORDER, BASE, D, SCALE, PLAN
from s7_b2_train import LOCK, compare, load_actor, open_graph
from s7_b2_ledger import CAPACITY_KEY, PROBE_KEY, digest, check, schedule


class Player(MoziSuperMimicSim2Sim):
    def _build_obs(self):
        x, i, d = self.bundle.motion, self.time_step, self.data
        rot = quat_to_mat(d.qpos[3:7])
        relative = rot.T @ quat_to_mat(x["body_quat_w"][i, 0])
        return np.concatenate([
            x["joint_pos"][i, ORDER], x["joint_vel"][i, ORDER],
            rot.T @ (x["body_pos_w"][i, 0] - d.qpos[:3]), relative[:, :2].reshape(-1),
            rot.T @ d.qvel[:3], d.qvel[3:6], d.qpos[self.policy_qids] - self.bundle.default_q_action,
            d.qvel[self.policy_dids], self.last_action,
        ]).astype(np.float32)[None]


def make_bundle(ref, net):
    with np.load(ref, allow_pickle=False) as data:
        x = {k:data[k] for k in ("joint_names", "joint_pos", "joint_vel", "body_names", "body_pos_w",
                                 "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
    check(tuple(x["joint_names"]) == C and x["body_names"][0] == "trunk", "reference")
    home = np.array([b.robot.HOME[j] for j in A])
    limits = b.robot.policy_hard_limits()
    lo, hi = np.array([limits[j] for j in A]).T
    act = ActuatorCfg()

    def infer(obs, frame):
        return net.run(None, {net.get_inputs()[0].name:obs})[0][0].astype(float)

    return SimpleNamespace(body_names=tuple(x["body_names"]),
        tree_joint_names=C, action_joint_names=A, anchor_body_name="trunk",
        anchor_body_idx=0, ref_anchor_quat_w=x["body_quat_w"][:, 0], meta={},
        kp_fw_legs=16., kp_fw_others=10., kp_fw_tree=np.array([act.joint_kp_fw(j) for j in C]),
        action_dim=19, history_length=1, motion=x, num_frames=len(x["joint_pos"]),
        joint_vel_source="simulation", default_q_action=home, action_scale=np.full(19, SCALE),
        action_lo=lo, action_hi=hi, policy_in_tree_idx=np.array(ORDER), act=infer)


@torch.no_grad()
def parity(pt, graph, it, envs):
    check(digest(BASE/"train.json") == PLAN["locks"]["train"], "manifest")
    r = json.loads((BASE/"train.json").read_bytes())[0]
    ref = BASE / r["file"]
    check(ref.resolve() == BASE/"train"/ref.name and digest(ref) == r["npz"], "training only")
    actor = load_actor(pt, it, envs)
    bundle = make_bundle(ref, open_graph(graph))
    home, lo, hi = bundle.default_q_action, bundle.action_lo, bundle.action_hi
    results = {}
    for engine in ("mj", "mx"):
        sim = Player(bundle, b.robot.XML, b.robot.BAM_JSON, delay_ms=24, loop_mode="hold",
                     gyro_frame="trunk", action_clip=0.)
        sim.reset(frame=0)
        with tempfile.TemporaryDirectory() as tmp:
            mx = b.MotrixStepper(sim, b.compile_scene(Path(tmp))) if engine=="mx" else None
            b.setup(sim, "nominal", mx)
            errors = []
            for i in range(64):
                sim.delay_queue.lag = 6
                obs = torch.from_numpy(sim._build_obs())
                y = actor(TensorDict({"actor":obs}, batch_size=[1]))[0].numpy().astype(float)
                check(sim.step()["frame"] == i, "clock")
                targets = np.clip(home + SCALE*y, lo, hi)
                expected = np.array([targets[A.index(j)] for j in C])
                errors.append([abs(y-sim.last_action), abs(expected-list(sim.delay_queue)[-1])])
            action, target = np.max(errors, axis=0)
            check(np.isfinite(errors).all() and action.max() <= 1e-4 and target.max() <= min(1e-4, SCALE*1e-4+1e-7),
                  "deployment")
            results[engine] = dict(steps=64, action_A=action.tolist(), target_C=target.tolist())
    return dict(sha256=digest(pt), onnx=digest(graph), reference=r["name"], engines=results)


def readback(folder):
    b.init_worker()
    start = json.loads((folder/"start.json").read_bytes())
    complete = json.loads((folder/"complete.json").read_bytes())
    check(start["mode"] in ("cpu", "gpu-probe") and start["lock"] == LOCK and start["seed"] == 42
          and start["parent"] is None and not (folder/"stopped.json").exists(), "probe only")
    n, updates = (8, 2) if start["mode"] == "cpu" else (4096, 6)
    check(complete["start"] == digest(folder/"start.json") and start["envs"] == n and start["updates"] == updates
          and complete["updates"] == digest(folder/"updates.jsonl"), "ledger")
    rows = [json.loads(line) for line in (folder/"updates.jsonl").read_text().splitlines()]
    check(len(rows) == updates and all(row["iteration"] == i and row["interactions"] == n*24*(i+1)
                                      for i,row in enumerate(rows)), "budget")
    snapshots = []
    for it, row in zip(schedule(updates), complete["saved"], strict=True):
        step = folder/f"step_{it}"
        pt, graph = step/f"model_{it}.pt", step/f"model_{it}.onnx"
        check(row == json.loads((step/"receipt.json").read_bytes()) and row["iteration"] == it
              and row["interactions"] == (it+1)*24*n and 0 <= row["max_abs"] <= 1e-4
              and row["checkpoint"] == digest(pt) and row["onnx"] == digest(graph), "checkpoint readback")
        error = compare(pt, graph, it, n)
        check(0 <= error <= 1e-4, "independent ONNX readback")
        snapshots.append(dict(iteration=it, checkpoint=row["checkpoint"], onnx=row["onnx"],
                              max_abs=error, normalizer_count=row["interactions"], adam=(it+1)*20))
    result = parity(pt, graph, it, n)
    check(result["sha256"] == row["checkpoint"] and result["onnx"] == row["onnx"],
          "checkpoint or export changed during playback")
    if start["mode"] == "gpu-probe":
        result["snapshots"] = snapshots
        result["order_A"], result["order_C"] = list(A), list(C)
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    check(path.is_relative_to(D/"tmp") or path in (D/"jobs"/PROBE_KEY, D/"jobs"/CAPACITY_KEY), "probe folder")
    print("B2 PARITY", json.dumps(readback(path), sort_keys=True))
