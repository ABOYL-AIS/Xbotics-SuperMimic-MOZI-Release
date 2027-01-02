"""Read-only Uni EMA transfer check on the first locked training clip."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch

import benchmark as b
from rl.tasks.supermimic.configs.actuator_cfg import ActuatorCfg
from s7_lock import DEST, verify
from tools.sim2sim import MoziSuperMimicSim2Sim


class Player(MoziSuperMimicSim2Sim):
    def _build_obs(self):
        return np.stack(self.proprio_hist)[None]


@torch.no_grad()
def check(folder):
    report = json.loads((folder/"result-probe.json").read_bytes())
    assert report["updates"] == 2 and report["ema_changes"] > 0
    for k, name in (("ref","ema.pt"),("onnx","ema.onnx")):
        assert b.sha(folder/name) == report[k]
    torch.set_num_threads(1)
    b.init_worker()
    model = torch.jit.load(str(folder/"ema.pt"), map_location="cpu").eval()
    results, row = play(folder, report["scale"], model=model)
    print("UNI PARITY PASS",json.dumps(dict(ref=row["name"],result=results),sort_keys=True))


def make_bundle(x, scale, goals, net):
    a, c = b.robot.JOINTS, b.robot.TREE_JOINTS
    assert tuple(x["joint_names"]) == c
    offsets = np.array([b.robot.HOME[j] for j in a])
    limits = b.robot.policy_hard_limits()
    lo, hi = np.array([limits[j] for j in a]).T
    act = ActuatorCfg()

    def infer(obs, i):
        return net.run(None, {"obs":obs, "goal":goals[i:i+1]})[0][0].astype(float)

    return SimpleNamespace(
        body_names=tuple(x["body_names"]),
        tree_joint_names=c, action_joint_names=a, anchor_body_name="trunk",
        anchor_body_idx=list(x["body_names"]).index("trunk"), ref_anchor_quat_w=x["root_quat_w"],
        meta={}, kp_fw_legs=16., kp_fw_others=10.,
        kp_fw_tree=np.array([act.joint_kp_fw(j) for j in c]),
        action_dim=19, history_length=10, motion=x, num_frames=len(x["joint_pos"]),
        joint_vel_source="simulation", default_q_action=offsets, action_scale=np.full(19,scale),
        action_lo=lo, action_hi=hi, policy_in_tree_idx=np.array([c.index(j) for j in a]), act=infer)


def play(folder, scale, *, model=None):
    """ONNX drives both engines. Keep all actual inputs and targets for eager replay."""
    verify()
    row = json.loads((DEST/"train.json").read_bytes())[0]
    ref = b.ROOT/"s7/refs-v1"/row["file"]
    assert ref.resolve() == b.ROOT/"s7/refs-v1/train"/ref.name and b.sha(ref) == row["npz"]
    if model is None:
        b.init_worker()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(str(folder/"ema.onnx"), opts, providers=["CPUExecutionProvider"])
    goals = np.load(folder/"goals.npy", allow_pickle=False)
    assert goals.shape == (64,530) and np.isfinite(goals).all()
    with np.load(ref, allow_pickle=False) as f:
        x = dict(f)
    bundle = make_bundle(x, scale, goals, net)
    a, c = bundle.action_joint_names, bundle.tree_joint_names
    offsets, lo, hi = bundle.default_q_action, bundle.action_lo, bundle.action_hi
    infer = bundle.act
    results = {}
    for engine in ("mj","mx"):
        sim = Player(bundle,b.robot.XML,b.robot.BAM_JSON,delay_ms=24,loop_mode="hold",
                     gyro_frame="trunk",action_clip=20.)
        sim.reset(frame=0)
        with tempfile.TemporaryDirectory() as tmp:
            mx = b.MotrixStepper(sim,b.compile_scene(Path(tmp))) if engine=="mx" else None
            b.setup(sim,"nominal",mx)
            errors, samples = [], []
            for i in range(64):
                sim.delay_queue.lag = 6
                obs = sim._build_obs()
                z = infer(obs,i)
                assert z.shape == (19,) and np.isfinite(z).all()
                assert sim.step()["frame"] == i
                np.testing.assert_allclose(sim.last_action,np.clip(z,-20,20),rtol=0,atol=1e-6)
                if model is None:
                    samples.append((obs[0], z, np.array(list(sim.delay_queue)[-1], copy=True)))
                    continue
                y = model(torch.from_numpy(obs),torch.from_numpy(goals[i:i+1]))[0].numpy().astype(float)
                assert y.shape == (19,)
                targets = np.clip(offsets+scale*np.clip(y,-20,20),lo,hi)
                expected = np.array([targets[a.index(j)] for j in c])
                errors.append([abs(y-z).max(),abs(expected-list(sim.delay_queue)[-1]).max()])
            if model is None:
                obs, action, target = map(np.stack, zip(*samples))
                assert obs.shape == (64,10,63) and action.shape == target.shape == (64,19)
                with (folder/(engine+".npz")).open("xb") as out:
                    np.savez(out, obs=obs, action=action, target=target, order_A=a, order_C=c)
                results[engine] = b.sha(folder/(engine+".npz"))
                continue
            assert np.isfinite(errors).all()
            action,target = np.max(errors,axis=0)
            assert action <= 1e-4 and target <= scale*1e-4+1e-7
            results[engine] = dict(steps=64,action_max_abs=action,target_max_abs=target)
    return results, row


if __name__ == "__main__" and __debug__:
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        check(folder)
    elif len(sys.argv) == 3 and sys.argv[2] == "--capture":
        torch.set_num_threads(1)
        meta = json.loads((folder/"export.json").read_bytes())
        assert meta["source"] == "models.policy" and meta["iteration"] == 4000
        assert meta["scale"] == 0.051172214688845225
        assert all(b.sha(folder/k) == meta[k] for k in ("goals.npy", "ema.onnx"))
        captures, row = play(folder, meta["scale"])
        print("UNI CAPTURE", json.dumps(dict(captures=captures, reference=row["name"])))
    else:
        raise ValueError("expected FOLDER [--capture]")
