"""Restore the deployed MOZI actor, gate its actions, and archive complete snapshots."""

import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from tensordict import TensorDict

from rl.tasks.supermimic import robot
from rl.tasks.supermimic.representations import term_major_to_temporal
from tools.sim2sim import MoziSuperMimicSim2Sim, SuperMimicOnnxBundle

ORIGIN_SHA = "38b3fe2a3b79d6835bead11407aa747df81925229a9db48e21559b5a885fa9ca"
MOTION_BUFFERS = {"_" + n for n in ("joint_pos", "joint_vel", "body_pos_w",
                                     "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observations(policy, refs):
    rng = np.random.default_rng(42)
    for k in range(64):
        yield f"rng42-{k}", k, rng.normal(0, (0.3, 1.0)[k % 2], (1, 944)).astype(np.float32)
    for ref in sorted(refs.glob("*.npz")):
        bundle = SuperMimicOnnxBundle(policy, motion_npz=ref)
        for delay in (16, 24, 32):
            sim = MoziSuperMimicSim2Sim(bundle, robot.XML, robot.BAM_JSON,
                                        delay_ms=delay, loop_mode="hold")
            sim.reset(frame=0)
            for k in range(5):
                yield f"{ref.stem}-{delay}-{k}", k, sim._build_obs().astype(np.float32).reshape(1, 944)
                sim.step()


@torch.no_grad()
def restore_actor(actor, policy, refs, record):
    if digest(policy) != ORIGIN_SHA:
        raise ValueError("Frozen actor SHA-256 mismatch")
    graph = onnx.load(policy)
    tensors = {t.name: torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
               for t in graph.graph.initializer if t.name not in MOTION_BUFFERS}
    consumed = {}
    for target_name, target in actor.named_parameters():
        if target_name.startswith("priv_head."):
            continue  # Training-only auxiliary head, initialized from the Stage-1 B checkpoint.
        key = "actor." + target_name.replace("encoders.motion.", "encoder.")
        if tensors[key].shape != target.shape:
            raise ValueError(target_name)
        target.copy_(tensors[key])
        consumed[key] = target_name
    for name, norm in (("obs_normalizer", actor.obs_normalizer),
                       ("goal_normalizer", actor.goal_normalizers["motion"])):
        mean = "actor." + name + "._mean"
        (div,) = [n for n in graph.graph.node if n.name == f"/actor/{name}/Div" and n.op_type == "Div"]
        denominator = tensors[div.input[1]]
        norm._mean.copy_(tensors[mean])
        norm._std.copy_(denominator - norm.eps)
        if not torch.equal(norm._std.cpu() + norm.eps, denominator):
            raise ValueError("Folded ONNX denominator could not be recovered")
        norm._var.copy_(norm._std.square())
        norm.count.zero_()  # Statistics stay frozen during both phases.
        consumed[mean] = name + "._mean"
        consumed[div.input[1]] = name + "._std + eps"
    if consumed.keys() != tensors.keys() or len(consumed) != 28:
        raise ValueError("Incomplete ONNX initializer mapping")

    cpu = copy.deepcopy(actor).cpu().eval()
    meta = {p.key: p.value for p in graph.metadata_props}
    widths = json.loads(meta["term_widths"])
    session = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
    errors = {}
    for label, step, x in observations(policy, refs):
        inp = torch.from_numpy(x)
        hist = cpu.history_length * cpu.obs_dim
        td = TensorDict({"history": term_major_to_temporal(inp[:, :hist], widths, cpu.history_length),
                         "goal_motion": inp[:, hist:]}, batch_size=[1])
        actual = cpu(td).clamp(-robot.ACTION_CLIP, robot.ACTION_CLIP).numpy()
        expected = session.run(["actions"], {"obs": x, "time_step": np.float32([[step]])})[0]
        errors[label] = float(np.max(np.abs(actual - expected)))
    report = {"policy_sha256": ORIGIN_SHA, "initializer_mapping": consumed,
              "probe_max_abs": errors, "max_abs": max(errors.values()), "threshold": 1e-5}
    record.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if len(errors) != 139 or report["max_abs"] >= report["threshold"]:
        raise ValueError(f"Step 0 parity gate failed: {report['max_abs']}")


def archive_snapshot(run, step):
    dest = run / "checkpoints" / f"iter{step:04d}"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        hashes = []
        for name in ("actor.pt", "critic.pt", "world_model.pt", "policy.onnx"):
            path = stage / name
            shutil.copyfile(run / name, path)
            hashes.append(f"{digest(path)}  {name}")
        (stage / "sha256.txt").write_text("\n".join(hashes) + "\n")
        os.rename(stage, dest)  # Existing nonempty snapshots cannot be replaced.
