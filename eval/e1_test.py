"""CPU-only actor export, input parity, mixed-state interface gate and frozen V1 check."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from rl.tasks.supermimic import robot
from rl.tasks.supermimic.models import MultiEncoderAE
from rl.tasks.supermimic.motion import MotionLibrary
from rl.tasks.supermimic.representations import GenCoordRepresentation
from rl.tasks.supermimic.runners.exporter import export_actor_standalone
from rl.tasks.supermimic.tasks.task_spec import make_motion_task
from tools.sim2sim import SuperMimicOnnxBundle, quat_to_mat

from e1_player import contract, players
from stage2_backend import compile_scene, player, MotrixStepper
from stage2_pair import LIBRARY_SHA, POLICY_SHA, close, interface_gate, sha


def exercise(bundle, arm, model, rep, motion):
    contract(bundle, arm)
    assert bundle.meta["motion_sha256"] == LIBRARY_SHA
    with players(arm):
        gates = interface_gate(bundle, model, (16, 24, 32))
        a, b = player(bundle, 24), player(bundle, 24)
        mx = MotrixStepper(b, model)
        checks = []
        for xy in ([0., 0.], [.04, -.06], [-.16, .22]):
            a.reset(frame=0)
            q = np.array([8., 1., 2., 3.])/np.sqrt(78)
            a.data.qpos[3:7] = q
            a.data.qpos[:3] -= quat_to_mat(q) @ np.r_[xy, 0.]
            mj.mj_forward(a.model, a.data)
            mx.import_state(a.data.qpos, a.data.qvel)
            mx.read_state()
            mx.kinematics()
            left, right = a._build_obs(), b._build_obs()
            _, goal = rep.compute_wm_goal(motion, torch.tensor([201]),
                                          torch.tensor(a.data.qpos[:7][None], dtype=torch.float32))
            n = bundle.input_dim
            assert left.shape == right.shape == (n,) and goal.shape == (1, n-504)
            if n == 946:
                close(left[-2:], np.clip(np.array(xy)/.1, -1, 1), 1e-5)
            checks.append(dict(xy=xy, obs=close(left, right, 1e-4),
                               training=close(left[504:], goal.numpy()[0], 1e-4),
                               action=close(bundle.act(left, 0), bundle.act(right, 0), 1e-4)))
        return dict(width=bundle.input_dim, gate=gates, checks=checks)


def main(arm, base, dest, v1):
    assert not torch.cuda.is_available() and sha(v1) == POLICY_SHA
    torch.manual_seed(42)
    folder = dest / ("probe_" + arm)
    folder.mkdir()
    motion = MotionLibrary(base, cyclic=True)
    assert motion.clip_names[1] == "02_slow_walk" and motion.sha256 == LIBRARY_SHA
    rep = GenCoordRepresentation(19, torch.zeros(19), obs_joint_indices=robot.POLICY_IN_TREE_IDX)
    rep.anchor_ori_yaw_align = "current"
    actor = MultiEncoderAE(63, 19, [make_motion_task(rep, 470)], {"motion": 1.},
                           64, (512, 512), 1., 8, history_encoder_dim=128,
                           sim_ctx_dim=51, priv_aux_weight=.05)
    export_actor_standalone(actor=actor.eval(), motion=motion, path=folder, run_name="cpu_" + arm,
                            term_widths=[3, 3, 19, 19, 19], anchor_ori_yaw_align="current",
                            joint_vel_source="encoder_fd")
    model = compile_scene(folder)
    ref = base / "02_slow_walk.npz"
    b = SuperMimicOnnxBundle(folder / "policy.onnx", motion_npz=ref)
    report = exercise(b, arm, model, rep, motion)
    if arm == "A":
        report["v1"] = exercise(SuperMimicOnnxBundle(v1, motion_npz=ref), "A", model, rep, motion)
    (dest / f"cpu_{arm}.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(arm, "ONNX, training, MJ and MX passed", report["width"])


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
