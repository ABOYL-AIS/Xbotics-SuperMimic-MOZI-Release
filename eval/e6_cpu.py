"""Check the actual patched recipe, ONNX metadata and shared MJ/MX input path on CPU."""
import json
import math
import os
import sys
from pathlib import Path

sys.path.append(os.environ["MTX_SITE"])
import mujoco
import numpy as np
import torch
from rl.tasks.supermimic.configs.train_cfg import get_recipe
from e1_test import (GenCoordRepresentation, MotionLibrary, MultiEncoderAE, SuperMimicOnnxBundle,
                     compile_scene, export_actor_standalone, make_motion_task,
                     MotrixStepper, player, robot, POLICY_SHA, sha)
from e1_player import contract, players, PG_ARMS
from unittest.mock import patch
from tools.sim2sim import quat_to_mat
from stage2_pair import interface_gate

REPO = Path(__file__).resolve().parents[1]


def check(path, arm, rep, model, motion, ref):
    b = SuperMimicOnnxBundle(path, motion_npz=ref)
    contract(b, arm)
    mode = b.anchor_ori_yaw_align
    try:
        contract(b, "C" if mode == "none" else "Y")
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong mode accepted")
    for field in ("anchor_ori_yaw_align", "observation_names"):
        with patch.dict(b.meta):
            del b.meta[field]
            try:
                contract(b, arm)
            except ValueError:
                continue
            raise AssertionError("Missing metadata accepted")
    try:
        contract(b, "P" if arm in PG_ARMS else "PG")
    except ValueError:
        pass
    else:
        raise AssertionError("Width mismatch accepted")
    rep.anchor_ori_yaw_align = mode
    a, h = player(b, 24), player(b, 24)
    mx = MotrixStepper(h, model)
    checks = []
    for degrees, xy in zip((0, 30, -90, 163), ((0.,0.), (.04,-.06), (-.16,.22), (.32,-.5))):
        a.reset(frame=0)
        # The MX adapter replaces mj_resetData. No history advances in this static sweep.
        theta = math.radians(degrees)
        q = a.data.qpos[3:7].copy()
        mujoco.mju_mulQuat(a.data.qpos[3:7], np.array([math.cos(theta/2), 0., 0., math.sin(theta/2)]), q)
        a.data.qpos[:3] -= quat_to_mat(a.data.qpos[3:7]) @ np.r_[xy, 0.]
        mujoco.mj_forward(a.model, a.data)
        mx.import_state(a.data.qpos, a.data.qvel)
        mx.read_state()
        mx.kinematics()
        left, right = a._build_obs(), h._build_obs()
        _, goal = rep.compute_wm_goal(motion, torch.tensor([201]),
                                      torch.tensor(a.data.qpos[:7][None], dtype=torch.float32))
        assert left.shape == right.shape == (b.input_dim,) and goal.shape == (1, b.input_dim-504)
        if arm in PG_ARMS:
            np.testing.assert_allclose(left[-2:], np.clip(np.array(xy)/.25, -1, 1), atol=1e-6)
        first = left[884:890].reshape(3, 2)
        expected = -theta if mode == "none" else 0.
        observed = math.atan2(first[1, 0], first[0, 0])
        error = abs(math.remainder(observed - expected, 2*math.pi))
        assert error < 1e-5, (degrees, observed, expected)
        checks.append(dict(xy=xy, yaw_deg=degrees, observed_deg=math.degrees(observed), error_rad=error,
                           obs_max_abs=float(np.max(abs(left-right))),
                           training_max_abs=float(np.max(abs(left[504:]-goal.numpy()[0])))))
    gates = interface_gate(b, model, (16, 24, 32))
    assert max(r["obs_max_abs"] for r in checks + gates) < 1e-5
    assert max(r["training_max_abs"] for r in checks) < 1e-5
    return dict(policy_sha256=sha(path), mode=mode, width=b.input_dim, checks=checks, gate=gates)


def main(arm, root, out):
    assert not torch.cuda.is_available()
    from e6_rewards import test_delta
    delta = test_delta(arm, root)
    torch.manual_seed(42)
    algo = get_recipe().algo
    spec = json.loads((REPO / f"configs/{root.name}.json").read_text())["arms"][arm]
    assert all(getattr(algo, k) == (tuple(v) if isinstance(v, list) else v)
               for k, v in spec.items() if k != "iterations")
    base = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic/stage1-fdc2717"
    motion = MotionLibrary(base, cyclic=True)
    ref = base / "02_slow_walk.npz"
    assert motion.clip_names[1] == ref.stem
    rep = GenCoordRepresentation(19, torch.zeros(19), obs_joint_indices=robot.POLICY_IN_TREE_IDX)
    rep.anchor_ori_yaw_align = algo.anchor_ori_yaw_align
    actor = MultiEncoderAE(63, 19, [make_motion_task(rep, 470)], {"motion": 1.},
                           64, algo.actor_hidden_dims, 1., 8, history_encoder_dim=algo.history_encoder_dim,
                           sim_ctx_dim=51, priv_aux_weight=.05)
    export_actor_standalone(actor=actor.eval(), motion=motion, path=out, run_name="cpu_" + arm,
                            term_widths=[3, 3, 19, 19, 19], anchor_ori_yaw_align=algo.anchor_ori_yaw_align,
                            joint_vel_source="encoder_fd")
    model = compile_scene(out)
    with players(arm):
        report = {arm: check(out / "policy.onnx", arm, rep, model, motion, ref)}
        if arm == "PGA":
            pg = root.parent / "e5/PG-42/train/checkpoints/iter10000/policy.onnx"
            assert sha(pg) == "c7b542da8f5a0ff571cf20ee5e2af8e4807509dc34bce102426d59bb4773cf3b"
            report["E5-PG"] = check(pg, "PG", rep, model, motion, ref)
    report[arm]["delta"] = delta
    if arm == "PA":
        report.update(legacy(model, rep, motion, ref, root))
    write_report(out, report, arm)


def legacy(model, rep, motion, ref, root):
    report = {}
    v1 = root.parent / "stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
    e2 = root.parent / "e2/C-42/train/checkpoints/iter8000/policy.onnx"
    assert sha(v1) == POLICY_SHA and sha(e2) == "4b5d9380d44a1661efeb384d59ed441a0e80fa8343a68e54a0956c4cbbd7a148"
    for k, p in (("V1", v1), ("E2-C", e2)):
        report[k] = check(p, "C", rep, model, motion, ref)
    yl = root.parent / "e4/YL-42/train/checkpoints/iter6000/policy.onnx"
    assert sha(yl) == "550d7efc970a717d176e0ba69529057b10e2393dab6046bc703d52ddba4610d9"
    report["E4-YL"] = check(yl, "YL", rep, model, motion, ref)
    p = root.parent / "e5/P-42/train/checkpoints/iter6000/policy.onnx"
    assert sha(p) == "b2e3c550cf00093a0bed088de1877bb020a100dab2a9f17dd86eb6fcc0a81dba"
    report["E5-P"] = check(p, "P", rep, model, motion, ref)
    return report


def write_report(out, report, arm):
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(arm, "passed", list(report))


if __name__ == "__main__":
    if sys.argv[1] == "legacy":
        root, out = map(Path, sys.argv[2:])
        assert not torch.cuda.is_available()
        base = Path(os.environ["LAB_DATA_ROOT"]) / "xbotics-supermimic/stage1-fdc2717"
        rep = GenCoordRepresentation(19, torch.zeros(19), obs_joint_indices=robot.POLICY_IN_TREE_IDX)
        write_report(out, legacy(compile_scene(out), rep, MotionLibrary(base, cyclic=True),
                                 base/"02_slow_walk.npz", root), "legacy")
    else:
        main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
