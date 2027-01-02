"""S7-B2 offline protocol validation. No rollout, optimizer, or scoring entry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS

from s7_plan import HERE, sha

ROOT = Path(__file__).resolve().parent
LOCK = "52a247bdab917886f2e96539d9114e1cd2568e016282c38634982e8488cbe280"
CPU_SHA = "f732df77f9e93f61a47a179d18eba3749f6ed8edb342dce6240a0f246754f92b"
RECEIPT = HERE / "evidence/s7/mjlab-cpu.json"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def protocol(raw, upstream=False):
    require(sha(raw) == LOCK, "B2 lock")
    p = json.loads(raw)
    for name, digest in p["locks"].items():
        require(sha((HERE / "s7locks" / (name + ".json")).read_bytes()) == digest, name)
    require(sha((HERE / "s7_beyond_probe.py").read_bytes()) == p["clock_sha256"], "clock")
    old = (HERE / "s7_beyond.json").read_bytes()
    require(sha(old) == p["reference_lock_sha256"], "reference lock")
    ref = json.loads(old)
    require((ref["repository"], ref["commit"]) == (p["reference"], p["reference_commit"]), "reference")
    if upstream:
        for src in (ref, p):
            url = "repos/{repository}/git/trees/{commit}?recursive=1".format(**src)
            tree = json.loads(subprocess.check_output(["gh", "api", url]))
            ids = {o["path"]: o["sha"] for o in tree["tree"] if o["type"] == "blob"}
            require(not tree["truncated"] and all(ids.get(k) == v for k, v in src["git_blobs"].items()),
                    src["repository"])
    return p, ref


def nodes(p):
    # RSL-RL saves after updating. The last write is unconditional with a writer.
    end = p["updates"] - 1
    ids = p["curve_iterations"]
    require(ids == sorted(set(ids)) and ids[0] == 0 and ids[-1] == end
            and all(i % p["save_interval"] == 0 for i in ids[:-1])
            and p["endpoint"] == f"model_{end}.pt", "checkpoint schedule")
    counts = [(i + 1) * p["rollout"] * p["envs"] for i in ids]
    require(counts[-1] == p["transitions"] == 2949120000, "budget")
    return counts


def sources(p):
    import importlib.metadata as md
    import mjlab
    import rsl_rl
    require(md.version("mjlab") == p["version"] and md.version("rsl-rl-lib") == p["rsl_rl"], "versions")
    for k, v in p["git_blobs"].items():
        data = (Path(mjlab.__file__).parent / Path(k).relative_to("src/mjlab")).read_bytes()
        require(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == v, k)
    for k, v in p["rsl_sha256"].items():
        require(sha((Path(rsl_rl.__file__).parent / k).read_bytes()) == v, k)


def clock_probe(rows, command):
    import torch
    from s7_beyond_probe import MotionClock, compare
    lengths = torch.tensor([r["steps"] + 1 for r in rows])
    require(len(rows) == 579 and lengths.sum().item() == 2528373, "manifest")
    for t in [lengths[0], lengths.min(), lengths.max()]:
        compare(command._adaptive_sampling, int(t))
    clock = MotionClock(lengths)
    prob = clock.probabilities()
    ids = torch.arange(len(prob))
    for frac in (0., .9999):
        c, t = clock.decode(ids, torch.full_like(prob, frac))
        require(((0 <= t) & (t < lengths[c])).all() and (prob > 0).all(), "bin edges")
    torch.testing.assert_close(torch.zeros_like(lengths, dtype=prob.dtype).scatter_add_(0, c, prob),
                               lengths / lengths.sum(), atol=1e-8, rtol=1e-5)
    clips = torch.arange(len(rows))
    ok = torch.zeros_like(clips, dtype=torch.bool)
    c, t, reset = clock.advance(clips, lengths - 2, ok)
    require(not reset.any() and torch.equal(c, clips) and torch.equal(t, lengths - 1), "early reset")
    c, t, reset = clock.advance(c, t, ok)
    require(reset.all() and ((0 <= t) & (t < lengths[c])).all(), "missing reset")
    return len(prob)


def observations(motion, env, ref):
    import torch
    from mjlab.sensor.builtin_sensor import BuiltinSensor
    from mjlab.utils.lab_api.math import quat_apply_inverse
    from rl.tasks.supermimic import robot
    from tensordict import TensorDict

    # Tensor fixtures replace hardware, noise and simulation, never the MDP terms.
    class Imu(BuiltinSensor):
        def __init__(self, value):
            self.value = value

        @property
        def data(self):
            return self.value

    n = 64
    q, v = motion.joint_pos[:n], motion.joint_vel[:n]
    pos, rot = motion.body_pos_w[:n], motion.body_quat_w[:n]
    lin, ang = motion.body_lin_vel_w[:n], motion.body_ang_vel_w[:n]
    require(ref["tracked"][0] == ref["anchor"] == "trunk", "anchor")
    cfg = env.commands["motion"]
    cfg.body_names, cfg.anchor_body_name = tuple(ref["tracked"]), ref["anchor"]
    env.terminations["ee_body_pos"].params["body_names"] = tuple(ref["end_effectors"])
    cmd = NS(cfg=cfg, anchor_pos_w=pos[:, 0], anchor_quat_w=rot[:, 0],
             robot_anchor_pos_w=pos[:, 0].clone(), robot_anchor_quat_w=rot[:, 0].clone(),
             body_pos_relative_w=pos, body_quat_relative_w=rot, body_lin_vel_w=lin, body_ang_vel_w=ang,
             robot_body_pos_w=pos.clone(), robot_body_quat_w=rot, robot_body_lin_vel_w=lin,
             robot_body_ang_vel_w=ang)
    limits = robot.policy_soft_limits()
    data = NS(joint_pos=q, joint_pos_biased=q, joint_vel=v, default_joint_vel=torch.zeros_like(v),
              default_joint_pos=torch.tensor([[robot.HOME[j] for j in robot.JOINTS]]).expand_as(q),
              soft_joint_pos_limits=torch.tensor([limits[j] for j in robot.JOINTS]).expand(n, -1, -1),
              gravity_vec_w=torch.tensor([[0., 0., -1.]]).expand(n, -1))
    force = torch.zeros(n, 1, 4, 3)
    scene = {"robot": NS(data=data), "self_collision": NS(data=NS(force_history=force)),
             "robot/imu_lin_vel": Imu(quat_apply_inverse(rot[:, 0], lin[:, 0])),
             "robot/imu_ang_vel": Imu(quat_apply_inverse(rot[:, 0], ang[:, 0]))}
    fixture = NS(scene=scene, num_envs=n, max_episode_length=500, episode_length_buf=torch.zeros(n),
                 command_manager=NS(get_term=lambda _: cmd, get_command=lambda _: torch.cat([q, v], 1)),
                 action_manager=NS(action=torch.zeros_like(q), prev_action=torch.zeros_like(q)))

    def call(term):
        return term.func(fixture, **term.params)

    obs = TensorDict({k: torch.cat([call(t) for t in group.terms.values()], 1)
                      for k, group in env.observations.items()}, batch_size=[n])
    for name, term in env.rewards.items():
        val = call(term)
        require(val.isfinite().all() and val.shape == (n,), name)
        if name.startswith("motion_"):
            torch.testing.assert_close(val, torch.ones_like(val), atol=1e-5, rtol=0)
    require(not any(call(t).any() for t in env.terminations.values()), "aligned pose")
    force[0, 0, :2, 0] = torch.tensor([10., 10.1])
    require(call(env.rewards["self_collisions"])[0].item() == 1, "contact threshold")
    fixture.episode_length_buf[0] = 500
    cmd.robot_anchor_pos_w[1, 2] += .26
    cmd.robot_anchor_quat_w[2] = torch.tensor([0., 1., 0., 0.])
    cmd.robot_body_pos_w[3, ref["tracked"].index("left_elbow"), 2] += .26
    for i, key in enumerate(("time_out", "anchor_pos", "anchor_ori", "ee_body_pos")):
        require(call(env.terminations[key]).nonzero().flatten().tolist() == [i], key)
    return obs

def export_probe(obs, cfg, p):
    import torch
    import onnxruntime as ort
    from rsl_rl.models import MLPModel
    from copy import deepcopy
    for name, outputs in (("critic", 1), ("actor", 19)):
        m = getattr(cfg, name)
        require(list(m.hidden_dims) == p["hidden"] and m.obs_normalization and m.activation == "elu"
                and obs[name].shape == (64, p[name + "_inputs"]), name)
        model = MLPModel(obs, cfg.obs_groups, name, outputs, hidden_dims=list(m.hidden_dims),
                         activation=m.activation, obs_normalization=m.obs_normalization,
                         distribution_cfg=deepcopy(m.distribution_cfg)).eval()
        y = model(obs).detach()
        require(y.shape == (64, outputs) and y.isfinite().all(), "forward")
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "actor.onnx")
        torch.onnx.export(model.as_onnx(verbose=False), (obs["actor"],), path,
                          input_names=["obs"], opset_version=18, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        out, = session.run(None, {"obs": obs["actor"].numpy()})
        return (torch.from_numpy(out) - y).abs().max().item()


def collect(p, ref):
    import numpy as np
    import torch
    import mujoco
    from importlib.metadata import version
    from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
    from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
    from mjlab.tasks.tracking.mdp.commands import MotionLoader, MotionCommand
    from rl.tasks.supermimic import robot

    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(),
            "CPU probe only")
    sources(p)
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    env, cfg = unitree_g1_flat_tracking_env_cfg(), unitree_g1_tracking_ppo_runner_cfg()
    env.scene.num_envs = p["envs"]
    env.seed = cfg.seed = p["seed"]
    m = env.commands["motion"]
    require((cfg.max_iterations, cfg.save_interval, cfg.num_steps_per_env, cfg.clip_actions) ==
            (p["updates"], p["save_interval"], p["rollout"], None), "runner")
    require(env.sim.mujoco.timestep * env.decimation == .02 and env.episode_length_s == 10
            and not env.is_finite_horizon and env.observations["actor"].enable_corruption
            and not env.observations["critic"].enable_corruption
            and (m.sampling_mode, m.adaptive_uniform_ratio, m.adaptive_alpha, m.adaptive_kernel_size)
            == ("adaptive", .1, .001, 1), "task")
    require(tuple(ref["policy_joints"]) == robot.JOINTS and tuple(ref["tree_joints"]) == robot.TREE_JOINTS,
            "MOZI order")
    base = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7/refs-v1"
    raw = (base / "train.json").read_bytes()
    require(sha(raw) == p["locks"]["train"], "train manifest")
    rows = json.loads(raw)
    bins = clock_probe(rows, MotionCommand)
    errors = []
    samples = [rows[0], min(rows, key=lambda r:r["steps"]), max(rows, key=lambda r:r["steps"])]
    for r in samples:
        path = base / r["file"]
        require(sha(path.read_bytes()) == r["npz"], "training clip")
        with np.load(path, allow_pickle=False) as x:
            require(x["joint_names"].tolist() == ref["tree_joints"] and x["fps"].item() == 50, "axes")
            bodies = [x["body_names"].tolist().index(j) for j in ref["tracked"]]
        motion = MotionLoader(str(path), torch.tensor(bodies), device="cpu")
        require(motion.time_step_total == r["steps"] + 1, "frames")
        order = [ref["tree_joints"].index(j) for j in ref["policy_joints"]]
        motion.joint_pos, motion.joint_vel = motion.joint_pos[:, order], motion.joint_vel[:, order]
        obs = observations(motion, env, ref)
        errors.append(export_probe(obs, cfg, p))
    for r in rows:
        path = base / r["file"]
        require(r["split"] == "train" and path.parent == base / "train"
                and sha(path.read_bytes()) == r["npz"], "NPZ digest")
    return dict(protocol=LOCK, cpu_seed=20261229, training_interactions=0, test_clips_read=0,
                versions=dict(torch=torch.__version__, mujoco=mujoco.__version__,
                              mujoco_warp=version("mujoco-warp"), warp=version("warp-lang")),
                clips=len(rows), bins=bins, single_draws=3*16*4096, sources=len(p["git_blobs"]),
                examples=[r["name"] for r in samples], rewards={k:t.weight for k,t in env.rewards.items()},
                stops=list(env.terminations), inputs={k:v.shape[1] for k,v in obs.items()},
                onnx_max_abs=errors, curve_interactions=nodes(p))


def validate(x, p):
    rows = json.loads((HERE / "s7locks/train.json").read_bytes())
    samples = [rows[0], min(rows, key=lambda r:r["steps"]), max(rows, key=lambda r:r["steps"])]
    require(x["protocol"] == LOCK and x["cpu_seed"] == 20261229
            and x["training_interactions"] == x["test_clips_read"] == 0
            and (x["clips"], x["bins"], x["single_draws"], x["sources"]) == (579, 50859, 196608, 31)
            and x["examples"] == [r["name"] for r in samples] and x["curve_interactions"] == nodes(p),
            "receipt scope")
    require(x["inputs"] == {"actor":110, "critic":209} and len(x["onnx_max_abs"]) == 3
            and all(0 <= v <= 1e-4 for v in x["onnx_max_abs"]), "interface")
    require(x["rewards"] == dict(motion_global_root_pos=.5, motion_global_root_ori=.5, motion_body_pos=1,
            motion_body_ori=1, motion_body_lin_vel=1, motion_body_ang_vel=1, action_rate_l2=-.1,
            joint_limit=-10, self_collisions=-10)
            and x["stops"] == ["time_out", "anchor_pos", "anchor_ori", "ee_body_pos"], "tracking")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    plan, original = protocol((ROOT / "s7_mjlab.json").read_bytes(), args.upstream)
    if args.collect:
        result = collect(plan, original)
    else:
        raw = RECEIPT.read_bytes()
        require(sha(raw) == CPU_SHA, "CPU receipt digest")
        result = json.loads(raw)
    validate(result, plan)
    print(json.dumps(result, indent=2, sort_keys=True) if args.collect else "S7-B2 CPU interface PASS")
