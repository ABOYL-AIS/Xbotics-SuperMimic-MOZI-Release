"""MOZI adapter for the registered RSL-RL PPO. No local optimizer or GAE."""
import inspect
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from rl.tasks.supermimic import robot
from rl.tasks.supermimic.configs.train_cfg import get_recipe
from rl.tasks.supermimic.runners.exporter import (
    _attach_mozi_metadata, _base_mozi_contract, _export_onnx,
)
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from s7_lock import DEST, sha

PLAN = "996a8fec9b6f9cf0c07715e9fd57558fcd3904fbd1597e3f75e415be95d833c4"
WIDTHS = [3, 3, 19, 19, 19]


def config():
    import json
    raw = (DEST/"plan.json").read_bytes()
    if sha(raw) != PLAN:
        raise ValueError("unreviewed plan")
    spec = json.loads(raw)["from_scratch"]
    p = spec["ppo"]
    for package, required, obj, digest in (
        ("rsl-rl-lib", "5.0.1", PPO, "implementation_sha256"),
        ("mjlab", "1.3.0", unitree_g1_tracking_ppo_runner_cfg, "config_sha256"),
    ):
        if (version(package) != required or
                sha(Path(inspect.getfile(obj)).read_bytes()) != p[digest]):
            raise ValueError(package)
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    expected = dict(
        class_name="PPO", num_learning_epochs=p["epochs"], num_mini_batches=p["minibatches"],
        clip_param=p["clip"], gamma=p["gamma"], lam=p["lam"], optimizer=p["optimizer"],
        value_loss_coef=p["value_coef"], entropy_coef=p["entropy"], learning_rate=p["lr"],
        max_grad_norm=p["grad_norm"], use_clipped_value_loss=p["clipped_value"],
        schedule=p["schedule"], desired_kl=p["desired_kl"],
        normalize_advantage_per_mini_batch=False, share_cnn_encoders=False)
    if (asdict(cfg.algorithm) != expected or cfg.num_steps_per_env != p["rollout"]
            or cfg.actor.distribution_cfg != dict(class_name="GaussianDistribution",
                                                   init_std=p["init_std"], std_type="scalar")
            or cfg.critic.distribution_cfg is not None or not p["learn_std"]
            or any(m.activation != "elu" or m.obs_normalization != p["normalized_obs"]
                   or tuple(m.hidden_dims) != (512, 256, 128) for m in (cfg.actor, cfg.critic))
            or robot.ACTION_CLIP != 3.0 or len(robot.JOINTS) != 19):
        raise ValueError("native configuration drift")
    options = asdict(cfg.algorithm)
    for k in ("class_name", "share_cnn_encoders"):
        del options[k]
    return spec, cfg, options


def observations(td):
    history, goal = td["history"], td["goal_motion"]
    n = len(history)
    if history.shape != (n, 8, 63) or goal.shape != (n, 442):
        raise ValueError("MOZI shapes")
    terms = [x.flatten(1) for x in history.split(WIDTHS, dim=2)]
    return TensorDict({"mozi": torch.cat([*terms, goal], dim=1)}, batch_size=[n])


def build(obs):
    spec, cfg, options = config()
    n = spec["ppo"]["envs"]
    x = obs["mozi"]
    if x.shape != (n, 946) or x.dtype != torch.float32:
        raise ValueError("MOZI batch")
    groups = {"actor": ["mozi"], "critic": ["mozi"]}

    def model(name, size):
        m = getattr(cfg, name)
        return MLPModel(obs, groups, name, size, hidden_dims=spec[name+"_hidden"],
                        activation=m.activation, obs_normalization=m.obs_normalization,
                        distribution_cfg=dict(m.distribution_cfg) if m.distribution_cfg else None)

    storage = RolloutStorage("rl", n, cfg.num_steps_per_env, obs, (19,), device=x.device)
    return PPO(model("actor", 19), model("critic", 1), storage, device=x.device, **options)


@torch.no_grad()
def step(algorithm, obs, wrapped, advance):
    # mjlab clamps out-of-place. Keep raw Gaussian samples and log probabilities in storage.
    if wrapped.clip_actions != robot.ACTION_CLIP or wrapped.cfg.is_finite_horizon:
        raise ValueError("action or timeout contract")
    raw = algorithm.act(obs)
    data, reward, done, extras = wrapped.step(raw)
    timeout = extras["time_outs"]
    if timeout.shape != done.shape or timeout.dtype != torch.bool:
        raise ValueError("timeouts")
    next_obs = observations(advance(data, raw.clamp(-3, 3), reward, done, timeout))
    algorithm.process_env_step(next_obs, reward, done, extras)
    return next_obs


def export(actor, path, run_name, motion):
    # Same policy-order scales, joint limits, firmware, actuator delay and history as SM.
    if path.exists():
        raise FileExistsError(path)
    act = get_recipe("gencoord-moziv1").actuator
    names = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "actions",
             "command", "motion_anchor_ori_b", "rel_pos_b_xy_0p25_clipped"]
    metadata = _base_mozi_contract(
        task_slot="motion", actor=SimpleNamespace(history_length=8, obs_dim=63),
        term_widths=WIDTHS, run_name=run_name, motion_sha256=motion.sha256,
        obs_names=names, obs_history_lengths=[8]*5+[1]*3, input_dim=946,
        has_motion_buffers=False, motion_length=motion.time_step_total,
        cyclic_motion=motion.cyclic, kp_fw_legs=act.kp_fw_legs, kp_fw_others=act.kp_fw_others,
        kp_fw_per_joint=[act.joint_kp_fw(name) for name in robot.JOINTS],
        delay_min_lag=act.delay_min_lag, delay_max_lag=act.delay_max_lag,
        delay_nominal_lag=act.resolved_delay_nominal_lag(),
        anchor_ori_yaw_align="none", joint_vel_source="encoder_fd")
    module = torch.nn.Sequential(actor.as_onnx(verbose=False), torch.nn.Hardtanh(-3., 3.))
    _export_onnx(module, (torch.zeros(1, 946),), ["obs"], ["actions"], path)
    _attach_mozi_metadata(path, metadata)
