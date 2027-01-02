"""MOZI binding for the locked mjlab G1 tracking task, training partition only."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import NATURAL_FREQ, DAMPING_RATIO
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from rl.core import hd1910m
from rl.tasks.supermimic import robot
from s7_beyond_probe import MotionClock
from s7_mjlab import HERE, protocol, require, sha, sources

D = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7"
BASE = D / "refs-v1"
PLAN, REF = protocol((HERE / "s7_mjlab.json").read_bytes())
A, C = tuple(REF["policy_joints"]), tuple(REF["tree_joints"])
BODIES = tuple(REF["tracked"])
ORDER = [C.index(j) for j in A]
INERTIA = hd1910m.params()["armature"]
EFFORT = float(hd1910m.summary(vin=8.)["stall_Nm"])
KP = INERTIA * NATURAL_FREQ**2
KD = 2 * DAMPING_RATIO * INERTIA * NATURAL_FREQ
SCALE = .25 * EFFORT / KP


def spec():
    import hashlib
    xml = ET.parse(robot.XML)
    files = [robot.XML] + [robot.XML.parent.parent / "meshes" / m.get("file") for m in xml.iter("mesh")]
    digest = sha(b"".join(hashlib.sha256(f.read_bytes()).digest() for f in files))
    require(digest == "c9c850ef721c7645ac03b2651e5e5bfa57d56794d54577ec60587da041df2c5b", "MJCF/meshes")
    root = xml.getroot()
    root.find("compiler").set("meshdir", str((robot.XML.parent / "../meshes").resolve()))
    root.remove(root.find("actuator"))
    root.remove(root.find("option"))
    # The native MOZI hardware IMU is offset and rotated. Policy velocities
    # are measured in the trunk frame, so use its origin site instead.
    for sensor in root.find("sensor"):
        if sensor.get("name") in ("imu_ang_vel", "imu_lin_vel"):
            sensor.set("site", "body")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


class Position(JointPositionAction):
    def _find_targets(self, cfg):
        require(tuple(self._entity.joint_names) == C, "joint order")
        return ORDER, list(A)


@dataclass(kw_only=True)
class PositionCfg(JointPositionActionCfg):
    def build(self, env):
        return Position(self, env)


def config(count, seed):
    require(A == robot.JOINTS and C == robot.TREE_JOINTS, "joint contract")
    cfg = unitree_g1_flat_tracking_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = count
    cfg.sim.nconmax, cfg.sim.njmax = 128, 768
    actuator = BuiltinPositionActuatorCfg(target_names_expr=C, stiffness=KP, damping=KD,
                                           effort_limit=EFFORT, armature=INERTIA)
    cfg.scene.entities["robot"] = EntityCfg(
        spec_fn=spec, articulation=EntityArticulationInfoCfg(actuators=(actuator,), soft_joint_pos_limit_factor=.9),
        init_state=EntityCfg.InitialStateCfg(pos=(0., 0., robot.home_height()), joint_pos=dict(robot.HOME),
                                              joint_vel={".*": 0.}))
    sensor, = cfg.scene.sensors
    sensor.primary = ContactMatch(mode="subtree", pattern="trunk", entity="robot")
    sensor.secondary = ContactMatch(mode="subtree", pattern="trunk", entity="robot")
    require(sensor.num_slots == 1 and sensor.reduce == "none" and sensor.history_length == 4, "contact")
    cfg.actions["joint_pos"] = PositionCfg(entity_name="robot", actuator_names=A, scale=float(SCALE))
    for group in cfg.observations.values():
        group.nan_policy = 'error'
        for term in ("joint_pos", "joint_vel"):
            from mjlab.managers.scene_entity_config import SceneEntityCfg
            group.terms[term].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=A, preserve_order=True)
    cfg.viewer.body_name = "trunk"
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk",)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = r"^(left|right)_foot_collision_1$"
    cfg.terminations["ee_body_pos"].params["body_names"] = tuple(REF["end_effectors"])
    m = cfg.commands["motion"]
    m.anchor_body_name, m.body_names = "trunk", BODIES
    m.debug_vis = False
    # MotionCommand loads its initial single clip before installing the bank.
    raw = (BASE / "train.json").read_bytes()
    require(sha(raw) == PLAN["locks"]["train"], "train manifest")
    first = json.loads(raw)[0]
    source = BASE / first["file"]
    require(source.resolve() == BASE / "train" / source.name and sha(source.read_bytes()) == first["npz"],
            "first motion")
    m.motion_file = str(source)
    cfg.commands["motion"] = MultiCfg(**vars(m))
    return cfg

FIELDS = dict(joint_pos=(19,), joint_vel=(19,), body_pos_w=(11, 3), body_quat_w=(11, 4),
              body_lin_vel_w=(11, 3), body_ang_vel_w=(11, 3))


def references(device):
    import io
    raw = (BASE / "train.json").read_bytes()
    require(sha(raw) == PLAN["locks"]["train"], "train manifest")
    rows = json.loads(raw)
    lengths = [r["steps"] + 1 for r in rows]
    require(len(rows) == 579 and sum(lengths) == 2528373, "training frames")
    arrays = {k: torch.empty((sum(lengths), *shape), dtype=torch.float32) for k, shape in FIELDS.items()}
    cursor = 0
    for r, n in zip(rows, lengths, strict=True):
        f = BASE / r["file"]
        require(r["split"] == "train" and f.resolve() == BASE / "train" / f.name, "split")
        raw = f.read_bytes()
        require(sha(raw) == r["npz"], "train clip")
        with np.load(io.BytesIO(raw), allow_pickle=False) as x:
            require(x["fps"].item() == 50 and tuple(x["joint_names"]) == C, "clip axes")
            indexes = [x["body_names"].tolist().index(b) for b in BODIES]
            for key, shape in FIELDS.items():
                v = x[key]
                if key.startswith("body_"):
                    v = v[:, indexes]
                require(v.shape == (n, *shape) and np.isfinite(v).all(), key)
                arrays[key][cursor:cursor + n].copy_(torch.from_numpy(v))
        cursor += n
    return (SimpleNamespace(**{k:v.to(device) for k,v in arrays.items()}, time_step_total=cursor),
            torch.tensor(lengths, device=device))


class MultiMotion(MotionCommand):
    """Keep native reset noise and sim writes. Never advance globally across clips."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motion, lengths = references(self.device)
        self.clock = MotionClock(lengths)
        self.starts = lengths.cumsum(0) - lengths
        self.clip = torch.zeros_like(self.time_steps)
        self.bin_count = len(self.clock.failure)
        self.bin_failed_count = self.clock.failure
        self._current_bin_failed = self.clock.count
        require(self.bin_count == 50859 and self.cfg.sampling_mode == "adaptive"
                and self.cfg.adaptive_kernel_size == 1 and self.cfg.adaptive_alpha == .001
                and self.cfg.adaptive_uniform_ratio == .1, "clock")

    @property
    def command(self):
        return torch.cat((self.joint_pos[:, ORDER], self.joint_vel[:, ORDER]), dim=1)

    def assign(self, ids, clips, frames):
        if not ((clips >= 0) & (clips < len(self.starts))).all():
            raise ValueError("clip index")
        if not ((frames >= 0) & (frames < self.clock.length[clips])).all():
            raise ValueError("cross-clip read")
        self.clip[ids] = clips
        self.time_steps[ids] = self.starts[clips] + frames

    def _adaptive_sampling(self, env_ids):
        clip = self.clip[env_ids]
        frame = self.time_steps[env_ids] - self.starts[clip]
        fail = self._env.termination_manager.terminated[env_ids]
        clips, frames = self.clock.resample(clip, frame, fail)
        self.assign(env_ids, clips, frames)
        prob = self.clock.probabilities()
        pmax, index = prob.max(dim=0)
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = index.float() / self.bin_count
        self.metrics["sampling_entropy"][:] = -(prob * (prob + 1e-12).log()).sum() / np.log(self.bin_count)

    def _update_command(self):
        # Hold the final valid frame until resampled, including during the
        # upstream full-batch gather. The terminal failure bin is unchanged.
        end = self.starts[self.clip] + self.clock.length[self.clip] - 1
        expired = (self.time_steps == end).nonzero().flatten()
        self.time_steps[:] = torch.minimum(self.time_steps + 1, end)
        if expired.numel():
            self._resample_command(expired)
            # Native resampling writes qpos/qvel after env.forward(). Refresh
            # derived data before reading body poses for the new clip.
            self._env.sim.forward()
        self.update_relative_body_poses()
        self.clock.failure.copy_(.001 * self.clock.count + .999 * self.clock.failure)
        self.clock.count.zero_()


@dataclass(kw_only=True)
class MultiCfg(MotionCommandCfg):
    def build(self, env):
        return MultiMotion(self, env)
