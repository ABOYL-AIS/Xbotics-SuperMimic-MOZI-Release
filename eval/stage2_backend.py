"""Native Motrix integration behind the frozen SuperMimic player and BAM servo."""

import json
import xml.etree.ElementTree as ET
from unittest.mock import patch

import motrixsim as mtx
import mujoco as mj
import numpy as np
from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_motrixsim.compiler import build_scene_model
from rl.tasks.supermimic import robot
from tools.sim2sim import MoziSuperMimicSim2Sim, build_mozi_model

SOLES = ("right_sole_collision", "left_sole_collision")


def compile_scene(scratch, *, training_limits=None):
    """Export the exact Stage-1 player spec at compile time, including BAM limits."""
    (scratch / "meshes").symlink_to(robot.MESHES, target_is_directory=True)
    xml = scratch / "mjcf" / "scene.xml"
    xml.parent.mkdir()
    compile_original = mj.MjSpec.compile

    def export(spec, *args, **kwargs):
        model = compile_original(spec, *args, **kwargs)
        tree = ET.fromstring(spec.to_xml())
        # to_xml rounds generated constants. Keep the frozen BAM values at full precision.
        for actuator in tree.findall("actuator/*"):
            name = actuator.attrib["name"]
            values = (model.actuator(name).forcerange if training_limits is None
                      else training_limits[name])
            actuator.set("forcerange", " ".join(format(x, ".17g") for x in values))
        for joint in tree.findall(".//joint[@armature]"):
            dof = model.joint(joint.attrib["name"]).dofadr[0]
            joint.set("armature", format(model.dof_armature[dof], ".17g"))
        for texture in tree.findall("asset/texture[@colorspace='auto']"):
            del texture.attrib[
                "colorspace"
            ]  # Unsupported visual attribute in the MX importer.
        xml.write_bytes(ET.tostring(tree))
        return model

    with patch.object(mj.MjSpec, "compile", export):
        model, _ = build_mozi_model(
            robot.XML, json.loads(robot.BAM_JSON.read_text()), robot.TREE_JOINTS
        )
    return build_scene_model(
        SceneCfg(file=xml),
        SimCfg(
            dt=model.opt.timestep,
            solver_iterations=model.opt.iterations,
            solver_tolerance=model.opt.tolerance,
        ),
    )


def player(bundle, delay):
    sim = MoziSuperMimicSim2Sim(
        bundle, robot.XML, robot.BAM_JSON, delay_ms=delay, loop_mode="hold"
    )
    sim.reset(frame=0)
    if sim.gyro_frame != "trunk" or bundle.joint_vel_source != "encoder_fd":
        raise ValueError("Unexpected frozen policy sensor contract")
    return sim


class MujocoContacts:
    def __init__(self, sim):
        self.model = sim.model
        self.scratch = mj.MjData(self.model)
        self.floor = self.model.geom("floor").id
        self.soles = [self.model.geom(n).id for n in SOLES]

    def sample(self, sim):
        self.scratch.qpos[:] = sim.data.qpos
        mj.mj_fwdPosition(self.model, self.scratch)
        hits = {tuple(sorted(p)) for p in self.scratch.contact.geom}
        return [int(tuple(sorted((self.floor, foot))) in hits) for foot in self.soles]


class MotrixContacts:
    def __init__(self, model):
        self.model = model
        self.data = mtx.SceneData(model, batch=[1])
        self.qids = [model.get_joint(n).dof_pos_index for n in robot.TREE_JOINTS]
        self.query = model.compile_query(
            {"feet": mtx.query.GeomPairCollision([("floor", n) for n in SOLES])}
        ).allocate(self.data)

    def sample(self, pos):
        self.data.set_dof_pos(pos, self.model)
        self.model.forward_kinematic(self.data)
        self.query.execute(self.data)
        return self.query["feet"].reshape(2).astype(int).tolist()

    def at_mujoco_pose(self, sim):
        pos = self.data.dof_pos.copy()
        pos[0, :7] = sim.data.qpos[[0, 1, 2, 4, 5, 6, 3]]
        pos[0, self.qids] = sim.data.qpos[sim.tree_qids]
        return self.sample(pos)


class MotrixStepper:
    """Advance only SceneData. MjData holds named sensor values and rigid-body Jacobians."""

    def __init__(self, sim, model):
        self.sim, self.model = sim, model
        self.data = mtx.SceneData(model, batch=[1])
        self.contacts = MotrixContacts(model)
        self.joints = [model.get_joint(n) for n in sim.bundle.tree_joint_names]
        self.qids = [j.dof_pos_index for j in self.joints]
        self.vids = [j.dof_vel_index for j in self.joints]
        motors = [model.get_actuator(n) for n in sim.bundle.tree_joint_names]
        self.aids = [a.index for a in motors]
        if [a.target_name for a in motors] != list(sim.bundle.tree_joint_names):
            raise ValueError("Motrix actuator-to-joint mapping")
        np.testing.assert_array_equal(sorted(self.qids), np.arange(7, 26))
        np.testing.assert_array_equal(sorted(self.vids), np.arange(6, 25))
        np.testing.assert_array_equal(sorted(self.aids), np.arange(19))
        np.testing.assert_allclose(
            [a.force_range for a in motors],
            sim.model.actuator_forcerange[sim.bam.act_ids],
        )
        self.root = model.get_link(sim.bundle.anchor_body_name)
        self.bodies = list(range(1, sim.model.nbody))
        self.links = [model.get_link(sim.model.body(i).name).index for i in self.bodies]
        model.reports.contact_forces = True
        self.status = np.zeros(1, dtype=np.int32)
        self.ctrl = np.zeros((1, model.num_actuators), dtype=np.float32)
        for j in self.joints:
            j.set_damping_override(
                self.data, np.array([sim.bam.friction_viscous], np.float32)
            )

        self.import_state(sim.data.qpos, sim.data.qvel)
        self.read_state()
        self.kinematics()
        sim.data.qfrc_constraint[:] = 0
        sim.data.qfrc_actuator[:] = 0
        # The native contact projection already excludes DOF dry friction.
        sim.bam._dof_friction_forces = lambda: np.zeros(len(self.joints))
        sim._mujoco = self
        sim._prev_q_policy = None
        sim.proprio_hist.clear()
        first = sim._current_proprio()
        sim.proprio_hist.extend(first.copy() for _ in range(sim.bundle.history_length))

    def import_state(self, qpos, qvel):
        p, v = self.data.dof_pos.copy(), self.data.dof_vel.copy()
        p[0, :7] = qpos[[0, 1, 2, 4, 5, 6, 3]]
        v[0, :6] = qvel[
            :6
        ]  # World linear velocity and body angular velocity in both engines.
        p[0, self.qids] = qpos[self.sim.tree_qids]
        v[0, self.vids] = qvel[self.sim.tree_dids]
        self.data.set_dof_pos(p, self.model)
        self.data.set_dof_vel(v)
        self.model.forward_kinematic(self.data)

    def read_state(self):
        p, v = self.data.dof_pos[0], self.data.dof_vel[0]
        d = self.sim.data
        d.qpos[:7], d.qvel[:6] = p[[0, 1, 2, 6, 3, 4, 5]], v[:6]
        d.qpos[self.sim.tree_qids], d.qvel[self.sim.tree_dids] = (
            p[self.qids],
            v[self.vids],
        )

    def kinematics(self):
        m, d = self.sim.model, self.sim.data
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 0, d.qfrc_bias)

    def sample(self):
        return self.contacts.sample(self.data.dof_pos)

    def mj_step(self, m, d):
        # The frozen player observes pre-final-substep xmat with integrated q/dq.
        # Scoring/contact queries use the actual integrated endpoint independently.
        self.kinematics()
        servo = self.sim.bam
        self.ctrl[0, self.aids] = d.ctrl[servo.act_ids]
        self.data.actuator_ctrls = self.ctrl
        for j, friction in zip(
            self.joints, m.dof_frictionloss[servo.dof_ids], strict=True
        ):
            j.set_frictionloss_override(self.data, np.array([friction], np.float32))
        self.model.step_n(self.data, 1, result=self.status, post_kinematics=True)
        if self.status[0]:
            raise RuntimeError(f"MotrixSim step status {self.status[0]}")
        # Project native contact reports about each COM at the just-solved pose.
        # The pinned Motrix API exposes contact wrenches but no joint-stop multipliers.
        wrenches = self.model.get_link_net_contact_forces(self.data, self.links)[
            0
        ].astype(float)
        d.qfrc_constraint[:] = 0
        for i in np.flatnonzero(np.any(wrenches, axis=1)):
            body = self.bodies[i]
            mj.mj_applyFT(
                m,
                d,
                wrenches[i, :3],
                wrenches[i, 3:],
                d.xipos[body],
                body,
                d.qfrc_constraint,
            )
        d.qfrc_actuator[servo.dof_ids] = np.clip(
            d.ctrl[servo.act_ids], *m.actuator_forcerange[servo.act_ids].T
        )
        self.read_state()
