"""Compare MOZI in MuJoCo and the MotrixLab scene compiler with policy disabled."""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import motrixsim as mtx
import mujoco as mj
import numpy as np
from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_motrixsim.compiler import build_scene_model
from rl.tasks.supermimic import robot

NAMES = tuple(robot.JOINTS)
SOLES = ("right_sole_collision", "left_sole_collision")
# Identical diagnostic servo on both engines. Units are Nm/rad, Nm s/rad, Nm.
KP, KD, CAP = 1.0, 0.03, 0.12
STEPS = 250


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_scene(directory):
    spec = robot.robot_spec()
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[2, 2, 0.05],
        friction=list(robot.CONTACT_FRICTION),
    )
    directory.mkdir()
    (directory.parent / "meshes").symlink_to(robot.MESHES, target_is_directory=True)
    scene = directory / "scene.xml"
    scene.write_text(spec.to_xml())
    return scene


class Mujoco:
    def __init__(self, scene):
        self.model = m = mj.MjModel.from_xml_path(str(scene))
        self.joints = [m.joint(name) for name in NAMES]
        self.qids = [int(j.qposadr[0]) for j in self.joints]
        self.vids = [int(j.dofadr[0]) for j in self.joints]
        self.aids = [m.actuator(n).id for n in NAMES]
        self.floor = m.geom("floor").id
        self.soles = [m.geom(n).id for n in SOLES]
        root = m.joint("trunk_freejoint")
        self.root = int(root.qposadr[0])
        self.reset()

    def reset(self):
        self.data = mj.MjData(self.model)

    def pose(self, q, xyz, xyzw):
        d, i = self.data, self.root
        d.qpos[self.qids] = q
        d.qpos[i : i + 3] = xyz
        d.qpos[i + 3 : i + 7] = xyzw[[3, 0, 1, 2]]
        mj.mj_forward(self.model, d)

    def state(self):
        d, i = self.data, self.root
        return (
            d.qpos[self.qids],
            d.qvel[self.vids],
            d.qpos[i : i + 3],
            d.qpos[i + 3 : i + 7][[1, 2, 3, 0]],
        )

    def contacts(self):
        pairs = {tuple(sorted((a, b))) for a, b in self.data.contact.geom}
        return [int(tuple(sorted((self.floor, sole))) in pairs) for sole in self.soles]

    def step(self, torque):
        self.data.ctrl[self.aids] = torque
        mj.mj_step(self.model, self.data)
        # Update Cartesian poses and contacts for the integrated q(t+dt).
        mj.mj_forward(self.model, self.data)


class Motrix:
    def __init__(self, scene, *, solver_tolerance=None):
        self.model = m = build_scene_model(
            SceneCfg(file=scene), SimCfg(dt=robot.DT, solver_tolerance=solver_tolerance)
        )
        self.joints = [m.get_joint(name) for name in NAMES]
        self.qids = [j.dof_pos_index for j in self.joints]
        self.vids = [j.dof_vel_index for j in self.joints]
        self.aids = [m.get_actuator(n).index for n in NAMES]
        self.base = m.get_link(robot.ROOT_BODY)
        self.contact_data = mtx.SceneData(m, batch=[1])
        self.contact_read = m.compile_query(
            {"feet": mtx.query.GeomPairCollision([("floor", n) for n in SOLES])}
        ).allocate(self.contact_data)
        self.status = np.zeros(1, dtype=np.int32)
        self.reset()

    def reset(self):
        self.data = mtx.SceneData(self.model, batch=[1])

    def pose(self, q, xyz, xyzw):
        state = self.data.dof_pos.copy()
        state[0, self.qids] = q
        # The model has exactly one floating base. Its packed pose precedes hinges.
        state[0, :7] = np.r_[xyz, xyzw]
        self.data.set_dof_pos(state, self.model)
        self.model.forward_kinematic(self.data)

    def state(self):
        pose = self.base.get_pose(self.data)[0].copy()
        return (
            self.data.dof_pos[0, self.qids],
            self.data.dof_vel[0, self.vids],
            pose[:3],
            pose[3:],
        )

    def contacts(self):
        # step_n refreshes link poses but retains the contacts from the start
        # of the step. Evaluate geometry at the logged pose on a separate state.
        self.contact_data.set_dof_pos(self.data.dof_pos, self.model)
        self.model.forward_kinematic(self.contact_data)
        self.contact_read.execute(self.contact_data)
        return self.contact_read["feet"].reshape(2).astype(int).tolist()

    def step(self, torque):
        ctrls = np.empty((1, len(NAMES)), dtype=np.float32)
        ctrls[0, self.aids] = torque
        self.data.actuator_ctrls = ctrls
        self.model.step_n(self.data, 1, result=self.status, post_kinematics=True)
        if self.status[0]:
            raise RuntimeError(f"MotrixSim step status {self.status[0]}")


def quat_error(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    np.testing.assert_allclose([np.linalg.norm(a), np.linalg.norm(b)], 1, atol=1e-5)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    return 4 * np.arcsin(
        min(1.0, min(np.linalg.norm(a - b), np.linalg.norm(a + b)) / 2)
    )


def contract(mjrun, mxrun):
    a, b = mjrun.model, mxrun.model
    actual = tuple(
        a.joint(int(i)).name
        for i in np.flatnonzero(a.jnt_type == mj.mjtJoint.mjJNT_HINGE)
    )
    if (
        len(set(NAMES)) != 19
        or actual != robot.TREE_JOINTS
        or set(NAMES) != set(b.joint_names)
    ):
        raise ValueError("Unexpected joint inventory or MuJoCo tree order")
    if (
        a.nu != 19
        or b.num_actuators != 19
        or (b.num_dof_pos, b.num_dof_vel) != (26, 25)
    ):
        raise ValueError("Unexpected actuator or floating-base DoF count")
    np.testing.assert_allclose(
        [a.opt.timestep, b.options.timestep], robot.DT, rtol=1e-6
    )
    np.testing.assert_array_equal(sorted(mxrun.qids), np.arange(7, 26))
    np.testing.assert_array_equal(sorted(mxrun.aids), np.arange(19))
    mapping = []
    for i, name in enumerate(NAMES):
        joint, other = mjrun.joints[i], mxrun.joints[i]
        if (
            a.actuator(name).trnid[0] != joint.id
            or b.get_actuator(name).target_name != name
        ):
            raise ValueError(f"Actuator target mismatch for {name}")
        for axis in (joint.axis, other.axis):
            np.testing.assert_allclose(axis, robot.EXPECTED_AXES[name], atol=1e-6)
        np.testing.assert_allclose(
            joint.range, np.asarray(other.range).reshape(2), atol=1e-5
        )
        mapping.append(
            {
                "name": name,
                "policy": i,
                "tree": actual.index(name),
                "mj_q": mjrun.qids[i],
                "mx_q": other.dof_pos_index,
                "mj_v": mjrun.vids[i],
                "mx_v": other.dof_vel_index,
                "mj_act": mjrun.aids[i],
                "mx_act": mxrun.aids[i],
                "axis": joint.axis.tolist(),
            }
        )
    # Each named hinge is displaced independently. Compare its moving link in
    # world coordinates; a non-identity root rotation also probes quat ordering.
    xyzw = np.array([1.0, 2.0, 3.0, 8.0]) / np.sqrt(78)
    xyz = [0.02, -0.01, 0.4]
    for i, name in enumerate(NAMES):
        pose = np.zeros(19)
        pose[i] = 0.10 if mjrun.joints[i].range[1] >= 0.10 else -0.10
        mjrun.pose(pose, xyz, xyzw)
        mxrun.pose(pose, xyz, xyzw)
        np.testing.assert_allclose(mxrun.state()[0], pose, atol=1e-6)
        link = a.body(int(mjrun.joints[i].bodyid[0])).name
        mx_pose = b.get_link(link).get_pose(mxrun.data)[0]
        mj_body = mjrun.data.body(link)
        np.testing.assert_allclose(mx_pose[:3], mj_body.xpos, atol=2e-5)
        error = quat_error(mx_pose[3:], mj_body.xquat[[1, 2, 3, 0]])
        if error > 2e-4:
            raise ValueError(f"{name} FK rotation differs by {error} rad")
        mapping[i]["fk_rotation_error_rad"] = float(error)
        # Excite the named motor in both directions away from the floor.
        # Subtraction cancels gravity and exposes a reversed torque sign.
        for backend, engine in (("mj", mjrun), ("mx", mxrun)):
            velocities = []
            for sign in (-1, 1):
                engine.reset()
                engine.pose(pose, xyz, xyzw)
                pulse = np.zeros(len(NAMES))
                pulse[i] = sign * CAP
                engine.step(pulse)
                velocities.append(float(engine.state()[1][i]))
            response = velocities[1] - velocities[0]
            if not np.isfinite(response) or response <= 0:
                raise ValueError(
                    f"{backend} {name} torque sign probe failed: {response}"
                )
            mapping[i][f"{backend}_pulse_delta_rad_s"] = response
    return mapping


def sine_wave(step):
    t = (step // robot.DECIMATION) * robot.POLICY_DT
    return np.sin(2 * np.pi * t + np.linspace(0.0, np.pi, len(NAMES)))


def rollout(case, engines, dest):
    left, right = engines
    height = robot.home_height()
    for engine in engines:
        engine.reset()
        engine.pose(
            robot.HOME_POLICY, [0.0, 0.0, height], np.array([0.0, 0.0, 0.0, 1.0])
        )
    errors, contacts = [], []
    dt = robot.DT
    with gzip.open(dest / f"{case}.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step",
                "t_s",
                "joint",
                "input",
                "mj_tau_Nm",
                "mx_tau_Nm",
                "mj_q_rad",
                "mx_q_rad",
                "mx_minus_mj_rad",
                "mj_v_rad_s",
                "mx_v_rad_s",
            ]
        )
        with (dest / f"{case}-base.csv").open("w", newline="") as base_file:
            base = csv.writer(base_file)
            fields = (
                "x_m",
                "y_m",
                "z_m",
                "qx",
                "qy",
                "qz",
                "qw",
                "right_contact",
                "left_contact",
            )
            base.writerow(
                [
                    "step",
                    "t_s",
                    *(f"{e}_{f}" for e in ("mj", "mx") for f in fields),
                    "rotation_error_rad",
                ]
            )
            for k in range(STEPS):
                wave = sine_wave(k)
                if case == "zero_torque":
                    command = np.zeros(len(NAMES))
                elif case == "sine_torque":
                    command = 0.08 * wave
                else:
                    command = np.clip(
                        0.25 * wave,
                        left.model.jnt_range[[j.id for j in left.joints], 0],
                        left.model.jnt_range[[j.id for j in left.joints], 1],
                    )
                applied = []
                for engine in engines:
                    q, v, _, _ = engine.state()
                    torque = (
                        KP * (command - q) - KD * v if case == "sine_pd" else command
                    )
                    applied.append(np.clip(torque, -CAP, CAP))
                    engine.step(applied[-1])
                qa, va, xa, ra = left.state()
                qb, vb, xb, rb = right.state()
                np.asarray_chkfinite(
                    np.r_[qa, va, xa, ra, qb, vb, xb, rb, applied[0], applied[1]]
                )
                dq = qb - qa
                hits = [e.contacts() for e in engines]
                contacts.append(hits)
                errors.append(dq)
                now = (k + 1) * dt
                base.writerow(
                    [
                        k + 1,
                        now,
                        *xa,
                        *ra,
                        *hits[0],
                        *xb,
                        *rb,
                        *hits[1],
                        quat_error(ra, rb),
                    ]
                )
                writer.writerows(
                    zip(
                        [k + 1] * 19,
                        [now] * 19,
                        NAMES,
                        command,
                        *applied,
                        qa,
                        qb,
                        dq,
                        va,
                        vb,
                    )
                )
    k_peak, i_peak = np.unravel_index(np.argmax(np.abs(errors)), np.shape(errors))
    mj_contact, mx_contact = np.asarray(contacts).transpose(1, 0, 2)
    return {
        "joint_rmse_rad": float(np.sqrt(np.mean(np.square(errors)))),
        "peak_joint_error_rad": float(np.max(np.abs(errors))),
        "peak_joint": NAMES[i_peak],
        "peak_step": int(k_peak + 1),
        "foot_contact_steps_mj_mx_RL": np.sum(contacts, axis=0).tolist(),
        "foot_contact_mismatch_steps_RL": np.count_nonzero(
            mj_contact != mx_contact, axis=0
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    dest.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        scene = save_scene(Path(scratch) / "mjcf")
        left = Mujoco(scene)
        right = Motrix(scene, solver_tolerance=left.model.opt.tolerance)
        engines = left, right
        mapping = contract(*engines)
        dump(dest / "mapping.json", mapping)
        metrics = {
            case: rollout(case, engines, dest)
            for case in ("zero_torque", "sine_torque", "sine_pd")
        }
        summary = {
            "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "physics_dt": robot.DT,
            "solver_tolerance_mj_mx": [
                left.model.opt.tolerance,
                right.model.options.solver_tolerance,
            ],
            "decimation": robot.DECIMATION,
            "steps": STEPS,
            "foot_contact_sample_time": "step_endpoint",
            "spawn_z_m": robot.home_height(),
            "kp": KP,
            "kd": KD,
            "torque_cap_Nm": CAP,
            "packages": {
                n: version(n)
                for n in ("numpy", "mujoco", "motrixsim-core", "motrix-env-motrixsim")
            },
            "results": metrics,
        }
        dump(dest / "summary.json", summary)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
