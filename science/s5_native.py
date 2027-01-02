"""Batched MotrixSim transitions. Warp supplies named observations and bias only."""
import os
import sys
import tempfile
from pathlib import Path

import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

sys.path.append(os.environ["MTX_SITE"])
from stage2_backend import compile_scene, mtx, SOLES


def short(name):
    return name.rsplit("/", 1)[-1]


def array(t):
    return t.detach().cpu().numpy().astype(np.float32, copy=False)


class Native:
    def __init__(self, env):
        self.sim = sim = env.sim
        n = env.num_envs
        self.calls = 0
        self.origins = array(env.scene.env_origins)
        m = sim.mj_model
        if (m.nq, m.nv, m.nu, m.njnt) != (26, 25, 19, 20):
            raise ValueError("unexpected topology")
        names = [short(m.joint(i).name) for i in range(1, 20)]
        # Training uses the 8.5 V supply ceiling. Frozen replay uses 8.0 V.
        ranges = {names[j-1]: m.actuator_forcerange[i]
                  for i, j in enumerate(m.actuator_trnid[:, 0])}
        if set(ranges) != set(names):
            raise ValueError("training limits")
        mtx.init_thread_pool(12)
        with tempfile.TemporaryDirectory() as tmp:
            self.mx = mx = compile_scene(Path(tmp), training_limits=ranges)
        mx.reports.contact_forces = True
        self.data = x = mtx.SceneData(mx, batch=[n])
        self.status = np.zeros(n, np.int32)
        self.ctrl = np.zeros((n, 19), np.float32)
        self.joints = [mx.get_joint(k) for k in names]
        acts = [mx.get_actuator(k) for k in names]
        self.aids = [a.index for a in acts]
        self.uids = [np.flatnonzero(m.actuator_trnid[:, 0] == j).item()
                     for j in range(1, 20)]
        self.pids = [0, 1, 2, 6, 3, 4, 5] + [j.dof_pos_index for j in self.joints]
        self.vids = list(range(6)) + [j.dof_vel_index for j in self.joints]
        for ids in (self.aids, self.uids, self.pids, self.vids):
            np.testing.assert_array_equal(sorted(ids), np.arange(len(ids)))
        np.testing.assert_array_equal(m.jnt_qposadr[1:], np.arange(7, 26))
        np.testing.assert_array_equal(m.jnt_dofadr[1:], np.arange(6, 25))
        np.testing.assert_array_equal([a.target_name for a in acts], names)
        limits = m.actuator_forcerange[self.uids]
        np.testing.assert_allclose([a.force_range for a in acts], limits)
        self.limits = torch.as_tensor(limits.T, dtype=torch.float32, device=env.device)
        self.feet = [(mx.get_geom(k), next(g for g in range(m.ngeom)
                      if short(m.geom(g).name) == k)) for k in SOLES]
        self.bids = [i for i in range(1, m.nbody) if m.body_mass[i] > 0]
        self.links = []
        mask = np.zeros((19, len(self.bids)), np.float32)
        mass, com, inertia = (array(getattr(sim.model, k)) for k in
                              ("body_mass", "body_ipos", "body_inertia"))
        for col, i in enumerate(self.bids):
            link = mx.get_link(short(m.body(i).name))
            self.links.append(link.index)
            link.set_mass_override(x, mass[:, i].copy())
            link.set_center_of_mass_override(x, com[:, i].copy())
            link.set_principal_inertia_override(
                x, inertia[:, i].copy(), m.body_iquat[i, [1, 2, 3, 0]].astype(np.float32))
            while i:
                mask[m.jnt_bodyid[1:] == i, col] = 1
                i = m.body_parentid[i]
        self.mask = torch.as_tensor(mask, device=env.device)
        # Native reports exclude dry friction and do not expose joint stops.
        bam = env.scene["robot"].actuators[0]
        bam._dof_friction_force = lambda nv: torch.zeros_like(sim.data.qfrc_constraint)
        sim.forward = self.forward
        sim.step = self.step
        print("MotrixSim batch", n, "threads", 12, "joints", names, flush=True)

    def forward(self):
        sim = self.sim
        with wp.ScopedDevice(sim.wp_device):
            for fn in (mw.kinematics, mw.com_pos, mw.com_vel, mw.rne):
                fn(sim.wp_model, sim.wp_data)

    def step(self):
        d, model, mx, x = self.sim.data, self.sim.model, self.mx, self.data
        if self.calls % 5 == 0:
            # Synchronize resets, interval pushes and randomization at the policy boundary.
            p, v = x.dof_pos.copy(), x.dof_vel.copy()
            p[:, self.pids], v[:, self.vids] = array(d.qpos), array(d.qvel)
            p[:, :3] -= self.origins
            x.set_dof_pos(p, mx)
            x.set_dof_vel(v)
            mx.forward_kinematic(x)
            fr = array(model.geom_friction)
            for geom, i in self.feet:
                geom.set_friction_override(x, fr[:, i].copy())
            damping = array(model.dof_damping)
            for k, j in enumerate(self.joints, 6):
                j.set_damping_override(x, damping[:, k].copy())
        self.forward()
        u = d.ctrl[:, self.uids]
        self.ctrl[:, self.aids] = array(u)
        x.actuator_ctrls = self.ctrl
        dry = array(model.dof_frictionloss)
        for k, j in enumerate(self.joints, 6):
            j.set_frictionloss_override(x, dry[:, k].copy())
        mx.step_n(x, 1, result=self.status, post_kinematics=True)
        if np.any(self.status):
            raise RuntimeError(f"native solver status {np.unique(self.status)}")
        self.calls += 1
        # Project COM wrenches onto all ancestor axes at the pre-integration pose.
        wrench = mx.get_link_net_contact_forces(x, self.links)
        f, tau = torch.as_tensor(wrench, device=u.device, dtype=u.dtype).split(3, -1)
        moment = tau + torch.cross(d.xipos[:, self.bids], f, dim=-1)
        torque = self.mask @ moment - torch.cross(d.xanchor[:, 1:], self.mask @ f, dim=-1)
        d.qfrc_constraint.zero_()
        d.qfrc_constraint[:, 6:] = (torque * d.xaxis[:, 1:]).sum(-1)
        d.qfrc_actuator[:, 6:] = u.clamp(*self.limits)
        q = np.ascontiguousarray(x.dof_pos[:, self.pids])
        q[:, :3] += self.origins
        d.qpos.copy_(torch.from_numpy(q))
        d.qvel.copy_(torch.from_numpy(np.ascontiguousarray(x.dof_vel[:, self.vids])))
        d.time.add_(0.004)
