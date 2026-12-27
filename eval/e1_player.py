"""Scope the XY extension to a single evaluation process. Legacy players are untouched."""
import json
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from tools.sim2sim import MoziSuperMimicSim2Sim, quat_to_mat


PG_ARMS = ("PG", "PGA", "PGAH")


def contract(bundle, arm):
    # Both backends consume the same upstream observation builder. Require explicit ONNX mode.
    expected = "none" if arm in ("Y", "YL", "P", "PA", "PAV", *PG_ARMS) else "current"
    if bundle.meta.get("anchor_ori_yaw_align") != expected or bundle.anchor_ori_yaw_align != expected:
        raise ValueError(f"{arm}: expected explicit anchor_ori_yaw_align={expected}")
    xy = arm in ("B", "D", *PG_ARMS)
    name = "rel_pos_b_xy_0p25_clipped" if arm in PG_ARMS else "rel_pos_b_xy_0p1_clipped"
    names = json.loads(bundle.meta.get("observation_names", "[]"))
    tail = ["command", "motion_anchor_ori_b"] + ([name] if xy else [])
    if (bundle.input_dim != (946 if xy else 944) or names[-len(tail):] != tail
            or bundle.anchor_body_idx != 0):
        raise ValueError(f"{arm}: input shape or observation metadata mismatch")


class XYPlayer(MoziSuperMimicSim2Sim):
    def _build_obs(self):
        assert self.loop_mode == "hold" and self.bundle.input_dim == 946
        with patch.object(self.bundle, "input_dim", 944):
            obs = super()._build_obs()
        target = self.bundle.motion["body_pos_w"][self.time_step, self.bundle.anchor_body_idx]
        rel = quat_to_mat(self.data.qpos[3:7]).T @ (target - self.data.qpos[:3])
        scale = .25 if json.loads(self.bundle.meta["observation_names"])[-1] == "rel_pos_b_xy_0p25_clipped" else .1
        return np.r_[obs, np.clip(rel[:2]/scale, -1, 1).astype(np.float32)]


@contextmanager
def players(arm):
    if arm in ("B", "D", *PG_ARMS):
        with patch("stage1_tracking.MoziSuperMimicSim2Sim", XYPlayer), \
             patch("stage2_backend.MoziSuperMimicSim2Sim", XYPlayer):
            yield
    else:
        yield
