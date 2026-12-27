"""Body-frame translation and yaw rate, with the same weight and idle gate as C."""
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

WEIGHT = 2.0


def components(v, q, w):
    # Column 0 is the heading vector h. Differentiate atan2(hy,hx) using dh = w cross h.
    h = matrix_from_quat(q)[..., :, 0]
    xy = h[..., :2]
    norm2 = xy.square().sum(-1).clamp_min(1e-6)
    forward = xy / norm2.sqrt().unsqueeze(-1)
    side = torch.stack((-forward[..., 1], forward[..., 0]), -1)
    rate = w[..., 2] - h[..., 2] * (xy * w[..., :2]).sum(-1) / norm2
    return torch.stack(((v[..., :2] * forward).sum(-1), (v[..., :2] * side).sum(-1)), -1), rate


def heading_score(v, q, w, target_v, target_q, target_w):
    actual, yaw = components(v, q, w)
    ref, rate = components(target_v, target_q, target_w)
    speed2 = ref.square().sum(-1)
    ramp = ((speed2.clamp_min(1e-12).sqrt() - .01) / .03).clamp(0., 1.)
    gate = ramp.square() * (3. - 2. * ramp)
    similarity = 2 * (actual * ref).sum(-1) / (actual.square().sum(-1) + speed2).clamp_min(1e-8)
    turn = torch.exp(-((yaw - rate) / 1.5).square())
    return gate * (.8 * similarity + .2 * turn)


def real_forward(env):
    m = env.command_manager.get_term("motion")
    return heading_score(m.robot_anchor_lin_vel_w, m.robot_anchor_quat_w, m.robot_anchor_ang_vel_w,
                         m.anchor_lin_vel_w, m.anchor_quat_w, m.anchor_ang_vel_w)
