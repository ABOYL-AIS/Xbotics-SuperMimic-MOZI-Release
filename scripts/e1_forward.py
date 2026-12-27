"""Shared by the mjlab reward manager and the differentiable GenCoord reward."""
import torch

WEIGHT = 2.0


def forward_score(actual, target):
    """World-frame link-origin velocities in m/s. No time scaling here."""
    ref = target[..., :2]
    speed = torch.linalg.vector_norm(ref, dim=-1)
    axis = ref / speed.clamp_min(1e-6).unsqueeze(-1)
    along = (actual[..., :2] * axis).sum(-1)
    ramp = ((speed - .01) / .03).clamp(0., 1.)
    gate = ramp.square() * (3. - 2. * ramp)
    # Signed, bounded speed similarity. Zero progress earns zero even at moderate speed.
    return gate * (2. * along * speed) / (along.square() + speed.square()).clamp_min(1e-8)


def real_forward(env):
    command = env.command_manager.get_term("motion")
    return forward_score(command.robot_anchor_lin_vel_w, command.anchor_lin_vel_w)
