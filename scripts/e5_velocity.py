"""World XY velocity kernel shared by mjlab and differentiable rollouts."""
import torch

WEIGHT_XY = 2.5


def velocity_score(actual, target):
    ref = target[..., :2]
    ramp = ((torch.linalg.vector_norm(ref, dim=-1) - .10) / .10).clamp(0., 1.)
    gate = ramp.square() * (3. - 2. * ramp)
    return gate * torch.exp(-(actual[..., :2] - ref).square().sum(-1) / .12**2)


def real_xy(env):
    command = env.command_manager.get_term("motion")
    return velocity_score(command.robot_anchor_lin_vel_w, command.anchor_lin_vel_w)
