"""Compare the original and CUDA-graph-safe BPTT reward and its derivatives."""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from rl.tasks.supermimic import rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "rl.tasks.supermimic.original_rewards", args.upstream / "rl/tasks/supermimic/rewards.py"
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    torch.manual_seed(42)
    batch = 32

    def rand(*dims):
        return 0.03 * torch.randn(batch, *dims, device="cuda")

    def unit(x):
        return torch.nn.functional.normalize(x, dim=-1)

    pred = rand(20, 3).requires_grad_()
    velocity = rand(20, 3).requires_grad_()
    joints = rand(38).requires_grad_()
    args = (torch.cat([rand(3), unit(rand(4))], -1), pred, rewards.matrix_from_quat(unit(rand(20, 4))),
            velocity, rand(20, 3), joints, rand(19), rand(19), rand(20, 3), unit(rand(20, 4)),
            rand(20, 3), rand(20, 3), torch.tensor([[-1., 1.]] * 19, device="cuda"), 0.02)
    target = rand(19)

    def evaluate(module):
        reward = module.tracking_reward(*args, target_joint_pos=target)
        grads = torch.autograd.grad(reward.sum(), (pred, velocity, joints))
        return reward, *grads

    expected = evaluate(original)
    eager = evaluate(rewards)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = rewards.tracking_reward(*args, target_joint_pos=target)
    graph.replay()
    labels = ("reward", "d_position", "d_velocity", "d_joints")
    results = {"eager": {}}
    for label, ref, actual in zip(labels, expected, eager, strict=True):
        torch.testing.assert_close(actual, ref, rtol=0, atol=1e-6)
        results["eager"][label] = (ref - actual).abs().max().item()
    torch.testing.assert_close(captured, expected[0], rtol=0, atol=0)
    results["graph_reward"] = (captured - expected[0]).abs().max().item()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
