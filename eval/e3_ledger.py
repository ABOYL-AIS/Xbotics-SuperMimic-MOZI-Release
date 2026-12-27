"""CPU cross-check for both H reward paths on training clips only."""
import os
import sys
from pathlib import Path

sys.path.append(os.environ["MTX_SITE"])

import numpy as np
import torch
from e1_ledger import (SuperMimicOnnxBundle, counterfactuals, gencoord_env_cfg, reward,
                       rollout, tensor, write)
from rl.tasks.supermimic.e1_forward import components, heading_score
from stage2_pair import POLICY_SHA, sha


def test():
    # Independent +90 degree rotation of the actual motion. Both yaw rates are zero.
    v = tensor([[0, .2, 0], [0, -.2, 0], [0, 0, 0], [0, .2, 0]]).requires_grad_()
    q = tensor([[2**-.5, 0, 0, 2**-.5]] * 4)
    w = tensor([[0, 0, 0]] * 3 + [[0, 0, 2]])
    r = heading_score(v, q, w, tensor([[.2, 0, 0]]), tensor([[1, 0, 0, 0]]), torch.zeros_like(w))
    assert abs(r[0].item()-1) < 1e-6 and r[1] < r[2] < r[3] < r[0]
    r.sum().backward()
    assert torch.isfinite(v.grad).all() and v.grad[2, 1] > 0
    assert torch.allclose(components(v, q, w)[1], w[:, 2])


def main(root):
    assert not torch.cuda.is_available()
    test()
    policy = root.parent / "stage1b-f0c1250/train/checkpoints/policy_iter2048.onnx"
    assert sha(policy) == POLICY_SHA
    cfg = gencoord_env_cfg(root / "refs", recipe="gencoord-moziv1", cyclic=True)
    term = cfg.rewards["e1_forward"]
    rows = []
    for clip in ("01_stand", "02_slow_walk", "24_run_turn", "26_run_turn", "28_run_turn"):
        b = SuperMimicOnnxBundle(policy, motion_npz=root / f"refs/{clip}.npz")
        sim, _, _ = rollout(b)
        scores = {}
        for name, x, a in counterfactuals(b):
            old, extra, new = reward(sim, x[1:], a, np.arange(200), term)
            scores[name] = float(new.sum())
            rows.append(dict(clip=clip, case=name, old=old.sum(), extra=extra.astype(float).sum(),
                             new=new.sum(), max_delta=float(np.abs(new-old-extra).max())))
        print(clip, scores)
        if clip != "01_stand":
            assert scores["ideal"] > max(scores["no_xy"], scores["freeze"])
    write(root / "ledger.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
