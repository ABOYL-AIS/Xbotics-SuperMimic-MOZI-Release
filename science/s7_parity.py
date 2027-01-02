"""Read-only output comparison for train-only S7 device probes."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import benchmark as b
from s7_lock import DEST, verify

D = b.ROOT/"s7"


@torch.no_grad()
def check(folder, ref, engine):
    report = json.loads((folder/"probe.json").read_bytes())
    for item, name in (("onnx","policy.onnx"),("reference","reference.pt")):
        if b.sha(folder/name) != report[item]:
            raise ValueError(name)
    model = torch.jit.load(str(folder/"reference.pt"), map_location="cpu").eval()
    bundle = b.SuperMimicOnnxBundle(folder/"policy.onnx", ref)
    b.contract(bundle, "PGA")
    assert bundle.meta["motion_sha256"] == report["motion"]
    assert bundle.action_joint_names == tuple(b.robot.JOINTS)
    assert bundle.tree_joint_names == tuple(b.robot.TREE_JOINTS)
    sim = b.XYPlayer(bundle, b.robot.XML, b.robot.BAM_JSON, delay_ms=24, loop_mode="hold")
    sim.reset(frame=0)
    with tempfile.TemporaryDirectory() as temp:
        mx = b.MotrixStepper(sim, b.compile_scene(Path(temp))) if engine == "mx" else None
        b.setup(sim, "nominal", mx)
        err = 0.
        target_err = 0.
        for i in range(64):
            sim.delay_queue.lag = 6
            x = sim._build_obs()
            y = model(torch.from_numpy(x)[None])[0].numpy().astype(float)
            z = bundle.act(x, i)
            assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()
            err = max(err, float(np.abs(y-z).max()))
            assert sim.step()["frame"] == i
            np.testing.assert_allclose(sim.last_action, z, rtol=0, atol=1e-6)
            limits = b.robot.policy_hard_limits()
            values = {j:np.clip(b.robot.HOME[j]+b.robot.ACTION_SCALE[j]*a, *limits[j])
                      for j,a in zip(b.robot.JOINTS,y,strict=True)}
            targets = np.array([values[j] for j in b.robot.TREE_JOINTS])
            target_err = max(target_err, float(np.abs(list(sim.delay_queue)[-1]-targets).max()))
        if err > 1e-4 or target_err > 1.1e-4:
            raise ValueError((engine, err, target_err))
    return dict(steps=64, action_max_abs=err, target_max_abs=target_err)


def main(root):
    if not __debug__ or not root.resolve().is_relative_to((D/"lease").resolve()):
        raise ValueError("expected NFS probe output")
    plan = verify()
    r = json.loads((DEST/"train.json").read_bytes())[0]
    ref = D/"refs-v1"/r["file"]
    assert ref.resolve() == D/"refs-v1/train"/ref.name and b.sha(ref) == r["npz"]
    torch.set_num_threads(1)
    b.init_worker()
    result = {}
    revision = (root/"git_commit.txt").read_text().strip()
    for arm in ("sm","ppo"):
        folder = root/arm/"resume"
        a = json.loads((folder/"probe.json").read_bytes())
        assert a["arm"] == arm and a["git_commit"] == revision
        assert a["lock"] == plan["locks"]["train.json"]
        result[arm] = {e:check(folder,ref,e) for e in ("mj","mx")}
    print("S7 PARITY PASS", json.dumps(dict(arms=result, ref=r["name"], revision=revision),
                                       sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
