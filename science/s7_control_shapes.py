"""Read the six final checkpoints. Report the width deviation without changing the lock."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from s7_control import JOBS, REV, digest, endpoint
from s7_tables import BASE, encode, read_plan

ARCHIVE = BASE/"control/architecture.json"
MANIFEST = "d57e232ae9a36b7bda4f22a74fd08d69d826cc563384491085533c4891b67ebc"


def validate(report, plan):
    spec = plan["from_scratch"]
    if (report["manifest"] != MANIFEST or report["revision"] != REV
            or report["declared"] != [spec["actor_hidden"], spec["critic_hidden"]]
            or set(report["jobs"]) != set(JOBS)):
        raise ValueError("training release or declared architecture")
    for key, row in report["jobs"].items():
        arm = key.split("-")[0]
        dest = BASE/"control"/arm/key
        end = json.loads((dest/"endpoint.json").read_bytes())
        manifest = (dest/"done.sha256").read_text().splitlines()
        # Actual shapes are a post hoc observation, not an amended preregistration.
        expected = ([512, 512], [512, 512]) if arm=="ppo" else ([768, 768], [768, 768])
        if (row["checkpoint"] != manifest[1].split()[0] or row["onnx"] != end["policy"]
                or row["job_id"] != JOBS[key] or row["step"] != spec[arm]["steps"]
                or row["train"] != plan["locks"]["train.json"]
                or (row["actor"], row["critic"]) != expected
                or row["matches_declared"] is not (arm=="ppo")
                or row["encoder"] != ([768, 768] if arm=="sm" else [])
                or row["inputs"] != 128 or not 0 <= row["max_abs"] < 1e-4):
            raise ValueError("architecture or export mismatch "+key)


def collect(plan):
    import numpy as np
    import onnxruntime as ort
    import torch
    from tensordict import TensorDict

    d = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    release = d/"releases"/REV
    manifest = release/"SHA256SUMS"
    if digest(manifest)!=MANIFEST:
        raise ValueError("unexpected release")
    for line in manifest.read_text().splitlines():
        want, name = line.split("  ",1)
        if digest(release/name)!=want:
            raise ValueError(name)
    sys.path[:0] = [str(release), str(release/"science")]
    from rl.tasks.supermimic.configs.train_cfg import get_recipe
    from rl.tasks.supermimic.models import MultiEncoderAE
    from rl.tasks.supermimic.runners.exporter import _SingleEncoderOnnx
    import s7_ppo

    cfg = get_recipe("gencoord-moziv1").algo
    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = torch.randn(128,946)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    spec = plan["from_scratch"]
    declared = [spec["actor_hidden"], spec["critic_hidden"]]
    rows = {}
    for key in JOBS:
        arm, seed = key.split("-")
        receipt = endpoint(d, key)
        folder = d/"jobs"/key
        state = torch.load(folder/"latest.pt", map_location="cpu", mmap=True, weights_only=False)
        if (state["id"] != ("s7-"+arm, int(seed), REV, plan["locks"]["train.json"])
                or state["step"] != spec[arm]["steps"]):
            raise ValueError(key)
        actor, critic = state["models"][:2]
        if arm == "sm":
            net = MultiEncoderAE(63, 19, [SimpleNamespace(name="motion", goal_dim=442)],
                                 {"motion":1.}, cfg.latent_dim, cfg.actor_hidden_dims,
                                 cfg.latent_bc_weight, cfg.actor_history_len,
                                 history_encoder_dim=cfg.history_encoder_dim,
                                 sim_ctx_dim=actor["priv_head.weight"].shape[0],
                                 priv_aux_weight=cfg.priv_aux_weight)
            net.load_state_dict(actor)
            model = _SingleEncoderOnnx(net, "motion", s7_ppo.WIDTHS)
            encoder = [actor[f"encoders.motion.{i}.weight"].shape[0] for i in (0,3)]
            policy = [actor[f"decoder.{i}.weight"].shape[0] for i in (0,3)]
            value = [critic[f"{i}.weight"].shape[0] for i in (0,3)]
        else:
            obs = TensorDict({"mozi":torch.zeros(4096,946)}, batch_size=[4096])
            algo = s7_ppo.build(obs)
            algo.actor.load_state_dict(actor)
            algo.critic.load_state_dict(critic)
            model = algo.actor.as_onnx(verbose=False)
            encoder = []
            policy, value = [[m[f"mlp.{i}.weight"].shape[0] for i in (0,2)] for m in (actor,critic)]
        with torch.no_grad():
            native = model.eval()(x).clamp(-3,3).numpy()
        session = ort.InferenceSession(str(folder/"policy.onnx"), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        actual = np.concatenate([session.run(["actions"], {"obs":v[None]})[0] for v in x.numpy()])
        error = float(np.abs(native-actual).max())
        if native.shape != (128,19) or actual.shape != native.shape or not error < 1e-4:
            raise ValueError((key, error))
        rows[key] = dict(actor=policy, critic=value, encoder=encoder, step=state["step"],
                         matches_declared=([policy,value]==declared), train=state["id"][3],
                         job_id=receipt["job_id"], checkpoint=digest(folder/"latest.pt"),
                         onnx=receipt["policy"], inputs=len(x), max_abs=error)
    return dict(revision=REV, manifest=MANIFEST, declared=declared, jobs=rows)


if __name__ == "__main__":
    plan = read_plan()
    if sys.argv[1:]==["--collect"]:
        sys.stdout.buffer.write(encode(collect(plan)))
    elif not sys.argv[1:]:
        validate(json.loads(ARCHIVE.read_bytes()), plan)
        print("S7-A width deviation confirmed: SM 768/768 vs PPO 512/512")
    else:
        raise SystemExit("expected --collect or no flags")
