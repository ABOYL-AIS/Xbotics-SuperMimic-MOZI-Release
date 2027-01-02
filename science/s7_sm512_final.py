"""SM-512 final checkpoints only. CPU readback and training-reference parity."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import s7_sm512 as sm
from s7_sm512_receipt import REV
from s7_control import FILES, check_rows, digest

HERE = Path(sm.__file__).resolve().parent
ARCHIVE = HERE / "evidence/s7/sm512-final.json"
# Original scheduler ID, metadata, stdout log and four-file receipt hashes.
PINS = {
    42: ("jb70e14aa94ed4834",
          "9e2da078e308857228a123804560fdf86227101a874be3c9ce88edcff99941dc",
          "760baddab0f46f5ef44bb841958e8650b90a41a774382b0cd3b1b5069e95af94",
          "9ba2bca88cdb61b0964f61e2ee267d089c735b9f1fcc56c3e35d2745ff8c4acc"),
    123: ("j55a6db5b8a684528",
          "66aa2e78458ad8cb23f1d4a87a5512cf9e48d36cdfba15e5d9140fc2e8c425fc",
          "5a48939b31cbc0e1e7fbc7566a950f9e922df17b03a6fa200653c66e76525493",
          "c1048a27f1137e8697b1b3ae23a6bc22160c54a573a0a9e2aa9d387412ae04e7"),
    456: ("j12d376e9f74f4854",
          "883ba1f90d50ff436f8056ad7c723b9e520dc7d896a5abe46b254d26fd261b73",
          "754d93aad3bed92a51894132711111c8ff5ec1f221b8d7a2000f7b9bae84cf28",
          "79ac7e1db8fc23669c8ccad24b60df4f1cd28d6d8431f614daec451790e8e445"),
}
MOTION = "682a23868b609906f2eefa7cb7a839e29deed9008cd46fa2a31a40f249841973"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def manifest(files):
    require(set(files) == set(FILES), "formal files")
    return "".join(f"{files[f]}  {f}\n" for f in FILES).encode()


def account(lines, raw, job, sizes):
    starts = [json.loads(s.removeprefix("SM512 BEGIN ")) for s in lines if s.startswith("SM512 BEGIN ")]
    printed = [ast.literal_eval(s) for s in lines if s.startswith("{'step':")]
    rows = [json.loads(s) for s in raw.splitlines()]
    require(starts == [dict(job=job, shapes=sizes)] and raw.endswith(b"\n")
            and rows == printed and len(rows) == 384, "start, count or stdout mismatch")
    json.dumps(rows, allow_nan=False)
    return check_rows(job, rows)


def receipt(root, seed):
    key = f"sm512-{seed}"
    folder = root / "jobs" / key
    logs, = (root / "lease").glob("*/jobs/" + key)
    meta, = logs.glob("job_meta-*.json")
    jid, meta_sha, log_sha, receipt_sha = PINS[seed]
    paths = [folder / f for f in (*FILES, "done.sha256")]
    paths.extend([meta, logs / "run.log", logs / "receipt.txt"])
    require(all(p.resolve() == p and p.is_file() and p.stat().st_size for p in paths), key)
    require(meta.name == f"job_meta-{jid}.json" and digest(meta) == meta_sha
            and digest(logs / "run.log") == log_sha and digest(logs / "receipt.txt") == receipt_sha,
            "scheduler originals")
    result = json.loads(meta.read_bytes())
    require(result["job_id"] == jid and result["exit_code"] == 0
            and result["start_ts"] < result["end_ts"], "terminal receipt")
    files = {f: digest(folder / f) for f in FILES}
    require((folder / "git_commit.txt").read_text() == REV + "\n"
            and manifest(files) == (folder / "done.sha256").read_bytes()
            == (logs / "receipt.txt").read_bytes(), "endpoint digest")
    return folder, logs, dict(job_id=jid, exit_code=0, meta=meta_sha, log=log_sha,
                              receipt=receipt_sha, files=files)


def restore(folder, seed, cfg):
    import torch
    from rl.tasks.supermimic.models import MultiEncoderAE

    state = torch.load(folder / "latest.pt", map_location="cpu", mmap=True, weights_only=False)
    job = sm.budget(seed)
    require(state["id"] == ("s7-sm512", seed, REV, job["train"])
            and state["step"] == job["steps"], "checkpoint identity")
    weights, critic, world, context = state["models"]
    sizes = sm.shapes(weights, critic)
    sizes["world_hidden"] = [world[f"mlp.{i}.weight"].shape[0] for i in (0, 3, 6)]
    for model in (weights, critic, world, context):
        require(all(torch.isfinite(t).all() for t in model.values() if torch.is_tensor(t)),
                "non-finite model")
    steps, counts = [], []
    for i, opt in enumerate(state["opts"]):
        values = list(opt["state"].values())
        counts.append(len(values))
        if i % 2 == 0:
            step, = {float(v["step"]) for v in values}
            steps.append(step)
        else:
            require(all(torch.isfinite(v["momentum_buffer"]).all()
                        and torch.count_nonzero(v["momentum_buffer"]) for v in values), "momentum")
    net = MultiEncoderAE(63, 19, [SimpleNamespace(name="motion", goal_dim=442)],
                         {"motion": 1.}, cfg.latent_dim, cfg.actor_hidden_dims,
                         cfg.latent_bc_weight, cfg.actor_history_len,
                         history_encoder_dim=cfg.history_encoder_dim, sim_ctx_dim=51,
                         priv_aux_weight=cfg.priv_aux_weight)
    net.load_state_dict(weights, strict=True)
    return net.eval(), dict(job=job, step=state["step"], shapes=sizes,
                            optimizer_sizes=counts, adam_steps=steps)


def native(net, x):
    """Undo the five term-major history blocks and call the native actor directly."""
    import torch
    from rl.tasks.supermimic.tasks.task_spec import build_actor_obs_td

    require(x.ndim == 2 and x.shape[1] == 946 and torch.isfinite(x).all(), "observation")
    blocks = x[:, :504].split([24, 24, 152, 152, 152], dim=1)
    history = torch.cat([v.reshape(len(x), 8, -1) for v in blocks], dim=2)
    td = build_actor_obs_td({"motion": x[:, 504:]}, history)
    with torch.no_grad():
        return net(td).clamp(-3, 3).numpy().astype(float)


def compare(net, bundle, b, engine):
    import numpy as np
    import torch
    robot = b.robot
    a, c = robot.JOINTS, robot.TREE_JOINTS
    sim = b.XYPlayer(bundle, robot.XML, robot.BAM_JSON, delay_ms=24, loop_mode="hold")
    sim.reset(frame=0)
    limits = robot.policy_hard_limits()
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        mx = b.MotrixStepper(sim, b.compile_scene(Path(tmp))) if engine == "mx" else None
        b.setup(sim, "nominal", mx)
        for i in range(64):
            sim.delay_queue.lag = 6
            x = sim._build_obs()
            y = native(net, torch.from_numpy(x)[None])[0]
            z = bundle.act(x, i)
            require(sim.step()["frame"] == i, "clock")
            np.testing.assert_allclose(sim.last_action, z, rtol=0, atol=1e-6)
            by_name = {j: np.clip(robot.HOME[j] + robot.ACTION_SCALE[j] * v, *limits[j])
                       for j, v in zip(a, y, strict=True)}
            target = np.array([by_name[j] for j in c])
            errors.append([abs(y - z), abs(target - list(sim.delay_queue)[-1])])
    action, target = np.max(errors, axis=0)
    return dict(steps=len(errors), action_A=action.tolist(), target_C=target.tolist())


def collect():
    root = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/sci-bench/s7"
    for name in ("s7_sm512.py", "s7_sm512.sh", "s7_sm512.json"):
        require(digest(HERE / name) == digest(root / "external" / REV / "science" / name), name)
    train, rows, recipe = sm.setup(root)
    import numpy as np
    import torch
    import benchmark as b

    b.init_worker()
    torch.set_num_threads(1)
    ref = rows[0]
    require(ref["split"] == "train" and digest(train.TRAIN / ref["file"]) == ref["npz"], "train only")
    a, c = list(b.robot.JOINTS), list(b.robot.TREE_JOINTS)
    x = torch.randn(128, 946, generator=torch.Generator().manual_seed(42))
    report = dict(revision=REV, reference=ref["name"], npz=ref["npz"], motion=MOTION,
                  order_A=a, order_C=c, jobs={})
    for seed in sm.spec()["seeds"]:
        folder, logs, row = receipt(root, seed)
        net, info = restore(folder, seed, recipe.algo)
        shapes = {k: v for k, v in info["shapes"].items() if k != "world_hidden"}
        last = account((logs / "run.log").read_text().splitlines(),
                       (folder / "train.jsonl").read_bytes(), info["job"], shapes)
        bundle = b.SuperMimicOnnxBundle(folder / "policy.onnx", train.TRAIN / ref["file"])
        b.contract(bundle, "PGA")
        require(bundle.meta["motion_sha256"] == MOTION and bundle.meta["run_name"] == folder.name
                and list(bundle.action_joint_names) == a and list(bundle.tree_joint_names) == c
                and bundle.num_frames == ref["steps"] + 1, "ONNX identity or order")
        y = native(net, x)
        z = np.stack([bundle.act(v, i) for i, v in enumerate(x.numpy())])
        require(y.shape == z.shape == (128, 19), "action shape")
        row.update(info, rows=384, transitions=last["transitions"], inputs=len(x),
                   input_max_abs=float(np.abs(y-z).max()),
                   engines={e: compare(net, bundle, b, e) for e in ("mj", "mx")})
        report["jobs"][str(seed)] = row
    return report

def bounded(value, limit):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= limit


def validate(report):
    spec = sm.spec()
    lock = HERE / "s7locks/train.json"
    require(digest(lock) == spec["train"], "train lock")
    ref = json.loads(lock.read_bytes())[0]
    require(report["revision"] == REV and report["motion"] == MOTION
            and report["reference"] == ref["name"] and report["npz"] == ref["npz"]
            and ref["split"] == "train", "training reference or revision")
    axes = json.loads((HERE / "s7_beyond.json").read_bytes())
    require(report["order_A"] == axes["policy_joints"] and report["order_C"] == axes["tree_joints"],
            "joint order")
    expected = {k: spec[k] for k in ("motion", "decoder", "critic", "history", "privileged_head", "world_hidden")}
    require(set(report["jobs"]) == {str(seed) for seed in spec["seeds"]}, "seed coverage")
    for seed, pins in PINS.items():
        row = report["jobs"][str(seed)]
        require(tuple(row[k] for k in ("job_id", "meta", "log", "receipt")) == pins
                and row["exit_code"] == 0 and row["job"] == sm.budget(seed)
                and hashlib.sha256(manifest(row["files"])).hexdigest() == pins[-1], "receipt")
        require((row["step"], row["rows"], row["transitions"]) == (49152, 384, 100663296)
                and row["shapes"] == expected and row["optimizer_sizes"] == [24, 2, 9, 1, 12, 2]
                and row["adam_steps"] == [9828, 196560, 98280], "weights or updates")
        require(row["inputs"] == 128 and bounded(row["input_max_abs"], 1e-4)
                and set(row["engines"]) == {"mj", "mx"}, "actor or engine coverage")
        for result in row["engines"].values():
            require(result["steps"] == 64, "control steps")
            for name in ("action_A", "target_C"):
                v = result[name]
                require(len(v) == 19 and all(bounded(x, 1e-4) for x in v), name)


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        report = collect()
        validate(report)
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    elif not sys.argv[1:]:
        validate(json.loads(ARCHIVE.read_bytes()))
        print("SM-512 final receipts and train-side MJ/MX parity OK")
    else:
        raise SystemExit("expected --collect or no flags")
