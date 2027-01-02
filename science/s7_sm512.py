"""SM-512 width correction. Only the training split is accessible to this entry."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

LOCK = "690370b23789b2f2a6d49d1b57cdb1fa288252072de6ddea71486887e3e2d55e"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec():
    path = Path(__file__).with_suffix(".json")
    if digest(path) != LOCK:
        raise ValueError("SM-512 lock changed")
    return json.loads(path.read_bytes())


def budget(seed, probe=False):
    s = spec()
    if seed not in ([s["probe_seed"]] if probe else s["seeds"]):
        raise ValueError("wrong seed or mode")
    steps = s["probe_steps" if probe else "steps"]
    return dict(arm="sm512", seed=seed, probe=probe, parent=None, start=0, envs=s["envs"],
                steps=steps, transitions=s["envs"]*steps, train=s["train"], lock=LOCK)


def narrow(base):
    a = base.algo
    if (a.actor_hidden_dims != (768,768) or a.critic_hidden_dims != (768,768)
            or list(a.wm_hidden_dims) != spec()["world_hidden"]):
        raise ValueError("unexpected PGA recipe")
    return replace(base, algo=replace(a, actor_hidden_dims=(512,512), critic_hidden_dims=(512,512)))


def shapes(actor, critic):
    s = spec()
    result = {}
    for key, group, prefix in (("motion", actor, "encoders.motion."),
                               ("decoder", actor, "decoder."), ("critic", critic, ""),
                               ("history", actor, "history_encoder."),
                               ("privileged_head", actor, "priv_head.")):
        dims = s[key]
        names = [""] if key=="privileged_head" else [f"{i*3}." for i in range(len(dims)-1)]
        for n, x, y in zip(names, dims[:-1], dims[1:], strict=True):
            w = group[prefix+n+"weight"]
            if list(w.shape) != [y,x] or list(group[prefix+n+"bias"].shape) != [y]:
                raise ValueError("shape "+key)
        result[key] = dims
    return result


def setup(d):
    s = spec()
    release = d/"releases"/s["base"]
    manifest = release/"SHA256SUMS"
    if not __debug__ or digest(manifest) != s["manifest"]:
        raise ValueError("base manifest")
    for row in manifest.read_text().splitlines():
        h, name = row.split("  ",1)
        if digest(release/name) != h:
            raise ValueError(name)
    sys.path[:0] = [str(release), str(release/"science")]
    import train
    import s7_runtime
    import s7_train
    if (Path(train.__file__).resolve() != release/"science/train.py"
            or s7_train.PLAN != s["plan"] or s7_runtime.D != d):
        raise ValueError("release")
    for seed in s["seeds"]:
        job = s7_train.budget("sm",seed)
        if (job["envs"],job["steps"],job["transitions"]) != (s["envs"],s["steps"],100663296):
            raise ValueError("budget drift")
    rows = s7_runtime.references()
    if len(rows) != s["train_count"] or digest(train.LOCK) != s["train"]:
        raise ValueError("train population")
    return train, rows, narrow(train.recipe("sm"))


def cpu(train, rows, rec, folder):
    import numpy as np
    import onnxruntime as ort
    import torch
    import s7_ppo
    from rl.tasks.supermimic.representations import GenCoordRepresentation
    from rl.tasks.supermimic.motion import MotionLibrary
    from rl.tasks.supermimic.runners.supermimic_runner import build_actor
    from rl.tasks.supermimic.runners.exporter import _SingleEncoderOnnx

    torch.set_num_threads(1)
    torch.manual_seed(spec()["probe_seed"])
    robot = train.robot
    rep = GenCoordRepresentation(19, torch.tensor([robot.HOME[j] for j in robot.TREE_JOINTS]),
                                 obs_joint_indices=robot.POLICY_IN_TREE_IDX)
    wm = SimpleNamespace(representation=rep, num_goals=470, num_actions=19,
                         sim_context=SimpleNamespace(output_dim=51))
    cfg = train.SuperMimicRunnerCfg.from_recipe(rec, max_iterations=49152, run_dir=str(folder))
    actor = build_actor(cfg, wm, "cpu").eval()
    critic = train.build_mlp(rep.rep_state_dim+wm.num_goals+wm.sim_context.output_dim,
                             cfg.critic_hidden_dims, output_dim=1)
    sizes = shapes(actor.state_dict(), critic.state_dict())
    net = _SingleEncoderOnnx(actor,"motion",s7_ppo.WIDTHS).eval()
    motion = MotionLibrary(train.TRAIN/rows[0]["file"], cyclic=True)
    path = folder/"policy.onnx"
    # Only reuse the shared MOZI serialization contract. No PPO policy is built.
    s7_ppo.export(SimpleNamespace(as_onnx=lambda verbose:net), path, "sm512-init", motion)
    from rl.tasks.supermimic.tasks.task_spec import build_actor_obs_td
    td = build_actor_obs_td({"motion":torch.randn(128,442)}, torch.randn(128,8,63))
    x = s7_ppo.observations(td)["mozi"]
    native = torch.nn.Sequential(net,torch.nn.Hardtanh(-3.,3.)).eval()
    with torch.no_grad():
        y = actor(td).clamp(-3,3).numpy()
        np.testing.assert_allclose(y, native(x).numpy(), atol=1e-5, rtol=0)
        torch.jit.trace(native,x[:1]).save(str(folder/"reference.pt"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    ses = ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    z = np.concatenate([ses.run(["actions"],{"obs":v[None]})[0] for v in x.numpy()])
    err = float(np.abs(y-z).max())
    if z.shape != (128,19) or not err <= 1e-4:
        raise ValueError("native/ONNX")
    report = dict(mode="cpu_init", shapes=sizes, motion=motion.sha256,
                  inputs=len(x), native_onnx=err, onnx=digest(path),
                  reference=digest(folder/"reference.pt"),
                  dry_runs=[budget(seed) for seed in spec()["seeds"]])
    (folder/"probe.json").write_text(json.dumps(report))
    return report


def parity(train, rows, folder):
    import s7_parity
    ref = train.TRAIN/rows[0]["file"]
    s7_parity.b.init_worker()
    return {e:s7_parity.check(folder,ref,e) for e in ("mj","mx")}


def gpu(train, rows, rec, job, revision):
    import numpy as np
    import torch
    import s7_probe
    from unittest.mock import patch

    folder = Path.cwd()
    d = train.ROOT/"s7"
    key = "sm512-probe-"+revision if job["probe"] else f"sm512-{job['seed']}"
    if (not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count()!=1
            or folder != d/"jobs"/key or sorted(p.name for p in folder.iterdir()) != ["git_commit.txt"]
            or Path("git_commit.txt").read_text().strip()!=revision
            or Path(__file__).resolve()!=d/"external"/revision/"science/s7_sm512.py"):
        raise ValueError("fresh SM-512 release and single device required")
    seed = job["seed"]
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train.N, train.STEPS = job["envs"], job["steps"]
    train.INTERVAL = train.STEPS if job["probe"] else 1024
    state = train.journal("s7-sm512",seed,revision)
    if state["step"] != 0:
        raise ValueError("no resume")
    # Feed the narrowed recipe to both environment and runner in this process only.
    with patch.object(train,"recipe",return_value=rec) as factory:
        r = train.environment(seed,folder,"sm")
        factory.assert_called_once_with("sm")
    try:
        if (r._sampler is None or not r.env.unwrapped.cfg.auto_reset
                or r.motion.time_step_total!=2528373 or r.motion.num_clips!=len(rows)
                or {p.name for p in r.motion.files}!={Path(t["file"]).name for t in rows}):
            raise ValueError("training population")
        actor = r.policy_learner.actor
        sizes = shapes(actor.state_dict(),r.policy_learner.critic.state_dict())
        before = actor.decoder[0].weight.detach().clone()
        print("SM512 BEGIN",json.dumps(dict(job=job,shapes=sizes)))
        train.fit(r,"sm",state)
        end = torch.load("latest.pt", map_location="cpu", mmap=True, weights_only=False)
        log = [json.loads(row) for row in Path("train.jsonl").read_text().splitlines()]
        if (end["id"]!=state["id"] or end["step"]!=job["steps"]
                or shapes(*end["models"][:2])!=sizes
                or torch.equal(before,actor.decoder[0].weight)
                or [(v["step"],v["transitions"]) for v in log] !=
                   [(i,i*train.N) for i in range(128,train.STEPS+1,128)]):
            raise ValueError("checkpoint, update or accounting")
        files = ["git_commit.txt","latest.pt","policy.onnx","train.jsonl"]
        if job["probe"]:
            s7_probe.reference(r,actor,"sm")
            evidence = dict(job=job,shapes=sizes,git_commit=revision,motion=r.motion.sha256,
                            reference=digest(Path("reference.pt")),onnx=digest(Path("policy.onnx")),
                            signature=s7_probe.signature(r))
            Path("probe.json").write_text(json.dumps(evidence,sort_keys=True,allow_nan=False))
            files.extend(["probe.json","reference.pt"])
        with open("done.sha256","x") as out:
            for f in files:
                print(train.digest(Path(f)),f,sep="  ",file=out)
    finally:
        r.logger.close()
        r.env.unwrapped.close()


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--cpu",action="store_true")
    mode.add_argument("--probe",metavar="REV")
    mode.add_argument("--run",metavar="REV")
    mode.add_argument("--parity",metavar="REV")
    p.add_argument("--seed",type=int)
    args = p.parse_args()
    if (args.run is not None) != (args.seed is not None):
        p.error("only a formal run takes a seed")
    rev = args.probe or args.run or args.parity
    if rev is not None and (len(rev)!=40 or set(rev)-set("abcdef0123456789")):
        raise ValueError("revision")
    if args.dry_run:
        print(json.dumps([budget(i) for i in spec()["seeds"]]))
        return
    d = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    train, rows, rec = setup(d)
    if args.probe or args.run:
        job = budget(spec()["probe_seed"],True) if args.probe else budget(args.seed)
        gpu(train, rows, rec, job, rev)
        return
    if args.parity:
        folder = d/"jobs"/("sm512-probe-"+rev)
        report = json.loads((folder/"probe.json").read_bytes())
        if (report["job"] != budget(spec()["probe_seed"],True) or report["git_commit"]!=rev
                or (folder/"git_commit.txt").read_text().strip()!=rev
                or digest(Path(__file__))!=digest(d/"external"/rev/"science/s7_sm512.py")):
            raise ValueError("wrong probe")
        print("SM512 GPU PARITY",json.dumps(parity(train,rows,folder),allow_nan=False))
        return
    with tempfile.TemporaryDirectory(dir=d/"tmp") as tmp:
        folder = Path(tmp)
        report = cpu(train,rows,rec,folder)
        report.update(parity=parity(train,rows,folder), ref=rows[0]["npz"],
                      train_count=len(rows), entry=digest(Path(__file__)))
        print("SM512 PASS",json.dumps(report,sort_keys=True,allow_nan=False))


if __name__ == "__main__":
    main()
