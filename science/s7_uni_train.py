"""S7-B1 continuous Uni run. CPU mode executes the pinned train/save loop on counters."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
SEEDS = (42, 123, 456)
PACK = "e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d"
BUDGET = {2000: 20520960, 4000: 41000960}
SOURCE = "models.policy"
FILES = ("git_commit.txt", "start.json", "train.jsonl", "ckpt_002000.pt",
         "ckpt_004000.pt", "last.pt", "endpoint.json")
INPUTS = ("s7_uni_train.py", "s7_uni_train.sh", "s7_uni.py", "s7_uni.json",
          "s7locks/plan.json", "s7locks/train.json")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(path, obj):
    with path.open("x") as out:
        print(json.dumps(obj, sort_keys=True, allow_nan=False), file=out)


def fresh(root, seed):
    require(seed in SEEDS, "formal seed")
    job = root/"jobs"/f"uni-{seed}"
    require(not list((root/"lease").glob(f"*/jobs/uni-{seed}/job_meta-*.json")), "previous job")
    require(not job.exists() and not job.is_symlink(), "occupied slot, never resume")
    return job


def check_code(rev, root):
    require(__debug__ and re.fullmatch("[a-f0-9]{40}", rev), "revision")
    require(HERE == (root/"external"/rev/"science").resolve(), "archive")
    repo = Path(os.environ["LAB_REPO_ROOT"])/"Xbotics-SuperMimic-MOZI-Release"
    for name in INPUTS:
        raw = subprocess.check_output(["git", "-C", repo, "show", rev+":science/"+name])
        require((HERE/name).read_bytes() == raw, name)


A100 = "NVIDIA A100 80GB PCIe"
MODEL = re.compile(r"[A-Za-z0-9 ._()+/-]{1,96}")


def idle_a100(name, used_mib, utilization, processes):
    return name == A100 and 0 <= used_mib < 320 and utilization == 0 and processes == 0


def exclusive():
    card = os.environ["CUDA_VISIBLE_DEVICES"]
    require(re.fullmatch("[0-9]+", card), "one physical GPU")
    for i in range(2):
        if i:
            time.sleep(2)
        def query(arg):
            return subprocess.check_output(["nvidia-smi", "-i", card, arg,
                                            "--format=csv,noheader,nounits"], text=True).strip()
        name, used, busy = query("--query-gpu=name,memory.used,utilization.gpu").split(", ")
        # Count even on a memory/model mismatch. Never print or persist a PID.
        processes = len(query("--query-compute-apps=pid").splitlines())
        fields = dict(name=name, used_mib=int(used), utilization=int(busy), processes=processes)
        if not idle_a100(**fields):
            if not MODEL.fullmatch(name):
                fields["name"] = "unknown"
            print("UNI IDLE_REJECT", json.dumps(dict(fields, sample=i+1), sort_keys=True), flush=True)
            raise ValueError("not an idle exclusive A100")
        print("UNI IDLE", name, used, busy, flush=True)


def prepare(folder, seed, rev, dry):
    import numpy as np
    import torch
    import s7_uni as uni
    from unilab.training.seed import apply_configured_training_seed

    require({p.name for p in folder.iterdir()} == (set() if dry else {"git_commit.txt"}),
            "nonempty workdir")
    rows = uni.verify()
    pack = uni.D/"external/train.pt"
    require(len(rows) == 579 and all(r["split"] == "train" for r in rows)
            and sha(pack) == PACK, "training lock or compact data")
    cfg, app, spec, options, scale = uni.configuration(folder, seed)
    a, m = cfg.algo, cfg.env.commands.motion
    run = app.build_run_config(cfg)
    require(not a.resume and a.checkpoint == -1 and not options.checkpoint_replay
            and list(m.motion_files) == [str(pack)] and cfg.training.sim_backend == "mjwarp",
            "parent, backend or motion override")
    require((a.policy_type, a.joint_dim, a.joint_heads, a.joint_ff_dim, a.lr,
             a.num_envs, run.iterations, run.checkpoint_every, options.utd, options.pi_ema,
             max(options.warmup_steps, m.history_length, options.wm_window)) ==
            ("joint", 192, 4, 384, .00105, 4096, 4000, 2000, .4, .995, 10), "native recipe")
    np.random.seed(seed)
    rng = apply_configured_training_seed(cfg, torch_runtime=True, cuda=not dry)
    seeds = dict(env=cfg.env.seed, algo=a.seed, effective=rng.effective_seed,
                 torch=torch.initial_seed(), numpy=int(np.random.get_state()[1][0]))
    require(random.getstate() == random.Random(seed).getstate(), "Python seed")
    seeds["python"] = seed
    require(set(seeds.values()) == {seed}, "seed mismatch")
    if not dry:
        require(torch.cuda.device_count() == 1 and torch.cuda.initial_seed() == seed, "CUDA seed")
    learner, _ = uni.build(folder, True, cfg, app, spec, options, scale,
                           counter=counter_class() if dry else None)
    seeds["learner"] = learner.seed if dry else torch.initial_seed()
    require(seeds["learner"] == seed and learner.env.num_envs == 4096 and
            (learner.iteration, learner.sim_steps, learner._ema_updates, learner.buffer.size)
            == (0, 0, 0, 0), "not fresh")
    if not dry:
        require(tuple(learner.mdp.motion._ref.shape) == (2528373, 51)
                and learner.pi_avg is not None, "training motion or EMA")
    start = dict(seed=seed, seeds=seeds, git_commit=rev, dry_run=dry, key=f"uni-{seed}",
                 plan=uni.P["plan_sha256"], train=sha(HERE/"s7locks/train.json"),
                 clips=len(rows), compact=PACK, recipe=sha(HERE/"s7_uni.json"),
                 upstream=uni.P["git_blobs"]["src/unisupermimic/training/learner.py"],
                 joint_attention=sha(uni.G/"conf/supermimic/joint_attention.yaml"),
                 envs=a.num_envs, iterations=run.iterations, checkpoint_every=run.checkpoint_every,
                 utd=options.utd, ema=options.pi_ema, parent=None, start_step=0, replay=0)
    validate_start(start, seed, rev, dry)
    return learner, run, start


def counter_class():
    """Use upstream train(), stage/finish and save(). No sim, nets or gradient updates."""
    import torch
    from types import SimpleNamespace
    from unisupermimic import SuperMimicLearner

    class Counter(SuperMimicLearner):
        def __init__(self, env, config, folder, *, seed, **kwargs):
            require(env.seed == seed, "environment override seed")
            self.seed, self.env, self.config, self.checkpoint_dir = seed, env, config, folder
            self.device = torch.device("cpu")
            self.mdp = SimpleNamespace(history_length=10)
            self.buffer = SimpleNamespace(size=0)
            self._dev_stats = None
            self._extra_updates = ()
            self._exam_rows = self._exam_fail_ema = self.wall_time = 0
            self.sim_steps = self.iteration = self._ema_updates = 0

        def collect(self, steps):
            self.sim_steps += self.env.num_envs * steps
            self.buffer.size = min(self.buffer.size + steps, self.config.buffer_steps)

        def _advance_exam_schedule(self, iteration):
            pass

        def _set_learning_rates(self, lr):
            pass

        def wm_update(self):
            return (torch.tensor(0.),) * 2

        def policy_update(self):
            self._ema_updates += 1
            return (torch.tensor(0.),) * 5

        def state_dict(self, *, optimizers=True):
            result = dict(iteration=self.iteration, sim_steps=self.sim_steps, ema_updates=self._ema_updates,
                          models=dict(policy={"fake": torch.tensor(self._ema_updates)},
                                      policy_live={"fake": torch.tensor(-1)}), config={"pi_ema": .995})
            if optimizers:
                result["optimizers"] = dict(world_model={}, policy={}, critic={})
            return result
    return Counter


def check_step(i, steps, total):
    require(1 <= i <= 4000 and steps == (2 if i % 2 else 3)
            and total == (10 + 5*i//2)*4096, "unexpected collection")


def checkpoint(state, i, full):
    require(i in BUDGET and state["iteration"] == state["ema_updates"] == i
            and state["sim_steps"] == BUDGET[i] and state["config"]["pi_ema"] == .995
            and "replay" not in state and ("optimizers" in state) == full, "checkpoint counters")
    if full:
        require(set(state["optimizers"]) == {"world_model", "policy", "critic"}, "optimizers")
    models = state["models"]
    require(models["policy"] and models["policy"].keys() == models["policy_live"].keys(), "EMA keys")


def saved(folder, i):
    import torch
    name = f"ckpt_{i:06d}.pt"
    full, short = [torch.load(folder/f, map_location="cpu", weights_only=True)
                   for f in ("last.pt", name)]
    checkpoint(full, i, True)
    checkpoint(short, i, False)
    for key in ("policy", "policy_live"):
        left, right = full["models"][key], short["models"][key]
        require(left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left),
                "numbered differs from full")
    ema = short["models"]["policy"]
    require(any(not torch.equal(v, short["models"]["policy_live"][k]) for k, v in ema.items()),
            "live-only weights")
    return dict(iteration=i, ema_updates=i, transitions=BUDGET[i], file=name, sha256=sha(folder/name))


def execute(folder, learner, run, start):
    from unisupermimic.training.sink import SilentSink
    record(folder/"start.json", start)
    saves = []
    with (folder/"train.jsonl").open("x", buffering=1) as out:
        class Audit(SilentSink):
            count = 0

            def on_warmup_done(self):
                require(learner.sim_steps == 40960 and learner.buffer.size == 10, "warmup")

            def on_iteration(self, report):
                self.count += 1
                require(report.iteration == self.count and report.policy_updated, "iteration order")
                check_step(self.count, report.collect_steps, report.sim_steps)
                print(json.dumps([self.count, report.collect_steps, report.sim_steps, report.wall_time],
                                 allow_nan=False), file=out)

            def on_checkpoint(self, path):
                require(path == folder/f"ckpt_{self.count:06d}.pt", "checkpoint path")
                saves.append(saved(folder, self.count))

        result = learner.train(resume=None, run=run, sink=Audit())
    require(result["completed"] and result["iteration"] == 4000 and result["sim_steps"] == BUDGET[4000]
            and [s["iteration"] for s in saves] == list(BUDGET), "incomplete")
    record(folder/"endpoint.json", dict(saves=saves, source=SOURCE, file="ckpt_004000.pt"))
    with (folder/"done.sha256").open("x") as f:
        f.write(manifest(folder))


def manifest(folder):
    return "".join(f"{sha(folder/name)}  {name}\n" for name in FILES)


def seal(folder, reason):
    # No truncation or replacement, even if last.pt was saved before the failure.
    record(folder/"stopped.json", dict(reason=reason, resume=False,
                                       files={p.name: sha(p) for p in sorted(folder.iterdir())
                                              if p.is_file() and not p.is_symlink()}))


def terminal(meta, job, success):
    rc = meta["exit_code"]
    require(re.fullmatch("j[0-9a-f]{16}", job) and meta["job_id"] == job and type(rc) is int
            and (rc == 0) == success and meta["end_ts"] > meta["start_ts"], "job receipt")


def verify_files(folder, start):
    require(not (folder/"stopped.json").exists() and (folder/"done.sha256").read_text() == manifest(folder)
            and (folder/"git_commit.txt").read_text() == start["git_commit"]+"\n"
            and json.loads((folder/"start.json").read_bytes()) == start, "manifest or start")
    lines = (folder/"train.jsonl").read_text().splitlines()
    require(len(lines) == 4000, "iteration count")
    for i, line in enumerate(lines, 1):
        n, steps, total, _ = json.loads(line)
        require(i == n, "gap or duplicate")
        check_step(i, steps, total)
    endpoint = json.loads((folder/"endpoint.json").read_bytes())
    require(endpoint == dict(source=SOURCE, file="ckpt_004000.pt", saves=[
        dict(iteration=i, ema_updates=i, transitions=v, file=f"ckpt_{i:06d}.pt",
             sha256=sha(folder/f"ckpt_{i:06d}.pt")) for i, v in BUDGET.items()]), "EMA endpoint")
    return endpoint


def validate_start(start, seed, rev, dry):
    require(start == dict(seed=seed, seeds=dict.fromkeys(
        ("env", "algo", "effective", "torch", "numpy", "python", "learner"), seed),
        git_commit=rev, dry_run=dry, key=f"uni-{seed}",
        plan=sha(HERE/"s7locks/plan.json"), train=sha(HERE/"s7locks/train.json"),
        clips=579, compact=PACK, recipe=sha(HERE/"s7_uni.json"),
        upstream="6c5d4e1c76477b840e977731d8a4a99a4f6afec5",
        joint_attention="f5e4e0475764c7828c63275fda2103ca7ba025330e0cb5f335f9c2289260e6c6",
        envs=4096, iterations=4000, checkpoint_every=2000, utd=.4, ema=.995,
        parent=None, start_step=0, replay=0), "wrong start or lock")


def verify_job(root, folder, seed, rev, job, failed):
    meta, = (root/"lease").glob(f"*/jobs/uni-{seed}/job_meta-{job}.json")
    log = meta.parent/"run.log"
    terminal(json.loads(meta.read_bytes()), job, not failed)
    require((folder/"git_commit.txt").read_text().strip() == rev, "wrong revision")
    if failed:
        if not (folder/"stopped.json").exists():
            seal(folder, "external interruption")
        record(folder/"failure.json", dict(job=job, receipt=sha(meta), log=sha(log),
                                           stopped=sha(folder/"stopped.json")))
        return
    start = json.loads((folder/"start.json").read_bytes())
    validate_start(start, seed, rev, False)
    endpoint = verify_files(folder, start)
    require(saved(folder, 4000) == endpoint["saves"][-1], "final")
    import torch
    checkpoint(torch.load(folder/"ckpt_002000.pt", map_location="cpu", weights_only=True), 2000, False)
    verify_log(log, seed, rev, sha(folder/"done.sha256"))
    return dict(job=job, rc=0, receipt=sha(meta), log=sha(log), manifest=sha(folder/"done.sha256"),
                start=start, endpoint=endpoint)


def verify_log(log, seed, rev, digest):
    lines = log.read_text().splitlines()
    samples = [s for s in lines if s.startswith("UNI IDLE ")]
    require([s for s in lines if s.startswith("UNI DONE ")] == [f"UNI DONE {seed} {rev} {digest}"]
            and len(samples) == 2 and all(
                re.fullmatch(r"UNI IDLE NVIDIA A100 80GB PCIe [0-9]+ 0", s)
                and int(s.split()[-2]) < 320 for s in samples)
            and "Traceback (most recent call last):" not in lines, "scheduler log")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("rev")
    parser.add_argument("seed", type=int, choices=SEEDS)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--verify", metavar="JOB")
    modes.add_argument("--seal", metavar="FAILED_JOB")
    args = parser.parse_args()
    root = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
    rev, seed = args.rev, args.seed
    check_code(rev, root)
    if args.verify or args.seal:
        require(re.fullmatch("j[0-9a-f]{16}", args.verify or args.seal), "ID")
        print(json.dumps(verify_job(root, root/"jobs"/f"uni-{seed}", seed, rev,
                                    args.verify or args.seal, bool(args.seal)), sort_keys=True))
        return
    target = fresh(root, seed)
    if args.dry_run:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
        with tempfile.TemporaryDirectory(dir=root/"tmp", prefix=f"uni-{seed}-") as tmp:
            folder = Path(tmp)
            learner, run, start = prepare(folder, seed, rev, True)
            (folder/"git_commit.txt").write_text(rev+"\n")
            execute(folder, learner, run, start)
            endpoint = verify_files(folder, start)
            print(json.dumps(dict(start=start, warmup=10, pattern=[2,3], pairs=2000,
                                  counter_saves=endpoint["saves"], source=endpoint["source"],
                                  real_interactions=0, resume=False), sort_keys=True))
        return
    exclusive()
    signal.signal(signal.SIGTERM, stop)
    continuous(target, seed, rev)


def stop(*_):
    raise InterruptedError("SIGTERM")


def continuous(target, seed, rev):
    target.mkdir()
    try:
        (target/"git_commit.txt").write_text(rev+"\n")
        previous = Path.cwd()
        try:
            os.chdir(target)
            execute(target, *prepare(target, seed, rev, False))
        finally:
            os.chdir(previous)
        print(f"UNI DONE {seed} {rev} {sha(target/'done.sha256')}", flush=True)
    except BaseException as exc:
        seal(target, type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
