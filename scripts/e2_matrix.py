"""Launch the preregistered E2 matrix in the NFS-only mount namespace."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/e2"
UP = Path(os.environ["LAB_REPO_ROOT"]) / "xbotics-supermimic-upstream/mozi-stage1"
SPLIT = "e7b75781886419a3201d091877a2c5602c4c1987889783202cae5c46a6106614"
PLAN = json.loads((REPO / "configs/e2.json").read_text())
SETTINGS = """--recipe gencoord-moziv1 --cyclic --iterations 10000 --num-envs 2048
--wm-batch-size 2048 --policy-batch-size 2048 --wm-num-batches 10 --replay-ratio 24
--buffer-size 500 --save-interval 1000 --log-interval 100 --min-free-vram-gb 0""".split()


def read(*args):
    return sp.check_output(args, text=True).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def space():
    remaining = shutil.disk_usage("/").free
    print(time.strftime("%F %T"), "root bytes", remaining)
    if remaining < 768 * 2**20:
        raise RuntimeError("Root space fell below 768 MiB")


def processes(card):
    return read("nvidia-smi", "-i", card, "--query-compute-apps=pid", "--format=csv,noheader").splitlines()


def idle(card):
    name, free, util = read("nvidia-smi", "-i", card, "--query-gpu=name,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits").split(", ")
    return name == "NVIDIA GeForce RTX 4090" and int(free) >= 21000 and int(util) == 0 and not processes(card)


def train(key, card, *, root=OUT, settings=SETTINGS, split=SPLIT, patcher='e1_patch.py'):
    arm, seed = key.split("-")
    run = root / key
    run.mkdir()
    src = run / "source"
    shutil.copytree(UP / "rl", src / "rl")
    for folder in ("tools", "model", "bam"):
        (src / folder).symlink_to(UP / folder)
    for patch in ("cuda-reward-indices", "wp4-snapshots"):
        sp.run(["patch", "-s", "-d", src, "-p1", "-i", REPO / f"scripts/patches/{patch}.patch"], check=True)
    sp.run([sys.executable, REPO / "scripts" / patcher, src, arm], check=True)
    for folder in ("tmp", "runtime", "home"):
        (run / folder).mkdir(mode=0o700)
    device = read("nvidia-smi", "-i", card, "--query-gpu=uuid", "--format=csv,noheader")
    env = dict(os.environ, PYTHONPATH=f"{src}:{REPO}/eval", CUDA_VISIBLE_DEVICES=device,
               OMP_NUM_THREADS="4", HOME=str(run / "home"), XDG_RUNTIME_DIR=str(run / "runtime"),
               TMPDIR=str(run / "tmp"), TMP=str(run / "tmp"), TEMP=str(run / "tmp"), WANDB_DIR=str(run))
    (run / "git_commit.txt").write_text(
        f"project={read('git','rev-parse','HEAD')}\nmozi_rl={read('git','-C',UP,'rev-parse','HEAD')}\n"
        f"arm={arm} seed={seed} init=scratch\ngpu_index={card}\nNVIDIA GeForce RTX 4090\n"
        f"split_sha256={split}\n{' '.join(settings)}\n")
    assert idle(card), card
    with (run / "train.log").open("x") as log:
        return sp.Popen([sys.executable, "-u", "-m", "rl.tasks.supermimic.train", *settings,
                         "--motion", root / "refs", "--seed", seed, "--run-dir", run / "train"],
                        env=env, cwd=src, stdout=log, stderr=sp.STDOUT, start_new_session=True)


def arm_settings(spec):
    args = SETTINGS.copy()
    args[args.index("--iterations") + 1] = str(spec["iterations"])
    return args


def verify(key, root=OUT):
    run = root / key
    folder = run / "train"
    meta = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    iterations = 10000
    if root.name in ("e4", "e5", "e6", "e7"):
        arm = key.split("-")[0]
        plan = json.loads((REPO / f"configs/{root.name}.json").read_text())
        spec = plan["arms"][arm]
        iterations = spec["iterations"]
        assert all(meta["recipe"][k] == v for k, v in spec.items() if k != "iterations")
        assert sha(run / "source/rl/tasks/supermimic/e1_forward.py") == sha(REPO / "scripts/e1_forward.py")
    assert status["status"] == "trained_candidate" and status["iteration"] == iterations
    library = json.loads((root / "split.json").read_text())["train"]
    assert meta["motion_sha256"] == library["sha256"]
    assert meta["motion_clips"] == [c["clip"] for c in library["clips"]]
    arm, seed = key.split("-")
    assert f"arm={arm} seed={seed} init=scratch" in (run / "git_commit.txt").read_text().splitlines()
    expected = dict(seed=int(seed), iterations=iterations, num_envs=2048, policy_batch_size=2048,
                    wm_batch_size=2048, wm_num_batches=10, replay_ratio=24, buffer_size=500,
                    save_interval=1000, cyclic=True, resume=None)
    assert expected.items() <= meta["cli_args"].items()
    for step in range(1000, iterations + 1, 1000):
        ck = folder / f"checkpoints/iter{step}"
        names = ("actor.pt", "critic.pt", "world_model.pt", "policy.onnx")
        assert (ck / "sha256.txt").read_text().splitlines() == [f"{sha(ck/n)}  {n}" for n in names]
    print(key, "verified", iterations // 1000, "snapshots")


def launch(*, root=OUT, split=SPLIT, plan=PLAN, patcher='e1_patch.py'):
    cards = [c for c in read("nvidia-smi", "--query-gpu=index", "--format=csv,noheader").splitlines()
             if idle(c)]
    assert cards, "No idle 4090"
    arms = plan.get("arms", "CA" if len(cards) >= 4 else "C")
    keys = [f"{arm}-{seed}" for arm in arms for seed in plan["seeds"]]
    settings = {a: arm_settings(arms[a]) for a in arms} if isinstance(arms, dict) else None
    with (root / "matrix.json").open("x") as f:
        json.dump(dict(keys=keys, cards=cards, split_sha256=split, settings=settings or SETTINGS,
                       training=read("git", "rev-parse", "HEAD"), priority=plan["priority"]), f, indent=2)
    for i in range(0, len(keys), len(cards)):
        jobs = {}
        try:
            print(read("nvidia-smi"), read("df", "-h", "/", "."))
            space()
            for key, card in zip(keys[i:], cards):
                args = settings[key.split("-")[0]] if settings else SETTINGS
                p = train(key, card, root=root, split=split, settings=args, patcher=patcher)
                print(key, "GPU", card, "pid", p.pid)
                jobs[key] = p, card
            start = time.monotonic()
            while jobs:
                space()
                if time.monotonic() - start > 3600:
                    raise TimeoutError
                for key, (p, card) in list(jobs.items()):
                    if p.poll() is not None:
                        del jobs[key]
                        if p.returncode:
                            raise RuntimeError((key, p.returncode))
                        verify(key, root)
                    else:
                        for pid in processes(card):
                            if pid != str(p.pid):
                                raise RuntimeError(("GPU collision", card, pid))
                if jobs:
                    time.sleep(6)
        finally:
            for p, _ in jobs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            for p, _ in jobs.values():
                p.wait()
            print(read("df", "-h", "/", "."))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for d in ("/", REPO, OUT / "refs", OUT / "split.json", os.environ["LAB_DATA_ROOT"]):
        assert read("findmnt", "-T", d, "-no", "OPTIONS").startswith("ro,")
    assert sha(OUT / "split.json") == SPLIT
    assert PLAN["steps"] == list(range(1000, 10001, 1000)) and PLAN["seeds"] == [42, 123]
    if sys.argv[1] == "train":
        launch()
    elif sys.argv[1] == "evaluate":
        keys = json.loads((OUT / "matrix.json").read_text())["keys"]
        for key in keys:
            verify(key)
        from e2_eval import evaluate
        evaluate(OUT, keys)
    else:
        raise ValueError(sys.argv[1])
