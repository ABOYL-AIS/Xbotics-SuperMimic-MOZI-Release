"""Local Colab entry and CPU return verifier. Never schedules, uploads or resumes."""
import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile

SELF = Path(__file__).resolve()
REV = {"uni": "6cab11f5f195e9a27cb5b3b1541cd4664c6394f4",
       "b2": "d04683013f04e056c3d968ef7cdf4dee79ce40aa"}
KEYS = ("uni-123", "uni-456", "b2-probe-42")
# All three logical tasks already started on direct hosts. Keep offline tools only.
LAB_JOBS = {"uni-123": "j2660495140104aed", "uni-456": "j8c354ca5b4c246d6",
            "b2-probe-42": "j0c6b34c14f4148bd"}  # lab key b2-probe2-42
INPUT = {
    "uni-src": "4664a16a64a0de299fa36367ec0d60b20f481cd8854375d4cc531e011b501c42",
    "uni-data": "f75460f973976ab1ba266203dc512d164232c87e05135bdb8542a4e8e3716142",
    "b2-src": "c20e99519aa28da884effb53e9a95ea6899e983b66e76eb85febb26806d5691c",
    "b2-data": "8c4af97bcb7f804ba24971ed145f92d21d639af3da7e098167f3ece0b6b8f142",
}
BASE = {"torch": "2.9.1+cu128", "torchvision": "0.24.1+cu128", "triton": "3.5.1",
        "numpy": "2.2.6", "scipy": "1.16.3", "tensorboard": "2.22.0", "onnxruntime": "1.32.0"}
PINS = {
    "uni": dict(BASE, **{"unilab": "1.6.4", "unisim-core": "2.9.0", "mjbatch-uni": "0.3.3",
                         "motrixsim-core": "1.0.0", "hydra-core": "1.3.7", "omegaconf": "2.3.1",
                         "mujoco": "4.0.1", "mujoco-warp": "4.0.1", "warp-lang": "1.16.0"}),
    "b2": dict(BASE, **{"mjlab": "1.3.0", "rsl-rl-lib": "5.0.1", "tensordict": "0.10.0",
                        "mujoco": "3.10.0", "mujoco-warp": "3.8.1", "warp-lang": "1.12.0",
                        "onnx": "1.23.2", "onnxscript": "0.7.2"}),
}
UP = Path("repos/xbotics-supermimic-upstream")
DATA = Path("xbotics-supermimic/sci-bench/s7")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, allow_nan=False), file=f)


def read(path):
    return json.loads(path.read_bytes())


def unpack(path, expected, dest, label):
    # Authenticate against a separately supplied digest before opening the ZIP.
    require(sha(path) == expected, path.name)
    manifest = label+".sha256"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and manifest in names, "ZIP inventory")
        files = []
        for name in names:
            if name == manifest:
                continue
            p = dest/name
            require(p.resolve().is_relative_to(dest.resolve()) and not p.is_symlink()
                    and Path(name).as_posix() == name and ".." not in Path(name).parts, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, p.open("xb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            files.append(f"{sha(p)}  {name}\n")
        require(files and "".join(files).encode() == z.read(manifest), "member SHA-256")


def inputs(arm):
    return {k: v for k, v in INPUT.items() if k.startswith(arm+"-")}


def stage(arm, base, work):
    work.mkdir(mode=0o700)
    for label, digest in inputs(arm).items():
        unpack(base/(label+".zip"), digest, work, label)
    (work/DATA/"jobs").mkdir()
    return work/DATA


def sample():
    def query(arg):
        return subprocess.check_output(["nvidia-smi", arg, "--format=csv,noheader,nounits"],
                                       text=True).strip()
    name, total, free, used, util, driver = query(
        "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,driver_version").split(", ")
    return dict(name=name, total=int(total), free=int(free), used=int(used), util=int(util),
                driver=driver, processes=len(query("--query-compute-apps=pid").splitlines()))


def admission(s, allow_l4):
    a100 = re.fullmatch(r"(NVIDIA )?A100[ A-Za-z0-9-]*", s["name"]) and s["total"] >= 39000
    l4 = s["name"] in ("NVIDIA L4", "L4") and allow_l4 is True
    # nodeA100 seed 42 peaked at 22,324 MiB. Leave at least 512 MiB additional headroom.
    require((a100 or l4) and 22836 <= s["free"] <= s["total"] and 0 <= s["used"] < 320
            and s["processes"] == s["util"] == 0, "GPU type, headroom or occupancy")


def idle(allow_l4):
    samples = []
    for i in range(2):
        if i:
            time.sleep(2)
        s = sample()
        admission(s, allow_l4)
        samples.append(s)
        print("COLAB IDLE", json.dumps(s, sort_keys=True), flush=True)
    require(samples[0]["name"] == samples[1]["name"], "GPU changed")
    return samples


def install(arm, base, env, log):
    def run(cmd):
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    # Bootstrap an isolated 3.12 environment without touching notebook packages.
    tool = base/"tools/bin/uv"
    if not tool.exists():
        run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--target",
             base/"tools", "uv==0.13.13"])
    venv = base/("venv-"+arm)
    py = venv/"bin/python"
    uv = [tool, "--no-config"]
    if not py.is_file():
        run(uv+["venv", "--python", "3.12", venv])
    pins = [f"{k}=={v}" for k, v in PINS[arm].items()]
    pip = uv+["pip", "install", "--python", py]
    run(pip+["--index", "https://download.pytorch.org/whl/cu128",
             "torch=="+BASE["torch"], "torchvision=="+BASE["torchvision"]])
    run(pip+pins)
    run(uv+["pip", "check", "--python", py])
    return py


def bind(work):
    up = work/UP
    sys.path[:0] = [str(p) for p in (work/"science", up/"mozi-stage1", up/"uni-s7/src",
                                     up/"uni-s7/tasks/src")]
    os.environ.update(LAB_SHARED_ROOT=str(work), LAB_REPO_ROOT=str(work/"repos"), LAB_OUT_ROOT=str(work))


def versions(arm):
    actual = {k: md.version(k) for k in PINS[arm]}
    require(actual == PINS[arm] and sys.version_info[:2] == (3, 12), "dependency drift")
    return actual


def preflight(arm, work):
    bind(work)
    pins = versions(arm)
    import torch
    import mujoco
    import mujoco_warp
    import warp as wp
    wp.init()
    driver, toolkit = wp.get_cuda_driver_version(), wp.get_cuda_toolkit_version()
    require(torch.version.cuda == "12.8" and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported() and wp.is_cuda_available()
            and driver and toolkit and driver >= (12, 8), "CUDA runtime")
    # Compile and step a real mjwarp model in a separate process before claiming the run.
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><freejoint/>"
                                           "<geom type='sphere' size='.1'/></body></worldbody></mujoco>")
    wp.set_device("cuda:0")
    m = mujoco_warp.put_model(model)
    d = mujoco_warp.put_data(model, mujoco.MjData(model), nworld=1)
    mujoco_warp.step(m, d)
    wp.synchronize_device("cuda:0")
    require(float(d.time.numpy()[0]) > 0, "mjwarp step")
    if arm == "b2":
        import s7_b2_train as b
        b.sources(b.PLAN)
    else:
        import s7_uni as u
        from unisupermimic_g1.scripts import train_supermimic  # import smoke test
        u.verify()
    write(work/"runtime.json", dict(pins=pins, cuda=torch.version.cuda, driver=driver, toolkit=toolkit,
          gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0], warp_step=True,
          packages=sorted(f"{p.name}=={p.version}" for p in md.distributions())))


def worker(key, work, allow_l4):
    require(__debug__ and key in KEYS and key not in LAB_JOBS and os.environ["AIS242_COLAB"] == key, "approval")
    bind(work)
    arm, seed = key.split("-")[0], int(key.split("-")[-1])
    rev = REV[arm]
    folder = work/DATA/"jobs"/key
    samples = idle(allow_l4)
    write(work/"idle.json", samples)
    if arm == "uni":
        import s7_uni_train as u
        signal.signal(signal.SIGTERM, u.stop)
        require(u.fresh(work/DATA, seed) == folder, "slot")
        u.continuous(folder, seed, rev)
    else:
        import s7_b2_train as b
        b.sources(b.PLAN)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, b.interrupt)
        with b.Ledger(folder, "gpu-probe", 42, rev, b.LOCK) as ledger:
            (folder/"git_commit.txt").write_text(rev+"\n")
            b.run(ledger, "cuda:0", dict(card=0, idle=samples))


def cpu_check(key, work):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    arm = key.split("-")[0]
    bind(work)
    versions(arm)
    if arm == "uni":
        import s7_uni_train as u
        seed = int(key.split("-")[-1])
        folder = u.fresh(work/DATA, seed)
        folder.mkdir()
        args = u.prepare(folder, seed, REV[arm], True)
        (folder/"git_commit.txt").write_text(REV[arm]+"\n")
        u.execute(folder, *args)
        u.verify_files(folder, args[-1])
        print("CPU counters", seed, len(u.FILES), u.BUDGET, "real interactions 0")
    else:
        import s7_b2_train as b
        b.sources(b.PLAN)
        from s7_b2_env import references, spec
        spec()
        b.config(4096, 42)
        references("cpu")
        print("CPU B2 sources, MJCF and 579 motions", b.dry_loop(), "real interactions 0")


ROOT_FILES = {"receipt.json", "runtime.json", "run.log", "setup.log", "idle.json"}
UNI_FILES = {"git_commit.txt", "start.json", "train.jsonl", "ckpt_002000.pt", "ckpt_004000.pt",
             "last.pt", "endpoint.json", "done.sha256", "motion.py", "mdp.py", "manager_terms.py", "scene.xml"}
B2_FILES = {"git_commit.txt", "start.json", "updates.jsonl", "complete.json", "metrics.json"}
for step in (0, 5):
    B2_FILES.update(f"step_{step}/{name}" for name in
                    ("receipt.json", f"model_{step}.pt", f"model_{step}.onnx"))


def check_members(key, members, failed=False):
    require(key in KEYS, "unknown key")
    uni = key.startswith("uni-")
    allowed = UNI_FILES if uni else B2_FILES
    for name, path in members.items():
        require(path.is_file() and path.resolve() == path, "nonlocal file")
        if name in ROOT_FILES:
            continue
        require(name.startswith("job/"), "unexpected return file: "+name)
        leaf = name[4:]
        event = not uni and re.fullmatch(r"events\.out\.tfevents\.[\w.-]+", leaf)
        if not uni and leaf in ("step_0/receipt.json", "step_5/receipt.json"):
            require(set(read(path)) == {"iteration", "interactions", "checkpoint", "onnx", "max_abs"},
                    "checkpoint receipt fields")
        require(leaf in allowed or event or (failed and leaf == "stopped.json"),
                "unexpected job file: "+name)


# Check the whole ordered marker stream, including setup, rather than projecting
# out foreign lines. The expected completion is tied to the verified payload.
MARKER = re.compile(r"\b(?:UNI|B2|COLAB|PROBE)\s+(?:IDLE|DONE|PASS|REJECT|SAVED|LOADED|RESUME|PROBE|COMPLETE|FAIL)\w*"
                    r"|\bjob_meta\w*|\b(?:receipt|result)[\w.-]*\.json\b|Traceback \(most recent call last\)", re.I)


def check_log(members, key, samples):
    expected = ["COLAB IDLE "+json.dumps(s, sort_keys=True) for s in samples]
    if key.startswith("uni-"):
        expected.append(f"UNI DONE {key.split('-')[1]} {REV['uni']} {sha(members['job/done.sha256'])}")
    else:
        expected.append("B2 PASS "+json.dumps(read(members["job/metrics.json"]), sort_keys=True))
    require("setup.log" in members and not MARKER.search(members["setup.log"].read_text()), "setup markers")
    lines = members["run.log"].read_text().splitlines()
    require(len(samples) == 2 and [line for line in lines if MARKER.search(line)] == expected,
            "foreign, missing or conflicting run markers")


def bundle(work, key, receipt):
    # Include logs and original endpoint files, never input data, HOME or environment.
    dest = work.parent/(key+"-return.zip")
    folder = work/DATA/"jobs"/key
    write(work/"receipt.json", receipt)
    members = {n: work/n for n in ROOT_FILES if (work/n).is_file()}
    members.update({"job/"+p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()})
    check_members(key, members, failed=receipt["exit_code"] != 0)
    if receipt["exit_code"] == 0:
        check_log(members, key, read(work/"idle.json"))
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        lines = []
        for name, p in sorted(members.items()):
            require(p.resolve() == p, "nonlocal file")
            lines.append(f"{sha(p)}  {name}\n")
            z.write(p, name)
        z.writestr("return.sha256", "".join(lines))
    digest = sha(dest)
    with dest.with_suffix(".sha256").open("x") as f:
        print(digest, dest.name, sep="  ", file=f)
    print("RETURN", digest, dest, "exit", receipt["exit_code"], flush=True)


def launch(key, allow_l4):
    require(__debug__ and key in KEYS and key not in LAB_JOBS and os.environ.get("AIS242_COLAB") == key,
            "separate approval and exclusive key required")
    require(Path.cwd() == Path("/content") and importlib.util.find_spec("google.colab") is not None,
            "Colab only")
    arm = key.split("-")[0]
    base = Path.cwd()
    work = base/("s7-"+key)
    require(not (base/(key+"-return.zip")).exists() and not work.exists(), "occupied slot")
    admission(sample(), allow_l4)
    require(all(shutil.which(x) for x in ("g++", "openssl")), "compiler or OpenSSL")
    subprocess.run(["g++", "-fopenmp", "-x", "c++", "-fsyntax-only", "-"],
                   input=b"#include <omp.h>\n", check=True)
    stage(arm, base, work)
    home = work/"home"
    home.mkdir()
    env = dict(PATH=os.environ["PATH"], HOME=str(home), LANG="C.UTF-8", CUDA_VISIBLE_DEVICES="0",
               MUJOCO_GL="disable", WANDB_MODE="disabled", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="3" if arm == "uni" else "1", MKL_NUM_THREADS="1", AIS242_COLAB=key,
               UV_CACHE_DIR=str(base/"uv-cache"), UV_PYTHON_INSTALL_DIR=str(base/"pythons"))
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    receipt = dict(platform="colab", key=key, rev=REV[arm], launcher=sha(SELF), inputs=inputs(arm),
                   allow_l4=allow_l4, start_ts=time.time(), exit_code=1)
    # Isolate Warp compilation from the training process and its idle checks.
    code = ("import runpy,sys,pathlib; f=runpy.run_path(sys.argv[1]); "
            "f[sys.argv[2]](sys.argv[3],pathlib.Path.cwd(),*([sys.argv[4]=='1'] if sys.argv[2]=='worker' else []))")
    try:
        start = time.monotonic()
        with (work/"setup.log").open("x") as log:
            env["UV_NO_PROGRESS"] = "1"
            try:
                py = install(arm, base, env, log)
            finally:
                receipt["install_seconds"] = time.monotonic()-start
            env["PATH"] = str(py.parent)+os.pathsep+env["PATH"]
            print("INSTALL seconds", receipt["install_seconds"], flush=True)
            prefix = [py, "-IBu", "-c", code, SELF]
            subprocess.run(prefix+["preflight", arm], cwd=work, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        receipt["setup_seconds"] = time.monotonic()-start
        with (work/"run.log").open("x") as log:
            result = subprocess.run(prefix+["worker", key, str(int(allow_l4))], cwd=work, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        receipt["exit_code"] = result.returncode
        result.check_returncode()
    finally:
        receipt["end_ts"] = time.time()
        bundle(work, key, receipt)


def verify(key, root):
    arm, seed = key.split("-")[0], int(key.split("-")[-1])
    rev = REV[arm]
    members = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if not p.is_dir()}
    check_members(key, members)
    require(ROOT_FILES <= members.keys(), "incomplete Colab provenance")
    r = read(root/"receipt.json")
    require(set(r) == {"platform", "key", "rev", "launcher", "inputs", "allow_l4", "start_ts",
                       "end_ts", "exit_code", "install_seconds", "setup_seconds"}, "receipt fields")
    require(r["platform"] == "colab" and r["key"] == key and r["rev"] == rev
            and r["launcher"] == sha(SELF) and r["inputs"] == inputs(arm)
            and type(r["exit_code"]) is int and r["exit_code"] == 0
            and 0 < r["start_ts"] < r["end_ts"] < math.inf
            and 0 < r["install_seconds"] <= r["setup_seconds"] < math.inf, "receipt")
    samples = read(root/"idle.json")
    runtime = read(root/"runtime.json")
    require(set(runtime) == {"pins", "cuda", "driver", "toolkit", "gpu", "python", "warp_step", "packages"},
            "runtime fields")
    require(len(samples) == 2 and runtime["pins"] == PINS[arm] and runtime["cuda"] == "12.8"
            and runtime["warp_step"] is True and tuple(runtime["driver"]) >= (12, 8)
            and runtime["python"].startswith("3.12."), "runtime")
    for s in samples:
        require(set(s) == {"name", "total", "free", "used", "util", "driver", "processes"}, "sample fields")
        admission(s, r["allow_l4"])
        require(s["name"] == runtime["gpu"] and s["driver"] == samples[0]["driver"], "GPU mismatch")
    check_log(members, key, samples)
    job = root/"job"
    require(not (job/"stopped.json").exists() and not (job/"failure.json").exists(), "interrupted")
    if arm == "uni":
        import s7_uni_train as u
        import torch
        start = read(job/"start.json")
        u.validate_start(start, seed, rev, False)
        endpoint = u.verify_files(job, start)
        require(u.saved(job, 4000) == endpoint["saves"][-1], "EMA")
        u.checkpoint(torch.load(job/"ckpt_002000.pt", map_location="cpu", weights_only=True), 2000, False)
        digest = sha(job/"done.sha256")
    else:
        from s7_b2_audit import audit
        from s7_b2_gpu import estimate
        endpoint = audit(job, "gpu-probe", rev)
        wall = endpoint["wall"]
        expected = estimate(wall["cold_seconds"], wall["hot_seconds"], wall["save_seconds"])
        require(wall["card"] == 0 and wall["idle"] == samples and wall["final_sample"]["name"] == runtime["gpu"]
                and all(wall[k] == v for k, v in expected.items())
                and endpoint["peak_reserved"] >= endpoint["peak_allocated"] > 0, "timing")
        digest = sha(job/"complete.json")
    return dict(receipt=r, gpu=runtime["gpu"], manifest=digest, endpoint=endpoint)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("key", choices=KEYS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", type=Path, metavar="INPUT_DIR")
    mode.add_argument("--verify", type=Path, metavar="RETURN_ZIP")
    parser.add_argument("--sha256")
    parser.add_argument("--allow-l4", action="store_true")
    args = parser.parse_args()
    require(__debug__, "no optimized runs")
    key = args.key
    if args.run:
        launch(key, args.allow_l4)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    work = Path.cwd()/("offline-"+key)
    if args.check:
        stage(key.split("-")[0], args.check, work)
        cpu_check(key, work)
    else:
        require(args.sha256 and re.fullmatch("[0-9a-f]{64}", args.sha256), "independent return digest")
        work.mkdir(mode=0o700)
        unpack(args.verify, args.sha256, work, "return")
        print(json.dumps(verify(key, work), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
