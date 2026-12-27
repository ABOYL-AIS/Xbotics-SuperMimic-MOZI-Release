"""Standard library verification of both E6 locks. The NFS export also needs ONNX."""
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from e1_report import read, write, digest
from e2_report import load, REPO, TABLES, pack, tables
from e6_rules import KEYS, OLD, PRIORITY
from records.e5.verify import compressed, decompose, xyh

PLAN = load(REPO / "configs/e6.json")
GROUPS = {"e2": ["C-42", "C-123"], "e4": ["YL-42", "YL-123"], "e5": OLD,
          "reselect": OLD, "e6": KEYS}
EXTRA = ("comparison.csv", "elbows.csv", "run.csv", "candidates.csv",
         "e5_reselect.csv", "e5_summary.csv")
FILES = TABLES + EXTRA + ("matrix.png", "matrix.json", "split.json", "quality.json", "cpu.json",
                          "evidence.json.gz", "reselect.json.gz", "reselect_matrix.json",
                          "timing.json", "contracts.json", "focus.json.gz", "reselect_locked.sha256")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def timing(root):
    out = root / "evaluation"
    lock = out/"locked.sha256"
    frames = list(out.glob("*/*/frames.csv.gz"))
    assert len(frames) == 12
    return dict(revision=(out/"revision").read_text().strip(), lock_sha256=digest(lock),
                last_selection_ns=max(f.stat().st_mtime_ns for f in out.glob("*/selection.json")),
                lock_ns=lock.stat().st_mtime_ns, first_pair_ns=min(f.stat().st_mtime_ns for f in frames))


def control(root, key):
    import onnx
    arm, seed = key.split("-")
    src = root/key/"train"
    m = load(src/"manifest.json")
    old = load(root.parent/f"e5/P-{seed}/train/manifest.json")
    c = PLAN["reward"][arm]
    expected = old["recipe"]
    expected["sections"]["reward"].update(anchor_pos_weight=c["anchor_pos"], anchor_pos_std=c["anchor_std_m"],
                                          arm_joint_pos_weight=c["arm_joint_pos"])
    assert expected == m["recipe"] and expected["actor_yaw_drift_rad"] == .35
    args = old["cli_args"]
    args.update(run_dir=str(src), motion=str(root/"refs"))
    assert m["cli_args"] == args and args["seed"] == int(seed)
    for field in ("motion_sha256", "motion_clips", "bam_source_sha256"):
        assert old[field] == m[field]
    sources = m["source_sha256"]
    assert old["source_sha256"].keys() == sources.keys()
    diff = sorted(n for n in sources if sources[n] != old["source_sha256"][n])
    files = ["configs/reward_cfg.py"] + (["e5_velocity.py"] if arm == "PAV" else [])
    assert diff == ["rl/tasks/supermimic/"+n for n in files], diff
    policies = []
    for step in range(1000, 10001, 1000):
        path = src / f"checkpoints/iter{step}/policy.onnx"
        model = onnx.load(path)
        meta = {p.key: p.value for p in model.metadata_props}
        policies.append(dict(step=step, sha256=digest(path), yaw=meta["anchor_ori_yaw_align"],
                             width=model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value,
                             last_term=json.loads(meta["observation_names"])[-1], library=meta["motion_sha256"]))
    return dict(seed=args["seed"], changes={n:sources[n] for n in diff}, policies=policies,
                manifest_sha256=digest(src/"manifest.json"), iterations=args["iterations"],
                recipe={n:expected[n] for n in PLAN["arms"][arm] if n != "iterations"})


def collect(root):
    # Store all 19 axis RMS values, not just the two elbow values.
    samples = {}
    for phase, keys in GROUPS.items():
        runs = root/"reselect" if phase == "reselect" else root.parent/phase
        for key in keys:
            held = runs/"evaluation"/key/"held"
            for row in read(held/"joint_rmse_rad.csv"):
                if row["clip"] == "h03_dance":
                    label = f"{phase}/{key}/{row['delay_ms']}/{row['backend']}"
                    joint = {k:float(v) for k,v in row.items() if k not in ("clip","delay_ms","backend")}
                    assert len(joint) == 19 and label not in samples
                    samples[label] = dict(dance=joint, run=[])
            for row in read(held/"frames.csv.gz"):
                if row["clip"] == "h04_run":
                    label = f"{phase}/{key}/{row['delay_ms']}/{row['backend']}"
                    seq = samples[label]["run"]
                    assert int(row["step"]) == 1+len(seq)
                    seq.append(xyh(row))
    return samples


def compare(records, out):
    ref = compressed(HERE.parent/"e3/e3-roots.json.gz")["refs"]["h04_run"]
    dx, dy = (ref[-1][j]-ref[0][j] for j in (0,1))
    samples = compressed(records/"focus.json.gz")
    dance, run, comparisons = [], [], []
    for phase, keys in GROUPS.items():
        folder = out if phase == "e6" else out/"reselect" if phase == "reselect" else HERE.parent/phase
        trials, summary = read(folder/"trials.csv"), read(folder/"summary.csv")
        for key in keys:
            cases = [r for r in trials if r["key"] == key]
            assert len(cases) == 36
            group = {r["suite"]:r for r in summary if r["key"] == key}
            def passes(clip):
                return sum(r["both_success"]=="True" for r in cases if r["clip"]==clip)
            tag = dict(phase=phase, key=key, step=group["all"]["step"])
            for delay in ("16","24","32"):
                by_clip = {r["clip"]:r for r in cases if r["delay"]==delay}
                for bk in ("mj","mx"):
                    sample = samples[f"{phase}/{key}/{delay}/{bk}"]
                    attrs = dict(**tag, delay=delay, backend=bk)
                    joints = sample["dance"]
                    total = sum(v*v for v in joints.values())
                    left, right = joints["left_elbow"], joints["right_elbow"]
                    elbows = left**2+right**2
                    assert len(joints)==19 and math.isclose(math.sqrt(total/19),
                        float(by_clip["h03_dance"][bk+"_joint_rmse_rad"]), abs_tol=1e-7)
                    dance.append(dict(**attrs, left_rad=left, right_rad=right, joint_rad=math.sqrt(total/19),
                                      other17_rad=math.sqrt((total-elbows)/17), elbow_pct=100*elbows/total,
                                      success=by_clip["h03_dance"][bk+"_success"]))
                    seq = [ref[0], *sample["run"]]
                    d = decompose(seq, ref)
                    trial = by_clip["h04_run"]
                    assert math.isclose(d["world_cm"], float(trial[bk+"_cm"]), abs_tol=1e-7)
                    d["root_rmse_cm"] = 100*float(trial[bk+"_root_rmse_m"])
                    assert d["axis_rmse_cm"] <= d["root_rmse_cm"]+1e-5
                    d["lag_128_cm"] = 100*((ref[64][0]-seq[64][0])*dx+(ref[64][1]-seq[64][1])*dy)/math.hypot(dx,dy)
                    run.append(dict(**attrs, success=trial[bk+"_success"], **d))
            a, b = dance[-6:], run[-6:]
            comparisons.append(dict(**tag, survived=group["all"]["both_survived"], success=group["all"]["both_success"],
                agree=group["all"]["agree_success"], base=group["base"]["both_success"], held=group["held"]["both_success"],
                video=group["video"]["both_success"], slow=group["slow"]["both_success"],
                dance=passes("h03_dance"), run=passes("h04_run"),
                elbow_pct=100*sum(v["left_rad"]**2+v["right_rad"]**2 for v in a)/sum(19*v["joint_rad"]**2 for v in a),
                left_rad=math.sqrt(mean(v["left_rad"]**2 for v in a)), right_rad=math.sqrt(mean(v["right_rad"]**2 for v in a)),
                **{name:mean(v[name] for v in b) for name in ("world_cm","axis_rmse_cm","root_rmse_cm","lag_128_cm","yaw_mae_deg")}))
    assert len(dance) == len(run) == len(samples) == 96
    for name, rows in (("comparison", comparisons),("elbows", dance),("run", run)):
        write(out/(name+".csv"), rows)


def check_cpu(records):
    assert digest(records/"cpu.json") == PLAN["cpu_sha256"]
    tests = load(records/"cpu.json")
    assert set(tests) == {"PA","PAV","V1","E2-C","E4-YL","E5-P"}
    for key, item in tests.items():
        assert item["mode"] == ("current" if key in ("V1","E2-C") else "none")
        assert item["width"] == 944 and len(item["gate"]) == 15 and len(item["checks"]) == 4
        assert all(0 <= c["obs_max_abs"] <= 1e-5 for c in item["gate"]+item["checks"])
        assert all(c["training_max_abs"]<=1e-5 and c["error_rad"]<=1e-5 for c in item["checks"])
        if key in PLAN["arms"]:
            d = item["delta"]
            assert d["n"]==256 and max(d["mjlab_max"],d["wm_max"])<=1e-6


def regenerate(records, out):
    check_cpu(records)
    assert PLAN["priority"] == PRIORITY and digest(records/"split.json") == PLAN["split_sha256"]
    meta, times = load(records/"contracts.json"), load(records/"timing.json")
    old = out/"reselect"
    old.mkdir()
    for name in ("split.json","quality.json"):
        shutil.copyfile(records/name, old/name)
    shutil.copyfile(records/"reselect.json.gz", old/"evidence.json.gz")
    shutil.copyfile(records/"reselect_matrix.json", old/"matrix.json")
    old_seal = tables(old, old, "reselect")
    assert old_seal == PLAN["reselect_sha256"] == digest(records/"reselect_locked.sha256")
    for src, dest in (("trials.csv","e5_reselect.csv"),("summary.csv","e5_summary.csv")):
        shutil.copyfile(old/src, out/dest)
    prior = compressed(HERE.parent/"e5/evidence.json.gz")
    for key in OLD:
        assert (old/"raw"/key/"base.csv").read_bytes() == prior[key+"/base.csv"].encode()
    seal = tables(records, out, "e6")
    candidates = []
    for name, h, folder, keys in (("reselect",old_seal,old,OLD), ("e6",seal,out,KEYS)):
        t = times[name]
        assert t["lock_sha256"] == h and t["last_selection_ns"] <= t["lock_ns"] < t["first_pair_ns"]
        for key in keys:
            lock = load(folder/"raw"/key/"selection.json")
            if name == "e6":
                arm, seed = key.split("-")
                info = meta[key]
                assert dict(info["recipe"],iterations=info["iterations"]) == PLAN["arms"][arm]
                assert info["seed"] == int(seed)
                for p,c in zip(info["policies"],lock["candidates"],strict=True):
                    assert (p["step"],p["sha256"]) == (c["step"],c["sha256"])
                    assert p["width"]==944 and p["yaw"]=="none" and p["last_term"]=="motion_anchor_ori_b"
                    assert p["library"]==lock["training_sha256"]
            candidates.extend(dict(phase=name,key=key,selected=c==lock["selected"],**c) for c in lock["candidates"])
    assert len(candidates)==80
    write(out/"candidates.csv", candidates)
    compare(records,out)
    return seal


def export(root):
    dest = root/"report"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src, out, old = work/"records", work/"out", work/"old"
        for p in (src,out,old):
            p.mkdir()
        pack(root,src)
        pack(root/"reselect",old)
        shutil.copyfile(old/"evidence.json.gz", src/"reselect.json.gz")
        shutil.copyfile(old/"matrix.json", src/"reselect_matrix.json")
        shutil.copyfile(root/"reselect/evaluation/reselect_locked.sha256",src/"reselect_locked.sha256")
        dump(src/"timing.json",dict(reselect=timing(root/"reselect"),e6=timing(root)))
        shutil.copyfile(root/"cpu.json",src/"cpu.json")
        dump(src/"contracts.json",{k:control(root,k) for k in KEYS})
        (src/"focus.json.gz").write_bytes(gzip.compress(
            json.dumps(collect(root),allow_nan=False,separators=(",",":")).encode(),mtime=0))
        assert regenerate(src,out)==digest(root/"evaluation/locked.sha256")
        for name in TABLES+EXTRA:
            shutil.copyfile(out/name,src/name)
        shutil.copytree(src,dest)


def verify(folder):
    manifest = dict(t.split("=",1) for t in (folder/"git_commit.txt").read_text().splitlines())
    assert all(digest(folder/name)==manifest[name] for name in FILES)
    assert manifest["training"]==load(folder/"matrix.json")["training"]
    assert manifest["evaluation"]==load(folder/"timing.json")["e6"]["revision"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(folder,out)==manifest["locked.sha256"]
        for name in TABLES+EXTRA:
            if digest(out/name)==manifest[name]:
                continue
            # The stored file hash was checked above. Darwin and glibc libm can
            # round trig functions differently in the heading reconstruction.
            assert name == "run.csv", name
            trig = {"body_cm", "lateral_cm", "aligned_cm", "aligned_xy_rmse_cm",
                    "yaw_mae_deg", "yaw_max_deg"}
            for a,b in zip(read(folder/name),read(out/name),strict=True):
                assert list(a) == list(b)
                for k in a:
                    if k in trig:
                        assert abs(float(a[k])-float(b[k])) <= 1e-12, k
                    else:
                        assert a[k] == b[k], k
    print("Verified 80 candidates, both locks, 288 paired trials and 96 run/dance traces each")


def verify_archive(path):
    """Match every report and selected policy to the repository without extracting files."""
    manifest = dict(t.split("=",1) for t in (HERE/"git_commit.txt").read_text().splitlines())
    reports = {*FILES, "git_commit.txt"}
    models = {f"{k}.tar": k for k in KEYS}
    models.update({f"Reselect-{k}.tar": k for k in OLD})
    expected = {f"cold/{n}" for n in models} | {f"report/{n}" for n in reports}
    with tarfile.open(path, "r:") as bundle:
        assert len(bundle.getnames()) == len(expected) and set(bundle.getnames()) == expected
        assert all(m.isfile() for m in bundle)
        for n in reports:
            assert bundle.extractfile("report/"+n).read() == (HERE/n).read_bytes(), n
        for name,key in models.items():
            data = bundle.extractfile("cold/"+name).read()
            assert hashlib.sha256(data).hexdigest() == manifest[name]
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as policy:
                lock = "reselect_locked.sha256" if key in OLD else "locked.sha256"
                seal = policy.extractfile(lock).read()
                assert hashlib.sha256(seal).hexdigest() == manifest[lock]
                selection = policy.extractfile("selection.json").read()
                assert f"{hashlib.sha256(selection).hexdigest()}  {key}/selection.json" in seal.decode().splitlines()
                selected = json.loads(selection)["selected"]
                assert hashlib.sha256(policy.extractfile("policy.onnx").read()).hexdigest() == selected["sha256"]
    print(f"Matched {len(reports)} reports and {len(models)} policies. SHA-256 {digest(path)}")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    if len(sys.argv)==3 and sys.argv[1]=="export":
        export(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=="--archive":
        verify(HERE)
        verify_archive(Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]) if len(sys.argv)==2 else HERE)
