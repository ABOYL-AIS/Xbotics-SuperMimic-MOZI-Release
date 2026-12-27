"""Standard library verification of the E7 lock and 10k truncation. The NFS export also needs ONNX."""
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
from e6_rules import PRIORITY, precision
from records.e5.verify import compressed, decompose, xyh
from records.e6.verify import timing

PLAN = load(REPO / "configs/e7.json")
KEYS = ["PGA-42", "PGA-123", "PGAH-42", "PGAH-123"]
HISTORY = {"e2": ["C-42", "C-123"], "e4": ["YL-42", "YL-123"],
           "reselect": ["PG-42", "PG-123"]}
EXTRA = ("comparison.csv", "elbows.csv", "run.csv", "single_leg.csv", "candidates.csv", "budget.csv")
FILES = TABLES + EXTRA + ("matrix.png", "matrix.json", "split.json", "quality.json", "cpu.json",
                          "evidence.json.gz", "timing.json", "contracts.json", "focus.json.gz",
                          "locked.sha256")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def control(root, key):
    import onnx
    arm, seed = key.split("-")
    src = root/key/"train"
    m = load(src/"manifest.json")
    old = load(root.parent/f"e5/PG-{seed}/train/manifest.json")
    c = PLAN["reward"][arm]
    expected = old["recipe"]
    expected["sections"]["reward"].update(anchor_pos_weight=c["anchor_pos"], anchor_pos_std=c["anchor_std_m"],
                                          arm_joint_pos_weight=c["arm_joint_pos"])
    assert expected == m["recipe"] and expected["actor_yaw_drift_rad"] == .35
    args = old["cli_args"]
    args.update(iterations=12000, run_dir=str(src), motion=str(root/"refs"))
    assert m["cli_args"] == args and args["seed"] == int(seed)
    for field in ("motion_sha256", "motion_clips", "bam_source_sha256"):
        assert old[field] == m[field]
    sources = m["source_sha256"]
    assert old["source_sha256"].keys() == sources.keys()
    diff = sorted(n for n in sources if sources[n] != old["source_sha256"][n])
    files = ["configs/reward_cfg.py"]
    assert diff == ["rl/tasks/supermimic/"+n for n in files], diff
    policies = []
    for step in range(1000, 12001, 1000):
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
    phase = "e7"
    for key in KEYS:
        held = root/"evaluation"/key/"held"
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


def thresholds(trial, bk):
    root = 100 * float(trial[bk+"_root_rmse_m"])
    joint = float(trial[bk+"_joint_rmse_rad"])
    return dict(root_rmse_cm=root, margin_mm=10*(8-root), joint_rad=joint,
                joint_margin_rad=.30-joint, success=trial[bk+"_success"])


def compare(records, out):
    ref = compressed(HERE.parent/"e3/e3-roots.json.gz")["refs"]["h04_run"]
    samples = compressed(records/"focus.json.gz")
    assert len(samples) == 24
    old = HERE.parent/"e6"
    historical = compressed(old/"focus.json.gz")
    dance, run, leg, groups = [], [], [], []
    for phase, keys in {**HISTORY, "e7": KEYS}.items():
        folder = out if phase == "e7" else old if phase == "reselect" else HERE.parent/phase
        trials = read(folder/("e5_reselect.csv" if phase == "reselect" else "trials.csv"))
        summary = read(folder/("e5_summary.csv" if phase == "reselect" else "summary.csv"))
        for key in keys:
            rows = {(t["clip"], int(t["delay"])): t for t in trials if t["key"] == key}
            assert len(rows) == 36
            g = {r["suite"]:r for r in summary if r["key"] == key}
            tag = dict(phase=phase, key=key, step=g["all"]["step"])
            def passed(clip):
                return sum(rows[clip,ms]["both_success"] == "True" for ms in (16,24,32))
            for ms in (16,24,32):
                for bk in ("mj","mx"):
                    sample = (samples if phase == "e7" else historical)[f"{phase}/{key}/{ms}/{bk}"]
                    attrs = dict(**tag, delay=ms, backend=bk)
                    q = sample["dance"]
                    total = sum(v*v for v in q.values())
                    left, right = q["left_elbow"], q["right_elbow"]
                    elbows = left**2 + right**2
                    d = thresholds(rows["h03_dance",ms], bk)
                    assert len(q) == 19 and abs(math.sqrt(total/19)-d["joint_rad"]) <= 1e-7
                    dance.append(dict(**attrs, **d, left_rad=left, right_rad=right,
                                      other17_rad=math.sqrt((total-elbows)/17), elbow_pct=100*elbows/total))
                    t = rows["h04_run",ms]
                    h = thresholds(t,bk)
                    assert len(sample["run"]) == 200
                    p = decompose([ref[0], *sample["run"]], ref)
                    assert abs(p["world_cm"]-float(t[bk+"_cm"])) < 1e-7
                    assert p["axis_rmse_cm"] <= h["root_rmse_cm"]+1e-5
                    run.append(dict(**attrs, **h, axis_rmse_cm=p["axis_rmse_cm"], world_cm=p["world_cm"]))
                    if ms == 24:
                        leg.append(dict(**attrs, **thresholds(rows["single_leg",ms],bk)))
            a, b = dance[-6:], run[-6:]
            groups.append(dict(**tag, survived=g["all"]["both_survived"], success=g["all"]["both_success"],
                agree=g["all"]["agree_success"], base=g["base"]["both_success"], held=g["held"]["both_success"],
                video=g["video"]["both_success"], slow=passed("02_slow_walk"), dance=passed("h03_dance"),
                run=passed("h04_run"), single=passed("single_leg"),
                elbow_pct=100*sum(v["left_rad"]**2+v["right_rad"]**2 for v in a)/sum(19*v["joint_rad"]**2 for v in a),
                left_rad=math.sqrt(mean(v["left_rad"]**2 for v in a)), right_rad=math.sqrt(mean(v["right_rad"]**2 for v in a)),
                dance_max_rad=max(v["joint_rad"] for v in a), leg24_mm=min(v["margin_mm"] for v in leg[-2:]),
                run_min_mm=min(v["margin_mm"] for v in b),
                **{name:mean(v[name] for v in b) for name in ("world_cm","axis_rmse_cm","root_rmse_cm")}))
            for field in ("both_survived", "both_success", "agree_success"):
                assert int(g["all"][field]) == sum(t[field]=="True" for t in rows.values())
    assert len(groups) == 10 and len(dance) == len(run) == 60 and len(leg) == 20
    for name, rows in (("comparison", groups),("elbows",dance),("run",run),("single_leg",leg)):
        write(out/(name+".csv"), rows)


def check_cpu(records):
    assert digest(records/"cpu.json") == PLAN["cpu_sha256"]
    tests = load(records/"cpu.json")
    assert set(tests) == {"PGA","PGAH","V1","E2-C","E4-YL","E5-P","E5-PG"}
    for key, item in tests.items():
        assert item["mode"] == ("current" if key in ("V1","E2-C") else "none")
        assert item["width"] == (946 if key in ("PGA","PGAH","E5-PG") else 944)
        assert len(item["gate"]) == 15 and len(item["checks"]) == 4
        assert all(0 <= c["obs_max_abs"] <= 1e-5 for c in item["gate"]+item["checks"])
        assert all(c["training_max_abs"]<=1e-5 and c["error_rad"]<=1e-5 for c in item["checks"])
        if key in PLAN["arms"]:
            d = item["delta"]
            assert d["n"] == 256 and max(d["mjlab_max"],d["wm_max"]) <= 1e-6


def regenerate(records, out):
    check_cpu(records)
    assert PLAN["priority"] == PRIORITY and digest(records/"split.json") == PLAN["split_sha256"]
    assert PLAN["cutoff"] == 10000 and PLAN["save_interval"] == 1000 and PLAN["seeds"] == [42,123]
    meta, times = load(records/"contracts.json"), load(records/"timing.json")
    seal = tables(records, out, "e7")
    assert times["lock_sha256"] == seal == digest(records/"locked.sha256")
    assert times["last_selection_ns"] <= times["lock_ns"] < times["first_pair_ns"]
    candidates, budget = [], []
    for key in KEYS:
        lock = load(out/"raw"/key/"selection.json")
        arm, seed = key.split("-")
        info = meta[key]
        assert dict(info["recipe"],iterations=info["iterations"]) == PLAN["arms"][arm]
        assert info["seed"] == int(seed) and info["iterations"] == 12000
        assert list(info["changes"]) == ["rl/tasks/supermimic/configs/reward_cfg.py"]
        base = read(out/"raw"/key/"base.csv")
        assert len(base) == 180
        short = precision([r for r in base if int(r["step"]) <= PLAN["cutoff"]], range(1000,10001,1000))["selected"]
        assert short == lock["cutoff_selected"]
        full = lock["selected"]
        budget.append(dict(key=key, step10=short["step"], step12=full["step"], changed=short != full,
                           root10_m=short["root_m"], root12_m=full["root_m"], joint10_rad=short["joint_rad"],
                           joint12_rad=full["joint_rad"], sha10=short["sha256"], sha12=full["sha256"]))
        for p,c in zip(info["policies"],lock["candidates"],strict=True):
            assert (p["step"],p["sha256"]) == (c["step"],c["sha256"])
            assert p["width"] == PLAN["inputs"][arm] == 946 and p["yaw"] == "none"
            assert p["last_term"] == PLAN["xy_term"] == "rel_pos_b_xy_0p25_clipped"
            assert p["library"] == lock["training_sha256"]
            candidates.append(dict(key=key, selected=c==full, cutoff_selected=c==short, **c))
    assert len(candidates) == 48
    write(out/"candidates.csv", candidates)
    write(out/"budget.csv", budget)
    compare(records,out)
    return seal


def export(root):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"records", Path(tmp)/"out"
        src.mkdir()
        out.mkdir()
        pack(root,src)
        shutil.copyfile(root/"evaluation/locked.sha256",src/"locked.sha256")
        dump(src/"timing.json",timing(root))
        shutil.copyfile(root/"cpu.json",src/"cpu.json")
        dump(src/"contracts.json",{k:control(root,k) for k in KEYS})
        (src/"focus.json.gz").write_bytes(gzip.compress(
            json.dumps(collect(root),allow_nan=False,separators=(",",":")).encode(),mtime=0))
        assert regenerate(src,out) == digest(root/"evaluation/locked.sha256")
        for name in TABLES+EXTRA:
            shutil.copyfile(out/name,src/name)
        shutil.copytree(src,root/"report")


def verify(folder):
    manifest = dict(t.split("=",1) for t in (folder/"git_commit.txt").read_text().splitlines())
    assert all(digest(folder/name)==manifest[name] for name in FILES)
    assert manifest["training"] == load(folder/"matrix.json")["training"]
    assert manifest["evaluation"] == load(folder/"timing.json")["revision"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(folder,out)==manifest["locked.sha256"]
        for name in TABLES+EXTRA:
            assert digest(out/name)==manifest[name], name
    print("Verified 48 snapshots, 720 base episodes, both budgets, 144 pairs and three diagnostic tables")


def verify_archive(path):
    """Match every report and selected policy to the repository without extracting files."""
    manifest = dict(t.split("=",1) for t in (HERE/"git_commit.txt").read_text().splitlines())
    reports = {*FILES, "git_commit.txt"}
    models = {f"{k}.tar": k for k in KEYS}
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
                lock = "locked.sha256"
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
