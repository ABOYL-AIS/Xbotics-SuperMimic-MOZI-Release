"""Rebuild E5 tables from compact evidence with Python's standard library.

Only export from the lab run needs ONNX. Verification never loads a policy.
"""
import gzip
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "e3"
sys.path[:0] = [str(HERE.parents[1]), str(PREV)]
from e1_report import read, write, digest
from e2_report import load, REPO, TABLES, pack, tables, steps_for
from heading import FOCUS, motion, wrap, xyh

PLAN = load(REPO / "configs/e5.json")
KEYS = ["P-42", "P-123", "PG-42", "PG-123"]
EXTRA = ("heading.csv", "comparison.csv", "candidates.csv")
FILES = TABLES + EXTRA + ("evidence.json.gz", "split.json", "quality.json", "matrix.json", "matrix.png",
                          "cpu.json", "diag.json", "timing.json", "contracts.json", "roots.json.gz")


def compressed(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def changes(arm):
    files = ["configs/reward_cfg.py", "rewards.py", "e5_velocity.py"]
    if arm == "PG":
        files += ["representations.py", "runners/exporter.py"]
    return sorted("rl/tasks/supermimic/"+f for f in files)


def control(root, key):
    # The two copies of each field in the recipe must agree with the registered arm.
    arm, seed = key.split("-")
    src = root / key / "train"
    old = load(root.parent / f"e4/YL-{seed}/train/manifest.json")
    m = load(src / "manifest.json")
    adjusted = old["recipe"]
    spec = PLAN["arms"][arm]
    adjusted["sections"]["reward"]["anchor_pos_weight"] = PLAN["reward"]["anchor_pos"]
    assert m["recipe"]["actor_yaw_drift_rad"] == PLAN["yaw_bias_rad"]
    for name, value in spec.items():
        if name != "iterations":
            adjusted[name] = adjusted["sections"]["algo"][name] = value
    assert adjusted == m["recipe"]
    args = old["cli_args"]
    args.update(iterations=spec["iterations"], run_dir=str(src), motion=str(root / "refs"))
    assert m["cli_args"] == args and args["seed"] == int(seed)
    for field in ("motion_sha256", "motion_clips", "bam_source_sha256"):
        assert old[field] == m[field]
    sources = m["source_sha256"]
    diff = [n for n in sources if sources[n] != old["source_sha256"].get(n)]
    assert sources["rl/tasks/supermimic/e5_velocity.py"] == digest(REPO / "scripts/e5_velocity.py")
    assert old["source_sha256"].keys() <= sources.keys()
    assert sorted(diff) == changes(arm)
    import onnx
    policies = []
    for step in steps_for("e5", key):
        path = src / f"checkpoints/iter{step}/policy.onnx"
        model = onnx.load(path)
        meta = {p.key: p.value for p in model.metadata_props}
        policies.append(dict(step=step, sha256=digest(path), yaw=meta["anchor_ori_yaw_align"],
                             width=model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value,
                             last_term=json.loads(meta["observation_names"])[-1], library=meta["motion_sha256"]))
    return dict(recipe={n: m["recipe"][n] for n in spec if n != "iterations"},
                iterations=args["iterations"], seed=args["seed"], changed_sources=sorted(diff),
                manifest_sha256=digest(src / "manifest.json"), policies=policies)


def collect(root, dest):
    traces = {}
    for key in KEYS:
        for clip, suite in FOCUS.items():
            for r in read(root / "evaluation" / key / suite / "frames.csv.gz"):
                if r["clip"] == clip:
                    name = f"e5/{key}/{clip}/{r['delay_ms']}/{r['backend']}"
                    seq = traces.setdefault(name, [])
                    assert int(r["step"]) == 1 + len(seq)
                    seq.append(xyh(r))
    assert len(traces) == 48
    (dest / "roots.json.gz").write_bytes(gzip.compress(
        json.dumps(traces, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    (dest / "contracts.json").write_text(json.dumps({k: control(root, k) for k in KEYS}, indent=2)+"\n")


def decompose(points, ref):
    result = motion(points, ref)
    errors, sq = [], []
    x, y = ref[0][:2]
    for i in range(1, 201):
        a, b = points[i-1], points[i]
        r, s = ref[i-1], ref[i]
        mid_actual = a[2] + wrap(b[2]-a[2])/2
        mid_ref = r[2] + wrap(s[2]-r[2])/2
        angle = mid_ref - mid_actual
        dx, dy = b[0]-a[0], b[1]-a[1]
        x += dx*math.cos(angle)-dy*math.sin(angle)
        y += dx*math.sin(angle)+dy*math.cos(angle)
        sq.append((x-s[0])**2 + (y-s[1])**2)
        errors.append(abs(math.degrees(wrap(b[2]-s[2]))))
    dx, dy = (ref[-1][k] - ref[0][k] for k in (0, 1))
    along = [((p[0]-r[0])*dx + (p[1]-r[1])*dy)/math.hypot(dx, dy)
             for p, r in zip(points[1:], ref[1:], strict=True)]
    result["axis_rmse_cm"] = 100*math.sqrt(mean(a*a for a in along))
    result.update(yaw_max_deg=max(errors), aligned_xy_rmse_cm=100*math.sqrt(mean(sq)))
    assert sum(e > 90 for e in errors) == result["over90_steps"]
    assert all(math.isfinite(v) for v in result.values())
    return result


def comparisons(records, out):
    traces = compressed(records / "roots.json.gz")
    detail, comparison = [], []
    ref = compressed(PREV / "e3-roots.json.gz")["refs"]
    for phase, folder in (("e2", HERE.parent / "e2"), ("e4", HERE.parent / "e4"), ("e5", out)):
        if phase == "e4":
            traces.update(compressed(folder / "roots.json.gz"))
        if phase == "e2":
            old = compressed(PREV / f"{phase}-roots.json.gz")
            assert old["refs"] == ref
            traces.update(old["traces"])
        trials = read(folder / "trials.csv")
        keys = {"e2": ["C-42", "C-123"], "e4": ["YL-42", "YL-123"], "e5": KEYS}
        for key in keys[phase]:
            cases = [t for t in trials if t["key"] == key]
            assert len(cases) == 36
            for clip in FOCUS:
                tests = [t for t in cases if t["clip"] == clip]
                assert sorted(int(t["delay"]) for t in tests) == [16, 24, 32]
                def count(rows, field):
                    return sum(r[field] == "True" for r in rows)
                line = dict(phase=phase, key=key, clip=clip, survived=count(cases, "both_survived"),
                            success=count(cases, "both_success"), passed=count(tests, "both_success"),
                            agree=count(tests, "agree_success"))
                for bk in ("mj", "mx"):
                    group = []
                    for t in tests:
                        delay = t["delay"]
                        pts = traces[f"{phase}/{key}/{clip}/{delay}/{bk}"]
                        d = decompose([ref[clip][0], *pts], ref[clip])
                        assert math.isclose(float(t[bk+"_cm"]), d["world_cm"], abs_tol=1e-7)
                        d["root_rmse_cm"] = float(t[bk+"_root_rmse_m"])*100
                        assert d["axis_rmse_cm"] <= d["root_rmse_cm"] + 1e-5
                        d["axis_percent"] = 100*(d["axis_rmse_cm"]/d["root_rmse_cm"])**2
                        group.append(d)
                        detail.append(dict(phase=phase, key=key, clip=clip, delay=delay, backend=bk,
                                           **{k: round(v, 6) for k, v in d.items()}))
                    for field in ("body_cm", "world_cm", "aligned_cm", "yaw_mae_deg", "aligned_xy_rmse_cm",
                                  "axis_rmse_cm", "root_rmse_cm"):
                        line[bk+"_"+field] = round(mean(g[field] for g in group), 6)
                    line[bk+"_yaw_max_deg"] = round(max(g["yaw_max_deg"] for g in group), 6)
                    line[bk+"_over90_steps"] = sum(g["over90_steps"] for g in group)
                comparison.append(line)
    assert len(detail) == 96 and len(comparison) == 16
    write(out / "heading.csv", detail)
    write(out / "comparison.csv", comparison)


def check_cpu(records):
    assert digest(records / "cpu.json") == PLAN["cpu_sha256"]
    data = load(records / "cpu.json")
    assert set(data) == {"P", "PG", "V1", "E2-C", "E4-YL"}
    for arm, t in data.items():
        mode = "none" if arm in ("P", "PG", "E4-YL") else "current"
        assert t["mode"] == mode and t["width"] == PLAN["inputs"].get(arm, 944)
        assert len(t["gate"]) == 15 and [c["yaw_deg"] for c in t["checks"]] == [0, 30, -90, 163]
        assert all(0 <= c["obs_max_abs"] < 1e-5 for c in t["gate"] + t["checks"])
        for c in t["checks"]:
            expected = -c["yaw_deg"] if mode == "none" else 0.
            assert abs(math.radians(c["observed_deg"]-expected)) < 1e-5
            assert c["training_max_abs"] < 1e-5


def regenerate(records, out):
    check_cpu(records)
    diag = load(records / "diag.json")
    assert diag["frames"] == 200 and diag["max_pose_diff"] < 1e-6
    assert len(diag["limits"]["joints"]) == 19
    for joint in diag["limits"]["joints"].values():
        for metric in joint.values():
            assert metric["fraction"] == metric["near"]/metric["n"]
    for group in diag["weighted_per_step_before_dt"].values():
        for row in group.values():
            terms = [v for k, v in row.items() if k not in ("n", "total_e4", "e5_vel_xy_if_added")]
            assert math.isclose(sum(terms), row["total_e4"], abs_tol=1e-5)
    matrix, meta = load(records / "matrix.json"), load(records / "contracts.json")
    assert matrix["split_sha256"] == PLAN["split_sha256"] and matrix["priority"] == PLAN["priority"]
    assert matrix["keys"] == KEYS and set(meta) == set(KEYS)
    seal = tables(records, out, "e5")
    timing = load(records / "timing.json")
    assert seal == timing["lock_sha256"]
    assert timing["last_selection_ns"] <= timing["lock_ns"] < timing["first_paired_file_ns"]
    candidates = []
    for key in KEYS:
        lock = load(out / "raw" / key / "selection.json")
        arm, seed = key.split("-")
        info = meta[key]
        assert dict(info["recipe"], iterations=info["iterations"]) == PLAN["arms"][arm]
        args = matrix["settings"][arm]
        assert int(args[args.index("--iterations")+1]) == info["iterations"]
        assert info["seed"] == int(seed) and info["changed_sources"] == changes(arm)
        for t, p in zip(lock["candidates"], info["policies"], strict=True):
            assert (t["step"], t["sha256"]) == (p["step"], p["sha256"])
            assert p["width"] == PLAN["inputs"][arm] and p["yaw"] == "none" and p["library"] == lock["training_sha256"]
            assert p["last_term"] == (PLAN["xy_term"] if arm == "PG" else "motion_anchor_ori_b")
            candidates.append(dict(key=key, selected=t == lock["selected"], **t))
    assert len(candidates) == 40
    write(out / "candidates.csv", candidates)
    comparisons(records, out)
    return seal


def export(root):
    dest = root / "report"
    lock = root / "evaluation/locked.sha256"
    frames = list((root / "evaluation").glob("*/*/frames.csv.gz"))
    assert len(frames) == 12 and lock.stat().st_mtime_ns < min(f.stat().st_mtime_ns for f in frames)
    dest.mkdir()
    timing = dict(lock_sha256=digest(lock), lock_ns=lock.stat().st_mtime_ns,
                  first_paired_file_ns=min(f.stat().st_mtime_ns for f in frames),
                  last_selection_ns=max(f.stat().st_mtime_ns for f in lock.parent.glob("*/selection.json")))
    (dest / "timing.json").write_text(json.dumps(timing, indent=2)+"\n")
    pack(root, dest)
    shutil.copyfile(root / "cpu.json", dest / "cpu.json")
    shutil.copyfile(root / "diag.json", dest / "diag.json")
    collect(root, dest)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(dest, out) == digest(root / "evaluation/locked.sha256")
        for name in TABLES + EXTRA:
            shutil.copyfile(out / name, dest / name)


def verify(folder):
    manifest = dict(t.split("=", 1) for t in (folder / "git_commit.txt").read_text().splitlines())
    for name in FILES:
        assert digest(folder / name) == manifest[name], name
    assert manifest["training"] == load(folder / "matrix.json")["training"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert regenerate(folder, out) == manifest["locked.sha256"]
        for name in TABLES + EXTRA:
            assert digest(out / name) == manifest[name], name
    print("Verified CPU parity, split, 40 candidates, four locks, 144 pairs and 96 heading traces")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        export(Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE)
