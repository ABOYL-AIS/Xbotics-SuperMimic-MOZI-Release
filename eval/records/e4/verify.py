"""Rebuild E4 tables from compact evidence with Python's standard library.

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

PLAN = load(REPO / "configs/e4.json")
KEYS = ["Y-42", "Y-123", "YL-42", "YL-123"]
EXTRA = ("heading.csv", "comparison.csv", "candidates.csv")
FILES = TABLES + EXTRA + ("evidence.json.gz", "split.json", "quality.json", "matrix.json", "matrix.png",
                          "cpu.json", "contracts.json", "roots.json.gz")


def compressed(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def control(root, key):
    # The two copies of each field in the recipe must agree with the registered arm.
    arm, seed = key.split("-")
    src = root / key / "train"
    old = load(root.parent / f"e3/C-{seed}/train/manifest.json")
    m = load(src / "manifest.json")
    adjusted = old["recipe"]
    spec = PLAN["arms"][arm]
    for name, value in spec.items():
        if name != "iterations":
            adjusted[name] = adjusted["sections"]["algo"][name] = value
    assert adjusted == m["recipe"]
    args = old["cli_args"]
    args.update(iterations=spec["iterations"], run_dir=str(src), motion=str(root / "refs"))
    assert m["cli_args"] == args and args["seed"] == int(seed)
    for field in ("motion_sha256", "motion_clips", "bam_source_sha256"):
        assert old[field] == m[field]
    diff = [n for n in m["source_sha256"] if m["source_sha256"][n] != old["source_sha256"][n]]
    assert old["source_sha256"].keys() == m["source_sha256"].keys()
    assert diff == ["rl/tasks/supermimic/configs/train_cfg.py"]
    import onnx
    policies = []
    for step in steps_for("e4", key):
        path = src / f"checkpoints/iter{step}/policy.onnx"
        model = onnx.load(path)
        meta = {p.key: p.value for p in model.metadata_props}
        policies.append(dict(step=step, sha256=digest(path), yaw=meta["anchor_ori_yaw_align"],
                             width=model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value,
                             library=meta["motion_sha256"]))
    return dict(recipe={n: m["recipe"][n] for n in spec if n != "iterations"},
                iterations=args["iterations"], seed=args["seed"], changed_sources=diff,
                manifest_sha256=digest(src / "manifest.json"), policies=policies)


def collect(root, dest):
    traces = {}
    for key in KEYS:
        for clip, suite in FOCUS.items():
            for r in read(root / "evaluation" / key / suite / "frames.csv.gz"):
                if r["clip"] == clip:
                    name = f"e4/{key}/{clip}/{r['delay_ms']}/{r['backend']}"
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
    result.update(yaw_max_deg=max(errors), aligned_xy_rmse_cm=100*math.sqrt(mean(sq)))
    assert sum(e > 90 for e in errors) == result["over90_steps"]
    assert all(math.isfinite(v) for v in result.values())
    return result


def comparisons(records, out):
    traces = compressed(records / "roots.json.gz")
    detail, comparison = [], []
    ref = compressed(PREV / "e3-roots.json.gz")["refs"]
    for phase, folder in (("e2", HERE.parent / "e2"), ("e3", PREV), ("e4", out)):
        if phase != "e4":
            old = compressed(PREV / f"{phase}-roots.json.gz")
            assert old["refs"] == ref
            traces.update(old["traces"])
        trials = read(folder / "trials.csv")
        for key in KEYS if phase == "e4" else ["C-42", "C-123"]:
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
                        group.append(d)
                        detail.append(dict(phase=phase, key=key, clip=clip, delay=delay, backend=bk,
                                           **{k: round(v, 6) for k, v in d.items()}))
                    for field in ("body_cm", "world_cm", "aligned_cm", "yaw_mae_deg", "aligned_xy_rmse_cm"):
                        line[bk+"_"+field] = round(mean(g[field] for g in group), 6)
                    line[bk+"_yaw_max_deg"] = round(max(g["yaw_max_deg"] for g in group), 6)
                    line[bk+"_over90_steps"] = sum(g["over90_steps"] for g in group)
                comparison.append(line)
    assert len(detail) == 96 and len(comparison) == 16
    write(out / "heading.csv", detail)
    write(out / "comparison.csv", comparison)


def check_cpu(records):
    assert digest(records / "cpu.json") == (REPO / "configs/e4-cpu.sha256").read_text().strip()
    data = load(records / "cpu.json")
    assert set(data) == {"Y", "YL", "V1", "E2-C"}
    for arm, t in data.items():
        mode = "none" if arm in ("Y", "YL") else "current"
        assert t["mode"] == mode and t["width"] == 944
        assert len(t["gate"]) == 15 and [c["yaw_deg"] for c in t["checks"]] == [0, 30, -90, 163]
        assert all(0 <= c["obs_max_abs"] < 1e-5 for c in t["gate"] + t["checks"])
        for c in t["checks"]:
            expected = -c["yaw_deg"] if mode == "none" else 0.
            assert abs(math.radians(c["observed_deg"]-expected)) < 1e-5
            assert c["training_max_abs"] < 1e-5


def regenerate(records, out):
    check_cpu(records)
    matrix, meta = load(records / "matrix.json"), load(records / "contracts.json")
    assert matrix["split_sha256"] == PLAN["split_sha256"] and matrix["priority"] == PLAN["priority"]
    assert matrix["keys"] == KEYS and set(meta) == set(KEYS)
    seal = tables(records, out, "e4")
    candidates = []
    for key in KEYS:
        lock = load(out / "raw" / key / "selection.json")
        arm, seed = key.split("-")
        info = meta[key]
        assert dict(info["recipe"], iterations=info["iterations"]) == PLAN["arms"][arm]
        args = matrix["settings"][arm]
        assert int(args[args.index("--iterations")+1]) == info["iterations"]
        assert info["seed"] == int(seed) and info["changed_sources"] == ["rl/tasks/supermimic/configs/train_cfg.py"]
        for t, p in zip(lock["candidates"], info["policies"], strict=True):
            assert (t["step"], t["sha256"]) == (p["step"], p["sha256"])
            assert p["width"] == 944 and p["yaw"] == "none" and p["library"] == lock["training_sha256"]
            candidates.append(dict(key=key, selected=t == lock["selected"], **t))
    assert len(candidates) == 50
    write(out / "candidates.csv", candidates)
    comparisons(records, out)
    return seal


def export(root):
    dest = root / "report"
    dest.mkdir()
    pack(root, dest)
    shutil.copyfile(root / "cpu.json", dest / "cpu.json")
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
    print("Verified CPU parity, split, 50 candidates, four locks, 144 pairs and 96 heading traces")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "export":
        export(Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE)
