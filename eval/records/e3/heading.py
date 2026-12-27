"""Extract only root XY and yaw. Recompute the two signed displacements without NumPy."""
import csv
import gzip
import json
import math
import sys
from pathlib import Path
from statistics import mean

FOCUS = {"02_slow_walk": "base", "h04_run": "held"}


def yaw(q):
    w, x, y, z = map(float, q)
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def xyh(row):
    return [float(row["root_"+k]) for k in "xy"] + [yaw([row["rot_"+k] for k in "wxyz"])]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def motion(points, ref):
    assert len(points) == len(ref) == 201
    dx, dy = (ref[-1][i] - ref[0][i] for i in (0, 1))
    length = math.hypot(dx, dy)
    axis = math.atan2(dy, dx)
    local, side, corrected = [], [], []
    for i, (p, q) in enumerate(zip(points, points[1:])):
        a = p[2] + wrap(q[2]-p[2])/2
        b = ref[i][2] + wrap(ref[i+1][2]-ref[i][2])/2
        x, y = q[0]-p[0], q[1]-p[1]
        local.append(x*math.cos(a)+y*math.sin(a))
        side.append(y*math.cos(a)-x*math.sin(a))
        corrected.append(local[-1]*math.cos(b-axis)-side[-1]*math.sin(b-axis))
    errors = [abs(math.degrees(wrap(p[2]-q[2]))) for p, q in zip(points[1:], ref[1:])]
    return dict(target_cm=length*100, body_cm=100*sum(local), lateral_cm=100*sum(side),
                world_cm=100*((points[-1][0]-ref[0][0])*dx+(points[-1][1]-ref[0][1])*dy)/length,
                aligned_cm=100*sum(corrected), yaw_mae_deg=mean(errors),
                over90_steps=sum(a > 90 for a in errors))


def rows(data):
    for name, seq in data["traces"].items():
        phase, key, clip, delay, bk = name.split("/")
        ref = data["refs"][clip]
        yield dict(phase=phase, key=key, clip=clip, delay=int(delay), backend=bk,
                   **motion([ref[0], *seq], ref))


def extract(root, phase):
    import numpy as np
    refs, traces = {}, {}
    dist = []
    frozen = root.parent / "stage4-1ae55bd/refs/h04_run.npz"
    for p in [*sorted((root / "refs").glob("*.npz")), frozen, root / "probe/refs/probe.npz"]:
        with np.load(p) as f:
            points = [[float(x), float(y), yaw(q)] for (x, y), q in
                      zip(f["body_pos_w"][:, 0, :2], f["body_quat_w"][:, 0], strict=True)]
            peak = max(math.hypot(x, y) for x, y in f["body_lin_vel_w"][:, 0, :2])
        if p.stem in FOCUS or p.stem == "probe":
            refs[p.stem] = points
        d = motion(points, points)
        group = ("test" if p == frozen else "probe" if p.stem == "probe"
                 else "E2" if int(p.stem[:2]) <= 23 else "added")
        dist.append(dict(group=group, clip=p.stem, net_cm=d["target_cm"], peak_m_s=peak,
                         body_cm=d["body_cm"], turn_deg=sum(math.degrees(wrap(q[2]-t[2]))
                                                            for t, q in zip(points, points[1:]))))
    if phase == "e2":
        with (root / "probe/frames.csv").open() as f:
            traces["e3/probe/probe/24/mj"] = [[float(t[5]), float(t[6]), yaw(t[11:15])] for t in csv.reader(f)]
    folder = root.parent / phase
    keys = ["C-42", "C-123"] if phase == "e2" else json.loads((root / "matrix.json").read_text())["keys"]
    for key in keys:
        for clip, suite in FOCUS.items():
            with gzip.open(folder / "evaluation" / key / suite / "frames.csv.gz", "rt") as f:
                for r in csv.DictReader(f):
                    if r["clip"] != clip:
                        continue
                    name = f"{phase}/{key}/{clip}/{r['delay_ms']}/{r['backend']}"
                    seq = traces.setdefault(name, [])
                    assert int(r["step"]) == len(seq)+1
                    seq.append(xyh(r))
    assert len(traces) == len(keys)*12 + (phase == "e2")
    data = dict(refs=refs, traces=traces, distribution=dist)
    with (root / f"{phase}-roots.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
    for r in rows(data):
        if r["delay"] == 24:
            print(r["key"], r["clip"], r["backend"], *[round(r[k], 2) for k in
                  ("body_cm", "world_cm", "aligned_cm", "yaw_mae_deg")])


if __name__ == "__main__":
    extract(Path(sys.argv[1]), sys.argv[2])
