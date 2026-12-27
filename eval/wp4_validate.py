"""CPU-only cross-check from native logs, including signed progress along the reference."""

import csv
import gzip
import sys
from pathlib import Path

import numpy as np


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return list(csv.DictReader(f))


def check(folder):
    forecasts = read(folder / "forecast.csv")
    rows = []
    for s in read(folder / "servo.csv"):
        v, clip = s["version"], s["clip"]
        name = f"{v}-{clip}"
        raw = read(folder / f"{name}-servo.csv.gz")
        n = int(s["steps"])
        assert len(raw) == 1000
        part = raw[: 5 * n]
        tau = np.array([list(map(float, list(r.values())[4:])) for r in part])
        assert tau.shape == (5 * n, 19)
        with np.load(folder / f"{name}.npz") as d:
            lo, hi = d["limits"].T
            assert np.count_nonzero((tau <= lo) | (tau >= hi)) == int(s["torque_hits"])
            slip = sum(float(r["sum_speed_m_s"]) for r in part) / sum(
                int(r["points"]) for r in part
            )
            np.testing.assert_allclose(slip, float(s["slip_m_s"]), rtol=1e-10)
            for r in forecasts:
                if (v, clip) != (r["version"], r["clip"]):
                    continue
                h = int(r["h"])
                a, b = r["pair"].split("-")
                delta = d[a][:, h - 1].astype(float) - d[b][:, h - 1]
                assert len(delta) == int(r["windows"])
                xor = np.count_nonzero(d[a + "_hits"][:, :h] != d[b + "_hits"][:, :h])
                assert xor == int(r["xor"]) and int(r["foot_steps"]) == 2 * h * len(delta)
                np.testing.assert_allclose(
                    [
                        1000 * np.linalg.norm(delta[:, :2]) / np.sqrt(len(delta)),
                        np.linalg.norm(delta[:, 7:26]) / np.sqrt(19 * len(delta)),
                    ],
                    [float(r["xy_mm"]), float(r["joint_rad"])],
                    rtol=1e-7,
                )
            if clip == "01_stand":
                continue
            starts = d["starts"]
            origin = d["states"][starts, :2]
            target = d["target"].astype(float)
            for h in (8, 16):
                goal = target[starts + h] - target[starts]
                distance = np.linalg.norm(goal, axis=1)
                assert distance.min() > 1e-6
                u = goal / distance[:, None]
                for i, step in enumerate(starts):
                    line = dict(version=v, clip=clip, start=step, h=h, goal_mm=1000 * distance[i])
                    for label, key in (
                        ("mj", "mj"),
                        ("mx", "mx"),
                        ("wm", "warm" if v == "v1" else "expanded"),
                    ):
                        line[label + "_mm"] = 1000 * (d[key][i, h - 1, :2] - origin[i]) @ u[i]
                    rows.append(line)
    assert len(rows) == 64 and len(forecasts) == 210
    with (folder / "progress.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
