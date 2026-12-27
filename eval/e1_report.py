"""Offline verification and plots. Source records are always read-only."""
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

from e1_rules import ARMS, SEEDS, SLOW, choose

BLUE, GREEN, GRAY, INK = "#28569b", "#007369", "#688097", "#173451"


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canvas(title, sub):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                         "font.size": 12, "text.color": INK, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=120)
    fig.subplots_adjust(left=.115, right=.955, top=.73, bottom=.20, wspace=.38)
    fig.text(.045, .90, title, fontsize=22, weight="bold")
    fig.text(.045, .83, sub, fontsize=13)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2eaf1")
    return fig, axes


def cpu(src, out):
    frames, rows = read(src / "steps.csv.gz"), read(src / "ledger.csv")
    assert len(frames) == 2800 and len(rows) == 14
    for r in rows:
        group = [t for t in frames if (t["clip"], t["case"]) == (r["clip"], r["case"])]
        assert [int(t["step"]) for t in group] == list(range(1, 201))
        for k, field in (("old", "old"), ("real_extra", "extra"), ("bptt_new", "new")):
            assert abs(sum(float(t[k]) for t in group) - float(r[field])) < 1e-6
        for t in group:
            delta = float(t["bptt_new"]) - float(t["old"])
            assert abs(delta - float(t["real_extra"])) < 1e-7
            if r["clip"] == "01_stand":
                assert delta == 0
    stats = []
    tests = {arm: json.loads((src / f"cpu_{arm}.json").read_text()) for arm in ARMS}
    tests["v1"] = tests["A"]["v1"]
    for arm, test in tests.items():
        assert test["width"] == (946 if arm in ("B", "D") else 944)
        assert len(test["gate"]) == 15 and len(test["checks"]) == 3
        stats.append(dict(arm=arm, width=test["width"],
                          obs=max([r["obs_max_abs"] for r in test["gate"]] + [r["obs"] for r in test["checks"]]),
                          action=max([r["action_max_abs"] for r in test["gate"]] + [r["action"] for r in test["checks"]]),
                          training=max(r["training"] for r in test["checks"])))
        assert max(stats[-1][k] for k in ("obs", "action", "training")) <= 1e-4
    write(out / "interfaces.csv", stats)
    slow = {r["case"]: r for r in rows if r["clip"] == SLOW}
    fig, axes = canvas("同一批慢走轨迹，加入前进速度奖励后会怎样？",
                       "CPU 预验   /   24 ms 延迟   /   每段 4 秒累计回报   /   蓝色为原公式，绿色为加入速度项")
    for ax, names, labels, title, limit in (
        (axes[0], ["ideal", "no_xy", "freeze"], ["理想慢走", "步态去平移", "冻结首姿"], "01    运动学对照", 43),
        (axes[1], ["e0", "v1", "stand_mj", "v2"], ["E0 满配", "V1 慢走", "站立回放", "V2 慢走"], "02    MuJoCo 冻结回放", 28),
    ):
        ax.set_title(title, loc="left", weight="bold", pad=18)
        ax.set_yticks(range(len(names)), labels)
        for key, offset, color in (("old", -.18, BLUE), ("new", .18, GREEN)):
            bars = ax.barh([i+offset for i in range(len(names))], [float(slow[n][key]) for n in names],
                           height=.30, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=11)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
    ratio = [100*float(slow["no_xy"][k])/float(slow["ideal"][k]) for k in ("old", "new")]
    fig.text(.045, .103, f"去平移步态与理想慢走的回报比从 {ratio[0]:.1f}% 降至 {ratio[1]:.1f}%。站立目标的 1,400 个控制步回报均不变。")
    fig.text(.045, .048, "站立回放指 V1 站立轨迹按慢走目标计分。两图量程不同。这里只重算奖励，未用训练结果判断前进能力。", color=GRAY)
    fig.savefig(out / "ledger.png")


def suite_rows(folder, suite, selected, key, *, include_fall=False):
    pair = json.loads((folder / "paired.json").read_text())
    assert pair["policy_sha256"] == selected["sha256"]
    assert pair["rules"]["success_root_rmse_m"] == .08 and pair["rules"]["success_joint_rmse_rad"] == .30
    trials = pair["trials"]
    assert len(trials) == {"base": 15, "held": 12, "video": 9}[suite]
    endpoints = {(r["clip"], int(r["delay_ms"]), r["backend"]): r for r in read(folder / "frames.csv.gz")
                 if int(r["step"]) == 200}
    target = json.loads((folder / "targets.json").read_text())
    for t in trials:
        clip, delay = t["clip"], t["delay_ms"]
        row = dict(key=key, suite=suite, clip=clip, delay=delay)
        start, end = target[clip]
        dx, dy = (e-s for s, e in zip(start, end))
        norm = math.hypot(dx, dy)
        for bk in ("mj", "mx"):
            p = endpoints.pop((clip, delay, bk))
            row[bk+"_cm"] = 100*((float(p["root_x"])-start[0])*dx + (float(p["root_y"])-start[1])*dy)/norm if norm > 1e-6 else ""
            for field in ("survived", "success", "root_rmse_m", "joint_rmse_rad"):
                row[bk+"_"+field] = t[bk][field]
            if include_fall:
                row[bk+"_first_fall_s"] = t[bk]["first_fall_s"]
        for field in ("survived", "success"):
            x, y = row["mj_"+field], row["mx_"+field]
            row["both_"+field] = x and y
            row["agree_"+field] = x == y
        yield row
    assert not endpoints


def matrix_tables(src, out):
    locked = {name: h for h, name in (s.split() for s in (src / "locked.sha256").read_text().splitlines())}
    assert len(locked) == 8
    details, sums = [], []
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{arm}-{seed}"
            folder = src / key
            lock = folder / "selection.json"
            assert digest(lock) == locked[key+"/selection.json"]
            pick = json.loads(lock.read_text())
            assert (pick["arm"], pick["seed"]) == (arm, seed)
            assert digest(folder / "base.csv") == pick["base_sha256"]
            rank = choose(read(folder / "base.csv"))
            assert all(pick[k] == rank[k] for k in rank)
            sel = rank["selected"]
            trials = [r for suite in ("base", "held", "video")
                      for r in suite_rows(folder / suite, suite, sel, key)]
            details.extend(trials)
            for suite in ("base", "held", "video", "slow", "all"):
                part = [r for r in trials if suite == "all" or r["suite"] == suite or
                        (suite == "slow" and r["clip"] == SLOW)]
                sums.append(dict(key=key, suite=suite, step=sel["step"], n=len(part),
                                 **{k: sum(t[k] for t in part) for k in ("both_survived", "both_success", "agree_survived", "agree_success")},
                                 **{k: mean(t[k] for t in part) if suite == "slow" else "" for k in ("mj_cm", "mx_cm")}))
    write(out / "trials.csv", details)
    write(out / "summary.csv", sums)
    return sums


def matrix(src, out):
    sums = matrix_tables(src, out)
    fig, (a, b) = canvas("慢走进度与双端通过数", "每个种子单独列出   /   左图为三档延迟的平均有符号位移   /   右图为 36 对同卷")
    for ax, suite, fields, title in ((a, "slow", ("mj_cm", "mx_cm"), "慢走前进距离（cm）"),
                                     (b, "all", ("both_survived", "both_success"), "双端同时满足的场次")):
        rows = [r for r in sums if r["suite"] == suite]
        ax.set_yticks(range(8), [r["key"] for r in rows])
        ax.set_title(title)
        for k, sign, color in zip(fields, [-1, 1], [BLUE, GREEN]):
            bars = ax.barh([i+sign*.18 for i in range(8)], [r[k] for r in rows], height=.32, color=color)
            ax.bar_label(bars, fmt="%.2f" if ax == a else "%d", padding=3, fontsize=10)
        ax.margins(x=.26, y=.03)
        ax.invert_yaxis()
    fig.text(.045, .09, "左图蓝色为 MuJoCo，绿色为 MotrixSim，跌倒后的末端位移也计入。右图蓝色为存活，绿色为达标。")
    fig.savefig(out / "matrix.png")


if __name__ == "__main__":
    mode, src, dest = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if dest == src or src in dest.parents:
        raise ValueError("Use a fresh directory outside the archive")
    dest.mkdir(parents=True, exist_ok=False)
    {"cpu": cpu, "matrix": matrix}[mode](src, dest)
