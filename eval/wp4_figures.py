"""Rebuild the two quantitative figures from the archived CSVs alone."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, LIGHT = "#142f4b", "#425970", "#edf3f7"
TEAL, BLUE, RUST = "#00756c", "#2860ad", "#b44524"
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def canvas(label, title, sub):
    fig = plt.figure(figsize=(14, 7.6), dpi=140)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def text(x, y, s, size=13, color=INK, bold=False):
        ax.text(
            x, y, s, va="center", fontsize=size, color=color, weight="bold" if bold else "normal"
        )

    text(0.04, 0.947, label, 12, TEAL, True)
    text(0.04, 0.874, title, 23, INK, True)
    text(0.04, 0.805, sub, 13, MUTED)
    return fig, ax, text


def bar(ax, x, y, width, ratio, color):
    assert 0 <= ratio <= 1
    for factor, fill in ((1, "#dae5ed"), (ratio, color)):
        ax.add_patch(Rectangle((x, y - 0.010), width * factor, 0.020, color=fill, lw=0))


def finish(fig, path):
    fig.canvas.draw()
    for t in fig.axes[0].texts:
        box = t.get_window_extent()
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    fig.savefig(path)
    plt.close(fig)


def mechanism(folder):
    rows = read(folder / "probe/servo.csv")
    errors = {
        (r["version"], r["clip"], r["pair"]): float(r["xy_mm"])
        for r in read(folder / "probe/forecast.csv")
        if r["h"] == "16"
    }
    fig, ax, t = canvas(
        "01   /   MOZI     ·     L2     /     同动作开环诊断",
        "慢走时，世界模型的位移误差大于两引擎之差",
        "前两列为第 16 步水平位置 RMSE，均以 MuJoCo 为参照，横条满格为 45 mm。后两列来自 MuJoCo 闭环。",
    )
    for x, s, c in [
        (0.04, "动作", INK),
        (0.209, "世界模型  /  mm", RUST),
        (0.464, "MotrixSim  /  mm", BLUE),
        (0.707, "力矩触限  /  轴次", INK),
        (0.864, "足滑  /  cm/s", INK),
    ]:
        t(x, 0.712, s, 13, c, True)
    for i, r in enumerate(rows):
        v, clip = r["version"], r["clip"]
        y = 0.625 - i * 0.072 - (0.035 if i >= 3 else 0)
        name = {"01_stand": "站立", "02_slow_walk": "慢走", "h04_run": "跑转"}[clip]
        if name == "慢走":
            ax.add_patch(Rectangle((0.03, y - 0.033), 0.94, 0.066, color="#e7f5f1", lw=0))
        t(0.04, y, v.upper() + (" *   " if v == "v1" else "     ") + name, 14, INK, True)
        for x, src, c in [
            (0.209, "warm-mj" if v == "v1" else "expanded-mj", RUST),
            (0.464, "mx-mj", BLUE),
        ]:
            value = errors[v, clip, src]
            bar(ax, x, y, 0.149, value / 45, c)
            t(x + 0.16, y, f"{value:.2f}", 14, c, True)
        t(0.708, y, f"{r['torque_hits']} / {int(r['torque_total']):,}", 14)
        t(0.879, y, f"{100 * float(r['slip_m_s']):.2f}", 14)
    t(
        0.04,
        0.135,
        "*  V1 采用冻结策略后预热的代理世界模型，V2 采用同期模型。误差不可相加。",
        12,
        MUTED,
    )
    t(
        0.04,
        0.078,
        "延迟 24 ms。站立、慢走各 12 窗，跑转取前 0.8 秒内 4 个重叠窗。足滑按足底接触点的水平速率平均。",
        12,
        MUTED,
    )
    finish(fig, folder / "mechanism.png")


def tradeoff(folder):
    data = read(folder / "summary.csv")
    fig, ax, t = canvas(
        "02   /   MOZI     ·     L4     /     第 2,048 次快照",
        "缩短想象视界后，存活和跟踪如何变化？",
        "每行汇总 27 个固定工况。末两列为各自动作在三个延迟下的水平 RMSE 均值，单位 cm，包含跌倒后帧。",
    )
    for x, label in [
        (0.04, "引擎"),
        (0.20, "策略"),
        (0.315, "存活 / 27"),
        (0.54, "达标 / 27"),
        (0.771, "基础慢走"),
        (0.883, "留出行走"),
    ]:
        t(x, 0.704, label, 13, INK, True)
    for i, engine in enumerate(("mj", "mx")):
        y = 0.625 - i * 0.255
        t(0.04, y, ["MuJoCo", "MotrixSim"][i], 15, INK, True)
        for j, version in enumerate(("v1", "h16", "h8")):
            z = y - j * 0.073
            pair = [r for r in data if r["engine"] == engine and r["version"] == version]
            assert [r["suite"] for r in pair] == ["base", "held"]
            if j == 0:
                ax.add_patch(Rectangle((0.18, z - 0.033), 0.785, 0.066, color=LIGHT, lw=0))
            t(0.20, z, ["V1", "H = 16", "H = 8"][j], 14, INK, True)
            for x, key, c in [(0.315, "survived", BLUE), (0.54, "success", TEAL)]:
                n = sum(int(r[key]) for r in pair)
                bar(ax, x, z, 0.142, n / 27, c)
                t(x + 0.153, z, str(n), 15, c, True)
            for k, r in enumerate(pair):
                t(0.777 + 0.112 * k, z, f"{float(r['walk_xy_cm']):.2f}", 14, INK)
    t(
        0.04,
        0.125,
        "达标须存活 4 秒，且三维根位置 RMSE ≤ 8 cm、19 轴 RMSE ≤ 0.30 rad。水平误差仅作诊断。",
        12,
        MUTED,
    )
    t(
        0.04,
        0.068,
        "V1 为历史基线。H = 16 与 H = 8 从相同初始权重各训练一次，使用相同种子。两次训练无法估计跨种子方差。",
        12,
        MUTED,
    )
    finish(fig, folder / "tradeoff.png")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    mechanism(root)
    tradeoff(root)
