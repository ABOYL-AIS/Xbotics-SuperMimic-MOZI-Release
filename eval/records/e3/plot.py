"""Plot paired successes and signed h04_run displacement. Verification is separate."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, GREEN, BLUE = "#173451", "#007369", "#28569b"


def draw(path):
    with (path / "comparison.csv").open() as f:
        rows = sorted((r for r in csv.DictReader(f) if r["clip"] == "h04_run"),
                      key=lambda r: (int(r["key"].split("-")[1]), r["phase"], r["key"]))
    assert len(rows) == 6
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11,
                         "text.color": INK, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.6), dpi=120, gridspec_kw={"width_ratios": [.85, 1, 1]})
    fig.subplots_adjust(left=.115, right=.97, wspace=.22, top=.75, bottom=.22)
    fig.text(.035, .91, "跑转时，沿机头前进与沿目标前进是否一致？", fontsize=22, weight="bold")
    fig.text(.035, .845, "E2 使用 23 条动作，E3 使用 29 条。C 为世界系速度投影，H 为机体系速度与偏航速率匹配。", fontsize=13)
    y = [0, 1, 2, 3.6, 4.6, 5.6]
    vals = [float(r[b+"_"+f]) for r in rows for b in ("mj", "mx") for f in ("body_cm", "world_cm")]
    low = min(-50, min(vals)-20)
    high = max(102, max(vals)+20)
    for ax, title in zip(axes, ("双端达标（对 / 36）", "跑步 · 机头前向累计（cm）", "跑步 · 世界系目标投影（cm）")):
        ax.set_title(title, loc="left", pad=18, weight="bold", fontsize=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(6.2, -.6)
        ax.set_yticks([])
        ax.axhline(2.8, color="#c8d4df", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ebf2")
    axes[0].set_yticks(y, [r["phase"].upper()+"  "+r["key"] for r in rows])
    axes[0].set_xlim(0, 41)
    axes[0].set_xticks([0, 12, 24, 36])
    bars = axes[0].barh(y, [int(r["success"]) for r in rows], height=.53,
                        color=["#869bad" if r["phase"] == "e2" else INK for r in rows])
    axes[0].bar_label(bars, padding=5)
    for ax, field in zip(axes[1:], ("body_cm", "world_cm")):
        ax.set_xlim(low, high)
        ax.axvline(0, color=INK, lw=1)
        for bk, offset, color in (("mj", -.17, BLUE), ("mx", .17, GREEN)):
            bars = ax.barh([i+offset for i in y], [float(r[bk+"_"+field]) for r in rows], height=.27, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    fig.legend(handles=[Line2D([0], [0], lw=7, color=c, label=s) for c, s in ((BLUE, "MuJoCo"), (GREEN, "MotrixSim"))],
               loc="lower right", bbox_to_anchor=(.98,.86), ncol=2, frameon=False)
    fig.text(.035, .117, "右两图为 h04_run 在 16、24、32 ms 下的均值。机头前向累计按逐步偏航积分，世界系投影沿参考起终点方向，目标 +82.33 cm。")
    fig.text(.035, .058, "两种子分别报告。留出跑步只用于归因与锁模后的回放，未参与训练或快照排名。", color="#556c80")
    with (path / "matrix.png").open("xb") as f:
        fig.savefig(f, format="png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
