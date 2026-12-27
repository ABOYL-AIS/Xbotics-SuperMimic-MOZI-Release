"""Render only values from the verified comparison table."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, BLUE, GREEN, LIGHT = "#16324e", "#245aa1", "#007668", "#8299ae"


def draw(folder):
    with (folder / "comparison.csv").open() as f:
        rows = sorted((r for r in csv.DictReader(f) if r["clip"] == "h04_run"),
                      key=lambda r: (int(r["key"].split("-")[1]), r["phase"], r["key"]))
    assert len(rows) == 8
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11,
                         "text.color": INK, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), dpi=120, gridspec_kw={"width_ratios": [.8, 1, 1]})
    fig.subplots_adjust(left=.118, right=.965, wspace=.19, top=.78, bottom=.19)
    fig.text(.036, .91, "偏航反馈能让跑转沿目标方向前进吗？", fontsize=23, weight="bold")
    fig.text(.036, .85, "C 使用当前朝向对齐。Y 保留真实偏航差，YL 另增网络容量和训练步数。", fontsize=14)
    y = [0, 1, 2, 3, 4.55, 5.55, 6.55, 7.55]
    for ax, title in zip(axes, ("全卷双端达标（对 / 36）", "跑步 · 目标方向投影（cm）", "跑步 · 偏航绝对误差均值（度）")):
        ax.set_title(title, loc="left", pad=18, weight="bold", fontsize=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(8.15, -.6)
        ax.set_yticks([])
        ax.axhline(3.775, color="#b3c5d3", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e6ecf2")
    axes[0].set_yticks(y, [r["phase"].upper()+"  "+r["key"] for r in rows])
    axes[0].set_xlim(0, 41)
    axes[0].set_xticks([0, 12, 24, 36])
    bars = axes[0].barh(y, [int(r["success"]) for r in rows], height=.53,
                        color=[INK if r["phase"] == "e4" else LIGHT for r in rows])
    axes[0].bar_label(bars, padding=5)
    for ax, field in zip(axes[1:], ("world_cm", "yaw_mae_deg")):
        vals = [float(r[b+"_"+field]) for b in ("mj", "mx") for r in rows]
        if field == "world_cm":
            ax.set_xlim(min(-60, min(vals)-22), max(96, max(vals)+22))
            ax.axvline(0, color=INK, lw=1)
            ax.axvline(82.33, color="#ae5820", ls="--", lw=1.4)
        else:
            ax.set_xlim(0, max(vals)+24)
        for bk, dy, color in (("mj", -.17, BLUE), ("mx", .17, GREEN)):
            bars = ax.barh([i+dy for i in y], [float(r[bk+"_"+field]) for r in rows], height=.27, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    fig.legend(handles=[Line2D([0], [0], lw=7, color=c, label=s) for c, s in ((BLUE, "MuJoCo"), (GREEN, "MotrixSim"))],
               loc="lower right", bbox_to_anchor=(.97,.84), ncol=2, frameon=False)
    fig.text(.036, .098, "右两图为 h04_run 三档延迟的均值。橙色虚线为参考净位移 +82.33 cm。负值表示末端位置沿目标反方向偏移。")
    fig.text(.036, .048, "每个种子单独列出。E2 使用 23 条动作，E3 和 E4 使用同一套 29 条动作。全卷含 15 对基础、12 对留出和 9 对真人视频参考。", color="#556c80")
    with (folder / "matrix.png").open("xb") as f:
        fig.savefig(f, format="png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
