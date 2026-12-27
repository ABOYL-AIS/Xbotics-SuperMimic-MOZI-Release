"""Render the E2 plot from the checked summary. No plotting dependency for verification."""
import sys
from pathlib import Path

from e1_report import BLUE, GREEN, GRAY, canvas, read


def render(folder):
    rows = read(folder / "summary.csv")
    keys = [r["key"] for r in rows if r["suite"] == "all"]
    keys.sort(key=lambda k: (int(k.split("-")[1]), k[0]))
    summary = {(r["key"], r["suite"]): r for r in rows}
    fig, axes = canvas("扩大到 23 条训练动作后，两种奖励的双引擎表现",
                       "E2    /    A 原奖励，C 增加前进速度项    /    同一种子相邻排列    /    仅按 15 场基础集锁模")
    for ax, suite, title, n, ticks in (
        (axes[0], "all", "全部 36 对", 36, range(0, 37, 6)),
        (axes[1], "held", "其中，未参与训练的 LAFAN1 留出 12 对", 12, range(0, 13, 2)),
    ):
        ax.set_title(title, loc="left", weight="bold", pad=18)
        ax.set_yticks(range(len(keys)), keys)
        for field, dy, color in (("both_survived", -.17, BLUE), ("both_success", .17, GREEN)):
            vals = [int(summary[k, suite][field]) for k in keys]
            bars = ax.barh([i + dy for i in range(len(keys))], vals, height=.29, color=color)
            ax.bar_label(bars, padding=5)
        ax.set_xticks(ticks)
        ax.set_xlim(0, 1.12*n)
        ax.invert_yaxis()
    fig.text(.045, .103, "蓝色为两端均存活的对数，绿色为两端均达标的对数。达标要求存活且关节 RMSE ≤ 0.30 rad、根位置 RMSE ≤ 0.08 m。")
    fig.text(.045, .048, "每个策略独立回放基础 15 对、留出 12 对和真人视频 9 对。每条参考动作测试 16、24、32 ms 三种延迟。", color=GRAY)
    path = folder / "matrix.png"
    with path.open("xb") as f:
        fig.savefig(f, format="png")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
