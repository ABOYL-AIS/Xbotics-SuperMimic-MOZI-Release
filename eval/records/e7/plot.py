"""Draw paired counts and worst-end margins from the verified E7 comparison."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, TEAL, RUST = "#162e4a", "#46617c", "#00655c", "#9b361a"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(folder):
    data = rows(folder/"comparison.csv")
    run = rows(folder/"run.csv")
    assert len(data) == 10 and len(run) == 60
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "text.color":INK})
    fig = plt.figure(figsize=(16, 9), dpi=130, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0,100), ylim=(0,100))
    ax.axis("off")

    def text(x, y, value, size=12, *, color=INK, bold=False, left=False):
        ax.text(x, y, value, fontsize=size, color=color, va="center",
                ha="left" if left else "center", weight="bold" if bold else "normal")

    text(3,94,"E7   舞蹈、跑转和单腿能否由同一策略通过？",22,bold=True,left=True)
    text(3,88.6,"每行固定一个策略与种子。计数要求两端同时达标。余量取两端中较小值，负值表示超限。",13,color=MUTED,left=True)
    xs = [3,20,27,33.5,40,46.5,55,63,71,81,93]
    for x,t in ((12,"模型与选中迭代"),(36.5,"双端达标数"),(63,"跑转根误差余量  /  mm"),
                (81,"单腿  /  mm"),(93,"舞蹈  /  rad")):
        text(x,81.5,t,11,color=MUTED,bold=True)
    for i,t in enumerate(("配方与种子","步数","全卷 /36","舞蹈 /3","跑转 /3","单腿 /3",
                          "16 ms","24 ms","32 ms","24 ms","最差关节余量")):
        text(xs[i],77,t,11,bold=True,left=i==0)
    ax.plot([3,98],[74.5]*2,color=INK,lw=1)
    for i,r in enumerate(data):
        y = 71.75-i*5.5
        if i//2 % 2 == 0:
            ax.add_patch(Rectangle((2.5,y-2.75),96,5.5,color="#f0f5f9",lw=0))
        if i in (2,4,6):
            ax.plot([2.5,98.5],[y+2.75]*2,color="#8ba7bd",lw=.9)
        phase = "E5 重选" if r["phase"] == "reselect" else r["phase"].upper()
        text(xs[0],y,phase+"   "+r["key"],12,bold=i>=4,left=True)
        text(xs[1],y,str(int(r["step"])//1000)+"k")
        for j,k in enumerate(("success","dance","run","single"),2):
            value = int(r[k])
            color = TEAL if value==(36 if j==2 else 3) else RUST if value==0 else INK
            text(xs[j],y,str(value),13,color=color,bold=True)
        margins = []
        for delay in ("16","24","32"):
            pair = [float(t["margin_mm"]) for t in run if t["phase"]==r["phase"]
                    and t["key"]==r["key"] and t["delay"]==delay]
            assert len(pair)==2
            margins.append(min(pair))
        margins.extend([float(r["leg24_mm"]), .30-float(r["dance_max_rad"])])
        for j,value in enumerate(margins,6):
            ok = value >= 0
            ax.add_patch(Rectangle((xs[j]-(5.3 if j==10 else 3.8),y-2.1),
                                   10.6 if j==10 else 7.6,4.2,
                                   facecolor="#d9f1e9" if ok else "#fce6dc",lw=0))
            text(xs[j],y,f"{value:+.4f}" if j==10 else f"{value:+.2f}",11,color=TEAL if ok else RUST)
    text(3,15,"根余量 = 80 mm 减三维根 RMSE。舞蹈关节余量 = 0.30 rad 减三档、两端中最大的 19 关节 RMSE。",11,left=True)
    text(3,10.5,"余量列仅检查对应一项。各档还须通过另一项误差门槛且全程存活，按未舍入数值判定。单腿计数覆盖三档，余量只列 24 ms。",11,left=True)
    text(3,6,"E2-C 仅机载反馈，E4-YL 需可靠相对航向，E5 重选 PG 和 E7 需完整姿态及三维位置差或等效机体系投影。",11,left=True,color=MUTED)
    with (folder/"matrix.png").open("xb") as f:
        fig.savefig(f,format="png")
    plt.close(fig)


if __name__=="__main__":
    draw(Path(sys.argv[1]))
