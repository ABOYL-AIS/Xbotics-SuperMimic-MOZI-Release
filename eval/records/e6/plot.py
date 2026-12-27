"""Render all locked seeds in the same order as comparison.csv."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, MUTED, TEAL, RUST = "#152f49", "#45637b", "#006e63", "#aa451b"


def draw(folder):
    with (folder/"comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==16
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "text.color":INK, "font.size":12})
    fig = plt.figure(figsize=(16,10), dpi=120, facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis("off")
    def label(x,y,text,size=12,**kw):
        ax.text(x,y,text,fontsize=size,va="center",**kw)
    label(4,94,"重选快照与调整奖励，哪一步改善了跑转和舞蹈？",22,weight="bold")
    label(4,88.8,"左侧按双端同时达标计数，跑转四列为两引擎 × 三档延迟的均值。每一行固定一个种子。",13,color=MUTED)
    headers = ["配方与种子","全卷 /36","舞蹈 /3","跑转 /3","1.28 s 落后","末端投影","单轴 RMSE","三维根 RMSE","双肘占比"]
    xs = [4,23,31.5,40,50,60,70,81,92]
    for i,h in enumerate(headers):
        label(xs[i],82.8,h,12,weight="bold",ha="center" if i else "left")
    ax.plot([4,96],[80,80],color=INK,lw=1)
    for i,r in enumerate(rows):
        y = 77.8-i*4.09
        if i//2%2==0:
            ax.add_patch(Rectangle((3,y-2.04),94,4.09,color="#f1f5f8",lw=0))
        if i in (8,12):
            ax.plot([3,97],[y+2.04]*2,color="#698aa3",lw=1)
        phase = "E5 重选" if r["phase"]=="reselect" else r["phase"].upper()
        label(xs[0],y,phase+"   "+r["key"],12,weight="bold" if i>=8 else "normal")
        for j,k in enumerate(("success","dance","run"),1):
            value = int(r[k])
            color = TEAL if value==(36 if j==1 else 3) else RUST if value==0 else INK
            label(xs[j],y,str(value),13,color=color,ha="center",weight="bold")
        for j,k in enumerate(("lag_128_cm","world_cm","axis_rmse_cm","root_rmse_cm","elbow_pct"),4):
            v = float(r[k])
            label(xs[j],y,f"{v:.1f}%" if j==8 else f"{v:.2f}",12,ha="center")
    label(4,9,"跑转距离和误差单位为 cm，落后为正，目标投影为 +82.33 cm。达标按每端三维根 RMSE ≤ 8 cm、关节 RMSE ≤ 0.30 rad 且存活判定。",11)
    label(4,5,"双肘占比为舞蹈中左右肘的平方误差占全部 19 关节平方误差的比例。E5 重选复用原训练，只改变基础集选模顺序。",11,color=MUTED)
    with (folder/"matrix.png").open("xb") as f:
        fig.savefig(f,format="png")


if __name__=="__main__":
    draw(Path(sys.argv[1]))
