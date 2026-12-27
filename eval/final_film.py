"""Silent stage master and review copy. Timing is integer frame arithmetic."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from wp3_film import (BG, DIM, FF, GOLD, INK, JADE, LINE, PANEL, SIZE, Image,
                      ImageDraw, imageio_ffmpeg, label, np)

# Shot, title, main caption, optional caption for a second, slower view.
STORY = [
    ("pulse", "换个引擎，MOZI 还能跟上吗？", "开环对拍   /   19 轴按名映射，髋部四项换序。两端施加同一组正弦力矩。", ""),
    ("slow", "V1    站得住，却迈不开", "慢走位置误差超过 8 cm。全卷 36 对工况中，V1 有 18 对在两端同时达标。", ""),
    ("fall", "V1    同一个弯，两次失衡", "只放前 2 秒   /   右侧先跌，左侧晚 13 步。上方 RMSE 仍按整场 200 步计算。", ""),
    ("back", "01    纯机载，跑向了反方向", "944 维   /   只有 IMU 和关节反馈。青点是参考，末端沿目标方向应推进 +82.33 cm。",
     "俯看路径   /   负值表示倒退。两端都撑过了 4 秒，位置误差却超过半米。"),
    ("yaw", "02    看准朝向，终于向前", "944 维   /   需要可靠的相对偏航，仍无水平位置反馈。两端末端都转为正值。",
     "俯看路径   /   方向对了，距离还差约 30 厘米。两端的整场根误差都超过 8 cm。"),
    ("pose", "03    看见位置差，追上弯道", "946 维   /   需要完整姿态和三维位置差，或等效机体系投影。两端跟踪达标。",
     "俯看路径   /   青点是参考。沿目标方向的末端投影，与整场三维根误差分开看。"),
    ("repeat", "03    换个种子，再跑一次", "种子 123 独立选模。同样的 24 ms 延迟，两端都向目标推进约 80 cm。",
     "三档是不同方案的对照。训练库、奖励和种子也有变化，不能把进步全归给传感器。"),
    ("walk", "慢走    这一次，迈出去了", "基础动作   /   相同延迟下，两端的整场根误差从 V1 的约 9 cm 降到 2 cm 以内。", ""),
    ("dance", "舞蹈    看两边的肘", "历史留出   /   相比重选 PG，PGA 把上肢关节奖励权重从 0.22 提到 0.55。",
     "换个角度看双肘   /   下方显示当前关节角。是否达标取决于全身 19 轴与根位置。"),
    ("peak", "急弯    误差最大的那一帧", "历史留出   /   延迟调至 32 ms。右侧第 61 步根误差达到 112.975 mm。",
     "慢放复核   /   右侧整场根 RMSE 为 55.222 mm。瞬时偏差可以超过 80 mm。"),
    ("arms", "真人参考    抬臂绕环", "视频经单目估计、缩幅和重定向。双窗显示机器人跟踪，V1 在这项曾有判定分歧。",
     "缩幅参考   /   两端 19 轴关节 RMSE 都在 0.07 rad 左右。这里没有给引擎排名。"),
    ("trunk", "真人参考    躯干绕环", "缩幅参考   /   躯干只保留根部偏航，前倾幅度和相机深度位移没有被完整保留。", ""),
    ("leg", "真人参考    单腿平衡", "缩幅参考   /   这组延迟下，种子 42 的旧 PG 曾因位置误差超标丢掉这一对。",
     "侧看支撑腿   /   这里只评机器人对缩幅参考的跟踪，未评估真人动作还原度。"),
]
BLUE = "#82BDFF"


def cuts():
    start = 0
    for i, (name, title, line, replay) in enumerate(STORY):
        for v, note in enumerate([line, replay] if replay else [line]):
            seconds = 4 if replay and not v else 8
            yield dict(name=name, view=v, start=start, end=start+seconds, title=title, note=note,
                       act=1 if i < 3 else 2 if i < 7 else 3,
                       steps=250 if not i else 100 if name == "fall" else 200,
                       speed=.125 if not i else .25 if name == "fall" else 4/seconds)
            start += seconds
    for name in ("score", "limits"):
        yield dict(name=name, act=4, start=start, end=start+8)
        start += 8


def heading(act, title, tag):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    for i in range(4):
        d.rectangle((48+i*378, 26, 417+i*378, 31), fill=JADE if i < act else LINE)
    chapter = ["开环与起点", "同一急弯", "全卷选段", "固定基准"][act-1]
    label(im, 48, 53, f"MOZI   /   SuperMimic      +      0{act}   {chapter}", 26, JADE, True)
    label(im, 1552, 53, tag, 25, DIM, True, right=True)
    label(im, 48, 110, title, 48, INK, True, 1110)
    return im


def closing(name):
    score = name == "score"
    title = "每个种子，独立跑完 36 对" if score else "满分的边界在哪里？"
    im = heading(4, title, "L4    /    MuJoCo   ×   MotrixSim     ·     16   /   24   /   32 ms")
    d = ImageDraw.Draw(im)
    if score:
        label(im, 48, 214, "双端同时达标     /     基础 15 对   +   历史留出 12 对   +   真人缩幅 9 对", 33, DIM)
        for i, (who, result, condition) in enumerate([
            ("E2-C", "30/36      33/36", "944 维    机载 IMU 与关节"),
            ("E4-YL", "33/36      30/36", "944 维    需可靠相对偏航"),
            ("E7-PGA", "36/36      36/36", "946 维    需全位姿反馈"),
            ("E7-PGAH", "36/36      36/36", "946 维    全位姿对照")]):
            y = 339+i*106
            d.rectangle((48, y, 1552, y+97), fill=PANEL if i != 2 else "#10423F")
            color = JADE if i == 2 else INK
            label(im, 74, y+27, who, 39, color, True)
            label(im, 405, y+27, result, 40, color, True)
            label(im, 912, y+31, condition, 32, INK)
        for x, heading_text in [(74, "单策略"), (405, "种子 42"), (586, "种子 123"), (912, "所需反馈")]:
            label(im, x, 284, heading_text, 26, DIM)
        foot = "每个种子单独选模，每份 ONNX 独立计分。没有拼接策略，也没有增加测试动作。"
    else:
        for i, (left, right, sub) in enumerate([
            ("200 步整场 RMSE", "根位置 ≤ 80 mm     /     关节 ≤ 0.30 rad", "还要全程站稳。4 份 E7 策略各测 36 对，逐场按未舍入值计分。"),
            ("E7 最小余量", "11.164 mm     /     0.02268 rad", "分别来自 PGA-42 舞蹈的 32 和 16 ms，均在 MuJoCo。"),
            ("瞬时偏差", "1,583 / 57,600 帧超过 80 mm", "峰值 112.975 mm。历史留出已参与诊断，基础动作入训。")]):
            y = 237+i*179
            d.line((48, y-16, 1552, y-16), fill=LINE, width=2)
            label(im, 48, y+20, left, 35, DIM, True)
            label(im, 470, y+11, right, 43, JADE if i != 2 else GOLD, True, 1075)
            label(im, 470, y+86, sub, 29, INK, width=1075)
        foot = "结论限于固定双引擎基准。全位姿依赖外部信息，持续漂移与真机均未验证。"
    label(im, 48, 815, foot, 33, INK, True, 1500)
    return im


def template(c, s):
    name = c["name"]
    pulse = name == "pulse"
    policy = "开环" if pulse else "V1" if s["phase"] == "v1" else s["phase"].upper()+"-"+s["key"]
    delay = "1 Hz" if pulse else str(s["delay"])+" ms"
    im = heading(c["act"], c["title"], f'L1   /   {policy}     ·     {s["clip"]}     /     {delay}     /     {c["speed"]:g}×')
    d = ImageDraw.Draw(im)
    for i, (engine, b, color) in enumerate([("MuJoCo", "mj", JADE), ("MotrixSim", "mx", BLUE)]):
        x = 48+760*i
        d.rectangle((x, 182, x+743, 237), fill=PANEL)
        label(im, x+16, 193, engine, 30, color, True)
        if pulse:
            val = "同指令    /    4 ms 物理步"
        else:
            a = s[b]
            val = f'整场 RMSE    根 {1000*a["root"]:.1f} mm    关节 {a["joint"]:.3f} rad'
        label(im, x+726, 198, val, 24, INK, right=True)
        d.rectangle((x, 678, x+743, 756), fill=PANEL)
        if not pulse:
            label(im, x+16, 699, "达标" if a["success"] else "未达标", 30,
                  JADE if a["success"] else GOLD, True)
    label(im, 48, 807, c["note"], 31, INK, False, 1500)
    return im


def frames(out, c, shots, draft=False):
    name = c["name"]
    count = (c["end"]-c["start"])*50
    if c["act"] == 4:
        yield closing(name), count
        return
    s = shots[name]
    bg = template(c, s)
    rgb = np.load(out/f'{name}{c["view"]}.npy', mmap_mode="r")
    if name != "pulse":
        with np.load(out/(name+".npz")) as f:
            trace = dict(f)
    steps = c["steps"]
    for k in ([min(61, steps)] if draft else range(1, steps+1)):
        im = bg.copy()
        d = ImageDraw.Draw(im)
        t = k*(.004 if name == "pulse" else .02)
        label(im, 1552, 120, f'{k:03} 步     /     {t:.3f} s', 32, JADE, True, right=True)
        for i, b in enumerate(("mj", "mx")):
            x = 48+i*760
            im.paste(Image.fromarray(rgb[k-1, i]), (x, 238))
            color = INK
            if name == "pulse":
                val = "19 轴    /    同一时刻的实测位姿"
            else:
                a = s[b]
                gap = np.linalg.norm(trace["roots"][i, k-1]-trace["ref"][k])*1000
                if name == "fall":
                    val = "尚未跌倒" if k < a["fall"] else f'首跌   {a["fall"]} 步    /    {a["fall"]/50:.2f} s'
                    if k >= a["fall"]:
                        color = GOLD
                elif name == "dance":
                    right, left = trace["elbows"][i, k-1]
                    val = f"左肘 {left:+.2f}     右肘 {right:+.2f} rad"
                elif c["act"] == 2:
                    val = f'末端投影    {a["cm"]:+.2f} cm'
                else:
                    val = f'当前三维根误差    {gap:.3f} mm'
                    if gap > 80:
                        color = GOLD
            label(im, x+724, 701, val, 29, color, True, 580, right=True)
        d.rectangle((48, 766, 1552, 770), fill=LINE)
        d.rectangle((48, 766, 48+round(1504*k/steps), 770), fill=JADE)
        yield im, round(k*count/steps)-round((k-1)*count/steps)


def encode(out, draft=False):
    shots = json.loads((out/"replay.json").read_text())
    timeline = list(cuts())
    if draft:
        for i, c in enumerate(timeline):
            im, _ = next(frames(out, c, shots, True))
            im.resize((960, 540)).save(out/f"proof{i}.jpg", quality=94)
        return
    full, lite = out/"showcase_e7.mp4", out/"preview_e7.mp4"
    args = [FF, "-n", "-nostdin", "-nostats", "-v", "error"]
    common = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "6", "-movflags", "+faststart"]
    with subprocess.Popen(args+["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x900", "-r", "50",
                                "-i", "-"]+common+["-preset", "veryfast", "-crf", "16", str(full)],
                          stdin=subprocess.PIPE) as proc:
        for c in timeline:
            print(c["start"], c["name"], flush=True)
            for im, repeat in frames(out, c, shots):
                pixels = im.tobytes()
                for _ in range(repeat):
                    proc.stdin.write(pixels)
        proc.stdin.close()
        assert proc.wait() == 0
    subprocess.run(args+["-threads", "4", "-i", str(full), "-vf", r"select=not(mod(n\,2)),scale=1024:576",
                         "-r", "25"]+common+["-crf", "21", "-maxrate", "450k", "-bufsize", "650k", str(lite)],
                   check=True)
    files = {}
    length = timeline[-1]["end"]
    for path, fps, size in [(full, 50, SIZE), (lite, 25, (1024, 576))]:
        n, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
        assert n == length*fps and abs(seconds-length) < .01 and length <= 175
        files[path.name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                frames=n, seconds=length, fps=fps, size=size, bytes=path.stat().st_size)
    assert lite.stat().st_size < 10_000_000
    (out/"video.json").write_text(json.dumps(dict(files=files, cuts=timeline, inputs=shots),
                                             ensure_ascii=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    encode(Path(sys.argv[1]), "--draft" in sys.argv)
