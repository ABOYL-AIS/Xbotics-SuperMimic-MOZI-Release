"""Cut a silent, captioned talk track from measured RGB and the archived WP1 master."""
import csv
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1600, 900)
BG, PANEL, LINE = "#0B1521", "#142539", "#35495C"
INK, DIM, JADE, GOLD = "#F5F7F7", "#B6C9D9", "#55E6BE", "#FFB671"
FF = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 50
# Seconds on screen. Replays always start at control endpoint 1.
CUT = [("intro", 7), ("map", 8), ("contact", 8), ("protocol", 8),
       ("turn", 4), ("arms", 4), ("dance", 4), ("base", 8), ("held", 8),
       ("walk", 4), ("run", 4), ("slow", 8), ("v2", 4), ("choice", 8),
       ("human", 8), ("trunk_circles", 8), ("arm_circles", 8), ("single_leg", 8),
       ("edge", 9), ("total", 10), ("end", 10)]
TITLES = {
    "turn": ("训练动作   /   向左转身", "同一份 V1 权重直接迁移，两个引擎都通过。"),
    "arms": ("训练动作   /   手臂摆动", "关节按名字对应，比较同一个控制步结束时的姿态。"),
    "dance": ("训练动作   /   上身律动", "这是参与训练的动作。换引擎通过，换新动作也能通过吗？"),
    "walk": ("未见动作   /   低幅步态", "这条参考的水平路径仅约 3 厘米，三个延迟下两端都达标。"),
    "run": ("未见动作   /   跑步转向", "注意脚下的参考点。两端都在前两秒失去平衡。"),
    "slow": ("慢放   /   首跌相差 13 步", "先看右边第 44 步，再看左边第 57 步。只重放开头 2 秒。"),
    "v2": ("扩库对照   /   V2 保守站桩", "机器人留在原地附近。到最后一步，两端离目标都超过 80 厘米。"),
    "trunk_circles": ("躯干绕环   /   两端达标", "参考只保留根部偏航。真人明显前倾，机器人仍接近直立。"),
    "arm_circles": ("站立抬臂   /   临界分歧", "两端抬臂幅度都很小。只相差约千分之一弧度，判定就不同。"),
    "single_leg": ("单腿平衡   /   两端未达标", "机器人没有跟上抬腿幅度。全程未跌倒，关节误差仍超标。"),
}


@lru_cache(None)
def font(size, bold):
    name = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc", size, index=2)


def label(img, x, y, text, size=30, color=INK, bold=False, width=None, right=False):
    draw = ImageDraw.Draw(img)
    f = font(size, bold)
    box = draw.textbbox((0, 0), text, font=f)
    w = box[2] - box[0]
    x -= w if right else 0
    if x < 0 or x+w > SIZE[0] or (width and w > width) or y+box[3]-box[1] > SIZE[1]:
        raise ValueError((text, x, y, w, width))
    draw.text((x-box[0], y-box[1]), text, font=f, fill=color)


def page(chapter, kicker, title, footer):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    d.rectangle((48, 39, 58, 66), fill=JADE)
    label(im, 76, 40, "MOZI    /    SuperMimic", 27, INK, True)
    label(im, 1552, 42, chapter + "     /     " + kicker, 25, JADE, True, right=True)
    d.line((48, 98, 1552, 98), fill=LINE, width=2)
    label(im, 48, 131, title, 52, INK, True, 1480)
    d.line((48, 784, 1552, 784), fill=LINE, width=2)
    label(im, 48, 820, footer, 31, INK, False, 1490)
    return im


def rows(im, headings, data, cols, highlight=1):
    d = ImageDraw.Draw(im)
    for x, h in zip(cols, headings, strict=True):
        label(im, x, 270, h, 28, DIM)
    for i, row in enumerate(data):
        y = 333 + i*100
        d.rectangle((48, y, 1552, y+90), fill=PANEL if not i % 2 else "#101F30")
        for j, (x, item) in enumerate(zip(cols, row, strict=True)):
            width = (cols + [1540])[j+1]-x-16
            label(im, x, y+25, item, 36, JADE if j == highlight else INK, j == highlight, width)
    return im


def metrics(im, items, note):
    for i, (value, caption, sub) in enumerate(items):
        x = 48 + i*508
        d = ImageDraw.Draw(im)
        d.rectangle((x, 265, x+486, 585), fill=PANEL)
        d.rectangle((x, 265, x+486, 270), fill=JADE if i != 2 else GOLD)
        label(im, x+30, 308, caption, 32, DIM, True, 430)
        label(im, x+30, 386, value, 67, INK, True, 430)
        label(im, x+30, 508, sub, 27, DIM, width=434)
    label(im, 52, 660, note, 36, JADE, True, 1490)
    return im


def card(name, shots, directory):
    if name == "intro":
        im = Image.new("RGB", SIZE, BG)
        label(im, 65, 67, "XBOTICS    /    01      +      12.27", 31, JADE, True)
        label(im, 65, 208, "换个物理引擎，", 79, INK, True)
        label(im, 65, 345, "还能跟上吗？", 88, JADE, True)
        label(im, 69, 533, "一台 19 关节机器人，两套仿真器", 37)
        label(im, 69, 607, "SuperMimic    /    MuJoCo  →  MotrixSim", 31, DIM)
        k = shots["turn"]["peak_step"]
        img = np.load(directory / "turn.npy", mmap_mode="r")[k-1, 0]
        im.paste(Image.fromarray(img), (808, 180))
        label(im, 810, 650, f"MOZI V1.1     /     MuJoCo 实测回放     /     左转第 {k} 步", 25, DIM)
        ImageDraw.Draw(im).line((65, 772, 1535, 772), fill=LINE, width=2)
        label(im, 65, 814, "36 对工况     /     训练动作、留出动捕和公开真人视频", 32, INK, True)
        return im
    if name == "map":
        im = page("01   对齐", "STAGE 0   ·   L3", "先让同一条指令找到同一个关节",
                  "两端都在每个 4 毫秒物理步结束时重新查询足底接触。")
        return rows(im, ["19 个关节逐一按名映射", "策略序号 A", "模型序号 C", "检查结果"], [
            ["右髋  yaw / pitch", "4  /  6", "6  /  4", "交换"],
            ["左髋  yaw / pitch", "13  /  15", "15  /  13", "交换"],
            ["其余 15 个关节", "原序号", "原序号", "一致"],
            ["正负力矩脉冲", "19 轴", "19 轴", "方向一致"]], [78, 586, 936, 1270], 2)
    if name == "contact":
        im = page("01   对齐", "STAGE 0   ·   L3", "为什么失稳后，左肩角度会相差这么多？",
                  "地面和自碰撞共同放大了轨迹差异。移除两者后，差异仍未完全消失。")
        return rows(im, ["1 Hz 正弦力矩 · 原容差", "第 244 步左肩角差", "MotrixSim 减 MuJoCo"], [
            ["全部接触", "+1.667188 rad", "原始开环重放"],
            ["移走地面", "−0.128601 rad", "保留自碰撞"],
            ["关闭自碰撞", "+0.193098 rad", "保留地面"],
            ["同时移除两者", "+0.025243 rad", "仍有限位与摩擦"]], [78, 615, 1100])
    if name == "protocol":
        return metrics(page("02   迁移", "V1   ·   ITER 2048", "在 MuJoCo 训练，换引擎后直接测试",
            "每个动作测 16、24、32 毫秒三档延迟。每档 4 秒，记录 200 个控制步。"), [
            ("4 秒", "全程站稳", "根高 ≥ 12 cm，竖直余弦 ≥ 0.5"),
            ("≤ 0.30 rad", "19 轴关节角", "全程均方根误差"),
            ("≤ 8 cm", "三维根位置", "全程均方根误差")], "三个条件同时满足，才算跟踪达标。")
    if name == "base":
        return metrics(page("02   迁移", "STAGE 2   ·   L4", "同一份权重，两端 15 对判定逐项一致",
            "这五条动作参与过训练和快照选择。两轮 MuJoCo 微调也没能改善慢走。"), [
            ("15 / 15", "每端全程存活", "5 个动作 × 3 档延迟"),
            ("12 / 15", "每端跟踪达标", "站立、左转、摆臂和上身律动"),
            ("0 / 3", "慢走达标", "水平误差约 9 厘米")], "慢走没有摔倒，但位置偏差已经超过门槛。")
    if name == "held":
        return rows(page("03   泛化", "STAGE 4   ·   L4", "换成四段未入训的动捕，两端各达标 3 / 12",
            "两端各有 9 / 12 场站稳。能稳住身体，并不保证跟得上动作。"),
            ["每项 3 档延迟", "每端达标", "每端存活", "主要表现"], [
            ["低幅步态", "3 / 3", "3 / 3", "全部通过"],
            ["行走", "0 / 3", "3 / 3", "根位置误差超标"],
            ["舞蹈", "0 / 3", "3 / 3", "关节误差超标"],
            ["跑步转向", "0 / 3", "0 / 3", "两端均跌倒"]], [78, 545, 848, 1135])
    if name == "choice":
        return rows(page("03   泛化", "WP2   ·   L4", "多练五段动作后，为什么仍保留 V1？",
            "V2 跑步时的水平净位移仅约 3 至 4 厘米。留出达标数没增加，基础集还丢了两场。"),
            ["同一套 27 对工况", "V1", "V2", "变化"], [
            ["留出存活  /  每端", "9 / 12", "12 / 12", "跑步站稳了"],
            ["留出达标  /  每端", "3 / 12", "3 / 12", "没有增加"],
            ["MuJoCo 总达标", "15 / 27", "15 / 27", "持平"],
            ["MotrixSim 总达标", "15 / 27", "13 / 27", "左转丢两场"]], [78, 653, 950, 1230], 2)
    if name == "human":
        return metrics(page("04   真人视频", "WP1   ·   L3", "从一段普通视频，得到机器人能执行的参考",
            "缩幅后机器人参考跟踪   /   单目有遮挡，参考不保留躯干前倾和相机深度位移。"), [
            ("3 段", "公开单人视频", "DVIDS  ·  V1 未见"),
            ("363 帧", "单目姿态估计", "MediaPipe Pose  ·  全部检出"),
            ("603 帧", "缩幅与逆运动学", "参考关节硬限位越界 0 次")], "看三窗对比时，请留意机器人实际抬手和抬腿的幅度。")
    if name == "edge":
        return rows(page("04   真人视频", "WP1   ·   L4", "抬臂三场都在 0.300 rad 的门槛两侧",
            "缩幅后机器人参考跟踪   /   按未舍入值计分。这三处分歧对阈值敏感，不给引擎排名。"),
            ["关节 RMSE", "MuJoCo", "MotrixSim", "达标情况"], [
            ["16 ms", "0.300840", "0.299566", "仅 MotrixSim 达标"],
            ["24 ms", "0.300478", "0.299647", "仅 MotrixSim 达标"],
            ["32 ms", "0.300444", "0.299826", "仅 MotrixSim 达标"],
            ["三段视频合计", "3 / 9", "6 / 9", "两端存活 9 / 9"]], [78, 510, 862, 1210])
    if name == "total":
        return rows(page("05   结论", "V1   ·   L4", "36 对固定工况，最难的是跟上新动作",
            "每端每档仅一条确定性轨迹。V2 复用前 27 对，未重复计数。"),
            ["测试来源", "每端存活", "MuJoCo 达标", "MotrixSim 达标"], [
            ["训练动作", "15 / 15", "12 / 15", "12 / 15"],
            ["留出动捕", "9 / 12", "3 / 12", "3 / 12"],
            ["真人视频  ·  缩幅参考", "9 / 9", "3 / 9", "6 / 9"],
            ["合计", "33 / 36", "18 / 36", "21 / 36"]], [78, 578, 870, 1220])
    if name == "end":
        im = page("05   复现", "MOZI   /   SuperMimic", "从画面回到每一步的记录",
                  "复现入口见 README.md   /   WP2 在 PR #14，WP1 在 PR #15。")
        for i, (lv, name, desc) in enumerate([
            ("L1", "展示回放", "按步末位姿渲染，同步查看真人原片"),
            ("L3", "单端执行", "核对来源、权重、映射与硬限位"),
            ("L4", "双端闭环", "逐对查看存活、首跌、关节与根位置误差")]):
            y = 261 + i*103
            label(im, 60, y, lv, 47, JADE, True)
            label(im, 216, y+4, name, 38, INK, True)
            label(im, 570, y+8, desc, 33, DIM)
        ImageDraw.Draw(im).rectangle((48, 598, 1552, 739), fill=PANEL)
        label(im, 80, 620, "在已配置的实验环境中生成成片", 26, DIM)
        label(im, 80, 673, "MUJOCO_EGL_DEVICE_ID=0 bash scripts/run_wp3.sh", 36, INK, True)
        return im
    raise KeyError(name)


def pair(template, shot, rgb, trace, step):
    im = template.copy()
    d = ImageDraw.Draw(im)
    y = 222
    for i, (bk, engine) in enumerate((("mj", "MuJoCo"), ("mx", "MotrixSim"))):
        x = 48 + 760*i
        im.paste(Image.fromarray(rgb[i]), (x, y))
        first = shot["fall_steps"][bk]
        fallen = first is not None and step >= first
        state = f"首跌 {first/50:.2f} s" if fallen else "尚未跌倒"
        color = GOLD if fallen else JADE
        trial = shot["trial"][bk]
        result = "达标" if trial["success"] else "未达标"
        gap = np.linalg.norm(trace["roots"][i, step-1] - trace["ref"][step])
        d.rectangle((x, 662, x+743, 765), fill=PANEL)
        label(im, x+16, 673, engine, 29, INK, True)
        label(im, x+226, 675, state, 26, color, True)
        label(im, x+724, 675, f"全段跟踪 {result}", 26, JADE if trial["success"] else GOLD, True, right=True)
        label(im, x+16, 720, f"关节 {trial['joint_rmse_rad']:.3f} rad    根位置 {trial['root_rmse_m']:.3f} m    当前水平差 {gap:.3f} m",
              24, DIM, width=719)
    label(im, 1552, 143, f"第 {step:03} 步     /     {step/50:.2f} s", 32, JADE, True, right=True)
    d.rectangle((48, 782, 48+round(1504*step/200), 787), fill=JADE)
    return im


def generate(out, draft=False):
    info = json.loads((out / "replay.json").read_text())
    shots = info["shots"]
    src = Path(os.environ["LAB_OUT_ROOT"]) / "xbotics-supermimic/wp1-009d456/wp1.mp4"
    human = {v["clip"]: v for v in info["videos"]}
    reader = imageio_ffmpeg.read_frames(str(src))
    meta = next(reader)
    if meta["size"] != (1536, 500) or meta["fps"] != 50:
        raise ValueError(meta)
    original = list(reader)
    if len(original) != 600:
        raise ValueError("WP1 frame count")
    elapsed, index = 0, []
    for name, duration in CUT:
        count = RATE * duration
        key = "run" if name == "slow" else name
        shot = shots.get(key)
        movie = human.get(name)
        repeats = 4 if name == "slow" else 2 if movie else 1
        case = dict(name=name, first=elapsed, count=count, seconds=duration)
        index.append(case)
        if shot:
            speed = "0.25×" if repeats == 4 else "1×"
            version = "V2" if name == "v2" else "V1"
            template = page(f"L1   /   {version}    ·    24 ms    ·    {speed}",
                            "青色为参考轨迹    /    全段 RMSE", *TITLES[name])
            rgb = np.load(out / (key + ".npy"), mmap_mode="r")
            with np.load(out / (key + ".npz")) as f:
                trace = dict(f)
            case.update(peak_step=shot["peak_step"], first_fall=shot["fall_steps"])
        elif movie:
            template = page("WP1   /   L1    ·    24 ms    ·    0.5×", "缩幅后机器人参考跟踪", *TITLES[name])
            case.update(peak_step=movie["peak_step"], source_first=movie["first_video_frame"])
        else:
            still = card(name, shots, out)
        if shot or movie:
            case["repeats"] = repeats
        steps = count//repeats if shot or movie else 1
        for t in range(steps):
            if draft and t != min(case.get("peak_step", 1), steps)-1:
                continue
            if shot:
                im = pair(template, shot, rgb[t], trace, t+1)
            elif movie:
                im = template.copy()
                im.paste(Image.frombytes("RGB", meta["size"], original[case["source_first"]+t]), (32, 229))
            else:
                im = still
            if draft:
                im.resize((640, 360)).save(out / (name+".jpg"), quality=92)
            else:
                yield im.tobytes(), repeats if shot or movie else count
        elapsed += count
    if not draft:
        (out / "timeline.json").write_text(json.dumps(index, indent=2)+"\n")


def encode(out):
    full, lite = out / "demo_3min.mp4", out / "demo_preview.mp4"
    args = [FF, "-nostdin", "-nostats", "-v", "error", "-n"]
    with subprocess.Popen(args + ["-f","rawvideo","-pix_fmt","rgb24","-s","1600x900","-r","50",
            "-i","-", "-an","-c:v","libx264","-pix_fmt","yuv420p","-preset","veryfast","-threads","6",
            "-crf","16","-movflags","+faststart",str(full)], stdin=subprocess.PIPE) as proc:
        for pixels, n in generate(out):
            for _ in range(n):
                proc.stdin.write(pixels)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoder failed")
    subprocess.run(args + ["-threads","4","-i",str(full),"-vf","select=not(mod(n\\,2)),scale=1024:576",
        "-r","25","-an","-c:v","libx264","-pix_fmt","yuv420p","-threads","4","-crf","20",
        "-movflags","+faststart",str(lite)], check=True)
    files = {}
    length = sum(n for _, n in CUT)
    for path, rate in ((full, 50), (lite, 25)):
        count, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
        if count != length*rate or abs(seconds-length) > .01 or not 135 <= length <= 165:
            raise ValueError((path.name, count, seconds))
        files[path.name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                frames=count, seconds=seconds, fps=rate, bytes=path.stat().st_size)
    (out / "video.json").write_text(json.dumps(files, indent=2)+"\n")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    if "--draft" in sys.argv:
        list(generate(dest, draft=True))
    else:
        encode(dest)
