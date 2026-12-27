"""Render synchronized measured endpoints for both engines in one fixed camera per trial."""
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rl.tasks.supermimic import robot
from tools.sim2sim import build_mozi_model

W, H = 512, 320
TOP, BOTTOM = 72, 70
SIZE = (W * 2, TOP + H + BOTTOM)
BG, FG, MUTED = "#141a22", "#f2f6fa", "#bac4cf"
TEAL, ORANGE = "#63dfc3", "#ffb167"
FONT = ImageFont.truetype("DejaVuSans.ttf", 16)
BOLD = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)


def cases(trials):
    chosen = [t for t in trials if t["delay_ms"] == 24]
    # Add an example only if the midpoint delay misses an observed outcome.
    for status in ("success", "survived"):
        for value in (True, False):
            def exhibits(t):
                return any(t[b][status] == value for b in ("mj", "mx"))
            if not any(map(exhibits, chosen)):
                extra = next(filter(exhibits, trials), None)
                if extra is not None:
                    chosen.append(extra)
    return chosen


def marker(scene, xy, radius, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                    np.r_[xy, radius], np.eye(3).ravel(), np.array(color, dtype=np.float32))
    scene.ngeom += 1


def render(out):
    trials = cases(json.loads((out / "paired.json").read_text())["trials"])
    frames = defaultdict(list)
    with gzip.open(out / "frames.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            frames[r["clip"], int(r["delay_ms"]), r["backend"]].append(r)

    model, _ = build_mozi_model(robot.XML, json.loads(robot.BAM_JSON.read_text()), robot.TREE_JOINTS)
    data = mj.MjData(model)
    qids = [model.joint(n).qposadr[0] for n in robot.TREE_JOINTS]
    joint_fields = ["q_" + n for n in robot.TREE_JOINTS]
    root_fields = ["root_" + n for n in "xyz"] + ["rot_" + n for n in "wxyz"]
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    full, preview = out / "paired.mp4", out / "paired-preview.mp4"
    cmd = [ff, "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", "50", "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "2", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(full)]
    index = []
    with mj.Renderer(model, height=H, width=W) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for trial in trials:
            clip, delay = trial["clip"], trial["delay_ms"]
            rows = [frames[clip, delay, b] for b in ("mj", "mx")]
            with np.load(out / "refs" / (clip + ".npz"), allow_pickle=False) as f:
                ref = f["root_pos_w"][:, :2]
            coords = np.vstack([[[float(r["root_x"]), float(r["root_y"])] for r in side] for side in rows])
            cam = mj.MjvCamera()
            cam.lookat[:] = [*((coords.max(axis=0) + coords.min(axis=0)) / 2), 0.17]
            cam.distance = 0.72 + 1.25 * np.linalg.norm(np.ptp(coords, axis=0))
            cam.azimuth, cam.elevation = 115, -17
            index.append(dict(clip=clip, delay_ms=delay, first_video_frame=200*len(index),
                              verdicts={b: trial[b]["success"] for b in ("mj","mx")},
                              first_fall_s={b: trial[b]["first_fall_s"] for b in ("mj","mx")}))
            for k, pair in enumerate(zip(*rows, strict=True), 1):
                img = Image.new("RGB", SIZE, BG)
                draw = ImageDraw.Draw(img)
                for side, (bk, engine, row) in enumerate(zip(("mj","mx"), ("MuJoCo","MotrixSim"), pair, strict=True)):
                    if int(row["step"]) != k or abs(float(row["t_s"]) - k / 50) > 1e-10:
                        raise ValueError("Unsynchronized render input")
                    data.qpos[:7] = [float(row[n]) for n in root_fields]
                    data.qpos[qids] = [float(row[n]) for n in joint_fields]
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    for xy in ref[::12]:
                        marker(renderer.scene, xy, .0035, (.14,.62,.58,.75))
                    marker(renderer.scene, ref[k], .009, (.25,.95,.78,1))
                    x = side * W
                    img.paste(Image.fromarray(renderer.render()), (x, TOP))
                    draw.text((x+15,8), engine, font=BOLD, fill=FG)
                    draw.text((x+15,39), f"{clip}   /   {delay} ms   /   {k/50:.2f} s", font=FONT, fill=MUTED)
                    verdict = trial[bk]
                    fall = verdict["first_fall_s"]
                    fallen = fall is not None and k >= round(fall * 50)
                    state = f"FALL @ {fall:.2f} s" if fallen else "No fall so far"
                    status = "PASS" if verdict["success"] else "FAIL"
                    draw.text((x+15,TOP+H+7), f"{state}    |    4 s tracking: {status}", font=FONT,
                              fill=ORANGE if fallen or not verdict["success"] else TEAL)
                    xy_error = np.linalg.norm(data.qpos[:2] - ref[k])
                    draw.text((x+15,TOP+H+38), f"4 s root RMSE {verdict['root_rmse_m']:.3f} m   |   Ref XY (teal)  {xy_error:.2f} m away",
                              font=FONT, fill=FG)
                draw.line((W,0,W,SIZE[1]), fill=MUTED, width=1)
                enc.stdin.write(img.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Video encoder failed")
    subprocess.run([ff, "-nostdin", "-v", "error", "-n", "-i", str(full), "-vf", "fps=25,scale=768:-2",
                    "-an", "-c:v", "libx264", "-threads","2","-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(preview)], check=True)
    files = {}
    for p, fps in ((full, 50), (preview, 25)):
        count, seconds = imageio_ffmpeg.count_frames_and_secs(str(p))
        if count != fps * 4 * len(index) or abs(seconds - 4*len(index)) > 0.05:
            raise ValueError(f"Truncated video: {p.name}, {count}, {seconds}")
        files[p.name] = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), frames=count,
                             fps=fps, duration_s=seconds)
    (out / "video.json").write_text(json.dumps(dict(cases=index, files=files), indent=2) + "\n")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
