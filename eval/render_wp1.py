"""Replay measured endpoints in one renderer, alongside uncropped source RGB."""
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

from render_stage4 import BG, FG, TEAL, ORANGE, MUTED, FONT, BOLD, W, H, TOP, marker, cases

SIZE = W * 3, TOP + H + 108
SMALL = ImageFont.truetype("DejaVuSans.ttf", 15)
NOTICE = ("The appearance of U.S. Department of War (DoW) visual information "
          "does not imply or constitute DoW endorsement.")


def coverage(scene, model, data, ref):
    """Conservatively project enclosing spheres, including the full reference path."""
    a, b = scene.camera
    eye = (a.pos + b.pos) * .5
    forward, up = a.forward, a.up
    right = np.cross(forward, up)
    robot_geoms = model.geom_bodyid != 0
    centers = np.vstack([data.geom_xpos[robot_geoms], np.c_[ref, np.full(len(ref), .009)]])
    radii = np.r_[model.geom_rbound[robot_geoms], np.full(len(ref), .009)]
    x, y, z = (centers - eye).dot(np.stack([right, up, forward]).T).T
    if np.any(z - radii <= a.frustum_near) or np.any(z + radii >= a.frustum_far):
        raise ValueError("Clipped depth")
    scale = a.frustum_top / a.frustum_near
    ndc = (np.maximum(abs(x)*H/W, abs(y)) + radii) / (scale * (z - radii))
    return float(np.max(ndc))


def render(out):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/wp1.json").read_text())
    sources = {c["id"]: c for c in cfg["clips"]}
    fps = cfg["fps"]
    trials = cases(json.loads((out / "paired.json").read_text())["trials"])
    frames = defaultdict(list)
    with gzip.open(out / "frames.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            frames[r["clip"], int(r["delay_ms"]), r["backend"]].append(r)
    model, _ = build_mozi_model(robot.XML, json.loads(robot.BAM_JSON.read_text()), robot.TREE_JOINTS)
    data = mj.MjData(model)
    qids = [model.joint(n).qposadr[0] for n in robot.TREE_JOINTS]
    fields = ["q_" + n for n in robot.TREE_JOINTS]
    root = ["root_" + n for n in "xyz"] + ["rot_" + n for n in "wxyz"]
    full, preview = out / "wp1.mp4", out / "wp1-preview.mp4"
    encode = dict(fps=50, codec="libx264", pix_fmt_out="yuv420p", quality=None, macro_block_size=1,
                  output_params=["-threads", "2", "-crf", "18", "-movflags", "+faststart"])
    enc = imageio_ffmpeg.write_frames(str(full), SIZE, **encode)
    enc.send(None)
    index = []
    with mj.Renderer(model, height=H, width=W) as renderer, (out / "sync.csv").open("x", newline="") as sync:
        log = csv.writer(sync)
        log.writerow(["frame_0based", "clip", "delay_ms", "step", "source_frame_0based",
                      "source_minus_sim_s", "mj_fall", "mx_fall", "mj_bound_ndc", "mx_bound_ndc"])
        for trial in trials:
            clip, delay = trial["clip"], trial["delay_ms"]
            src = sources[clip]
            rgb = np.load(out / "pose" / (clip + ".npy"), mmap_mode="r")
            rows = [frames[clip, delay, b] for b in ("mj", "mx")]
            with np.load(out / "refs" / (clip + ".npz"), allow_pickle=False) as f:
                ref = f["root_pos_w"][:, :2]
                peak = int(np.argmax(np.linalg.norm(f["joint_pos"][1:] - f["joint_pos"][0], axis=1))) + 1
            coords = np.vstack([ref, *[[[float(r["root_x"]), float(r["root_y"])] for r in side] for side in rows]])
            cam = mj.MjvCamera()
            center = (coords.max(axis=0) + coords.min(axis=0)) / 2
            cam.lookat[:] = [*center, .175]
            cam.distance = .73 + 1.1 * np.linalg.norm(np.ptp(coords, axis=0))
            cam.azimuth, cam.elevation = 150, -14
            offset = 200 * len(index)
            rec = dict(clip=clip, delay_ms=delay, first_video_frame=offset, peak_step=peak,
                       camera_distance_m=cam.distance, max_bound_ndc=0.,
                       first_fall_s={b: trial[b]["first_fall_s"] for b in ("mj","mx")})
            index.append(rec)
            for k, pair in enumerate(zip(*rows, strict=True), 1):
                img = Image.new("RGB", SIZE, BG)
                draw = ImageDraw.Draw(img)
                j = round(k / 50 * fps)
                frame = j + src["start_frame"]
                img.paste(Image.fromarray(rgb[j]).resize((W, 288), Image.Resampling.LANCZOS), (0, TOP+16))
                name = clip.replace("_", " ").title()
                draw.text((16, 8), f"Source   /   {name}", font=BOLD, fill=FG)
                draw.text((16, 39), f"DVIDS #{src['video']}    |    Frame {frame}    |    {frame/fps:.3f} s", font=FONT, fill=MUTED)
                draw.text((16, TOP+H+7), "V1    /    Video pose to 19-joint reference", font=FONT, fill=TEAL)
                draw.text((16, TOP+H+37), "Capt. Matthew Holfinger   /   USMC TECOM via DVIDS", font=FONT, fill=FG)
                flags, bounds = [], []
                for side, (bk, engine, row) in enumerate(zip(("mj","mx"), ("MuJoCo","MotrixSim"), pair, strict=True), 1):
                    if int(row["step"]) != k or abs(float(row["t_s"]) - k / 50) > 1e-10:
                        raise ValueError("Unsynchronized render input")
                    data.qpos[:7] = [float(row[n]) for n in root]
                    data.qpos[qids] = [float(row[n]) for n in fields]
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    bound = coverage(renderer.scene, model, data, ref)
                    if not bound < .98:
                        raise ValueError(f"Framing failed at {clip}/{bk}/{k}: {bound}")
                    bounds.append(bound)
                    rec["max_bound_ndc"] = max(rec["max_bound_ndc"], bound)
                    for xy in ref[::10]:
                        marker(renderer.scene, xy, .003, (.14,.62,.58,.75))
                    marker(renderer.scene, ref[k], .009, (.25,.95,.78,1))
                    x = side * W
                    img.paste(Image.fromarray(renderer.render()), (x, TOP))
                    # Floor markers can be hidden by a foot. Show both roots in a shared XY inset.
                    ox, oy = x+W-57, TOP+70
                    draw.rectangle((ox-48, oy-64, ox+48, oy+47), fill=BG, outline=MUTED)
                    draw.text((ox-41, oy-61), "X up   Y left", font=SMALL, fill=FG)
                    scale = 40 / max(.1, .5*np.ptp(coords, axis=0).max())
                    for point, r, color in ((data.qpos[:2], 7, ORANGE), (ref[k], 4, TEAL)):
                        dx, dy = (point - center) * scale
                        u, v = ox-dy, oy-dx
                        draw.ellipse((u-r, v-r, u+r, v+r), fill=color)
                    draw.line((x,0,x,TOP+H+65), fill=MUTED)
                    draw.text((x+15,8), f"{engine}   /   {name}", font=BOLD, fill=FG)
                    draw.text((x+15,39), f"{delay} ms    |    Step {k} / 200    |    {k/50:.2f} s", font=FONT, fill=MUTED)
                    verdict = trial[bk]
                    fall = verdict["first_fall_s"]
                    fallen = fall is not None and k >= round(fall * 50)
                    flags.append(int(fallen))
                    state = f"FALL @ {fall:.2f} s" if fallen else "No fall so far"
                    status = "PASS" if verdict["success"] else "FAIL"
                    draw.text((x+15,TOP+H+7), f"{state}    |    4 s tracking: {status}", font=FONT,
                              fill=ORANGE if fallen or not verdict["success"] else TEAL)
                    xy_error = np.linalg.norm(data.qpos[:2] - ref[k])
                    draw.text((x+15,TOP+H+37), f"RMSE   {verdict['joint_rmse_rad']:.5f} rad   /   {verdict['root_rmse_m']:.3f} m   |   XY gap {xy_error:.3f} m",
                              font=FONT, fill=FG)
                draw.text((16, SIZE[1]-30), NOTICE, font=SMALL, fill=MUTED)
                draw.text((SIZE[0]-423, SIZE[1]-30), "XY inset     Teal = reference     Orange = robot", font=SMALL, fill=TEAL)
                log.writerow([offset+k-1, clip, delay, k, frame, j/fps-k/50, *flags, *bounds])
                enc.send(img.tobytes())
    enc.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-i", str(full),
                    "-vf", "select=not(mod(n\\,2)),scale=1152:-2", "-r", "25", "-an", "-c:v", "libx264",
                    "-threads","2","-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(preview)], check=True)
    files = {}
    for p, rate in ((full, 50), (preview, 25)):
        count, seconds = imageio_ffmpeg.count_frames_and_secs(str(p))
        if count != rate*4*len(index) or abs(seconds - 4*len(index)) > .05:
            raise ValueError("Truncated video")
        files[p.name] = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), frames=count,
                             fps=rate, duration_s=seconds)
    (out / "video.json").write_text(json.dumps(dict(cases=index, files=files), indent=2) + "\n")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
