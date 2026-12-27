"""Decode both deliverables and compare measured content and first-fall transitions."""
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def save_grid(out, name, frames, cols, width):
    h = width * 9 // 16
    cells = [cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA) for f in frames]
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    grid = np.vstack([np.hstack(cells[i:i+cols]) for i in range(0, len(cells), cols)])
    if not cv2.imwrite(str(out / name), grid, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise ValueError(name)


def verify(out):
    cv2.setNumThreads(2)
    timeline = json.loads((out / "timeline.json").read_text())
    full, lite = [cv2.VideoCapture(str(out / f)) for f in ("demo_3min.mp4", "demo_preview.mp4")]
    for cap, rate in ((full, 50), (lite, 25)):
        if cap.get(cv2.CAP_PROP_FPS) != rate:
            raise ValueError("Wrong frame rate")
    human = cv2.VideoCapture(str(Path(os.environ["LAB_OUT_ROOT"]) /
                                  "xbotics-supermimic/wp1-009d456/wp1.mp4"))
    firsts, peaks, events, slow, tail, pick = [], [], [], [], [], []
    index = 0
    worst = dict(panels=0., preview=0., wp1=0.)
    for cut in timeline:
        if index != cut["first"]:
            raise ValueError("Gap in edit")
        key = cut["name"]
        repeat = cut.get("repeats", 1)
        is_pair = "first_fall" in cut
        if is_pair:
            rgb = np.load(out / (("run" if key == "slow" else key)+".npy"), mmap_mode="r")
        if "source_first" in cut:
            human.set(cv2.CAP_PROP_POS_FRAMES, cut["source_first"])
        for j in range(cut["count"]):
            ok, frame = full.read()
            if not ok or frame.shape != (900, 1600, 3):
                raise ValueError(f"Missing master frame {index}")
            k = j//repeat+1
            if index % 2 == 0:
                ok, small = lite.read()
                if not ok or small.shape != (576, 1024, 3):
                    raise ValueError("Missing preview frame")
                reduced = cv2.resize(frame, (1024, 576), interpolation=cv2.INTER_AREA)
                worst["preview"] = max(worst["preview"], cv2.absdiff(reduced, small).mean())
            if is_pair:
                for i, engine in enumerate(("mj", "mx")):
                    x = 48+760*i
                    ref = cv2.cvtColor(rgb[k-1, i], cv2.COLOR_RGB2BGR)
                    worst["panels"] = max(worst["panels"], cv2.absdiff(frame[222:662, x:x+744], ref).mean())
                    # Gold text at this position signals a fall. Teal signals standing.
                    patch = frame[672:711, x+221:x+424].astype(np.int16)
                    gold = int(((patch[:, :, 2]-patch[:, :, 0]) > 65).sum())
                    first = cut["first_fall"][engine]
                    if (gold > 80) != (first is not None and k >= first):
                        raise ValueError((key, k, engine, gold))
            if "source_first" in cut:
                if j % repeat == 0:
                    ok, source = human.read()
                    if not ok:
                        raise ValueError("Missing source")
                worst["wp1"] = max(worst["wp1"], cv2.absdiff(frame[229:729, 32:1568], source).mean())
            if j == 0:
                firsts.append(frame)
            if j == cut["count"]-1:
                tail.append(frame)
            if j % repeat == 0 and k == cut.get("peak_step"):
                peaks.append(frame)
            if key in ("run", "slow") and j % repeat == 0 and k in (43, 44, 45, 56, 57, 58):
                (events if key == "run" else slow).append(frame)
            if (key, k) in (("intro", 1), ("turn", 106), ("walk", 159), ("run", 44),
                            ("run", 57), ("v2", 200), ("trunk_circles", 70), ("arm_circles", 125),
                            ("single_leg", 110), ("total", 1)) and not j % repeat:
                pick.append(frame)
            index += 1
    if (full.read()[0] or lite.read()[0] or index != 7400 or max(worst.values()) > 7
            or len(pick) != 10 or len(events) != 6 or len(slow) != 6):
        raise ValueError((index, worst))
    save_grid(out, "keyframes.jpg", pick, 2, 928)
    save_grid(out, "falls.jpg", events, 2, 896)
    for name, frames in (("first", firsts), ("last", tail), ("peak", peaks), ("slow", slow)):
        for i in range(0, len(frames), 6):
            save_grid(out, f"{name}-{i}.jpg", frames[i:i+6], 2, 672)
    report = dict(master_frames=index, preview_frames=index//2, cuts=len(firsts), peaks=len(peaks),
                  max_frame_mae_8bit=worst, fall_steps_checked=[43,44,45,56,57,58],
                  sheets={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (out/"keyframes.jpg", out/"falls.jpg")})
    (out / "checks.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
