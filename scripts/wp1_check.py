"""Decode the WP1 deliverables, verify synchronization and extract review frames."""
import csv
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def verify(out):
    video = json.loads((out / "video.json").read_text())
    pose = json.loads((out / "pose/pose.json").read_text())
    clips = {r["clip"]: r for r in pose["clips"]}
    with (out / "sync.csv").open() as f:
        sync = list(csv.DictReader(f))
    with gzip.open(out / "frames.csv.gz", "rt") as f:
        frames = list(csv.DictReader(f))
    full = cv2.VideoCapture(str(out / "wp1.mp4"))
    small = cv2.VideoCapture(str(out / "wp1-preview.mp4"))
    if full.get(cv2.CAP_PROP_FPS) != 50 or small.get(cv2.CAP_PROP_FPS) != 25:
        raise ValueError("Unexpected video rate")
    selected, pictures, dt, source_mae, preview_mae = [], [], [], [], []
    i = 0
    for trial in video["cases"]:
        name = trial["clip"]
        raw = np.load(out / "pose" / (name + ".npy"), mmap_mode="r")
        subset = [r for r in frames if r["clip"] == name and int(r["delay_ms"]) == trial["delay_ms"]]
        check = {1, trial["peak_step"]}
        falls = {}
        for bk in ("mj", "mx"):
            rows = [r for r in subset if r["backend"] == bk]
            if [int(r["step"]) for r in rows] != list(range(1, 201)):
                raise ValueError("Missing endpoints")
            falls[bk] = next((int(r["step"]) for r in rows if float(r["root_z"]) < .12 or
                              1 - 2*(float(r["rot_x"])**2 + float(r["rot_y"])**2) < .5), 201)
            if falls[bk] <= 200:
                check.update(range(falls[bk]-1, falls[bk]+2))
        for k in range(1, 201):
            row = sync[i]
            ok, img = full.read()
            j = round(k/50 * pose["fps"])
            dt.append(abs(j/pose["fps"] - k/50))
            if (not ok or row["clip"] != name or int(row["delay_ms"]) != trial["delay_ms"]
                    or int(row["frame_0based"]) != i or int(row["step"]) != k
                    or int(row["source_frame_0based"]) != clips[name]["first_frame"] + j
                    or any(int(row[b+"_fall"]) != (k >= falls[b]) for b in falls)
                    or any(float(row[b+"_bound_ndc"]) >= .98 for b in falls)):
                raise ValueError(f"Sync or framing mismatch at {i}")
            rgb = cv2.resize(raw[j], (512, 288), interpolation=cv2.INTER_AREA)
            source_mae.append(cv2.absdiff(rgb[:, :, ::-1], img[88:376, :512]).mean())
            if i % 2 == 0:
                ok, preview = small.read()
                if not ok:
                    raise ValueError("Short preview")
                down = cv2.resize(img, (1152, 376), interpolation=cv2.INTER_AREA)
                preview_mae.append(cv2.absdiff(preview, down).mean())
            if k in check:
                selected.append(i)
                pictures.append(img)
            i += 1
    if (full.read()[0] or small.read()[0] or len(sync) != i or max(dt) > .5/pose["fps"]
            or max(source_mae) > 8 or max(preview_mae) > 8):
        raise ValueError("Timing, crop or encode mismatch")
    if not cv2.imwrite(str(out / "wp1-qa.png"), np.vstack(pictures)):
        raise ValueError("Sheet write failed")
    report = dict(full_frames=i, preview_frames=len(preview_mae), sheet_frames_zero_based=selected,
                  max_time_error_s=max(dt), max_source_mae_8bit=max(source_mae),
                  max_preview_mae_8bit=max(preview_mae))
    (out / "video_check.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
