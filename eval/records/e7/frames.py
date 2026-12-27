"""Additional lab check of all raw frames. Requires NumPy, no simulator or GPU."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def load_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(root):
    report = root/"report"
    split = json.loads((report/"split.json").read_text())
    scores = {(r["key"], r["clip"], r["delay"]):r for r in load_rows(report/"trials.csv")}
    keys = json.loads((report/"matrix.json").read_text())["keys"]
    assert len(keys) == 4 and len(scores) == 144
    count = passed = 0
    margins = []
    expected = ["head"] + [side+"_"+part for side in ("right","left")
                            for part in ("shoulder_pitch","shoulder_roll","elbow","hip_pitch",
                                         "hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")]
    for key in keys:
        ok = {}
        for suite in ("base", "held", "video"):
            base = root/"evaluation"/key/suite
            traces = defaultdict(list)
            with gzip.open(base/"frames.csv.gz", "rt") as f:
                reader = csv.DictReader(f)
                assert [n[2:] for n in reader.fieldnames if n.startswith("q_")] == expected
                for row in reader:
                    trace = traces[row["clip"],row["delay_ms"],row["backend"]]
                    assert int(row["step"]) == len(trace)+1
                    trace.append([float(row[k]) for k in ("root_x","root_y","root_z","rot_x","rot_y")]
                                 + [float(row["q_"+name]) for name in expected])
                    count += 1
            for c in split[suite]["clips"]:
                clip = c["clip"]
                src = base/"refs"/(clip+".npz")
                assert hashlib.sha256(src.read_bytes()).hexdigest() == c["npz_sha256"]
                with np.load(src, allow_pickle=False) as motion:
                    xyz = motion["body_pos_w"][1:201,0,:]
                    q = motion["joint_pos"][1:201]
                for delay in ("16","24","32"):
                    pair = scores[key,clip,delay]
                    assert pair["suite"] == suite
                    for bk in ("mj","mx"):
                        arr = np.asarray_chkfinite(traces.pop((clip,delay,bk)))
                        assert arr.shape == (200,24)
                        survived = np.all((arr[:,2]>=.12) & (1-2*(arr[:,3:5]**2).sum(1)>=.5))
                        root_m = np.sqrt(np.mean(((arr[:,:3]-xyz)**2).sum(1)))
                        joint = np.sqrt(np.mean((arr[:,5:]-q)**2))
                        assert abs(root_m-float(pair[bk+"_root_rmse_m"])) < 1e-10
                        assert abs(joint-float(pair[bk+"_joint_rmse_rad"])) < 1e-10
                        assert survived == (pair[bk+"_survived"] == "True")
                        ok[bk] = survived and root_m <= .08 and joint <= .30
                        assert ok[bk] == (pair[bk+"_success"] == "True")
                        margins.append((1000*(.08-root_m),.30-joint,key,clip,delay,bk))
                    assert all(ok.values()) == (pair["both_success"] == "True")
                    passed += int(all(ok.values()))
            assert not traces
    assert count == 57600 and len(margins) == 288
    print("frames",count,"paired successes",passed)
    for i,unit in enumerate(("mm","rad")):
        row = min(margins,key=lambda x:x[i])
        print("minimum margin",float(row[i]),unit,*row[2:])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check(Path(sys.argv[1]))
