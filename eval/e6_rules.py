"""E6 precision ranking. Only the original 15 MuJoCo base episodes enter each row."""
import math
from statistics import mean
from e1_rules import choose as base_metrics

PRIORITY = ["survived desc", "success desc", "root_m asc", "joint_rad asc", "step asc"]
KEYS = ["PA-42", "PA-123", "PAV-42", "PAV-123"]
OLD = ["P-42", "P-123", "PG-42", "PG-123"]
BASE = ("01_stand", "02_slow_walk", "03_left_turn", "04_arm_gesture", "05_upper_body_dance")


def precision(rows, steps):
    grid = {(step, clip, delay) for step in steps for clip in BASE for delay in (16, 24, 32)}
    assert {(int(r["step"]), r["clip"], int(r["delay_ms"])) for r in rows} == grid
    candidates = base_metrics(rows, steps)["candidates"]
    for c in candidates:
        joint = mean(float(r["joint_rmse_rad"]) for r in rows if int(r["step"]) == c["step"])
        assert math.isfinite(joint) and joint >= 0
        c["joint_rad"] = joint
    winner = min(candidates, key=lambda t: (-t["survived"], -t["success"], t["root_m"],
                                            t["joint_rad"], t["step"]))
    return dict(selected=winner, candidates=candidates)
