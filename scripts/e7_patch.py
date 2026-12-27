"""Apply the audited E5-PG implementation and change only registered reward fields."""
import json
from pathlib import Path
import subprocess
import sys

src, arm = Path(sys.argv[1]), sys.argv[2]
repo = Path(__file__).resolve().parents[1]
plan = json.loads((repo/"configs/e7.json").read_text())
pg = json.loads((repo/"configs/e5.json").read_text())
assert plan["arms"][arm] == dict(pg["arms"]["PG"], iterations=12000)
assert plan["inputs"][arm] == 946 and plan["cutoff"] == 10000
for field in ("xy_term", "xy_scale_m", "weight", "save_interval", "seeds", "split_sha256",
              "yaw_bias_rad", "zero_bias_probability"):
    assert plan[field] == pg[field]
r = plan["reward"][arm]
weight, std = {"PGA": (.55, .11), "PGAH": (.80, .14)}[arm]
assert r == dict(pg["reward"], arm_joint_pos=weight, arm_std_rad=.15, anchor_std_m=std)
subprocess.run([sys.executable, repo/"scripts/e5_patch.py", src, "PG"], check=True)
cfg = src/"rl/tasks/supermimic/configs/reward_cfg.py"
text = cfg.read_text()
for field, old, new in (("arm_joint_pos_weight", .22, r["arm_joint_pos"]),
                        ("anchor_pos_std", .11, r["anchor_std_m"])):
    line = f"{field}: float = {old}"
    assert text.count(line) == 1
    text = text.replace(line, f"{field}: float = {new}")
cfg.write_text(text)
