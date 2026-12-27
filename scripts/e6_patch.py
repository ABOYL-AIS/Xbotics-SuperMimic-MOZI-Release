"""Apply only registered E6 reward changes over the unmodified E5-P recipe."""
import json
from pathlib import Path
import subprocess
import sys

src, arm = Path(sys.argv[1]), sys.argv[2]
repo = Path(__file__).resolve().parents[1]
plan = json.loads((repo/"configs/e6.json").read_text())
e5 = json.loads((repo/"configs/e5.json").read_text())
assert plan["arms"][arm] == e5["arms"]["P"] and plan["weight"] == 2.
assert plan["inputs"][arm] == 944 and plan["save_interval"] == 1000
subprocess.run([sys.executable, repo/"scripts/e5_patch.py", src, "P"], check=True)
task = src/"rl/tasks/supermimic"
r = plan["reward"][arm]


def edit(name, old, new):
    path = task/name
    text = path.read_text()
    assert text.count(old) == 1, old
    path.write_text(text.replace(old, new))


for field, old, key in (("anchor_pos_weight", 1.5, "anchor_pos"),
                        ("anchor_pos_std", .11, "anchor_std_m"),
                        ("arm_joint_pos_weight", .22, "arm_joint_pos")):
    edit("configs/reward_cfg.py", f"{field}: float = {old}", f"{field}: float = {r[key]}")
if arm == "PAV":
    low, high = r["gate_m_s"]
    assert abs(high-low-.1) < 1e-12
    edit("e5_velocity.py", "WEIGHT_XY = 2.5", f"WEIGHT_XY = {r['e5_vel_xy']}")
    edit("e5_velocity.py", "dim=-1) - .10", f"dim=-1) - {low}")
    edit("e5_velocity.py", "/ .12**2", f"/ {r['std_m_s']}**2")
