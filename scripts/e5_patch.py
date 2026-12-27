"""Materialize the registered E5 recipe only in the disposable upstream copy."""
import json
from pathlib import Path
import subprocess
import sys

src = Path(sys.argv[1])
plan = json.loads((Path(__file__).resolve().parents[1] / "configs/e5.json").read_text())
arm = plan["arms"][sys.argv[2]]
subprocess.run([sys.executable, Path(__file__).with_name("e1_patch.py"), src, "D" if sys.argv[2] == "PG" else "C"], check=True)
cfg = src / "rl/tasks/supermimic/configs/train_cfg.py"
text = cfg.read_text()
for name, old in (("anchor_ori_yaw_align", "current"), ("actor_hidden_dims", (512, 512)),
                  ("critic_hidden_dims", (512, 512)), ("wm_hidden_dims", (512, 512, 512)),
                  ("history_encoder_dim", 128)):
    (line,) = [s for s in text.splitlines() if s.startswith(f"    {name}:")]
    prefix, value = line.split(" = ")
    assert value == repr(old).replace("'", '"')
    new = tuple(arm[name]) if isinstance(old, tuple) else arm[name]
    text = text.replace(line, prefix + " = " + repr(new).replace("'", '"'))
cfg.write_text(text)

import shutil

task = cfg.parents[1]
assert plan["weight"] == 2. and plan["xy_scale_m"] == .25
assert plan["reward"] == dict(e5_vel_xy=2.5, gate_m_s=[.1, .2], std_m_s=.12,
                              anchor_pos=1.5, anchor_std_m=.11, action_rate=.28,
                              action_accel=.20, foot_slip=.30)


def edit(file, old, new, count=1):
    path = task / file
    content = path.read_text()
    assert content.count(old) == count, old
    path.write_text(content.replace(old, new))


if sys.argv[2] == "PG":
    edit("representations.py", "-tail+2] / 0.1", "-tail+2] / 0.25", 2)
    edit("runners/exporter.py", "rel_pos_b_xy_0p1_clipped", plan["xy_term"], 2)

shutil.copyfile(Path(__file__).with_name("e5_velocity.py"), task / "e5_velocity.py")
edit("configs/reward_cfg.py", "anchor_pos_weight: float = 0.5", "anchor_pos_weight: float = 1.5")
edit("rewards.py", "from .e1_forward import", """from .e5_velocity import real_xy, WEIGHT_XY, velocity_score
from .e1_forward import""")
edit("rewards.py", '    env_cfg.rewards["e1_forward"] =', '''    env_cfg.rewards["e5_vel_xy"] = RewardTermCfg(func=real_xy, weight=WEIGHT_XY)
    env_cfg.rewards["e1_forward"] =''')
edit("rewards.py", "    reward = reward + WEIGHT * forward_score", """    reward = reward + WEIGHT_XY * velocity_score(pred_lin_vel[..., 0, :], target_lin_vel[..., 0, :])
    reward = reward + WEIGHT * forward_score""")
