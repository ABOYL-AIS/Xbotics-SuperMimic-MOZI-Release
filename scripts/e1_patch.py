"""Patch the disposable upstream copy only. Keep WM, critic and orientation intact."""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "rl/tasks/supermimic"


def change(name, before, after):
    path = root / name
    text = path.read_text()
    assert text.count(before) == 1, before
    path.write_text(text.replace(before, after))


arm = sys.argv[2]
assert arm in ("A", "B", "C", "D")
if arm in ("C", "D"):
    shutil.copyfile(Path(__file__).with_name("e1_forward.py"), root / "e1_forward.py")
    change("rewards.py", "from .configs.asset_cfg import TREE_JOINTS",
           "from .e1_forward import WEIGHT, forward_score, real_forward\nfrom .configs.asset_cfg import TREE_JOINTS")
    change("rewards.py", '    env_cfg.rewards.pop("self_collisions", None)',
           '''    env_cfg.rewards.pop("self_collisions", None)
    env_cfg.rewards["e1_forward"] = RewardTermCfg(func=real_forward, weight=WEIGHT)''')
    line = "    reward = sum(w * torch.exp(-err / (std**2)) for err, w, std in terms)"
    change("rewards.py", line, line +
           "\n    reward = reward + WEIGHT * forward_score(pred_lin_vel[..., 0, :], target_lin_vel[..., 0, :])")
if arm not in ("B", "D"):
    sys.exit(0)

rep = "representations.py"
change(rep, "return num_goals - GOAL_REL_POS_DIM", "return num_goals - GOAL_REL_POS_DIM + 2")
change(rep, "return fn(content, root_pos, root_quat, target_pos, target_quat)",
       """wm, actor = fn(content, root_pos, root_quat, target_pos, target_quat)
        tail = GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
        return wm, torch.cat([actor, (wm[..., -tail:-tail+2] / 0.1).clamp(-1., 1.)], dim=-1)""")
change(rep, "wm_goal[..., -GOAL_REL_ORI_DIM:]], dim=-1)",
       "wm_goal[..., -GOAL_REL_ORI_DIM:], (wm_goal[..., -tail:-tail+2] / 0.1).clamp(-1., 1.)], dim=-1)")
export = "runners/exporter.py"
for old in ('actor_terms + ["command", "motion_anchor_ori_b"]',
            '["command", "motion_anchor_ori_b"] if ts.name'):
    change(export, old, old.replace('"motion_anchor_ori_b"', '"motion_anchor_ori_b", "rel_pos_b_xy_0p1_clipped"'))
change(export, "len(actor_terms) + [1, 1]", "len(actor_terms) + [1, 1, 1]")
