"""Patch only the copied trainer. Use the original arm C for the library control."""
import shutil
import subprocess
import sys
from pathlib import Path

assert sys.argv[2] in ("C", "H")
subprocess.run([sys.executable, Path(__file__).with_name("e1_patch.py"), sys.argv[1], "C"], check=True)
if sys.argv[2] == "H":
    root = Path(sys.argv[1]) / "rl/tasks/supermimic"
    shutil.copyfile(Path(__file__).with_name("e3_heading.py"), root / "e1_forward.py")
    p = root / "rewards.py"
    s = p.read_text().replace("WEIGHT, forward_score, real_forward", "WEIGHT, heading_score, real_forward")
    old = "forward_score(pred_lin_vel[..., 0, :], target_lin_vel[..., 0, :])"
    assert s.count(old) == 1
    p.write_text(s.replace(old, """heading_score(
        pred_lin_vel[..., 0, :], aux_state[..., 3:7], pred_ang_vel[..., 0, :],
        target_lin_vel[..., 0, :], target_quat[..., 0, :], target_ang_vel[..., 0, :])"""))
