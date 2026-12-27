"""Materialize the registered E4 recipe only in the disposable upstream copy."""
import json
from pathlib import Path
import subprocess
import sys

src = Path(sys.argv[1])
plan = json.loads((Path(__file__).resolve().parents[1] / "configs/e4.json").read_text())
arm = plan["arms"][sys.argv[2]]
subprocess.run([sys.executable, Path(__file__).with_name("e1_patch.py"), src, "C"], check=True)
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
