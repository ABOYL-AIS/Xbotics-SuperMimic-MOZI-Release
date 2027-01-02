"""Apply the KL term to the staged upstream learner only."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "rl/tasks/supermimic/learners/policy_learner.py"
code = p.read_text()
key = "            if use_caps:"
if code.count(key) != 1:
    raise RuntimeError("unexpected learner")
p.write_text(code.replace(key, """            if hasattr(self, "s5_anchor"):
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                    ref = self.s5_anchor(obs).float()
                kl = 0.5 * ((actions - ref) / self.s5_sigma).square().sum(-1)
                step_aux = step_aux + self.s5_weight * survival * kl
                if t == 0:
                    self.s5_kl.copy_(kl.detach().mean())
            if use_caps:"""))
