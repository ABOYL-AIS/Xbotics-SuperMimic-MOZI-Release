"""Predeclared training endpoints and evaluation matrix. No simulator imports."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCALE = (12582912, 25165824, 50331648, 100663296, 201326592)
SEEDS = (42, 123, 456)
ARMS = {"ua-sm": (SCALE[2],), "ua-ppo": (SCALE[2],), "native": (1048576,),
        "scale-ppo": SCALE, "scale-sm": SCALE[:3], "sm": (SCALE[2],)}


def plan():
    for arm, nodes in ARMS.items():
        for seed in SEEDS:
            job = f"{arm}-{seed}"
            if arm != "sm":
                suite = "ua" if arm.startswith("ua-") else "subject"
                for n in nodes:
                    yield f"{job}-{n}", (job, arm, seed, n, suite)
            if arm in ("sm", "ua-sm"):
                yield f"{job}-wp1", (job, arm, seed, nodes[-1], "wp1")


def dispatch(job):
    if job.startswith("sm-"):
        r = json.loads((HERE / "evidence/s2" / job / "receipt.json").read_text())
        return dict(id=r["scheduler"]["job_id"], revision=r["train_commit"])
    return json.loads((HERE / "s4_dispatch.json").read_text())[job]


def files(arm):
    return ["latest.pt", "policy.onnx", "train.jsonl", "git_commit.txt"] + [
        f"nodes/{n}/policy.onnx" for n in ARMS[arm][:-1]
    ]


if __name__ == "__main__":
    print("\n".join(dict(plan())))
