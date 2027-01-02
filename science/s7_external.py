"""Offline preregistration checks. Optionally compare pinned public Git trees via gh."""
import argparse
import json
import subprocess

from s7_lock import DEST, HERE, sha, verify

DIGESTS = {
    "beyond":"d0d20546118805bb4cabdfd45acea12794f7dc987c66299bfeb7e6425386d7c6",
    "uni":"d4ab7dc82aec3051d568ecc1c7fee3779815021cf51bda67ce7c7118abf6fd75",
}


def check(name, raw, plan, upstream=False):
    if sha(raw) != DIGESTS[name]:
        raise ValueError("external proposal changed")
    x = json.loads(raw)
    if (x["status"] != "proposal_only" or x["plan_sha256"] != sha((DEST/"plan.json").read_bytes())
            or x["seeds"] != plan["seeds"] or x["test_engines"] != plan["engines"]
            or x["test_cases"] != plan["cases"] or x["train_clips"] != plan["clips"]["train"]
            or x["test_clips"] != plan["clips"]["test"]):
        raise ValueError("unexpected population")
    a,c = x["policy_joints"], x["tree_joints"]
    n = len(a)
    if (n != 19 or len(set(a)) != n or sorted(c) != sorted(a)
            or [c.index(j) for j in a] != [0,1,2,3,6,5,4,7,8,9,10,11,12,15,14,13,16,17,18]
            or len(set(x["tracked"])) != 11 or not set(x["end_effectors"]) <= set(x["tracked"])):
        raise ValueError("MOZI anatomy")
    if name == "beyond":
        steps = x["rollout"]*x["iterations"]
        if (x["actor_inputs"] != 5*n+15
                or x["critic_inputs"] != x["actor_inputs"]+9*len(x["tracked"])):
            raise ValueError("G1 tracking features")
    else:
        steps = max(x["history"], x["wm_window"], x["warmup_steps"])
        accumulated = 0.
        for _ in range(x["iterations"]):
            accumulated += 1./x["utd"]
            steps += int(accumulated)
            accumulated -= int(accumulated)
        if (x["reference_dim"] != 13+2*n or x["obs_frame_dim"] != 6+3*n
                or x["goal_frame_dim"] != 15+2*n):
            raise ValueError("UniLab features")
    if x["transitions"] != steps*x["envs"]:
        raise ValueError("budget")
    if upstream:
        path = "repos/{repository}/git/trees/{commit}?recursive=1".format(**x)
        tree = json.loads(subprocess.check_output(["gh","api",path]))
        blobs = {o["path"]:o["sha"] for o in tree["tree"] if o["type"]=="blob"}
        if (tree["truncated"] or any(blobs.get(p) != oid for p,oid in x["git_blobs"].items())):
            raise ValueError("source mismatch")
    return x


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--upstream", action="store_true")
    args = cli.parse_args()
    plan = verify()
    for arm in DIGESTS:
        obj = check(arm,(HERE/f"s7_{arm}.json").read_bytes(),plan,args.upstream)
        print(arm, obj["status"], obj["transitions"], len(obj["git_blobs"]), "blobs")
