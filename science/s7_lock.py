"""Rebuild the two manifests and preregistration without a simulator."""
import argparse
import json
import os
from pathlib import Path

from s7_plan import ARCHIVE, HERE, LIMITS, encode, manifests, sha

DEST = HERE/"s7locks"
REV = "94944285f4c9f356135525e5060446c4db5a1f35"
SEEDS = [42, 123, 456]
ORIGINS = {"s2": "sm", "s5": "rev-sm", "s6": "train_dual-sm"}
FILES = ("pilot.json", "inventory.json", "train.json", "test.json")


def plan():
    records = json.loads((DEST/"inventory.json").read_bytes())
    locks = manifests(records)
    if sum(r["frames"] for r in records) != 4779750:
        raise ValueError("source frame count")
    pilots = sorted((r for r in records if r["pilot"]), key=lambda r:r["path"])
    if sum(not r["reject"] for r in pilots) < 30:
        raise ValueError("pilot gate")
    expected = {"pilot": pilots, "inventory": sorted(records, key=lambda r:r["name"]), **locks}
    for name, rows in expected.items():
        if (DEST/(name+".json")).read_bytes() != encode(rows):
            raise ValueError("archive mismatch: "+name)
    if {r["style"] for r in locks["train"]} & {r["style"] for r in locks["test"]}:
        raise ValueError("style leakage")
    actors = {}
    for stage, arm in ORIGINS.items():
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            receipt = json.loads((HERE/"evidence"/stage/name/"receipt.json").read_bytes())
            actors[name] = receipt["done"]["policy.onnx"]
    if len(set(actors.values())) != 9:
        raise ValueError("non-unique source policies")
    return dict(
        dataset="100STYLE", source="https://zenodo.org/records/8127870",
        archive_sha256=ARCHIVE, converter=REV, finalizer="842967969b94112c1f2738ce32c1323d85c8a299", protocol="Unseen-Style",
        actor_count=1, cuts="zero-based [start,stop)", fps=50, seeds=SEEDS,
        filters=LIMITS, support_rule="any contacting foot <= 0.60 m/s",
        locks={k:sha((DEST/k).read_bytes()) for k in FILES},
        styles={k:sorted({r["style"] for r in rows}) for k,rows in locks.items()},
        clips={k:len(rows) for k,rows in locks.items()},
        steps={k:sum(r["steps"] for r in rows) for k,rows in locks.items()},
        lafan1_endpoints=actors,
        from_scratch=dict(
            engine="mj", endpoint="final", parent=None, total_per_job=100663296,
            common="gencoord-moziv1", actor_hidden=[512,512], critic_hidden=[512,512],
            sm=dict(steps=49152, envs=2048, recipe="S2 SM"),
            ppo=dict(steps=24576, envs=4096, algorithm="rsl-rl-lib==5.0.1",
                     config="mjlab==1.3.0 tracking G1 PPO, MOZI interface and matched width",
                     implementation_sha256="a2d35e7ad7b884c80b7434e7d2ce785a6da1e18d93c96f1179fbd3a208669f8c",
                     config_sha256="88a8a0acc8052a4bb64957a93ab2a88fa345ee84f63e405ffc6fa70148c6e104",
                     rollout=24, init_std=1.0, learn_std=True, normalized_obs=True,
                     epochs=5, minibatches=4, clip=.2, clipped_value=True, value_coef=1.,
                     entropy=.005, lr=.001, schedule="adaptive", desired_kl=.01,
                     gamma=.99, lam=.95, grad_norm=1.0, optimizer="adam")),
        engines=["mj","mx"], cases=["nominal","slip","load","push","jitter"],
        comparison=["rev-sm vs sm", "dual-sm vs sm", "dual-sm vs rev-sm", "new sm vs new ppo", "new sm vs sm"],
        primary="failures per seed, engine and case; pair identical clips",
        secondary=["survival_s","g_mpjpe_mm","mpjpe_mm","vel_mm_s","acc_mm_s2",
                   "recovered","new_failures","both_survived_delta_g_mpjpe_mm","survivor_flags"],
        frozen_code={name:sha((HERE/name).read_bytes()) for name in
                     ["data.py","s7_plan.py","s7_prepare.py","metrics.py","benchmark.py","s5_tables.py"]},
        total_trials=15*2*5*len(locks["test"]),
        total_endpoints=15*2*5*sum(r["steps"] for r in locks["test"]))


def verify(raw=False):
    obj = plan()
    if (DEST/"plan.json").read_bytes() != encode(obj):
        raise ValueError("preregistration mismatch")
    if raw:
        # s7_prepare verify handles NPZ hashes. Check source bytes and old policies here.
        base = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench"
        for name in FILES:
            if (base/"s7/refs-v1"/name).read_bytes() != (DEST/name).read_bytes():
                raise ValueError(name)
        import zipfile
        from s7_plan import catalog
        source = Path(os.environ["LAB_DATA_ROOT"])/"xbotics-supermimic/100style_raw/100STYLE.zip"
        records = {r["name"]:r for r in json.loads((DEST/"inventory.json").read_bytes())}
        with zipfile.ZipFile(source) as archive:
            for clip in catalog(archive):
                row = records[clip["name"]]
                if (any(row[k] != v for k,v in clip.items())
                        or sha(archive.read(clip["path"])) != row["sha256"]):
                    raise ValueError(clip["name"])
        for key, digest in obj["lafan1_endpoints"].items():
            stage = "s6" if key.startswith("train_") else "s5" if key.startswith("rev-") else ""
            policy = base/stage/"jobs"/key.removeprefix("train_")/"policy.onnx"
            if sha(policy.read_bytes()) != digest:
                raise ValueError(key)
    return obj


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--raw", action="store_true")
    result = verify(cli.parse_args().raw)
    print("S7 lock OK", result["clips"], result["total_trials"], result["total_endpoints"])
