"""Frozen 27-case joins and a separate base-only checkpoint drift check."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from stage4_split import compare_embedded
from stage2_pair import close, dump, sha
from tools.sim2sim import SuperMimicOnnxBundle
from stage2_backend import player
from wp4_probe import forecast, state, context, write, CLIPS

VERSIONS = ("v1", "h16", "h8")


def load(p):
    return json.loads(p.read_text())


def compare(repo, out):
    rows, summary = [], []
    for suite, size, folder in (("base", 15, "stage2-2bc2d70"), ("held", 12, "stage4-1ae55bd")):
        original = repo / "eval/records" / folder
        frozen = load(original / "paired.json")
        for name in ("frames", "contacts", "errors"):
            path = f"{name}.csv.gz"
            if gzip.decompress((out / "v1" / suite / path).read_bytes()) != gzip.decompress(
                (original / path).read_bytes()
            ):
                raise ValueError(f"V1 replay changed {suite}/{path}")
        keys = {(t["clip"], t["delay_ms"]) for t in frozen["trials"]}
        assert len(keys) == size
        for version in VERSIONS:
            data = load(out / version / suite / "paired.json")
            assert data["verified_mj_frames"] == size * 200
            for field in ("library_sha256", "config_sha256", "rules"):
                assert data[field] == frozen[field]
            trials = data["trials"]
            assert len(trials) == size and {(t["clip"], t["delay_ms"]) for t in trials} == keys
            for engine in ("mj", "mx"):
                group = []
                for t in trials:
                    row = dict(
                        suite=suite,
                        version=version,
                        engine=engine,
                        clip=t["clip"],
                        delay=t["delay_ms"],
                        **t[engine],
                    )
                    group.append(row)
                    rows.append(row)
                walk = "02_slow_walk" if suite == "base" else "h02_walk"
                values = [r["xy_rmse_m"] for r in group if r["clip"] == walk]
                assert len(values) == 3
                summary.append(
                    dict(
                        suite=suite,
                        version=version,
                        engine=engine,
                        n=size,
                        survived=sum(r["survived"] for r in group),
                        success=sum(r["success"] for r in group),
                        walk_xy_cm=100 * np.mean(values),
                        walk_alive=sum(r["survived"] for r in group if r["clip"] == walk),
                    )
                )
    write(out / "trials.csv", rows)
    write(out / "summary.csv", summary)
    for row in summary:
        print(row)
    paired = []
    by_key = {(r["version"], r["engine"], r["clip"], r["delay"]): r for r in rows}
    for row in rows:
        if row["version"] == "v1":
            continue
        ref = by_key["v1", row["engine"], row["clip"], row["delay"]]
        changes = {
            k: row[k] - ref[k]
            for k in ("success", "survived", "joint_rmse_rad", "root_rmse_m", "xy_rmse_m")
        }
        paired.append(
            dict(
                version=row["version"],
                suite=row["suite"],
                engine=row["engine"],
                clip=row["clip"],
                delay=row["delay"],
                **changes,
            )
        )
    write(out / "delta_vs_v1.csv", paired)


def drift(prefix, base, out):
    # Each new run has its own matching world model. Compare the first H steps on all 15 base cases.
    snapshots, checks, cases = [], {}, []
    for arm in VERSIONS[1:]:
        run = prefix.with_name(prefix.name + "-" + arm)
        log = [json.loads(line) for line in (out / arm / "metrics.jsonl").read_text().splitlines()]
        for step in (2048, 3072):
            folder = run / "train/checkpoints" / f"iter{step}"
            policy = folder / "policy.onnx"
            checks[f"{arm}-{step}"] = compare_embedded(onnx.load(policy), base)
            report = load(
                out / arm / ("base/mj_oracle" if step == 2048 else "late") / "tracking.json"
            )
            assert report["policy_sha256"] == sha(policy)
            metrics = next(m for m in log if m["iteration"] == step - 1)
            group = []
            for trial in report["trials"]:
                clip, delay = trial["clip"], trial["delay_ms"]
                b = SuperMimicOnnxBundle(policy, motion_npz=base / f"{clip}.npz")
                sim = player(b, delay)
                x = state(sim)
                actions = [np.zeros(19)] * 3
                truth = []
                for _ in range(16):
                    sim.step()
                    actions.append(sim.last_action.copy())
                    truth.append(state(sim))
                group.append((x, actions, truth, context(sim)))
            x, a, y, c = map(np.array, zip(*group, strict=True))
            pred = forecast(folder / "world_model.pt", x, a, c)
            np.savez_compressed(
                out / arm / f"starts-{step}.npz",
                initial=x,
                actions=a,
                actual=y,
                context=c,
                prediction=pred,
            )
            error = pred - y
            for i, t in enumerate(report["trials"]):
                cases.append(
                    dict(
                        arm=arm,
                        step=step,
                        clip=t["clip"],
                        delay=t["delay_ms"],
                        fall=t["first_fall_step"],
                        xy8_mm=1000 * np.linalg.norm(error[i, 7, :2]),
                        xy16_mm=1000 * np.linalg.norm(error[i, 15, :2]),
                    )
                )
            snapshots.append(
                dict(
                    arm=arm,
                    step=step,
                    survived=sum(t["survived"] for t in report["trials"]),
                    success=sum(t["success"] for t in report["trials"]),
                    wm_loss=metrics["Loss/state"],
                    policy_grad=metrics["Policy/grad_norm"],
                    reward=metrics["Policy/reward"],
                    episode=metrics["Train/mean_episode_length"],
                    xy8_mm=1000 * np.sqrt(np.mean(np.sum(error[:, 7, :2] ** 2, axis=1))),
                    xy16_mm=1000 * np.sqrt(np.mean(np.sum(error[:, 15, :2] ** 2, axis=1))),
                )
            )
    write(out / "late.csv", snapshots)
    write(out / "starts.csv", cases)
    dump(out / "embedded.json", checks)


def verify_probe(repo, out):
    # Instrumentation must not change a single source pose.
    import csv
    from stage2_pair import XYZ, ROT, Q

    rec = repo / "eval/records"
    for version in ("v1", "v2"):
        for clip in CLIPS:
            base = not clip.startswith("h")
            folder = rec / ("stage2-2bc2d70" if base else "stage4-1ae55bd")
            if version == "v2":
                folder = rec / "wp2-cfe9d15/v2" / ("base" if base else "held")
            with gzip.open(folder / "frames.csv.gz", "rt") as f:
                poses = [
                    [float(t[n]) for n in XYZ + ROT + Q]
                    for t in csv.DictReader(f)
                    if t["backend"] == "mj" and t["delay_ms"] == "24" and t["clip"] == clip
                ]
            with np.load(out / "probe" / f"{version}-{clip}.npz") as raw:
                close(poses, raw["states"][1:, :26], 0)


if __name__ == "__main__":
    repo, prefix, base, out = map(Path, sys.argv[1:])
    verify_probe(repo, out)
    compare(repo, out)
    drift(prefix, base, out)
