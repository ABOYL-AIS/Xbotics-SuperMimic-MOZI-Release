"""Rank complete snapshots with MuJoCo on the original five training clips only."""
import json
import statistics
import sys
import zipfile
from pathlib import Path

import onnx

from stage4_split import compare_embedded, inventory, sha

def rank(row):
    return row["survived"], row["success"], -row["mean_root_m"]


def select(repo, archive, run, out):
    split = json.loads((run / "split.json").read_text())
    manifest = json.loads((run / "train/manifest.json").read_text())
    if (manifest["motion_sha256"] != split["training_sha256"]
            or manifest["motion_clips"] != [r["clip"] for r in split["training"]]
            or manifest["motion_frames"] != 2010):
        raise ValueError("Trainer manifest mismatch")
    pinned = json.loads((repo / "eval/records/stage4-1ae55bd/split.json").read_text())
    if sha(archive.read_bytes()) != pinned["archive_sha256"]:
        raise ValueError("Unexpected archive")
    configs = [json.loads((repo / "configs" / name).read_text()) for name in ("stage1.json", "wp2-extra.json")]
    clips = configs[0]["clips"] + configs[1]["clips"]
    with zipfile.ZipFile(archive) as z:
        digest, rows = inventory({"clips": clips}, run / "refs", z,
                                 {r["clip"]: r["npz_sha256"] for r in split["training"]})
    if digest != split["training_sha256"] or rows != split["training"] or rows[:5] != pinned["training"]:
        raise ValueError("Training library changed")
    for key in pinned["overlap"]:
        if {r[key] for r in rows} & {r[key] for r in pinned["heldout"]}:
            raise ValueError(f"Overlap with held-out references: {key}")
    candidates = []
    interval = manifest["cli_args"]["save_interval"]
    if interval not in (128, 512) or manifest["cli_args"]["iterations"] != interval * 6:
        raise ValueError("Unexpected snapshot schedule")
    for step in range(interval, interval * 7, interval):
        folder = run / "train/checkpoints" / f"iter{step:04d}"
        hashes = {name: digest for digest, name in
                  (line.split() for line in (folder / "sha256.txt").read_text().splitlines())}
        if set(hashes) != {"actor.pt", "critic.pt", "world_model.pt", "policy.onnx"}:
            raise ValueError("Incomplete snapshot")
        for name, digest in hashes.items():
            if sha((folder / name).read_bytes()) != digest:
                raise ValueError(f"Corrupt snapshot {step}: {name}")
        model = onnx.load(folder / "policy.onnx")
        metadata = {p.key: p.value for p in model.metadata_props}
        if metadata["motion_sha256"] != split["training_sha256"]:
            raise ValueError("Wrong training library")
        errors = compare_embedded(model, run / "refs")
        report = json.loads((out / "selection" / str(step) / "tracking.json").read_text())
        trials = report["trials"]
        expected = {(r["clip"], d) for r in split["training"][:5] for d in (16, 24, 32)}
        if (report["policy_sha256"] != hashes["policy.onnx"] or len(trials) != 15
                or {(t["clip"], t["delay_ms"]) for t in trials} != expected):
            raise ValueError("Selection inputs changed")
        candidates.append(dict(step=step, hashes=hashes, training_npz_vs_baked_max_abs=errors,
                               survived=sum(t["survived"] for t in trials),
                               success=sum(t["success"] for t in trials),
                               mean_root_m=statistics.mean(t["root_position_rmse_m"] for t in trials)))
    choice = max(candidates, key=rank)
    (out / "selection.json").write_text(json.dumps(dict(selected=choice["step"], candidates=candidates),
                                                   indent=2, allow_nan=False) + "\n")


def finalize(out):
    candidates = []
    for phase in ("train", "tune"):
        report = json.loads((out / phase / "selection.json").read_text())
        candidates.extend(dict(phase=phase, **r) for r in report["candidates"])
    choice = max(candidates, key=rank)
    (out / "selection.json").write_text(json.dumps(choice, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        finalize(Path(sys.argv[1]))
    else:
        select(*map(Path, sys.argv[1:]))
