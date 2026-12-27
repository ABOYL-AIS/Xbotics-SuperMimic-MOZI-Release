"""Replay every scheduled snapshot and record the fixed-set checkpoint selection."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "config", "references", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scorer = Path(__file__).with_name("stage1_tracking.py")
    records = []
    for iteration in (1024, 2048, 3072, 4096):
        policy = Path("train/checkpoints") / f"policy_iter{iteration}.onnx"
        folder = args.output / str(iteration)
        subprocess.run(
            [sys.executable, scorer, args.config, args.run / policy, args.references, folder],
            check=True,
        )
        tracking = json.loads((folder / "tracking.json").read_text())
        records.append({
            "iteration": iteration, "policy": policy.as_posix(),
            "policy_sha256": tracking["policy_sha256"],
            "successes": sum(t["success"] for t in tracking["trials"]),
            "survivors": sum(t["survived"] for t in tracking["trials"]),
            "trials": len(tracking["trials"]),
        })
    # The reported comparison uses all four scheduled snapshots, including regressions.
    selected = max(records, key=lambda r: (r["successes"], r["survivors"], -r["iteration"]))
    report = {"candidates": records, "selected": selected}
    (args.output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(selected))


if __name__ == "__main__":
    main()
