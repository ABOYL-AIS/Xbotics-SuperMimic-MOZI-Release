"""Gate actor unfreezing on identical actor state and measured critic/dynamics updates."""

import json
import sys
from pathlib import Path

import torch


def verify(warm):
    deltas = {}
    for component in ("actor", "critic", "world_model"):
        states = [torch.load(warm / "checkpoints" / step / f"{component}.pt", map_location="cpu")
                  for step in ("iter0000", "iter0256")]
        if component == "world_model":
            states = [s["dynamics"] for s in states]
        a, b = states
        if a.keys() != b.keys():
            raise ValueError(component)
        deltas[component] = {k: float((a[k].double() - b[k].double()).abs().max()) for k in a}
    (warm / "warm_delta.json").write_text(json.dumps(deltas, indent=2, allow_nan=False) + "\n")
    if any(deltas["actor"].values()) or any(
        not any(v > 0 for k, v in deltas[c].items() if k.endswith("weight"))
        for c in ("critic", "world_model")
    ):
        raise ValueError("Warm-up actor/critic/dynamics gate failed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
