"""S5 fixed endpoints. No test-set choice of policies, settings or stopping time."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = "3ae4ae4b5d78e09e391eb5d75686436cd95f40f6b6ab61e506b5a4c20fba93f7"
TEST = "8b98d88581ef22792e1bc38e9c128ecc23a3cc65778c42c31b91036414935e0e"
SEEDS = (42, 123, 456)
BATCH = 2048
STEPS = {"curr-sm": 3072, "rev-sm": 24576}
SIGMA, KL_WEIGHT = 0.10, 0.002
LR = 5e-6


def course(step):
    if not 0 <= step < STEPS["curr-sm"]:
        raise ValueError("outside curriculum")
    # probability of a lower-friction episode, bounds, max jitter (4 ms ticks)
    return ((0.05, 0.42, 0.60, 0), (0.15, 0.25, 0.50, 1),
            (0.25, 0.12, 0.40, 2))[step // 1024]


def parent(seed):
    if seed not in SEEDS:
        raise ValueError("unexpected seed")
    job = f"sm-{seed}"
    r = json.loads((HERE / "evidence/s2" / job / "receipt.json").read_text())
    if r["job"] != job or r["locks"]["train"] != TRAIN or r["scheduler"]["exit_code"] != 0:
        raise ValueError("unverified parent")
    return r


def jobs():
    return {f"{a}-{s}": (a, s, n * BATCH) for a, n in STEPS.items() for s in SEEDS}


def record_survivors(path, rows):
    """Keep the original JSON encoding. Never replace an archived diagnostic."""
    expected = (json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != expected:
            raise ValueError("survivor diagnostics differ from archive")
        return
    with path.open("xb") as stream:
        stream.write(expected)


def validate(key, records, history, scheduler):
    arm, seed, n = jobs()[key]
    d = json.loads((HERE / "s5_dispatch.json").read_text())[key]
    if scheduler["exit_code"] != 0 or scheduler["job_id"] != d["id"]:
        raise ValueError("wrong scheduler receipt")
    if not records or any(line.split()[:3] != [d["revision"], arm, str(seed)]
                          for line in records):
        raise ValueError("wrong release")
    expected = parent(seed)["done"]["latest.pt"] if arm == "curr-sm" else None
    if [r["step"] for r in history] != list(range(128, STEPS[arm]+1, 128)):
        raise ValueError("incomplete budget")
    for r in history:
        if (r["parent"] != expected or r["transitions"] != r["step"] * BATCH
                or not 0 < r["seconds"] < float("inf")):
            raise ValueError("parent, count or time mismatch")
        if arm == "curr-sm":
            if tuple(r["curriculum"]) != course(r["step"] - 1) or not 0 <= r["kl_first"] < float("inf"):
                raise ValueError("curriculum or KL")
        elif r["mx_substeps"] != 5 * r["transitions"]:
            raise ValueError("native substeps")
    return expected
