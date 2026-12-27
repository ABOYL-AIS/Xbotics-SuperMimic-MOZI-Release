"""Pure, deterministic E1 selection shared with the offline verifier."""
import math
from statistics import mean

ARMS = ("A", "B", "C", "D")
SEEDS = (42, 123)
STEPS = tuple(range(1000, 8001, 1000))
SLOW = "02_slow_walk"


def choose(rows, steps=STEPS):
    assert len(rows) == len(steps)*15
    rank = []
    for step in steps:
        trials = [r for r in rows if int(r["step"]) == step]
        assert len({(r["clip"], int(r["delay_ms"])) for r in trials}) == len(trials) == 15
        assert len({r["sha256"] for r in trials}) == 1
        slow = [r for r in trials if r["clip"] == SLOW]
        assert sorted(int(r["delay_ms"]) for r in slow) == [16, 24, 32]
        progress = mean(float(r["progress_cm"]) for r in slow)
        error = mean(float(r["root_position_rmse_m"]) for r in trials)
        assert math.isfinite(progress) and math.isfinite(error)
        rank.append(dict(step=step, sha256=trials[0]["sha256"],
                         survived=sum(str(t["survived"]) == "True" for t in trials),
                         success=sum(str(t["success"]) == "True" for t in trials),
                         slow_cm=progress, root_m=error))
    best = min(rank, key=lambda r: (-r["survived"], -r["success"], -r["slow_cm"],
                                    r["root_m"], r["step"]))
    return dict(selected=best, candidates=rank)
