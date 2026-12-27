"""CPU regression tests for the predeclared ordering and archived dual-engine reader."""
import json
import sys
import tempfile
from pathlib import Path

from e1_report import suite_rows
from e1_rules import STEPS, SLOW, choose


def ordering():
    def trials():
        for step in STEPS:
            for clip in (SLOW, "stand", "turn", "arm", "dance"):
                for delay in (16, 24, 32):
                    yield dict(step=step, clip=clip, delay_ms=delay, sha256=str(step), success=False,
                               survived=True, progress_cm=-4, root_position_rmse_m=.1)
    rows = list(trials())

    def check(step):
        assert choose(rows)["selected"]["step"] == step

    check(1000)
    rows[15]["root_position_rmse_m"] = .09
    check(2000)
    rows[30]["progress_cm"] = -3
    check(3000)
    rows[45]["success"] = True
    rows[45]["root_position_rmse_m"] = .01
    check(4000)
    rows[46]["survived"] = False
    check(3000)
    try:
        choose(rows[:-1])
    except AssertionError:
        return
    raise RuntimeError("Partial matrix was accepted")


def frozen(repo, refs, tmp):
    import numpy as np
    from e1_select import score
    from stage2_pair import POLICY_SHA
    base = repo / "eval/records/stage2-2bc2d70"
    for name in ("paired.json", "frames.csv.gz"):
        (tmp / name).symlink_to(base / name)
    targets = {}
    for p in refs.glob("*.npz"):
        with np.load(p) as f:
            targets[p.stem] = f["body_pos_w"][[0, -1], 0, :2].tolist()
    (tmp / "targets.json").write_text(json.dumps(targets))
    rows = list(suite_rows(tmp, "base", {"sha256": POLICY_SHA}, "v1"))
    assert len(rows) == 15 and sum(r["both_success"] for r in rows) == 12
    assert sum(r["both_survived"] for r in rows) == 15
    # Test the actual 15-trial selection path on a frozen, base-only E0 checkpoint.
    run = Path(sys.argv[3]) / "e0-2058d3b-full"
    cfg = json.loads((repo / "configs/stage1.json").read_text())
    scored = list(score(run, "A", 1000, refs, cfg))
    assert len(scored) == 15 and sum(r["success"] for r in scored) == 14
    assert sum(r["survived"] for r in scored) == 15
    assert abs(next(r["progress_cm"] for r in scored if r["clip"] == SLOW and r["delay_ms"] == 24) - 2.79044668) < 1e-5
    print("PASS ordering, incomplete input rejection, V1 pair reader and E0 base replay")


if __name__ == "__main__":
    ordering()
    if len(sys.argv) > 1:
        with tempfile.TemporaryDirectory() as tmp:
            frozen(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp))
