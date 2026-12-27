"""50 Hz endpoint evaluation. Keep post-failure samples."""

import numpy as np

CASES = ("nominal", "slip", "load", "push", "jitter")


def schedule(case, n):
    if case not in CASES:
        raise ValueError(case)
    if case == "jitter":
        return np.random.default_rng(20261226).integers(3, 14, n, dtype=np.int32)
    return np.full(n, 6, dtype=np.int32)


def score(x, y, quat, ref_quat):
    x, y, quat, ref_quat = [
        np.asarray_chkfinite(a, dtype=float) for a in (x, y, quat, ref_quat)
    ]
    if (
        x.shape != y.shape
        or x.ndim != 3
        or x.shape[-1] != 3
        or len(x) < 3
        or quat.shape != ref_quat.shape
        or quat.shape != (len(x), 4)
    ):
        raise ValueError("unaligned endpoints")

    def vertical(q):
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4)
        return 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)

    failures = np.flatnonzero(
        (np.abs(x[:, 0, 2] - y[:, 0, 2]) > 0.25)
        | (np.abs(vertical(quat) - vertical(ref_quat)) > 0.8)
    )
    err = 1000 * (x - y)

    def mean(a):
        return float(np.linalg.norm(a, axis=-1).mean())

    first = int(failures[0]) + 1 if len(failures) else None
    return {
        "failed": int(first is not None),
        "first": first,
        "survival_s": (first or len(x)) * 0.02,
        "g_mpjpe_mm": mean(err),
        "mpjpe_mm": mean(err - err[:, :1]),
        "vel_mm_s": mean(np.diff(err, axis=0) * 50),
        "acc_mm_s2": mean(np.diff(err, n=2, axis=0) * 2500),
    }


def summarize(rows):
    fields = ["failed", "survival_s", "g_mpjpe_mm", "mpjpe_mm", "vel_mm_s", "acc_mm_s2"]
    return dict(
        n=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in fields}
    )
