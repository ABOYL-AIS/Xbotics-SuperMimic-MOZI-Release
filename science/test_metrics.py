import json
import unittest
from pathlib import Path

import numpy as np
from metrics import schedule, score


class TestMetrics(unittest.TestCase):
    def test_derivatives(self):
        y = np.zeros((5, 2, 3))
        x = y.copy()
        x[:, :, 0] = np.arange(5)[:, None] ** 2 * 0.001
        quat = np.tile([1.0, 0, 0, 0], (5, 1))
        m = score(x, y, quat, quat)
        self.assertAlmostEqual(m["g_mpjpe_mm"], 6)
        self.assertEqual(m["mpjpe_mm"], 0)
        self.assertAlmostEqual(m["vel_mm_s"], 200)
        self.assertAlmostEqual(m["acc_mm_s2"], 5000)
        self.assertEqual(m["failed"], 0)
        self.assertAlmostEqual(m["survival_s"], 0.10)

    def test_failure(self):
        y = np.zeros((4, 2, 3))
        x = y.copy()
        x[:, 0, 2] = [0, 0.25, 0.251, 0]
        q = np.tile([1.0, 0, 0, 0], (4, 1))
        self.assertEqual(score(x, y, q, q)["first"], 3)
        a = q.copy()
        a[1] = [0, 1, 0, 0]
        self.assertEqual(score(x, y, a, q)["first"], 2)
        self.assertEqual(score(y, y, a, a)["failed"], 0)
        x[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            score(x, y, q, q)

    def test_lag(self):
        np.testing.assert_array_equal(schedule("jitter", 150), schedule("jitter", 150))
        self.assertEqual(set(schedule("jitter", 500)), set(range(3, 14)))

    def test_split(self):
        locks = Path(__file__).parent / "locks"
        a, b = [
            json.loads((locks / (s + ".json")).read_text()) for s in ("train", "test")
        ]
        self.assertEqual((len(a), len(b)), (64, 13))
        self.assertEqual({r["subject"] for r in a}, {1, 2, 3, 4})
        self.assertEqual({r["subject"] for r in b}, {5})
        self.assertEqual(sum(r["frames"] for r in a + b), 496672)
        self.assertEqual(sum(len(r["e7_windows"]) for r in b), 8)
        for k in ("name", "sha256", "npz", "file"):
            self.assertEqual(len({r[k] for r in a + b}), 77)
        for r in a + b:
            self.assertEqual(r["steps"], round((r["frames"] - 1) * 50 / 30))
            self.assertTrue(r["name"].endswith(f"_subject{r['subject']}.bvh"))


if __name__ == "__main__":
    unittest.main()
