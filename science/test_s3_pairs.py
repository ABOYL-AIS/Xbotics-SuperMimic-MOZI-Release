"""Cross-check pairing against the archived S2 parent comparison."""
import unittest

from s2 import E, indexed, parent_deltas, scores
from s3_pairs import compare


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.base = E / "s2"
        self.before = indexed(self.base, "sm", 123)
        self.after = indexed(self.base, "mx", 123)

    def test_counts_and_delta_direction(self):
        reference = list(parent_deltas(self.base, list(scores(self.base / "mx-123"))))
        expected = {(r["case"], r["engine"]): r for r in reference}
        results = list(compare(self.before, dict(reversed(self.after.items()))))
        self.assertEqual(len(results), 10)
        for row in results:
            ref = expected[row["case"], row["engine"]]
            self.assertEqual(row["new_failures"], ref["new_failures"])
            self.assertEqual(row["recovered"], ref["recovered"])
            self.assertEqual(row["both_survived"], ref["both_survive"])
            for k in row:
                if k.startswith("delta_"):
                    self.assertAlmostEqual(row[k], ref[k])

    def test_mismatches(self):
        key = next(iter(self.after))
        for field in ("seed", "n_steps"):
            bad = dict(self.after)
            bad[key] = {**bad[key], field: "-1"}
            with self.assertRaises(ValueError):
                list(compare(self.before, bad))
        del self.after[key]
        with self.assertRaises(ValueError):
            list(compare(self.before, self.after))
