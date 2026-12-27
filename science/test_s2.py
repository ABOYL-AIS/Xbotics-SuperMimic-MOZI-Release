"""Read-only checks using the first completed S2 job as a real fixture."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s2 import E, across_seeds, ingest, parent_deltas, publish, scores


class TestS2(unittest.TestCase):
    def setUp(self):
        self.job = "ppo-42"
        src = E / "s2" / self.job
        self.bundle = {p.name: p.read_text() for p in src.iterdir()}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_roundtrip(self):
        ingest(self.base, self.job, self.bundle)
        rows = list(scores(self.base / self.job))
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual(row["n"], 13)
            self.assertAlmostEqual(row["failure_rate"], row["failures"] / 13)
        with self.assertRaises(FileExistsError):
            ingest(self.base, self.job, self.bundle)

    def test_seed_summary_requires_all_conditions_and_seeds(self):
        rows = list(scores(E / "s2" / self.job))
        self.assertEqual(list(across_seeds(rows)), [])
        with self.assertRaises(ValueError):
            list(across_seeds(rows + rows))
        fixture = [
            {**row, "seed": seed, "g_mpjpe_mm": value}
            for seed, value in ((42, 20), (123, 10), (456, 30))
            for row in rows
        ]
        self.assertEqual(list(across_seeds(fixture[:-1])), [])
        report = list(across_seeds(fixture))
        self.assertEqual(len(report), 10)
        for row in report:
            self.assertEqual(row["n_seeds"], 3)
            self.assertEqual(row["g_mpjpe_mm_mean"], 20)
            self.assertEqual(row["g_mpjpe_mm_sd"], 10)

    def test_reject_bad_receipt(self):
        for key, value in (
            ("locks", {}),
            ("verify", ""),
            ("job_wall_s", 0),
            ("scheduler", {"exit_code": 1}),
        ):
            meta = json.loads(self.bundle["receipt.json"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                ingest(
                    self.base,
                    self.job,
                    dict(
                        self.bundle,
                        **{"receipt.json": json.dumps({**meta, key: value})},
                    ),
                )
            self.assertFalse((self.base / self.job).exists())

    def test_reject_altered_results(self):
        for name in ("train.jsonl", "trials.csv", "summary.json", "git_commit.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ingest(
                    self.base, self.job, {**self.bundle, name: self.bundle[name] + " "}
                )
            self.assertFalse((self.base / self.job).exists())

    def test_reject_mismatched_policy(self):
        meta = json.loads(self.bundle["receipt.json"])
        meta["done"]["policy.onnx"] = "0" * 64
        self.bundle["receipt.json"] = json.dumps(meta)
        with self.assertRaises(ValueError):
            ingest(self.base, self.job, self.bundle)

    def test_failed_publish_preserves_report(self):
        target = self.base / "scores.csv"
        target.write_text("original")
        with self.assertRaises(ValueError):
            publish(self.base, refresh=True)
        self.assertEqual(target.read_text(), "original")
        ingest(self.base, self.job, self.bundle)
        with (
            patch("s2.write_csv", side_effect=OSError("write interrupted")),
            self.assertRaises(OSError),
        ):
            publish(self.base, refresh=True)
        self.assertEqual(target.read_text(), "original")
        publish(self.base, refresh=True)
        self.assertEqual(len(target.read_text().splitlines()), 11)

    def test_target_delta_matches_complete_parent(self):
        for job in ("sm-42", "mx-42"):
            folder = E / "s2" / job
            ingest(self.base, job, {p.name: p.read_text() for p in folder.iterdir()})
        publish(self.base, refresh=True, vs_parent=True)
        with (self.base / "mx_vs_sm.csv").open() as f:
            contrasts = list(csv.DictReader(f))
        self.assertEqual(len(contrasts), 10)
        table = {
            (r["arm"], r["case"], r["engine"]): r
            for arm in ("sm", "mx")
            for r in scores(self.base / f"{arm}-42", self.base)
        }
        for row in contrasts:
            parent, child = (
                table[arm, row["case"], row["engine"]] for arm in ("sm", "mx")
            )
            self.assertEqual(
                int(row["new_failures"]) - int(row["recovered"]),
                child["failures"] - parent["failures"],
            )
            for k in ("survival_s", "g_mpjpe_mm", "mpjpe_mm", "vel_mm_s", "acc_mm_s2"):
                self.assertAlmostEqual(float(row["delta_" + k]), child[k] - parent[k])

    def test_reject_wrong_parent(self):
        parent = self.base / "sm-42"
        parent.mkdir()
        (parent / "receipt.json").write_text(self.bundle["receipt.json"])
        src = E / "s2" / "mx-42"
        with self.assertRaisesRegex(ValueError, "wrong parent"):
            ingest(self.base, "mx-42", {p.name: p.read_text() for p in src.iterdir()})
        self.assertFalse((self.base / "mx-42").exists())

    def test_survivor_only_deltas(self):
        folder = E / "s2" / "mx-456"
        pairs = list(parent_deltas(folder.parent, list(scores(folder))))
        self.assertEqual(sum(r["both_survive"] for r in pairs), 20)
        self.assertEqual(sum(r["both_survive_lower_global_error"] for r in pairs), 4)
        for r in pairs:
            self.assertEqual(
                r["both_survive_delta_g_mpjpe_mm"] is None, r["both_survive"] == 0
            )


if __name__ == "__main__":
    unittest.main()
