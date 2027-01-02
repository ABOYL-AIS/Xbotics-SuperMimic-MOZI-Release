"""Offline release, no-overwrite, pairing and endpoint diagnostics regressions."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import s7_sm512_eval as gate
import s7_sm512_tables as tables


class ReplayTest(unittest.TestCase):
    def test_full_hash_pins(self):
        gate.approved()
        for seed, digest in gate.POLICIES.items():
            with self.subTest(seed=seed), patch.dict(gate.POLICIES, {seed: digest[:-1] + "0"}):
                self.assertRaises(ValueError, gate.approved)
        with patch.object(gate, "TEST", gate.TEST[:-1] + "0"):
            self.assertRaises(ValueError, gate.approved)

    def test_fresh(self):
        for name in ("eval-sm512.once", "eval-sm512-42", "eval-sm512-456.log", "eval-sm512-123.rc"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                gate.fresh(root)
                (root / name).touch()
                self.assertRaises(ValueError, gate.fresh, root)
                self.assertEqual((root / name).read_bytes(), b"")

    def test_matched_subsets(self):
        def trial(fail, flag, error):
            return dict(failed=str(fail), flag=flag, g_mpjpe_mm=error, survival_s=1.)
        left = dict(a=trial(0, 0, 10), b=trial(0, 1, 30), c=trial(1, 0, 999),
                    d=trial(0, 0, 4), e=trial(1, 0, 555), f=trial(0, 0, 20))
        right = dict(f=trial(0, 1, 40), e=trial(0, 1, 12), d=trial(1, 0, 400),
                     c=trial(0, 0, 21), b=trial(0, 0, 6), a=trial(0, 0, 7))
        result = tables.paired_stats(left, right)
        self.assertEqual((result["both_survived"], result["both_unflagged"]), (3, 1))
        self.assertEqual((result["before_mm"], result["delta_unflagged_mm"]), (20, -3))
        self.assertEqual((result["recovered_unflagged"], result["recovered_flagged"],
                          result["new_failures"]), (1, 1, 1))
        self.assertEqual(tables.paired_stats({"a": left["a"]}, {"a": right["d"]})["delta_mm"], "")
        del right["b"]
        self.assertRaises(ValueError, tables.paired_stats, left, right)

    def test_jump_endpoints(self):
        rows = {("slip", "mj", "A"): dict(n_steps=8, first="5")}
        jump = dict(case="slip", clip="A", first_failure=5, endpoints=[5, 7])
        diag = dict(seed=42, mj_trials=655, jumps_over_one_m=[jump], qacc_warnings=3,
                    max_m_through_first_failure_or_end=2.)
        row = tables.numeric_row("sm512", "mj", 42, diag, rows)
        self.assertEqual((row["jump_traces"], row["jumps"], row["through_first_or_end"]), (1, 2, 1))
        for bad in ([1], [2, 2], [5, 9], []):
            jump["endpoints"] = bad
            self.assertRaises(ValueError, tables.numeric_row, "sm512", "mj", 42, diag, rows)

    def test_archive_tamper(self):
        bundles = {k: {p.name: p.read_text() for p in (tables.ROOT / k).iterdir()} for k in tables.KEYS}
        self.assertEqual(tables.sha(tables.encode(bundles)), tables.ARCHIVE_SHA)
        for name in ("trials.csv", "receipt.json", "numerics.json"):
            changed = dict(bundles["sm512-42"])
            changed[name] += " "
            self.assertRaisesRegex(ValueError, "changed SM-512", tables.render,
                                   {}, {**bundles, "sm512-42": changed})
        del bundles["sm512-456"]
        self.assertRaisesRegex(ValueError, "three seeds", tables.render, {}, bundles)

    def test_published_denominators(self):
        with (tables.ROOT / "matches.csv").open() as f:
            matches = list(csv.DictReader(f))
        self.assertEqual(len(matches), 3930)
        keys = {(r["seed"], r["case"], r["clip"], r["engine"]) for r in matches}
        self.assertEqual(len(keys), len(matches))
        self.assertEqual(sum(int(r["n_steps"]) for r in matches), 15954780)
        with (tables.ROOT / "paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 140)
        for row in rows:
            n = (393 if row["seed"] == "all" else 131) * {"perturbed": 4, "all": 5}.get(row["case"], 1)
            self.assertEqual(int(row["n"]), n)
            recovered, new = int(row["recovered"]), int(row["new_failures"])
            self.assertEqual(int(row["before_fail"]) - int(row["after_fail"]), recovered - new)
            self.assertEqual(int(row["both_survived"]), n - int(row["before_fail"]) - new)
            self.assertLessEqual(int(row["both_unflagged"]), int(row["both_survived"]))
            self.assertEqual(bool(row["delta_unflagged_mm"]), int(row["both_unflagged"]) > 0)
