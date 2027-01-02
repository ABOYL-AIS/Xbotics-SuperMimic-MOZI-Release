"""CPU-only release checks and independent reconciliation of the published wide table."""
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import s7_uni_eval as gate
import s7_uni_tables as tables


class UniTest(unittest.TestCase):
    def test_locked_actor_set(self):
        gate.approved()
        for seed, digest in gate.POLICIES.items():
            with self.subTest(seed=seed), patch.dict(gate.POLICIES, {seed: digest[:-1] + "0"}):
                self.assertRaises(ValueError, gate.approved)
        with patch.object(gate, "TEST", gate.TEST[:-1] + "0"):
            self.assertRaises(ValueError, gate.approved)

    def test_once_including_incomplete(self):
        for name in ("eval-uni.once", "eval-uni-42", "eval-uni-456.log", "eval-uni-123.rc"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/"uni-final-d68f79d").mkdir()
                gate.fresh(root)
                (root/name).touch()
                self.assertRaises(ValueError, gate.fresh, root)
                self.assertTrue((root/name).exists())

    def test_changed_bundle(self):
        bundles = tables.load(tables.ROOT, tables.KEYS)
        for name in ("trials.csv", "survivors.json", "receipt.json", "numerics.json"):
            changed = dict(bundles["uni-42"])
            changed[name] += " "
            self.assertRaisesRegex(ValueError, "changed Uni", tables.render, {},
                                   {**bundles, "uni-42": changed})
        del bundles["uni-456"]
        self.assertRaisesRegex(ValueError, "three seeds", tables.render, {}, bundles)

    def test_matched_population(self):
        with (tables.ROOT/"matches.csv").open() as f:
            wide = list(csv.DictReader(f))
        idx = {(r["seed"], r["case"], r["clip"], r["engine"]): r for r in wide}
        self.assertEqual(len(wide), 3930)
        self.assertEqual(len(idx), len(wide))
        self.assertEqual(sum(int(r["n_steps"]) for r in wide), 15954780)
        # Compare by key against the separately sealed three-arm table.
        with (tables.sm.ROOT/"matches.csv").open() as f:
            controls = list(csv.DictReader(f))
        self.assertEqual(len(controls), len(wide))
        for old in controls:
            current = idx[old["seed"], old["case"], old["clip"], old["engine"]]
            self.assertEqual({key: current[key] for key in old}, old)
        flagged = {k for k, r in idx.items() if r["Uni_flag"] == "1"}
        with (tables.ROOT/"deviations.csv").open() as f:
            for r in csv.DictReader(f):
                key = (r["key"].removeprefix("uni-"), r["case"], r["clip"], r["engine"])
                flagged.remove(key)
                self.assertEqual(idx[key]["Uni_failed"], "0")
                self.assertEqual(idx[key]["Uni_g_mpjpe_mm"], r["g_mpjpe_mm"])
                ref = float(r["reference_xy_m"])
                short = ref > 1 and 2 * float(r["actual_xy_m"]) < ref
                large = float(r["g_mpjpe_mm"]) > 500
                self.assertTrue(short or large)
                self.assertEqual((int(r["short_path"]), int(r["large_error"])), (short, large))
        self.assertFalse(flagged)
        with (tables.ROOT/"paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 196)
        self.assertEqual(len({tuple(r[k] for k in ("seed", "case", "before", "after",
                                                 "from_engine", "to_engine")) for r in rows}), 196)
        self.assertEqual({r["before"] for r in rows}, set(tables.ARMS.values()))
        for row in rows:
            before = row["before"]
            self.assertEqual(row["after"], "Uni")
            group = row["case"]
            n = (393 if row["seed"] == "all" else 131) * {"perturbed": 4, "all": 5}.get(group, 1)
            self.assertEqual(int(row["n"]), n)
            survived, clean = [], []
            recovered = lost = unflagged = count = 0
            failures = [0, 0]
            flags = [0, 0]
            for (seed, case, clip, engine), left in idx.items():
                if (row["seed"] not in ("all", seed) or engine != row["from_engine"]
                        or not (group in ("all", case) or (group == "perturbed" and case != "nominal"))):
                    continue
                count += 1
                right = idx[seed, case, clip, row["to_engine"]]
                a, b = int(left[before + "_failed"]), int(right["Uni_failed"])
                failures[0] += a
                failures[1] += b
                flags[0] += int(left[before + "_flag"])
                flags[1] += int(right["Uni_flag"])
                if a and not b:
                    recovered += 1
                    unflagged += right["Uni_flag"] == "0"
                if b and not a:
                    lost += 1
                if not (a or b):
                    delta = float(right["Uni_g_mpjpe_mm"]) - float(left[before + "_g_mpjpe_mm"])
                    survived.append(delta)
                    if left[before + "_flag"] == right["Uni_flag"] == "0":
                        clean.append(delta)
            self.assertEqual(count, n)
            self.assertEqual(failures, [int(row[k + "_fail"]) for k in ("before", "after")])
            self.assertEqual(flags, [int(row[k + "_flags"]) for k in ("before", "after")])
            self.assertEqual((recovered, unflagged, lost),
                             tuple(int(row[k]) for k in ("recovered", "recovered_unflagged", "new_failures")))
            for values, denom, field in ((survived, "both_survived", "delta_mm"),
                                         (clean, "both_unflagged", "delta_unflagged_mm")):
                self.assertEqual(len(values), int(row[denom]))
                if values:
                    self.assertAlmostEqual(mean(values), float(row[field]))
                else:
                    self.assertEqual(row[field], "")
