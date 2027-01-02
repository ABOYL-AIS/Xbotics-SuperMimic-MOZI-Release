"""Independent seed and denominator checks. No simulator or test inference."""
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import unittest

import s7_b2_eval as gate
import s7_b2_tables as tables


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(row):
    return row["clip"], row["case"], row["engine"]


class FinalBatchTest(unittest.TestCase):
    def test_no_retry(self):
        for marker in ("eval-b2.once", "eval-b2-42", "eval-b2-42.log", "eval-b2-42.rc"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                gate.fresh(root)
                (root/marker).touch()
                self.assertRaises(ValueError, gate.fresh, root)

    def test_exact_binding(self):
        self.assertEqual(gate.POLICIES, {42: "d741693591b72add2e3558f38b2011a4eae4c4a1b54ba75880a2d2e3399671ff"})
        self.assertEqual(gate.TEST, "3ab897713584f445add71734b9552231a4ed09e6116d5be0dae955133dccccd2")
        data = tables.uni.load(tables.ROOT, [gate.KEY])
        for name in data[gate.KEY]:
            changed = dict(data[gate.KEY])
            changed[name] += " "
            self.assertRaisesRegex(ValueError, "changed B2", tables.render, {}, {gate.KEY: changed})
        self.assertRaises(ValueError, tables.render, {}, {**data, "b2-123": data[gate.KEY]})

    def test_seed42_matches_and_flags(self):
        wide = rows(tables.ROOT/"matches.csv")
        by = {index(r): r for r in wide}
        self.assertEqual(len(wide), 1310)
        self.assertEqual(len(by), 1310)
        self.assertEqual({r["seed"] for r in wide}, {"42"})
        self.assertEqual(sum(int(r["n_steps"]) for r in wide), 5318260)
        old = [r for r in rows(tables.uni.ROOT/"matches.csv") if r["seed"] == "42"]
        self.assertEqual({index(r) for r in old}, set(by))
        for r in old:
            self.assertEqual(r, {k: by[index(r)][k] for k in r})
        raw = rows(tables.ROOT/gate.KEY/"trials.csv")
        self.assertEqual({index(r) for r in raw}, set(by))
        for r in raw:
            self.assertEqual((r["seed"], r["policy"]), ("42", gate.POLICIES[42]))
            for k in ("failed", "first", *tables.METRICS):
                self.assertEqual(r[k], by[index(r)]["B2_"+k])
        marked = {k for k, r in by.items() if r["B2_flag"] == "1"}
        for row in rows(tables.ROOT/"deviations.csv"):
            marked.remove(index(row))
            r = by[index(row)]
            self.assertEqual(r["B2_failed"], "0")
            ref = float(row["reference_xy_m"])
            short = ref > 1 and float(row["actual_xy_m"])*2 < ref
            large = float(r["B2_g_mpjpe_mm"]) > 500
            self.assertEqual((short, large), (int(row["short_path"]), int(row["large_error"])))
            self.assertTrue(short or large)
        self.assertFalse(marked)

    def test_survivor_denominators(self):
        wide = {index(r): r for r in rows(tables.ROOT/"matches.csv")}
        paired = rows(tables.ROOT/"paired.csv")
        transfer = rows(tables.ROOT/"transfer.csv")
        self.assertEqual(len(paired), 56)
        self.assertEqual(len(transfer), 7)
        self.assertEqual({r["before"] for r in paired}, set(tables.uni.ARMS.values()))
        for row in paired+transfer:
            group = row["case"]
            arm = row["before"] if "engine" in row else "B2"
            e, f = row.get("engine", "mj"), row.get("engine", "mx")
            items = [(r, wide[clip, case, f]) for (clip, case, engine), r in wide.items()
                     if engine == e and (group in ("all", case) or group == "perturbed" and case != "nominal")]
            self.assertEqual(len(items), 131*{"all": 5, "perturbed": 4}.get(group, 1))
            self.assertEqual(len(items), int(row["n"]))
            common, clean = [], []
            recovered = lost = 0
            for a, b in items:
                x, y = int(a[arm+"_failed"]), int(b["B2_failed"])
                recovered += x > y
                lost += x < y
                if not (x or y):
                    delta = float(b["B2_g_mpjpe_mm"])-float(a[arm+"_g_mpjpe_mm"])
                    common.append(delta)
                    if a[arm+"_flag"] == b["B2_flag"] == "0":
                        clean.append(delta)
            self.assertEqual((recovered, lost), (int(row["recovered"]), int(row["new_failures"])))
            for subset, denom, delta in ((common, "both_survived", "delta_mm"),
                                          (clean, "both_unflagged", "delta_unflagged_mm")):
                self.assertEqual(len(subset), int(row[denom]))
                if subset:
                    self.assertAlmostEqual(mean(subset), float(row[delta]))
                else:
                    self.assertEqual(row[delta], "")
