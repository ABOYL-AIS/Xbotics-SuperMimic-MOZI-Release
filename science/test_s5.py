import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from s5_plan import BATCH, HERE, SEEDS, STEPS, TEST, TRAIN, course, jobs, parent, record_survivors, validate
from s5_tables import flags, joint_errors


class S5(unittest.TestCase):
    def test_survivor_archive_is_read_only_on_recheck(self):
        archived = HERE / "evidence/s5/curr-sm-42/survivors.json"
        rows = json.loads(archived.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / archived.name
            record_survivors(path, rows)
            self.assertEqual(path.read_bytes(), archived.read_bytes())
            before = path.stat()
            record_survivors(path, rows)
            with self.assertRaisesRegex(ValueError, "differ"):
                record_survivors(path, rows[:-1])
            self.assertEqual(path.read_bytes(), archived.read_bytes())
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(path.stat().st_ino, before.st_ino)

    def test_locks_and_parent(self):
        for name, sha, n in (("train", TRAIN, 64), ("test", TEST, 13)):
            raw = (HERE / "locks" / (name + ".json")).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
            rows = json.loads(raw)
            self.assertEqual(len(rows), n)
            self.assertTrue(all((r["subject"] == 5) == (name == "test") for r in rows))
        self.assertEqual(len({parent(s)["done"]["latest.pt"] for s in SEEDS}), 3)
        self.assertEqual(len(jobs()), 6)

    def test_curriculum(self):
        self.assertEqual([course(x)[-1] for x in (0, 1023, 1024, 2047, 2048, 3071)],
                         [0, 0, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            course(3072)

    def test_provenance(self):
        for key, d in json.loads((HERE / "s5_dispatch.json").read_text()).items():
            arm, seed, n = jobs()[key]
            history = [dict(step=i, transitions=BATCH*i, seconds=i, parent=None,
                            mx_substeps=BATCH*i*5) for i in range(128, STEPS[arm]+1, 128)]
            if arm == "curr-sm":
                for r in history:
                    r.update(parent=parent(seed)["done"]["latest.pt"],
                             curriculum=course(r["step"]-1), kl_first=0)
            self.assertEqual(history[-1]["transitions"], n)
            args = [key, [f"{d['revision']} {arm} {seed}"], history,
                    dict(exit_code=0, job_id=d["id"])]
            validate(*args)
            with self.assertRaises(ValueError):
                validate(*args[:3], dict(exit_code=1, job_id=d["id"]))
            with self.assertRaises(ValueError):
                validate(key, args[1], history[:-1], args[-1])
            if arm == "curr-sm":
                history[0]["parent"] = parent(SEEDS[(SEEDS.index(seed)+1)%3])["done"]["latest.pt"]
            else:
                history[0]["mx_substeps"] -= 1
            with self.assertRaises(ValueError):
                validate(*args)

    def test_survivor_guard(self):
        k = ("slip", "mx", "clip")
        t = {k: dict(failed="0", g_mpjpe_mm="50", mpjpe_mm="10")}
        row = ["clip", "slip", "mx", 12, 5, .2, 1.]
        self.assertEqual(flags(t, [row]), {k})
        with self.assertRaises(ValueError):
            flags(t, [])
        self.assertEqual(dict(joint_errors(k[:2], t, t))["both_delta_g_mpjpe_mm"], 0.)
        self.assertEqual(dict(joint_errors(k[:2], t, {k: dict(failed="1")}))["both_delta_g_mpjpe_mm"], "")

    def test_dispatch(self):
        dispatch = json.loads((HERE / "s5_dispatch.json").read_text())
        self.assertEqual(set(dispatch), set(jobs()))
        current = {d["id"] for d in dispatch.values()}
        self.assertEqual(len(current), 6)
        for arm in STEPS:
            self.assertEqual(len({dispatch[f"{arm}-{s}"]["revision"] for s in SEEDS}), 1)
        for d in dispatch.values():
            for attempt in d.get("failed_before_first_update", []):
                self.assertNotIn(attempt["id"], current)

    def test_global_error_guard(self):
        k = ("nominal", "mj", "clip")
        trial = {k: dict(failed="0", g_mpjpe_mm="501")}
        row = ["clip", "nominal", "mj", 12, 13, .42, 1.]
        self.assertEqual(flags(trial, [row]), {k})
        trial[k]["g_mpjpe_mm"] = "500"
        self.assertFalse(flags(trial, [row]))
        with self.assertRaises(ValueError):
            flags(trial, [row, row])
        with self.assertRaises(ValueError):
            flags(trial, [row[:-1] + [math.nan]])

    def test_pair_counts_reconcile(self):
        from s5_tables import BASE, tables
        for job in jobs():
            folder = BASE / job
            if not folder.is_dir():
                continue
            new, paired, matrix = tables(folder)
            self.assertEqual(len(new), 10)
            self.assertEqual(len(paired), 10)
            self.assertEqual(len(matrix), 20 if job.startswith("rev-sm") else 0)
            for r in paired:
                self.assertEqual(r["n"], 13)
                self.assertEqual(sum(r[k] for k in ("new_failures", "recovered",
                                                    "both_failed", "both_survived")), 13)
                self.assertEqual(r["new_total_failures"], r["new_failures"] + r["both_failed"])
                self.assertEqual(r["sm_total_failures"], r["recovered"] + r["both_failed"])
                self.assertEqual(bool(r["both_survived"]), r["both_delta_g_mpjpe_mm"] != "")
