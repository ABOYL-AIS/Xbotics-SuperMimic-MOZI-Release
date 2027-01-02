"""Offline negative controls for the three formal SM-512 endpoints."""
import copy
import json
import unittest

import s7_sm512_final as final


class FinalTest(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(final.ARCHIVE.read_bytes())
        final.validate(self.report)

    def test_receipts(self):
        for key, value in (("exit_code", 1), ("job_id", "jf965cb446bd64174"),
                           ("rows", 383), ("step", 128), ("transitions", 100663295),
                           ("adam_steps", [23, 460, 230]), ("log", "0" * 64)):
            with self.subTest(key=key):
                data = copy.deepcopy(self.report)
                data["jobs"]["123"][key] = value
                self.assertRaises(ValueError, final.validate, data)
        self.report["jobs"]["42"]["files"]["latest.pt"] = self.report["jobs"]["456"]["files"]["latest.pt"]
        self.assertRaises(ValueError, final.validate, self.report)

    def test_coverage(self):
        for change in ("missing", "probe", "order", "width", "split", "engine", "inputs"):
            with self.subTest(change=change):
                data = copy.deepcopy(self.report)
                row = data["jobs"]["456"]
                if change == "missing":
                    del data["jobs"]["123"]
                elif change == "probe":
                    row["job"]["probe"] = True
                elif change == "order":
                    data["order_C"] = data["order_A"]
                elif change == "width":
                    row["shapes"]["decoder"][1] = 768
                elif change == "split":
                    data["npz"] = "0" * 64
                elif change == "engine":
                    del row["engines"]["mx"]
                else:
                    row["input_max_abs"] = float("nan")
                self.assertRaises(ValueError, final.validate, data)

    def test_axis_errors(self):
        for engine in ("mj", "mx"):
            for key in ("action_A", "target_C"):
                data = copy.deepcopy(self.report)
                data["jobs"]["42"]["engines"][engine][key][-1] = 1e-4
                final.validate(data)
                for values in ([0] * 18, [0] * 18 + [1.05e-4], [float("nan")] * 19):
                    data = copy.deepcopy(self.report)
                    data["jobs"]["42"]["engines"][engine][key] = values
                    self.assertRaises(ValueError, final.validate, data)

    def test_journal(self):
        job = final.sm.budget(42)
        start = "SM512 BEGIN " + json.dumps(dict(job=job, shapes={}))
        rows = [dict(step=i*128, seconds=i, transitions=i*128*2048) for i in range(1, 385)]
        lines = [start] + [str(r) for r in rows]
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
        self.assertEqual(final.account(lines, raw, job, {}), rows[-1])
        for altered in ([start] + lines, lines[:-1], lines[:-1] + [lines[-2]]):
            self.assertRaises(ValueError, final.account, altered, raw, job, {})
        rows[33] = rows[32]
        altered = "".join(json.dumps(r) + "\n" for r in rows).encode()
        self.assertRaises(ValueError, final.account, [start] + list(map(str, rows)), altered, job, {})
