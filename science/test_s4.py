import json
import unittest

from s4_plan import dispatch, files, plan, SCALE, HERE
from s4_split import split, HELD
from s4_tables import E, checked, check_timing, read, sha, table


class TestS4(unittest.TestCase):
    def test_lock(self):
        parts = split()
        self.assertEqual([len(r) for r in parts.values()], [49,28])
        self.assertTrue(HELD.isdisjoint(r["category"] for r in parts["train"]))
        self.assertEqual(HELD, {r["category"] for r in parts["test"]})
        self.assertEqual(301136, sum(r["steps"] for r in parts["test"]))
        self.assertEqual(77, len({r["npz"] for rs in parts.values() for r in rs}))

    def test_matrix(self):
        endpoints = dict(plan())
        self.assertEqual(39, len(endpoints))
        jobs = {j for j,a,*_ in endpoints.values() if a != "sm"}
        self.assertEqual(jobs, set(json.loads((HERE/"s4_dispatch.json").read_text())))
        self.assertEqual(15, len({dispatch(j)["id"] for j in jobs}))
        for name, (j,a,s,n,suite) in endpoints.items():
            if a.startswith("scale-") and n < (SCALE[-1] if a=="scale-ppo" else SCALE[2]):
                self.assertIn(f"nodes/{n}/policy.onnx", files(a))
            if suite == "wp1":
                self.assertIn(a, ["ua-sm", "sm"])

    def test_tamper(self):
        for key in ("test_lock","train_commit","policy","trials","summary","transitions"):
            data = read(E/"sm-42-wp1")
            r = json.loads(data["receipt.json"])
            r[key] = None
            data["receipt.json"] = json.dumps(r)
            with self.assertRaises(ValueError):
                checked("sm-42-wp1",data)

    def test_rebuild(self):
        self.assertEqual(table().encode(), (E/"scores.csv").read_bytes())
        if (E/"scaling_curve.csv").exists():
            self.assertEqual(table(scale=True).encode(), (E/"scaling_curve.csv").read_bytes())

    def test_review_timing_regressions(self):
        for field, value in (("eval_commit", None), ("eval_commit", "1"*40),
                             ("seconds", 1), ("seconds", True)):
            with self.subTest(field=field, value=value):
                data = read(E/"sm-456-wp1")
                receipt = json.loads(data["receipt.json"])
                receipt[field] = value
                data["receipt.json"] = json.dumps(receipt)
                with self.assertRaisesRegex(ValueError, "revision mismatch|timing mismatch"):
                    checked("sm-456-wp1", data)

    def test_milestone_timing(self):
        job, arm, _, n, _ = dict(plan())["scale-ppo-42-12582912"]
        # Duplicate node after a resume. Only the last occurrence is valid.
        journal = "".join(json.dumps(dict(step=t//2048, transitions=t, seconds=s))+"\n"
                          for t,s in ((n,400.), (n,410.), (SCALE[-1],6900.)))
        data = {"train.jsonl": journal, "eval_commit": "a"*40}
        info = {"done":{"train.jsonl":sha(journal.encode())},
                "eval_commit": "a"*40, "seconds":410.}
        check_timing(job, arm, n, info, data)
        for wrong in (400., 6900., 1):
            with self.assertRaisesRegex(ValueError,"timing mismatch"):
                check_timing(job, arm, n, dict(info, seconds=wrong), data)
        with self.assertRaisesRegex(ValueError,"journal changed"):
            check_timing(job, arm, n, info, {**data, "train.jsonl":journal+"\n"})
        with self.assertRaisesRegex(ValueError,"revision mismatch"):
            check_timing(job, arm, n, info, dict(data, eval_commit="b"*40))
        with self.assertRaisesRegex(ValueError,"timing mismatch"):
            check_timing(job, arm, SCALE[1], info, data)

    def test_transfer_grid(self):
        from unittest.mock import patch
        import csv
        import io
        from s4_tables import transfer

        def fixture(key, data):
            _, _, seed, _, _ = dict(plan())[key]
            return json.loads((HERE / f"evidence/s2/sm-{seed}/summary.json").read_text())

        with patch("s4_tables.read", return_value={}), patch("s4_tables.checked", fixture):
            rows = list(csv.DictReader(io.StringIO(transfer())))
        self.assertEqual(60, len(rows))
        self.assertEqual(60, len({(r["trained_on"], r["tested_on"], r["seed"], r["case"])
                                  for r in rows}))
