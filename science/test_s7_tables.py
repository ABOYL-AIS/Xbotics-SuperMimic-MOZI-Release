import csv
import io
import json
import unittest

from s7_tables import BASE, paired, ppo_check, read_plan, sha, validate


class PpoReceipt(unittest.TestCase):
    def test_binding(self):
        plan = read_plan()
        receipt = json.loads((BASE/"ppo-accept.json").read_bytes())
        ppo_check(plan, receipt)
        result = receipt["result"]
        options = result["options"]
        for field, value in (("git_commit", "0"*40), ("log_sha256", "0"*64)):
            with self.assertRaises(ValueError):
                ppo_check(plan, {**receipt, field:value})
        for change in ({"onnx_sha256":""}, {"onnx_sha256":"f"*64},
                       {"options":dict(options, gamma=.01)}, {"options":dict(options, bogus=True)},
                       *[{"options":{**options,k:None}} for k in options],
                       *[{"options":{x:v for x,v in options.items() if x != k}} for k in options]):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ppo_check(plan, dict(receipt, result={**result, **change}))


class Pairs(unittest.TestCase):
    def test_disjoint(self):
        def t(f, err):
            return dict(failed=str(f), g_mpjpe_mm=str(err))

        before = {0:t(1, 1000), 1:t(0, 100), 2:t(0, 200), 3:t(1, 3000)}
        after = {3:t(1, 5000), 0:t(0, 900), 1:t(1, 50), 2:t(0, 150)}
        self.assertEqual(paired(before, after),
                         dict(n=4, before_fail=2, after_fail=2, recovered=1, new_failures=1,
                              both_survived=1, before_mm=200, after_mm=150, delta_mm=-50))
        self.assertEqual(paired({1:before[1]}, {1:after[1]})["delta_mm"], "")
        with self.assertRaises(ValueError):
            paired(before, {**after, 4:t(0, 100)})


@unittest.skipUnless((BASE/"scores.csv").exists(), "legacy evidence not imported")
class Tamper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read_plan()
        cls.key = "sm-42"
        cls.bundle = {p.name:p.read_text() for p in (BASE/cls.key).iterdir()}
        validate(cls.key, cls.plan, cls.bundle)

    def reject(self, name, contents):
        b = dict(self.bundle)
        receipt = json.loads(b["receipt.json"])
        receipt["sha256"][name] = sha(contents.encode())
        b["receipt.json"] = json.dumps(receipt)
        b[name] = contents.replace("\r\n", "\n")
        with self.assertRaises(ValueError):
            validate(self.key, self.plan, b)

    def test_receipt(self):
        r = json.loads(self.bundle["receipt.json"])
        for k,v in (("policy","f"*64), ("key","rev-sm-42"), ("rc",1), ("real",["1m0.0s"]),
                    ("git_commit","0"*40), ("plan","0"*64), ("fk",""), ("verified","")):
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate(self.key, self.plan,
                         {**self.bundle, "receipt.json":json.dumps({**r,k:v})})

    def test_trial_fields(self):
        stream = list(csv.DictReader(io.StringIO(self.bundle["trials.csv"])))
        for name,value in (("clip","Aeroplane_BR"), ("case","pilot"), ("engine","none"),
                           ("seed","456"), ("policy","f"*64), ("n_steps","1"), ("first","-1"),
                           ("g_mpjpe_mm","NaN"), ("survival_s","0"), ("overlap","1")):
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(stream[0]))
            writer.writeheader()
            writer.writerows([{**stream[0],name:value}, *stream[1:]])
            with self.subTest(field=name):
                self.reject("trials.csv", buf.getvalue())

    def test_coverage(self):
        rows = self.bundle["trials.csv"].splitlines(keepends=True)
        for change in (rows[:-1], [*rows[:-1], rows[1]]):
            self.reject("trials.csv", "".join(change).replace("\n","\r\n"))
        summary = json.loads(self.bundle["summary.json"])
        summary[0]["failed"] = -1
        self.reject("summary.json", json.dumps(summary))
        self.reject("summary.json", "[]")
        self.reject("survivors.json", '[["alien","push","mj",0,0,0,0]]')
