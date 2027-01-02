import json
import unittest
from unittest.mock import patch

from s7_plan import LIMITS, assignment, manifests, pilot, reject
from s7_lock import DEST, verify


class StyleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((DEST/"inventory.json").read_bytes())

    def test_style_order_and_pilot(self):
        a = assignment(r["style"] for r in self.rows)
        b = assignment(r["style"] for r in reversed(self.rows))
        self.assertEqual(a, b)
        self.assertEqual(list(a.values()).count("test"), 20)
        self.assertEqual(pilot(a), pilot(b))
        self.assertEqual(len({r["style"] for r in self.rows if r["pilot"]}), 50)
        self.assertFalse(any(r["pilot"] and r["split"] == "test" for r in self.rows))

    def test_exclusions(self):
        self.assertFalse(reject(LIMITS))
        for name, value in LIMITS.items():
            self.assertEqual(reject(dict(LIMITS, **{name:value+.001})), [name])
        for x in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                reject(dict(LIMITS, fk_m=x))
        with self.assertRaises(ValueError):
            reject({})

    def test_reject_contamination(self):
        with self.assertRaises(ValueError):
            manifests(self.rows[:-1])
        first = self.rows[0]
        for change in [dict(split="test" if first["split"]=="train" else "train"),
                       dict(pilot=not first["pilot"]), dict(stop=first["frames"]+1),
                       dict(reject=["fake"]), dict(steps=first["steps"]-1),
                       *[{k:self.rows[1][k]} for k in ("name","sha256","trajectory","npz")]]:
            with self.subTest(change=change), patch.dict(first, change):
                with self.assertRaises(ValueError):
                    manifests(self.rows)

    def test_frozen_plan(self):
        obj = verify()
        self.assertEqual(len(obj["lafan1_endpoints"]), 9)
        train, test = (set(obj["styles"][k]) for k in ("train", "test"))
        self.assertFalse(train & test)
        self.assertEqual(obj["total_trials"], obj["clips"]["test"]*150)
        self.assertEqual(obj["total_endpoints"], obj["steps"]["test"]*150)
        for arm in ("sm","ppo"):
            job = obj["from_scratch"][arm]
            self.assertEqual(job["steps"] * job["envs"], 100663296)
        ppo = obj["from_scratch"]["ppo"]
        self.assertEqual(ppo["steps"] % ppo["rollout"], 0)
        self.assertTrue(ppo["learn_std"])
        with patch("s7_lock.SEEDS", [42,123]):
            with self.assertRaises(ValueError):
                verify()
