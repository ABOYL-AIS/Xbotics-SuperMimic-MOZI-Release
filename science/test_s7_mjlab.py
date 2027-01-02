import json
import unittest

from s7_mjlab import ROOT, RECEIPT, nodes, protocol, validate


class MjlabProtocolTest(unittest.TestCase):
    def setUp(self):
        self.p, self.ref = protocol((ROOT / "s7_mjlab.json").read_bytes())
        self.x = json.loads(RECEIPT.read_bytes())

    def test_sources_and_scope(self):
        self.assertEqual(self.p["seed"], 42)
        self.assertEqual(self.p["status"], "offline_only")
        self.assertEqual(len(self.ref["tracked"]), 11)
        for k, v in [("commit", "HEAD"), ("seed", 123), ("status", "train"),
                     ("actor_inputs", 946), ("hidden", [512, 512])]:
            with self.subTest(k=k):
                changed = json.dumps(dict(self.p, **{k: v}), indent=2) + "\n"
                self.assertRaises(ValueError, protocol, changed.encode())

    def test_completed_updates(self):
        counts = nodes(self.p)
        self.assertEqual(counts[0], 4096 * 24)
        self.assertEqual(counts[-1], 30000 * 4096 * 24)
        for diff in [dict(curve_iterations=[0, 4999, 29999]), dict(endpoint="model_30000.pt"),
                     dict(curve_iterations=[0, 0, 29999]), dict(envs=2048), dict(updates=1024)]:
            self.assertRaises(ValueError, nodes, {**self.p, **diff})

    def test_interface(self):
        validate(self.x, self.p)
        for diff in [dict(test_clips_read=1), dict(training_interactions=1), dict(clips=578),
                     dict(inputs={"actor": 110, "critic": 946}), dict(onnx_max_abs=[0, 0, 1.1e-4]),
                     dict(onnx_max_abs=[0, float("nan"), 0]), dict(stops=self.x["stops"][:-1]),
                     dict(rewards=dict(self.x["rewards"], self_collisions=-.1))]:
            self.assertRaises(ValueError, validate, {**self.x, **diff}, self.p)
