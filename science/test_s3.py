"""Queue receipts and evidence isolation for the exploratory batch."""
import json
import tempfile
import unittest
from pathlib import Path

from collect_s2 import scheduler_result
from s2 import arms, ingest, E


class TestS3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_select_successful_retry_by_id(self):
        for suffix, code in (("a", 1), ("b", 0)):
            d = self.path / ("gpuq-" + suffix)
            d.mkdir()
            (d / "result.json").write_text(
                json.dumps({"job_id": "j" + suffix, "exit_code": code})
            )
        with self.assertRaises(ValueError):
            scheduler_result(self.path, "ja")
        _, log = scheduler_result(self.path, "jb")
        self.assertEqual(log, self.path / "gpuq-b/run.log")

    def test_ambiguous_receipt(self):
        body = json.dumps({"job_id": "ja", "exit_code": 0})
        (self.path / "job_meta-ja.json").write_text(body)
        self.assertEqual(scheduler_result(self.path, "ja")[1], self.path / "run.log")
        (self.path / "gpuq-a").mkdir()
        (self.path / "gpuq-a/result.json").write_text(body)
        with self.assertRaises(ValueError):
            scheduler_result(self.path, "ja")

    def test_reject_cross_phase_ingest(self):
        self.assertTrue(set(arms(E / "s3")).isdisjoint(arms(E / "s2")))
        bundle = {p.name: p.read_text() for p in (E / "s2/sm-42").iterdir()}
        for phase, name in (("s2", "dr-42"), ("s3", "sm-42"), ("s3", "short-42")):
            with self.assertRaises(ValueError):
                ingest(self.path / phase, name, bundle)
            self.assertFalse((self.path / phase / name).exists())
