"""No dispatch. All scheduler replies, interrupted files and IDs here are fixtures."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import s7_uni_train as gate

REV = "a"*40
JOB = "j"+"b"*16
OK = dict(job_id=JOB, exit_code=0, start_ts=1, end_ts=2)


class FormalUni(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"jobs").mkdir()
        self.folder = gate.fresh(self.root, 42)

    def test_fresh(self):
        self.assertEqual(len({gate.fresh(self.root, s) for s in gate.SEEDS}), 3)
        with self.assertRaises(ValueError):
            gate.fresh(self.root, 20261229)
        self.folder.mkdir()
        for f in (None, "last.pt", "done.sha256"):
            if f:
                (self.folder/f).touch()
            with self.assertRaises(ValueError):
                gate.fresh(self.root, 42)

    def test_idle_samples(self):
        idle = "NVIDIA A100 80GB PCIe, 4, 0"
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2"), patch("time.sleep"), patch("builtins.print"):
            with patch("subprocess.check_output", side_effect=[idle, "", idle, ""]):
                gate.exclusive()
            for bad in (["tiny, 0, 0", ""], [idle, "123"], [idle, "", idle, "123"],
                        [idle, "", idle.replace("4,", "400,"), ""], [idle[:-1]+"1", ""]):
                with patch("subprocess.check_output", side_effect=bad), self.assertRaises(ValueError):
                    gate.exclusive()

    def test_counts(self):
        total = 40960
        for i in range(1, 4001):
            steps = 2 if i % 2 else 3
            total += 4096*steps
            gate.check_step(i, steps, total)
            if i in gate.BUDGET:
                self.assertEqual(total, gate.BUDGET[i])
        for row in ((1, 3, 49152), (2000, 3, 20520959), (4000, 3, 41041920)):
            with self.assertRaises(ValueError):
                gate.check_step(*row)

    def test_save_branches(self):
        state = dict(iteration=4000, ema_updates=4000, sim_steps=41000960,
                     config=dict(pi_ema=.995), models=dict(policy={"w": 1}, policy_live={"w": 2}))
        gate.checkpoint(state, 4000, False)
        full = dict(state, optimizers=dict(world_model={}, policy={}, critic={}))
        gate.checkpoint(full, 4000, True)
        for wrong in (full, dict(state, replay={}), dict(state, iteration=2000),
                      dict(state, ema_updates=3999), dict(state, sim_steps=41041920),
                      dict(state, config=dict(pi_ema=0)), dict(state, models={"policy_live": {}})):
            with self.assertRaises((KeyError, ValueError)):
                gate.checkpoint(wrong, 4000, False)

    def test_terminal(self):
        gate.terminal(OK, JOB, True)
        for changes in (dict(job_id="j"+"c"*16), dict(exit_code=1), dict(exit_code=False),
                        dict(exit_code="0"), dict(end_ts=0)):
            with self.assertRaises(ValueError):
                gate.terminal(dict(OK, **changes), JOB, True)

    def test_log(self):
        path = self.root/"run.log"
        sample = "UNI IDLE NVIDIA A100 80GB PCIe 4 0\n"
        success = sample*2 + f"UNI DONE 42 {REV} digest\n"
        path.write_text(success)
        gate.verify_log(path, 42, REV, "digest")
        for wrong in (success.replace("digest", "bad"), success.replace("4 0", "321 0"),
                      sample+success, success*2, success.replace("42 ", "123 ")):
            path.write_text(wrong)
            with self.assertRaises(ValueError):
                gate.verify_log(path, 42, REV, "digest")

    def test_endpoint_and_hashes(self):
        f = self.folder
        f.mkdir()
        (f/"git_commit.txt").write_text(REV+"\n")
        start = {"git_commit": REV}
        gate.record(f/"start.json", start)
        (f/"train.jsonl").write_text("".join(json.dumps([i, 3-i%2, (10+i*5//2)*4096, i])+"\n"
                                             for i in range(1, 4001)))
        for file in ("ckpt_002000.pt", "ckpt_004000.pt", "last.pt"):
            (f/file).write_text(file)
        endpoint = dict(source="models.policy", file="ckpt_004000.pt", saves=[
            dict(iteration=i, ema_updates=i, transitions=n, file=f"ckpt_{i:06d}.pt",
                 sha256=gate.sha(f/f"ckpt_{i:06d}.pt")) for i, n in gate.BUDGET.items()])
        def write(data):
            (f/"endpoint.json").write_text(json.dumps(data))
            (f/"done.sha256").write_text(gate.manifest(f))
        write(endpoint)
        gate.verify_files(f, start)
        for wrong in (dict(endpoint, source="models.policy_live"),
                      dict(endpoint, file="ckpt_002000.pt"), dict(endpoint, saves=[])):
            write(wrong)
            with self.assertRaises(ValueError):
                gate.verify_files(f, start)
        write(endpoint)
        (f/"last.pt").write_text("modified")
        with self.assertRaises(ValueError):
            gate.verify_files(f, start)

    def test_interruption(self):
        f = self.folder
        def interrupt(*args):
            (f/"last.pt").write_bytes(b"partial")
            (f/"train.jsonl").write_bytes(b"incomplete")
            gate.stop()
        with patch.object(gate, "prepare", side_effect=interrupt), self.assertRaises(InterruptedError):
            gate.continuous(f, 42, REV)
        stop = json.loads((f/"stopped.json").read_bytes())
        self.assertFalse(stop["resume"])
        self.assertEqual(stop["files"]["last.pt"], gate.sha(f/"last.pt"))
        self.assertEqual((f/"train.jsonl").read_bytes(), b"incomplete")
        with self.assertRaises(FileExistsError):
            gate.continuous(f, 42, REV)
        with self.assertRaises(ValueError):
            gate.fresh(self.root, 42)

    def test_hard_stop(self):
        f = self.folder
        f.mkdir()
        (f/"git_commit.txt").write_text(REV+"\n")
        (f/"last.pt").write_text("interrupted")
        logs = self.root/"lease/test/jobs/uni-42"
        logs.mkdir(parents=True)
        (logs/"run.log").write_text("failed")
        meta = logs/f"job_meta-{JOB}.json"
        gate.record(meta, dict(OK, exit_code=1))
        gate.verify_job(self.root, f, 42, REV, JOB, True)
        failure = json.loads((f/"failure.json").read_bytes())
        self.assertEqual(failure["receipt"], gate.sha(meta))
        self.assertEqual(failure["log"], gate.sha(logs/"run.log"))
        self.assertEqual(failure["stopped"], gate.sha(f/"stopped.json"))
        with self.assertRaises(ValueError):
            gate.fresh(self.root, 42)

    def test_archived_counters(self):
        rev = "6cab11f5f195e9a27cb5b3b1541cd4664c6394f4"
        path = gate.HERE/"evidence/s7/uni-dry.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual([r["start"]["seed"] for r in rows], [42, 123, 456])
        for row in rows:
            start = row["start"]
            seed = start["seed"]
            gate.validate_start(start, seed, rev, True)
            self.assertEqual((row["real_interactions"], row["resume"], row["source"]),
                             (0, False, "models.policy"))
            self.assertEqual((row["warmup"], row["pattern"], row["pairs"]), (10, [2,3], 2000))
            saves = row["counter_saves"]
            self.assertEqual([(s["iteration"], s["ema_updates"], s["transitions"], s["file"])
                              for s in saves], [(2000, 2000, 20520960, "ckpt_002000.pt"),
                                                (4000, 4000, 41000960, "ckpt_004000.pt")])
            for s in saves:
                self.assertRegex(s["sha256"], r"^[0-9a-f]{64}$")
            for k in start["seeds"]:
                with self.assertRaises(ValueError):
                    gate.validate_start(dict(start, seeds={**start["seeds"], k: 20261229}), seed, rev, True)
            for k in ("parent", "replay", "start_step", "git_commit", "recipe", "plan", "compact",
                      "train", "clips", "envs", "iterations", "joint_attention", "upstream"):
                with self.assertRaises(ValueError):
                    gate.validate_start(dict(start, **{k: "changed"}), seed, rev, True)
            with self.assertRaises(ValueError):
                gate.validate_start(start, seed, rev, False)
