"""Probe acceptance tests operate only on the compact, training-side record."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s7_uni_receipt import BASE, check, check_restore, sampling_oom


class UniPreflight(unittest.TestCase):
    def test_cold_counts(self):
        row = json.loads((BASE/"uni-a100.json").read_bytes())
        check_restore(row)
        for change in (dict(rc=1),dict(loaded=[2,61440,10]),dict(job="uni-d"),dict(revision="a"*40)):
            with self.assertRaises(ValueError):
                check_restore(row|change)
        for change in (dict(warmup=0),dict(additional=102400),dict(rate=0),
                       dict(parent="a"*64),dict(timing=[[6,102400,1],[12,163840,2]])):
            with self.assertRaises(ValueError):
                check_restore(row|dict(report=row["report"]|change))

    def test_oom_phase(self):
        trace = """Traceback (most recent call last):
/external/rev/science/s7_uni.py", line 260, in resume_probe
result = learner.train(run)
learner.py", line 2381, in train
self.collect(collect_steps)
learner.py", line 911, in collect
step_state = self.env.step(action)
backend.py", line 2479, in _execute_device_steps
RuntimeError: Graph launch error: Warp CUDA error 2: out of memory (in function wp_cuda_graph_launch,"""
        digest = "21b9968591234462a651d2f3db681e424df668d3235e7b1cb868fe2198f80a67"
        with tempfile.TemporaryDirectory() as tmp, patch("s7_uni_receipt.sha",return_value=digest) as sha:
            d = Path(tmp)
            sampling_oom(d,trace,"rev",d/"source")
            for bad in ("out of memory",trace.replace("2381","2100"),trace.replace("911","0"),
                        trace.replace("resume_probe","init"),trace+"CHECKPOINT 6",trace+trace):
                with self.assertRaises(ValueError):
                    sampling_oom(d,bad,"rev",d/"source")
            sha.return_value = "a"*64
            with self.assertRaises(ValueError):
                sampling_oom(d,trace,"rev",d/"source")
            sha.return_value = digest
            (d/"ckpt_000006.pt").touch()
            with self.assertRaises(ValueError):
                sampling_oom(d,trace,"rev",d/"source")

    def setUp(self):
        self.report = json.loads((BASE/"uni-gpu.json").read_bytes())["report"]

    def test_reject_cpu_fallback(self):
        cpu = json.loads((BASE/"uni-cpu.json").read_bytes())
        check(cpu,False)
        check(self.report,True)
        with self.assertRaises(ValueError):
            check(cpu,True)

    def test_require_full_width_mjwarp(self):
        for field,value in dict(envs=4,steps=20480,updates=1,compile=False,
                                backend="mujoco",ema_changes=0,peak_bytes=0,scale=1.).items():
            with self.subTest(field=field),self.assertRaises(ValueError):
                check(dict(self.report,**{field:value}),True)

    def test_duplicated_parameter(self):
        for module in ("pi","wm"):
            group = self.report[module]
            saved = group["adam"][0]
            group["adam"][0] = group["muon"][0]
            with self.assertRaises(ValueError):
                check(self.report,True)
            group["adam"][0] = saved
