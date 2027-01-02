"""Completion checks must fail before the test lock is opened."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import s7_control as gate


def data(arm):
    job = gate.budget(arm,42)
    interval = 384 if arm=="ppo" else 128
    rows = [dict(step=i,transitions=i*job["envs"],seconds=.1*i)
            for i in range(interval,job["steps"]+1,interval)]
    if arm=="ppo":
        for row in rows:
            row["adam"] = row["step"]//24*20
    return job,rows


def logs(job,rows):
    begin = "S7 BEGIN "+json.dumps(dict(job=job,start=0,boundary=None))
    return b"".join((json.dumps(row)+"\n").encode() for row in rows), "\n".join([begin,*map(str,rows)])


class Completion(unittest.TestCase):
    def test_interrupted(self):
        for arm in ("sm","ppo"):
            job,rows = data(arm)
            raw,log = logs(job,rows)
            self.assertEqual(gate.journal(job,raw,log)["transitions"],100663296)
            for bad in (rows[:-1], rows[:2]+rows[1:], rows[1:], rows[::-1],
                        [dict(rows[0],transitions=1),*rows[1:]]):
                with self.assertRaises(ValueError):
                    gate.journal(job,*logs(job,bad))
            for bad in (log+"\n"+log,log.replace('"start": 0','"start": 1024'),
                        log.replace("'step': ","'step': 1")):
                with self.assertRaises(ValueError):
                    gate.journal(job,raw,bad)
            with self.assertRaises(ValueError):
                gate.journal(job,raw[:-1],log)

    def test_wrong_optimizer_count(self):
        job,rows = data("ppo")
        rows[-1]["adam"] -= 1
        with self.assertRaises(ValueError):
            gate.journal(job,*logs(job,rows))

    def test_both_receipts(self):
        for arm in ("ppo","sm"):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp).resolve()
                key = arm+"-42"
                p = d/"jobs"/key
                p.mkdir(parents=True)
                out = d/"lease/example/jobs"/(key+"-r1" if arm=="ppo" else key)
                raw,log = logs(*data(arm))
                (p/"train.jsonl").write_bytes(raw)
                (p/"git_commit.txt").write_text(gate.REV+"\n")
                for f in ("latest.pt","policy.onnx"):
                    (p/f).write_text("fixture")
                folder = out if arm=="ppo" else out/"gpuq-example"
                folder.mkdir(parents=True)
                job_id = gate.JOBS[key]
                path = folder/(f"job_meta-{job_id}.json" if arm=="ppo" else "result.json")
                (folder/"run.log").write_text(log)
                doc = dict(job_id=job_id,exit_code=0,start_ts=1,end_ts=2)
                receipt = "".join(f"{gate.digest(p/f)}  {f}\n" for f in gate.FILES)
                (p/"done.sha256").write_text(receipt)
                (out/"receipt.txt").write_text(receipt)
                for change in (dict(exit_code=1),dict(job_id="probe"),dict(exit_code=False)):
                    path.write_text(json.dumps(doc|change))
                    with self.assertRaises(ValueError):
                        gate.endpoint(d,key)
                path.write_text(json.dumps(doc))
                if arm=="ppo":
                    with self.assertRaises(FileNotFoundError):
                        gate.endpoint(d,key)
                with patch.object(gate,"zero_attempt",return_value={"id":gate.INITIAL}) as check:
                    self.assertEqual(gate.endpoint(d,key)["job_id"],job_id)
                    self.assertEqual(check.call_count,int(arm=="ppo"))
                (p/"policy.onnx").write_text("replaced")
                with self.assertRaises(ValueError):
                    gate.endpoint(d,key)
