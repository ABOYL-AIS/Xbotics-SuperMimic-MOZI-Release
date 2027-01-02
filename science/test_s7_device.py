import copy
import json
import unittest

from s7_device import ARCHIVE, FIX_ARCHIVE, validate
from s7_external import DIGESTS, check
from s7_lock import HERE, encode
from s7_tables import read_plan


class External(unittest.TestCase):
    def test_proposals(self):
        plan = read_plan()
        for name in DIGESTS:
            x = check(name, (HERE/f"s7_{name}.json").read_bytes(), plan)
            for edit in (dict(status="approved"),dict(envs=2048),dict(iterations=1024),
                         dict(commit="0"*40),dict(git_blobs={}),dict(seeds=[42])):
                with self.subTest(name=name,edit=edit), self.assertRaises(ValueError):
                    check(name, encode({**x,**edit}), plan)


class Device(unittest.TestCase):
    def test_resume_receipt(self):
        receipt = json.loads(FIX_ARCHIVE.read_bytes())
        validate(receipt, fixed=True)
        for field, rc in (("job",0),("postcheck",1)):
            x = copy.deepcopy(receipt)
            x[field]["rc"] = rc
            with self.assertRaises(ValueError):
                validate(x, fixed=True)
        for arm in ("sm","ppo"):
            for field, value in (("cursor",0),("cut",0),("cut",1),("verified_before_step",False)):
                x = copy.deepcopy(receipt)
                x["reports"][arm+"/resume"]["boundary"][field] = value
                with self.subTest(arm=arm,field=field), self.assertRaises(ValueError):
                    validate(x, fixed=True)
        with self.assertRaises(ValueError):
            validate(self.obj, fixed=True)
        receipt["reports"]["ppo/resume"]["adam"] = 40
        with self.assertRaises(ValueError):
            validate(receipt, fixed=True)

    @classmethod
    def setUpClass(cls):
        cls.obj = json.loads(ARCHIVE.read_bytes())
        validate(cls.obj)

    def test_fail_closed(self):
        for path,value in (("job.id","wrong"),("job.rc",1),("first_attempt.rc",0),
                           ("first_attempt.id","wrong"),("job.log","f"*64),("parity_log","0"*64),
                           ("reports.ppo/resume.onnx","a"*64),("job.peak_gib",0),
                           ("reports.sm/first.both",0),("reports.ppo/resume.parent","f"*64),
                           ("reports.ppo/resume.adam",20),("reports.ppo/first.sampled_frames",1),
                           ("reports.sm/resume.before","a"*64),("reports.sm/resume.stop",255),
                           ("reports.ppo/first.task.dt",.04),("parity.arms.sm.mx.action_max_abs",.01),
                           ("parity.arms.ppo.mj.target_max_abs",.01)):
            x = copy.deepcopy(self.obj)
            d = x
            *keys, last = path.split(".")
            for k in keys:
                d = d[k]
            d[last] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(x)

    def test_timeout_not_terminal(self):
        x = copy.deepcopy(self.obj)
        x["reports"]["sm/first"]["injected"][0][2] = 1
        with self.assertRaises(ValueError):
            validate(x)
        for i in range(3):
            x = copy.deepcopy(self.obj)
            rewards, values, returns = x["reports"]["ppo/first"]["injected"]
            returns[i] = rewards[i] + (.99*values[i] if i == 0 else 0)
            with self.subTest(lane=i), self.assertRaises(ValueError):
                validate(x)
