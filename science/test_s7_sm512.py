import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace
from s7_sm512 import budget, narrow, shapes, spec


@dataclass(frozen=True)
class Algo:
    actor_hidden_dims: tuple = (768,768)
    critic_hidden_dims: tuple = (768,768)
    wm_hidden_dims: tuple = (768,768,768)
    history_encoder_dim: int = 192


@dataclass(frozen=True)
class Recipe:
    algo: Algo = Algo()


class WidthTest(unittest.TestCase):
    def test_budget(self):
        for seed in (42,123,456):
            job = budget(seed)
            self.assertEqual((job["envs"],job["steps"],job["transitions"]),(2048,49152,100663296))
            self.assertIsNone(job["parent"])
            self.assertEqual(job["start"],0)
            self.assertRaises(ValueError,budget,seed,True)
        self.assertRaises(ValueError,budget,20261229)
        self.assertEqual(budget(20261229,True)["transitions"],262144)

    def test_only_width(self):
        base = Recipe()
        self.assertEqual(narrow(base),Recipe(Algo((512,512),(512,512))))
        self.assertEqual(base, Recipe())
        for name in ("actor_hidden_dims","critic_hidden_dims","wm_hidden_dims"):
            self.assertRaises(ValueError,narrow,Recipe(replace(base.algo,**{name:(512,512)})))

    def test_real_layer_contract(self):
        a, c = {}, {}
        for model, prefix, dims in [(a,"encoders.motion.",[442,512,512,64]),
                                    (a,"decoder.",[319,512,512,19]),
                                    (a,"history_encoder.",[504,192]),
                                    (a,"priv_head.",[192,51]),(c,"",[569,512,512,1])]:
            for i,(x,y) in enumerate(zip(dims,dims[1:])):
                stem = prefix if prefix=="priv_head." else prefix+str(i*3)+"."
                model[stem+"weight"] = SimpleNamespace(shape=(y,x))
                model[stem+"bias"] = SimpleNamespace(shape=(y,))
        self.assertEqual(shapes(a,c)["critic"],[569,512,512,1])
        self.assertEqual(spec()["ppo_critic"],[946,512,512,1])
        for model in (a,c):
            for tensor in model.values():
                old = tensor.shape
                tensor.shape = (768,*old[1:])
                self.assertRaises(ValueError,shapes,a,c)
                tensor.shape = old

    def test_cpu_receipt(self):
        from pathlib import Path
        import json
        import s7_sm512 as entry
        root = Path(__file__).parent
        report = json.loads((root/"evidence/s7/sm512-cpu.json").read_bytes())
        self.assertEqual(report["mode"],"cpu_init")
        self.assertEqual(report["revision"],"aebdb28795407c2b99b9689a67b447e229d8d939")
        self.assertEqual(report["entry"],entry.digest(Path(entry.__file__)))
        self.assertEqual(report["log"],"d05876a25e36bcef083d9b6a589ab06fe8aad3bd5fdcf7b18856274cf3bfa473")
        self.assertEqual(report["dry_runs"],[budget(i) for i in (42,123,456)])
        lock = root/"s7locks/train.json"
        self.assertEqual(entry.digest(lock),spec()["train"])
        rows = json.loads(lock.read_bytes())
        self.assertEqual(report["train_count"],len(rows))
        self.assertEqual(report["ref"],rows[0]["npz"])
        self.assertEqual(report["inputs"],128)
        self.assertTrue(0 <= report["native_onnx"] <= 1e-4)
        self.assertEqual(report["shapes"],{k:spec()[k] for k in
                         ("motion","decoder","history","privileged_head","critic")})
        self.assertEqual(set(report["parity"]),{"mj","mx"})
        for v in report["parity"].values():
            self.assertEqual(v["steps"],64)
            self.assertTrue(0 <= v["action_max_abs"] <= 1e-4)
            self.assertTrue(0 <= v["target_max_abs"] <= 1.1e-4)

    def test_gpu_receipt(self):
        import copy
        import json
        import s7_sm512_receipt as receipt

        data = json.loads(receipt.ARCHIVE.read_bytes())
        receipt.validate(data)
        changes = [
            ("revision", "0"*40), ("scheduler.job_id", "other"), ("scheduler.exit_code", 1),
            ("job.seed", 42), ("job.probe", False), ("job.parent", "latest.pt"),
            ("job.train", "0"*64), ("training.step", 127), ("training.transitions", 262143),
            ("shapes.critic", [946,512,512,1]), ("shapes.decoder", [319,768,768,19]),
            ("adam_steps", [0,460,230]), ("optimizer_sizes", [24,2]),
            ("train_ref", "0"*64), ("parity.mj.steps", 63),
            ("parity.mx.action_max_abs", float("nan")), ("parity.mj.target_max_abs", .001),
            ("parity", {"mj":data["parity"]["mj"]}),
        ]
        for path, value in changes:
            with self.subTest(path=path):
                obj = copy.deepcopy(data)
                target = obj
                *keys, key = path.split(".")
                for part in keys:
                    target = target[part]
                target[key] = value
                self.assertRaises(ValueError,receipt.validate,obj)
        for name in receipt.FILES:
            with self.subTest(file=name):
                obj = copy.deepcopy(data)
                obj["files"][name] = "0"*64
                self.assertRaises(ValueError,receipt.validate,obj)
