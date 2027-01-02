"""Offline fixtures only. No scheduler, GPU, network or real training."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import s7_colab as c
import s7_colab_pack as pack
import s7_uni_train as u

GPU = dict(name="NVIDIA A100-SXM4-40GB", total=40536, free=40532, used=4,
           util=0, processes=0, driver="fixture")


class ColabTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_lock(self):
        self.assertEqual(c.REV, dict(uni=pack.UNI, b2=pack.B2))
        self.assertEqual(pack.PACK, u.PACK)
        self.assertEqual(pack.TRAIN, u.sha(u.HERE/"s7locks/train.json"))
        self.assertEqual(set(pack.FILES[pack.UNI]), set(u.INPUTS))
        for arm in c.REV:
            self.assertEqual(len(c.inputs(arm)), 2)
            for digest in c.inputs(arm).values():
                self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertEqual(c.KEYS, ("uni-123", "uni-456", "b2-probe-42"))

    def test_admission(self):
        c.admission(GPU, False)
        c.admission(dict(GPU, name="NVIDIA A100 80GB PCIe", total=81920, free=81916), False)
        l4 = dict(GPU, name="NVIDIA L4", total=23034, free=23030)
        c.admission(l4, True)
        with self.assertRaises(ValueError):
            c.admission(l4, False)
        for bad in [dict(l4, free=22835), dict(GPU, name="Tesla T4"), dict(GPU, used=320),
                    dict(GPU, util=1), dict(GPU, processes=1)]:
            with self.assertRaises(ValueError):
                c.admission(bad, True)
        with patch.object(c, "sample", side_effect=[GPU, dict(GPU, processes=1)]), \
                patch("time.sleep"), patch("builtins.print"), self.assertRaises(ValueError):
            c.idle(False)

    def test_no_dispatch(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(c, "sample") as sample:
            with self.assertRaises(ValueError):
                c.launch("uni-123", True)
            for key in c.KEYS:
                os.environ["AIS242_COLAB"] = key
                with self.assertRaisesRegex(ValueError, "approval"):
                    c.launch(key, False)
                with self.assertRaisesRegex(ValueError, "approval"):
                    c.worker(key, self.root, False)
            sample.assert_not_called()

    def test_input_zip(self):
        z = self.root/"demo.zip"
        out = self.root/"out"
        with contextlib.redirect_stdout(io.StringIO()):
            pack.archive(z, [("file", b"bytes")])
        with self.assertRaises(ValueError):
            c.unpack(z, "0"*64, out, "demo")
        c.unpack(z, c.sha(z), out, "demo")
        self.assertEqual((out/"file").read_bytes(), b"bytes")
        for i, name in enumerate(["../outside", "file"]):
            z = self.root/f"bad{i}.zip"
            with zipfile.ZipFile(z, "x") as f:
                f.writestr(name, b"bytes")
                f.writestr("demo.sha256", "bad")
            with self.assertRaises(ValueError):
                c.unpack(z, c.sha(z), self.root/f"bad{i}", "demo")
        self.assertFalse((self.root/"outside").exists())

    def fixture(self, key):
        arm = key.split("-")[0]
        rev = c.REV[arm]
        work = self.root/"run"
        folder = work/c.DATA/"jobs"/key
        folder.mkdir(parents=True)
        (work/"private").write_text("excluded")
        (work/"setup.log").write_text("installed")
        c.write(folder/"start.json", {})
        c.write(work/"runtime.json", dict(pins=c.PINS[arm], cuda="12.8", driver=[12, 8],
                python="3.12.16", toolkit=[12, 8], packages=[], gpu=GPU["name"], warp_step=True))
        c.write(work/"idle.json", [GPU, GPU])
        msg = "COLAB IDLE "+json.dumps(GPU, sort_keys=True)+"\n"
        if arm == "uni":
            (folder/"done.sha256").write_text("fixture")
            digest = c.sha(folder/"done.sha256")
            done = f"UNI DONE 123 {rev} {digest}"
        else:
            from s7_b2_gpu import estimate
            wall = dict(card=0, idle=[GPU, GPU], final_sample=GPU, cold_seconds=10,
                        hot_seconds=[2]*5, save_seconds=[1]*2, **estimate(10, [2]*5, [1]*2))
            metrics = dict(peak_reserved=3, peak_allocated=2, wall=wall)
            c.write(folder/"metrics.json", metrics)
            for i in (0, 5):
                (folder/f"step_{i}").mkdir()
                c.write(folder/f"step_{i}/receipt.json", dict(iteration=i, interactions=(i+1)*98304,
                        checkpoint="fixture", onnx="fixture", max_abs=0))
            c.write(folder/"complete.json", {})
            done = "B2 PASS "+json.dumps(metrics, sort_keys=True)
        (work/"run.log").write_text(msg*2+done+"\n")
        r = dict(platform="colab", key=key, rev=rev, launcher=c.sha(c.SELF), inputs=c.inputs(arm),
                 allow_l4=False, start_ts=1, end_ts=5, exit_code=0, install_seconds=1, setup_seconds=2)
        return work, folder, r

    def roundtrip(self, key):
        work, _, r = self.fixture(key)
        with contextlib.redirect_stdout(io.StringIO()):
            c.bundle(work, key, r)
        z = self.root/(key+"-return.zip")
        out = self.root/"out"
        c.unpack(z, c.sha(z), out, "return")
        self.assertFalse((out/"private").exists())
        return out, r

    def test_return(self):
        key = "uni-123"
        out, r = self.roundtrip(key)
        digest = c.sha(out/"job/done.sha256")
        with patch.dict("sys.modules", torch=unittest.mock.Mock()), patch.object(u, "validate_start"), \
                patch.object(u, "verify_files", return_value={"saves":[1]}), \
                patch.object(u, "saved", return_value=1) as saved, patch.object(u, "checkpoint"):
            self.assertEqual(c.verify(key, out)["manifest"], digest)
            saved.assert_called_once_with(out/"job", 4000)
            for other in ("uni-456", "b2-probe-42"):
                with self.assertRaises(ValueError):
                    c.verify(other, out)
            (out/"receipt.json").write_text(json.dumps(dict(r, exit_code=1)))
            with self.assertRaises(ValueError):
                c.verify(key, out)


    def test_b2_receipts(self):
        key = "b2-probe-42"
        out, _ = self.roundtrip(key)
        with patch("s7_b2_audit.audit", return_value=c.read(out/"job/metrics.json")) as audit:
            self.assertEqual(c.verify(key, out)["manifest"], c.sha(out/"job/complete.json"))
            audit.assert_called_once_with(out/"job", "gpu-probe", c.REV["b2"])

    def test_mixed_returns(self):
        for key in ("uni-123", "b2-probe-42"):
            with tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp).resolve()
                out, _ = self.roundtrip(key)
                original = (out/"run.log").read_text()
                for extra in ("UNI IDLE NVIDIA A100 80GB PCIe 4 0\n"*2,
                        "B2 IDLE 4 {}\n", "PROBE IDLE other\n", "B2 IDLE_REJECT {}\n",
                        " UNI DONE other\n", "B2 PASS {}\n", "COLAB DONE other\n",
                        original.splitlines()[-1]+"\n", "job_meta-other.json\n",
                        "COLAB IDLE {}\n"):
                    with self.subTest(key=key, extra=extra):
                        (out/"run.log").write_text(extra+original)
                        with self.assertRaisesRegex(ValueError, "markers"):
                            c.verify(key, out)
                (out/"run.log").write_text(original)
                (out/"setup.log").write_text("B2 IDLE 4 {}")
                with self.assertRaisesRegex(ValueError, "setup markers"):
                    c.verify(key, out)
                (out/"setup.log").write_text("installed")
                for i, name in enumerate(("job_meta-x.json", "job/job_meta-fixture.json",
                        "job/receipt.json", "job/nested/receipt-other", "receipt-old.json",
                        "job/step_1/receipt.json", "job/run.log", "job/failure.json",
                        "job/complete.json" if key.startswith("uni") else "job/done.sha256")):
                    with self.subTest(key=key, name=name):
                        # Recompute both hashes to exercise provenance after valid transport.
                        z = self.root/f"bad-{i}.zip"
                        entries = [(p.relative_to(out).as_posix(), p.read_bytes())
                                   for p in out.rglob("*") if p.is_file()]
                        with contextlib.redirect_stdout(io.StringIO()):
                            pack.archive(z, entries+[(name, b"{}")])
                        target = self.root/f"unpack-{i}"
                        c.unpack(z, c.sha(z), target, z.stem)
                        with self.assertRaisesRegex(ValueError, "unexpected"):
                            c.verify(key, target)

    def test_reject_before_pack(self):
        for key in ("uni-123", "b2-probe-42"):
            for kind in ("log", "file"):
                with tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp).resolve()
                    work, folder, receipt = self.fixture(key)
                    if kind == "log":
                        with (work/"run.log").open("a") as f:
                            print("UNI IDLE NVIDIA A100 80GB PCIe 4 0", file=f)
                    else:
                        c.write(folder/"job_meta-fixture.json", {})
                    with self.assertRaises(ValueError):
                        c.bundle(work, key, receipt)
                    self.assertFalse((self.root/(key+"-return.zip")).exists())


if __name__ == "__main__":
    unittest.main()
