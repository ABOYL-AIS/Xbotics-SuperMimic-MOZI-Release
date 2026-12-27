"""Offline checks only. No remote calls, GPU training, or measured results."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from e1_drive_bundle import check

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks/e1_colab.ipynb"


def notebook():
    data = NOTEBOOK.read_bytes()
    check(NOTEBOOK, data)
    ns = {}
    fake = Mock()
    with patch.dict(sys.modules, {"google.colab": fake}):
        for cell in json.loads(data)["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert not cell["outputs"] and cell["execution_count"] is None
            code = "".join(cell["source"])
            compile(code, cell["id"], "exec")
            exec(code.removesuffix("\nlaunch()"), ns)
    return ns


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.ns = notebook()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ns.update(ROOT=self.root, synced=Mock())

    def test_multica_drive_namespace(self):
        ns = notebook()
        relative = "MyDrive/MOZI-Reproduction/e1"
        self.assertEqual(ns["ROOT"], Path("/content/drive") / relative)
        self.assertEqual(ns["TAG"], "e1")
        self.assertIn(relative + "/", NOTEBOOK.read_text())
        self.assertNotIn("AIS-242/", NOTEBOOK.read_text())
        record = REPO / "eval/records/e1/git_commit.txt"
        entries = dict(line.split("=", 1) for line in record.read_text().splitlines())
        self.assertEqual(entries["project"], ns["REV"])
        self.assertEqual(entries["motion_library_sha256"], ns["LIBRARY"])
        self.assertEqual(REPO / entries["notebook"], NOTEBOOK)
        self.assertEqual(entries["nfs_restore"], "$LAB_OUT_ROOT/xbotics-supermimic/e1/")
        self.assertEqual(list((REPO / "eval/records").glob("e1-*")), [])
        self.assertEqual("MyDrive/" + entries["drive"], relative + "/")
        self.assertEqual(entries["notebook_sha256"], hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest())
        self.assertEqual(entries["bundle_sha256"], ns["BUNDLE"])

    def test_bundle_path_and_digest_gate(self):
        (self.root / "bundle.tar.gz").write_bytes(b"invalid")
        work = self.root / "work"
        work.mkdir()
        with self.assertRaisesRegex(RuntimeError, "训练包哈希不符"):
            self.ns["setup"](work)

    def test_t4_stops_before_mount(self):
        with patch("subprocess.check_output", return_value="Tesla T4, 15360, 15100"):
            with self.assertRaisesRegex(RuntimeError, "T4"):
                self.ns["launch"]()
        self.ns["drive"].mount.assert_not_called()
        self.ns["runtime"].unassign.assert_called_once()

    def test_failure_releases(self):
        self.ns.update(gpu=Mock(), matrix=Mock(side_effect=ValueError("training")))
        with self.assertRaisesRegex(ValueError, "training"):
            self.ns["launch"]()
        self.ns["drive"].flush_and_unmount.assert_called_once()
        self.ns["runtime"].unassign.assert_called_once()

    def test_sync_failure_releases(self):
        self.ns.update(gpu=Mock(), matrix=Mock(), synced=Mock(side_effect=OSError))
        with self.assertRaises(OSError):
            self.ns["launch"]()
        self.ns["runtime"].unassign.assert_called_once()

    def fixture(self, work, env, py, folder, arm, seed):
        # Tiny unit-test byte strings only, confined to a temporary directory.
        run = work / folder.name
        train = run / "train"
        train.mkdir(parents=True)
        (run / "git_commit.txt").write_text(f"arm={arm} seed={seed} init=scratch\n")
        for name in ("train.log", "time.txt", "packages.txt", "motions.sha256",
                     "train/metrics.jsonl", "train/runner.yaml"):
            (run / name).write_text("test")
        (train / "status.json").write_text(json.dumps(dict(status="trained_candidate", iteration=8000)))
        (train / "manifest.json").write_text(json.dumps(dict(
            motion_sha256=self.ns["LIBRARY"], cli_args=dict(seed=seed))))
        for step in range(1000, 8001, 1000):
            dest = train / f"checkpoints/iter{step}"
            dest.mkdir(parents=True)
            sums = []
            for name in ("actor.pt", "critic.pt", "world_model.pt", "policy.onnx"):
                (dest / name).write_bytes(b"unit test")
                sums.append(f"{hashlib.sha256(b'unit test').hexdigest()}  {name}\n")
            (dest / "sha256.txt").write_text("".join(sums))
        return run

    def test_resume(self):
        jobs = [(arm, seed) for seed in (42, 123) for arm in "ABCD"]
        self.ns.update(train=Mock(side_effect=self.fixture), setup=Mock(return_value=({}, None)))
        make = tempfile.mkdtemp
        with patch("tempfile.mkdtemp", side_effect=lambda **kw: make(dir=self.root)), \
                patch("subprocess.check_output", return_value="NVIDIA L4, 23034, 22998"):
            self.ns["launch"]()
            self.ns["runtime"].unassign.assert_called_once()
            self.assertEqual([c.args[-2:] for c in self.ns["train"].call_args_list], jobs)
            self.ns["matrix"]()
            self.ns["setup"].assert_called_once()
            folder = self.root / "outputs/e1-D-123"
            archive = next(folder.glob("*.tar"))
            with tarfile.open(archive) as t:
                self.assertEqual(len(t.getnames()), 49)
            archive.write_bytes(b"damaged")
            self.ns["matrix"]()
            self.assertEqual(self.ns["train"].call_count, 9)
            self.assertEqual(self.ns["train"].call_args.args[-2:], ("D", 123))
            self.assertTrue(self.ns["completed"](folder))
            (folder / "done.sha256").write_text("incomplete")
            self.assertFalse(self.ns["completed"](folder))

    def test_incomplete_snapshot(self):
        folder = self.root / "outputs"
        folder.mkdir()
        run = self.fixture(self.root, {}, None, self.root / "sample", "A", 42)
        (run / "train/checkpoints/iter8000/actor.pt").write_bytes(b"truncated")
        with self.assertRaisesRegex(RuntimeError, "8000"):
            self.ns["publish"](run, folder, "A", 42)
        self.assertFalse((folder / "done.sha256").exists())


if __name__ == "__main__":
    unittest.main()
