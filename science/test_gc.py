"""Exercise the cleanup guards with disposable files and a simulated remote."""

import contextlib
import gzip
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# gc is also the name of a built-in Python module.
gc = runpy.run_path(str(Path(__file__).with_name("gc.py")))


class TestCleanup(unittest.TestCase):
    def setUp(self):
        # cpu.sh bind-mounts the NFS scratch directory at /tmp. Use that alias
        # for fixtures so the real sci-bench ancestor remains protected.
        tmp = tempfile.gettempdir()
        if "sci-bench" in Path(tmp).parts and os.path.samefile(tmp, "/tmp"):
            tmp = "/tmp"
        temp = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "xbotics-supermimic"
        self.train = self.root / "e2/C-42/train"
        self.weights = {}
        for i in (1, 2, 3):
            dest = self.train / f"checkpoints/iter{i}"
            dest.mkdir(parents=True)
            onnx = dest / "policy.onnx"
            onnx.write_bytes(bytes([i]))
            self.weights[i] = dest / "actor.pt"
            self.weights[i].write_bytes(b"weight")
            (dest / "sha256.txt").write_text(
                "".join(f"{gc['digest'](p)}  {p.name}\n" for p in (onnx, self.weights[i]))
            )
        (self.train / "policy.onnx").write_bytes(bytes([3]))
        self.tmp = self.train / "policy.onnx.tmp"
        self.tmp.write_bytes(bytes([3]))
        (self.train / "status.json").write_text(json.dumps({
            "iteration": 3, "status": "trained_candidate",
            "onnx_sha256": hashlib.sha256(bytes([3])).hexdigest(),
        }))
        self.report = self.root / "e2/evaluation/C-42/selection.json"
        self.report.parent.mkdir(parents=True)
        self.report.write_text(json.dumps({
            "run": "C-42",
            "selected": {"step": 2, "sha256": hashlib.sha256(bytes([2])).hexdigest()},
        }))
        capture = contextlib.redirect_stdout(io.StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def test_cli_default_preview_and_idempotent_apply(self):
        cmd = [sys.executable, "-B", str(gc["HERE"] / "gc.py"), "nfs"]
        env = dict(os.environ, LAB_OUT_ROOT=str(self.root.parent))
        self.assertIn(b"would delete 2", subprocess.check_output(cmd, env=env))
        self.assertTrue(self.weights[1].exists())
        for stage in ("e7", "final-e7", "sci-bench", "datasets", "envs"):
            p = self.root / stage / "latest.pt"
            p.parent.mkdir()
            p.write_bytes(b"protected")
        gc["nfs"](self.root, True)
        self.assertFalse(self.weights[1].exists())
        self.assertFalse(self.tmp.exists())
        self.assertTrue(self.weights[2].exists() and self.weights[3].exists())
        self.assertEqual(len(list(self.root.glob("*/latest.pt"))), 5)
        self.assertIn(b"deleted 0", subprocess.check_output(cmd + ["--apply"], env=env))

    def test_refuse_redirected_roots_and_replaced_targets(self):
        for name in gc["RED"]:
            bad = self.root.parent / name / self.root.name
            bad.mkdir(parents=True)
            with self.assertRaises(ValueError):
                gc["nfs"](bad, True)
        path = self.weights[1]
        original = path.lstat()
        path.rename(path.with_suffix(".bak"))
        path.write_bytes(b"new")
        with self.assertRaises(ValueError):
            gc["remove_checked"](self.root, path, original)
        self.assertEqual(path.read_bytes(), b"new")

    def test_incomplete_or_modified_runs_are_skipped(self):
        self.weights[1].write_bytes(b"changed")
        gc["nfs"](self.root, True)
        self.assertTrue(self.weights[1].exists() and self.tmp.exists())
        self.weights[1].write_bytes(b"weight")
        self.report.unlink()
        gc["nfs"](self.root, True)
        self.assertTrue(self.weights[1].exists() and self.tmp.exists())

    def test_no_links_or_unverified_temps(self):
        os.link(self.weights[1], self.root / "link")
        self.tmp.write_bytes(b"unique")
        gc["nfs"](self.root, True)
        self.assertTrue(self.weights[1].exists() and self.tmp.exists())
        self.weights[1].unlink()
        self.weights[1].symlink_to(self.root / "link")
        gc["nfs"](self.root, True)
        self.assertTrue(self.weights[1].is_symlink())
        self.assertEqual((self.root / "link").read_bytes(), b"weight")

    def e5_fixture(self, key, steps):
        # Use archived, byte-exact selection records and locks. The real ONNX
        # files stay on NFS, so stub only their content hashes.
        records = gc["HERE"].parent / "eval/records"
        original = self.root / "e5/evaluation"
        reselect = self.root / "e6/reselect/evaluation"
        for archive, report, lock in (
            ("e5/evidence.json.gz", original, "locked.sha256"),
            ("e6/reselect.json.gz", reselect, "reselect_locked.sha256"),
        ):
            with gzip.open(records / archive) as f:
                data = json.load(f)
            (report / key).mkdir(parents=True)
            (report / lock).write_bytes(data["locked.sha256"].encode())
            name = f"{key}/selection.json"
            (report / name).write_bytes(data[name].encode())

        train = self.root / "e5" / key / "train"
        chosen = gc["read_record"](original / key / "selection.json")
        hashes = {c["step"]: c["sha256"] for c in chosen["candidates"]}
        policies = {train / "policy.onnx": hashes[10000]}
        for step in steps:
            dest = train / f"checkpoints/iter{step}"
            dest.mkdir(parents=True)
            policies[dest / "policy.onnx"] = hashes[step]
            lines = [f"{hashes[step]}  policy.onnx"]
            for name in gc["WEIGHTS"]:
                weight = dest / name
                weight.write_bytes(b"fixture")
                lines.append(f"{gc['digest'](weight)}  {name}")
            (dest / "sha256.txt").write_text("\n".join(lines))
        (train / "status.json").write_text(json.dumps({
            "status": "trained_candidate", "iteration": 10000,
            "onnx_sha256": hashes[10000],
        }))

        def digest(path):
            return policies[path] if path in policies else gc["digest"](path)

        fake = patch.dict(gc["nfs"].__globals__, digest=digest)
        fake.start()
        self.addCleanup(fake.stop)
        return train, reselect, policies

    def test_e5_original_reselection_and_last_are_never_green(self):
        for key, chosen, again in (
            ("P-123", 4000, 7000), ("PG-123", 4000, 9000),
            ("P-42", 6000, 10000), ("PG-42", 5000, 10000),
        ):
            with self.subTest(key=key):
                train, _, _ = self.e5_fixture(key, {3000, chosen, again, 10000})
                self.assertEqual(
                    set(gc["candidates"](self.root / "e5", train.parent)),
                    {train / "checkpoints/iter3000" / n for n in gc["WEIGHTS"]},
                )

    def test_e5_bad_lock_record_or_policy_skips_whole_run(self):
        train, report, policies = self.e5_fixture("P-123", (3000, 4000, 7000, 10000))
        (train / "policy.onnx.tmp").write_bytes(b"copy")
        policies[train / "policy.onnx.tmp"] = policies[train / "policy.onnx"]

        def skipped():
            with contextlib.redirect_stdout(io.StringIO()) as log:
                gc["nfs"](self.root, False)
            self.assertIn("YELLOW e5 P-123", log.getvalue())
            self.assertNotIn("GREEN e5/", log.getvalue())

        lock = report / "reselect_locked.sha256"
        record = report / "P-123/selection.json"
        original = self.root / "e5/evaluation/locked.sha256"
        for path in (lock, record, original):
            with self.subTest(path=path.name):
                data = path.read_bytes()
                path.unlink()
                skipped()
                path.write_bytes(data + b"\n")
                skipped()
                path.write_bytes(data)
        policies[train / "checkpoints/iter7000/policy.onnx"] = "0" * 64
        skipped()

    def test_protected_unmerged_changed_and_open_refs(self):
        refs = {name: gc["MAIN"] for name in gc["PROTECTED"]}
        refs.update({f"feat/{i}": str(i) * 40 for i in range(4)})
        approved = dict(refs)
        approved["feat/1"] = "f" * 40
        with patch("subprocess.run", side_effect=[
            subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 1)
        ]) as check:
            plan = gc["branch_plan"](refs, approved, {"feat/2"})
            self.assertEqual(plan, {"feat/0": refs["feat/0"]})
            self.assertEqual(check.call_count, 2)
        with self.assertRaises(ValueError):
            gc["branch_plan"]({**refs, "main": "a" * 40}, approved, set())

    def test_atomic_leased_delete_only_on_apply(self):
        fn = gc["branches"]
        approved = json.loads((gc["HERE"] / "retired_branches.json").read_text())
        name, sha = next(iter(approved.items()))
        keep = {n: gc["MAIN"] for n in gc["PROTECTED"]}
        refs = {**keep, name: sha}
        pushes = []

        def output(*cmd):
            if cmd[:2] == ("git", "push"):
                pushes.append(cmd)
            if cmd[:2] == ("git", "remote"):
                return "https://github.com/" + gc["REPO"]
            return "PRIVATE" if cmd[:2] == ("gh", "repo") else "[]"

        with patch.dict(fn.__globals__, output=output), patch("subprocess.run") as run:
            run.return_value.returncode = 0
            with patch.dict(fn.__globals__, heads=lambda: refs):
                fn(False)
                self.assertFalse(pushes)
            snapshots = iter((refs, refs, keep))
            with patch.dict(fn.__globals__, heads=lambda: next(snapshots)):
                fn(True)
        self.assertEqual(len(pushes), 1)
        self.assertIn("--atomic", pushes[0])
        self.assertIn(f"--force-with-lease=refs/heads/{name}:{sha}", pushes[0])
        self.assertEqual(pushes[0][-1], f":refs/heads/{name}")
