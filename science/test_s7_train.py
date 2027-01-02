"""No GPU, simulator, or scheduler is needed to audit the formal schedule."""
import ast
import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import s7_train as entry


class Schedule(unittest.TestCase):
    def test_jobs(self):
        for arm in ("sm","ppo"):
            for seed in (42,123,456):
                out = io.StringIO()
                with patch.object(entry,"execute",side_effect=AssertionError), contextlib.redirect_stdout(out):
                    entry.main([arm,str(seed),"--dry-run"])
                d = json.loads(out.getvalue())
                self.assertEqual(d, entry.budget(arm,seed))
                self.assertFalse(d["inject"])
                self.assertEqual(d["transitions"],100663296)
                self.assertEqual(d["envs"]*d["steps"],100663296)
                self.assertEqual(d["updates"],1024 if arm=="ppo" else None)
                with patch.object(entry,"execute") as run:
                    entry.main([arm,str(seed),"--run","a"*40])
                    run.assert_called_once_with(d,"a"*40)
        for arm,seed in (("sm",20261229),("ppo",0),("probe-ppo",42)):
            with self.assertRaises(ValueError):
                entry.budget(arm,seed)

    def test_continuity(self):
        n = entry.budget("ppo",42)["steps"]
        expected = list(range(24,24577,24))
        self.assertEqual(list(entry.rollouts(0,n)),expected)
        for cut in [0,*expected]:
            self.assertEqual(list(entry.rollouts(0,cut))+list(entry.rollouts(cut,n)),expected)
        for start,end in ((-24,n),(25,n),(n+24,n),(24,n-1)):
            with self.assertRaises(ValueError):
                entry.rollouts(start,end)

    def test_no_probe_imports(self):
        for filename in ("s7_train.py","s7_runtime.py","s7_ppo.py","train.py"):
            tree = ast.parse(Path(__file__).with_name(filename).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    self.assertNotEqual(node.module,"s7_probe")
                if isinstance(node,ast.Import):
                    self.assertNotIn("s7_probe",[m.name for m in node.names])
                if isinstance(node,ast.Name):
                    self.assertNotIn(node.id,("instrument","inject"))
