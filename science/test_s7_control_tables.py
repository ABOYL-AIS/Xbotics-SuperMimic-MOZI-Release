"""Exercise S7-A negative cases without invoking either simulator."""
import json
import unittest

from s7_control_tables import ROOT, read_plan, render, validate


@unittest.skipUnless((ROOT/"ppo").exists(), "PPO results not archived yet")
class Controlled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read_plan()
        cls.key = "ppo-42"
        cls.files = {p.name:p.read_bytes().decode() for p in (ROOT/"ppo"/cls.key).iterdir()}
        validate(cls.key, cls.files, cls.plan)

    def reject(self, file, **edits):
        doc = json.loads(self.files[file])
        with self.assertRaises(ValueError):
            validate(self.key, {**self.files, file:json.dumps(doc | edits)}, self.plan)

    def test_require_whole_arm(self):
        with self.assertRaises(ValueError):
            render("ppo", {self.key:self.files}, self.plan)

    def test_endpoint(self):
        for changes in (dict(job_id="probe"), dict(policy="f"*64), dict(interruptions=[]),
                        dict(seconds=1), dict(interactions_per_second=0), dict(manifest="0"*64),
                        dict(git_commit="0"*40), dict(receipt="a"*64)):
            with self.subTest(changes=changes):
                self.reject("endpoint.json", **changes)
        self.reject("job_meta.json", exit_code=False)
        self.reject("job_meta.json", exit_code=1)
        self.reject("job_meta.json", job_id="j9075ca1fc4c747bd")

    def test_train_prefix(self):
        rows = self.files["train.jsonl"].splitlines(keepends=True)
        for bad in (rows[:-1], [rows[0], *rows], rows[::-1]):
            with self.assertRaises(ValueError):
                validate(self.key, {**self.files, "train.jsonl":"".join(bad)}, self.plan)
        with self.assertRaises(ValueError):
            validate(self.key, {**self.files, "done.sha256":self.files["done.sha256"][:-1]}, self.plan)

    def test_wrong_eval(self):
        for changes in (dict(key="sm-42"), dict(git_commit="a"*40), dict(real=[]),
                        dict(fk="PASS"), dict(policy="d"*64), dict(plan="e"*64)):
            with self.subTest(changes=changes):
                self.reject("receipt.json", **changes)


class Contrasts(unittest.TestCase):
    def test_recovery_and_survival(self):
        from s7_control_pairs import contrast
        def trial(failed, seconds, error, flag=0):
            return dict(failed=str(failed), survival_s=seconds, g_mpjpe_mm=error, flag=flag)
        before = {1:trial(1, 1, 1e9), 2:trial(1, 3, 1e9), 3:trial(0, 5, 50), 4:trial(0, 7, 60)}
        after = {4:trial(0, 7, 80), 3:trial(1, 3, 1e9), 2:trial(0, 5, 700, 1), 1:trial(0, 5, 40)}
        row = contrast(before, after)
        self.assertEqual((row["before_fail"], row["after_fail"]), (2, 1))
        self.assertEqual((row["recovered"], row["new_failures"]), (2, 1))
        self.assertEqual((row["recovered_unflagged"], row["recovered_flagged"]), (1, 1))
        self.assertEqual((row["after_flags"], row["after_survivors"]), (1, 3))
        self.assertEqual((row["before_survival_s"], row["after_survival_s"]), (4, 5))
        self.assertEqual((row["both_survived"], row["delta_mm"]), (1, 20))
        self.assertEqual(contrast({1:before[1]}, {1:after[1]})["delta_mm"], "")
        with self.assertRaises(ValueError):
            contrast(before, {**after, 5:after[4]})

    def test_controlled_sm(self):
        from s7_control_pairs import comparisons, read_trials
        plan = read_plan()
        rows = list(comparisons(plan, read_trials(plan)))
        self.assertEqual(len(rows), 144)
        for r in rows:
            self.assertEqual(r["n"], 131*(3 if r["seed"]=="all" else 1)
                             *(4 if r["case"]=="perturbed" else 1))
            self.assertEqual(r["before_fail"]-r["after_fail"], r["recovered"]-r["new_failures"])
            self.assertEqual(r["recovered"], r["recovered_flagged"]+r["recovered_unflagged"])
            self.assertEqual(r["n"], r["both_survived"]+r["before_fail"]+r["new_failures"])
        ppo, = [r for r in rows if r["seed"]=="all" and r["case"]=="perturbed"
                and r["before"] == r["after"] == "ppo"]
        self.assertEqual((ppo["recovered"], ppo["recovered_unflagged"]), (174, 48))

    def test_deviation_cannot_be_relabelled(self):
        from s7_control_shapes import ARCHIVE, validate as check_shapes
        plan = read_plan()
        report = json.loads(ARCHIVE.read_bytes())
        check_shapes(report, plan)
        for key, changes in (("sm-42", dict(matches_declared=True)),
                             ("sm-456", dict(actor=[512,512])),
                             ("sm-123", dict(critic=[512,512])),
                             ("ppo-42", dict(max_abs=.001)),
                             ("ppo-456", dict(step=0)),
                             ("ppo-123", dict(checkpoint="0"*64))):
            original = report["jobs"][key]
            report["jobs"][key] = original | changes
            with self.assertRaises(ValueError):
                check_shapes(report,plan)
            report["jobs"][key] = original

    def test_numerics(self):
        import csv
        for arm in ("ppo","sm"):
            for engine, suffix in (("mj",""), ("mx","-mx")):
                path = ROOT.parent/f"{arm}{suffix}-numerics.json"
                rows = json.loads(path.read_bytes())
                self.assertEqual([r["seed"] for r in rows], [42,123,456])
                for r in rows:
                    key = f"{arm}-{r['seed']}"
                    with (ROOT/arm/key/"trials.csv").open() as f:
                        trials = {(t["case"], t["clip"]): t for t in csv.DictReader(f)
                                  if t["engine"] == engine}
                    self.assertEqual(r[engine+"_trials"], len(trials))
                    self.assertEqual(len(trials), 655)
                    seen = set()
                    for trace in r["jumps_over_one_m"]:
                        index = trace["case"], trace["clip"]
                        self.assertNotIn(index, seen)
                        seen.add(index)
                        t = trials[index]
                        first = int(t["first"]) if t["first"] else None
                        self.assertEqual(trace["first_failure"], first)
                        self.assertGreaterEqual(trace["max_m"], 1.)
                        steps = trace["endpoints"]
                        self.assertTrue(steps and steps == sorted(set(steps)))
                        self.assertTrue(all(2 <= n <= int(t["n_steps"]) for n in steps))
                    if (arm, engine, r["seed"]) == ("ppo","mj",456):
                        self.assertEqual((len(seen), r["qacc_warnings"]), (17, 80))
                        self.assertEqual(sum(len(t["endpoints"]) for t in r["jumps_over_one_m"]), 27)
                        self.assertTrue(all(t["first_failure"] < t["endpoints"][0]
                                            for t in r["jumps_over_one_m"]))
