import unittest

import s7_uni_final as final


class FinalUniTest(unittest.TestCase):
    def test_final_evidence(self):
        final.validate_all(final.read(final.EVIDENCE), final.read(final.HERE / "s7_uni.json"))

    def test_mutations(self):
        axes = final.read(final.HERE / "s7_uni.json")
        for path, value in [
            (("verified", "job"), final.JOBS[123]),
            (("verified", "start", "start_step"), 2000),
            (("verified", "endpoint", "saves", 1, "transitions"), 40960000),
            (("export", "source"), "models.policy_live"),
            (("export", "checkpoint"), "0" * 64),
            (("export", "different_live"), 0),
            (("engines", "mj", "steps"), 63),
            (("engines", "mx", "action_A", 18), float("nan")),
            (("engines", "mj", "action_A", 0), 1.1e-4),
            (("engines", "mx", "target_C", 18), 1e-5),
            (("order_C", 0), "unknown"),
        ]:
            with self.subTest(path=path):
                rows = final.read(final.EVIDENCE)
                node = rows[0]
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    final.validate_all(rows, axes)
