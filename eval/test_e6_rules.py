"""Tie-breakers and invariance to overshoot in the new selector."""
import unittest
from e6_rules import BASE, precision
from e1_rules import choose


class TestPrecision(unittest.TestCase):
    def test_priority(self):
        for changes, expected in [
            ({}, 1000),
            (dict(joint_rmse_rad=.05), 2000),
            (dict(root_position_rmse_m=.01, joint_rmse_rad=.20), 2000),
            (dict(root_position_rmse_m=.01, success=False), 1000),
            (dict(root_position_rmse_m=.01, survived=False, success=False), 1000),
        ]:
            rows = []
            for step in (2000, 1000):
                for clip in BASE:
                    for delay in (16,24,32):
                        row = dict(step=step, sha256=str(step), clip=clip, delay_ms=delay,
                                   root_position_rmse_m=.02, joint_rmse_rad=.1, success=True,
                                   survived=True, progress_cm=30 if step==2000 else 17)
                        if step==2000:
                            row.update(changes)
                        rows.append(row)
            self.assertEqual(precision(rows,[2000,1000])["selected"]["step"],expected)
            if not changes:
                self.assertEqual(choose(rows,[2000,1000])["selected"]["step"],2000)

    def test_invalid_base_grid(self):
        rows = [dict(step=1000, clip=clip, delay_ms=d, sha256="test",
                     root_position_rmse_m=.02, joint_rmse_rad=.1,
                     success=True, survived=True, progress_cm=17)
                for clip in BASE for d in (16,24,32)]
        for change in (dict(clip="h04_run"), dict(clip="single_leg"), dict(delay_ms=20)):
            with self.assertRaises(AssertionError):
                precision([dict(rows[0], **change), *rows[1:]], [1000])


if __name__=="__main__":
    unittest.main()
