import unittest

from action_lag import Lag


class TestDelay(unittest.TestCase):
    def test_increase_uses_prior_history(self):
        q = Lag(range(9), maxlen=9)
        for i, delay in enumerate([4, 8, 5, 6, 7, 8], start=9):
            q.append(i)
            q.lag = delay
            self.assertEqual(q[0], i - delay)
        with self.assertRaises(ValueError):
            _ = q[1]
