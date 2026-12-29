import unittest

import numpy as np

from envs.reach import Reach, SPAN


class ReachTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Reach()

    def test_roundtrip(self):
        e = self.env
        rng = np.random.default_rng(777)
        for q in rng.uniform(-SPAN, SPAN, (1000, 3)):
            goal = e.fk(q)
            self.assertLess(np.linalg.norm(e.fk(e.ik(goal)) - goal), 0.001)

    def test_bounds(self):
        e = self.env
        for q in (e.low, e.high):
            self.assertTrue(np.isfinite(e.fk(q)).all())
        self.assertRaises(ValueError, e.fk, e.high + 0.01)
        self.assertRaises(ValueError, e.ik, [3, 3, 3])
        e.reset(seed=1)
        for x in ([1, 2], [np.nan, 0, 1], [np.inf, 0, 1]):
            for fn in (e.fk, e.ik, e.step):
                self.assertRaises(ValueError, fn, x)
        self.assertEqual(e.steps, 0)

    def test_timeout_and_limit(self):
        e = self.env
        e.reset(seed=1)
        for i in range(250):
            old = e.d.ctrl[e.u].copy()
            _, _, done, timeout, _ = e.step([2, 0, 0])
            self.assertFalse(done)
            self.assertEqual(timeout, i == 249)
            self.assertLessEqual(np.max(abs(e.d.ctrl[e.u] - old)), e.delta + 1e-10)
        self.assertAlmostEqual(e.d.ctrl[e.u][0], e.high[0])

    def test_hold(self):
        e = self.env
        e.reset(seed=1)
        e.goal = e.fk(np.zeros(3))
        for i in range(25):
            self.assertEqual(e.step(np.zeros(3))[2], i == 24)


if __name__ == "__main__":
    unittest.main()
