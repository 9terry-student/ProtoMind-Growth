import unittest

import numpy as np

from controller import Controller, Observation, observe
from experiment import attribution, interventions, masked


def traced(lane, mode, index, error):
    trace = np.zeros((5, 3))
    trace[-1, 2] = error
    return Observation(lane, mode, index, trace, 0.)


class TestController(unittest.TestCase):
    def test_mode_zero_makes_competing_hypotheses_equal(self):
        c = Controller([.10, .10])
        for i in range(6):
            c.absorb(traced(1, 0, i, .35))
        initial = c.posterior()
        np.testing.assert_allclose(initial.pattern[1, 1:], .25, atol=1e-6)
        self.assertEqual(c.choose(initial)[0], (1, 1))
        for i in range(12):
            c.absorb(traced(1, 1, i, 0.))
        post = c.posterior()
        self.assertEqual(attribution(post.pattern[1]), "W")
        self.assertEqual(post.revised.tolist(), [[False, False], [True, False]])

    def test_ambiguous_worlds_yield_equal_data_and_actions(self):
        shape = (8, 2, 30, 5, 3)
        a = interventions("W1_276001")
        tape = np.zeros(shape)
        outcomes = []
        for i in (3, 4):
            observed = tape.copy()
            observed[..., -1, 2] += a["world"][i, ..., None]
            _, events, timeline = observe(observed, np.zeros(shape[:-2]), np.full(8, .10), "active")
            outcomes.append((events, timeline[24].pattern))
        self.assertEqual(outcomes[0][0], outcomes[1][0])
        np.testing.assert_array_equal(outcomes[0][1], outcomes[1][1])
        self.assertEqual(attribution(outcomes[0][1][a["target"]]), "DEFER")

    def test_query_mask_and_chronology(self):
        raw = np.ones((5, 3))
        q = masked(raw)
        np.testing.assert_array_equal(q[-1], [1, 0, 0])
        self.assertTrue(np.all(raw == 1))
        c = Controller([.1])
        with self.assertRaisesRegex(ValueError, "chronological"):
            c.absorb(traced(0, 0, 1, .3))


if __name__ == "__main__":
    unittest.main()
