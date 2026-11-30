"""Focused tests for Q2 assignment, matching, risk and atomic checkpoints."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from q2_dev import atomically, donor_lanes, experience, npwrite, read_input
from q2_evaluate import contrasts, levels_and_variance, score, summarize
from q2_verify import accumulated_experience


class TestQ2(unittest.TestCase):
    def test_donor_sign_depends_on_parent_generation(self):
        signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, 1], [-1, -1, -1]])
        donors = signs[::-1]
        for g in (0, 1):
            a = donor_lanes(signs, donors, g, False)
            b = donor_lanes(signs, donors, g, True)
            np.testing.assert_array_equal(donors[a], signs)
            np.testing.assert_array_equal(donors[b, g], -signs[:, g])

    def test_lineage_count_and_order(self):
        S = np.arange(3 * 16 * 24 * 3, dtype=np.float64).reshape(3, 16, 24, 3)
        D = np.concatenate((S[0], S[1], S[2, :, :4]), axis=1)
        r = experience(S, D, "W1", 276001, 2, 4)
        self.assertEqual(r["per_lane"], 52)
        self.assertEqual(r["unique"], 832)
        self.assertEqual(r["repeats"], 0)
        with self.assertRaises(AssertionError):
            experience(S, D[:, ::-1], "W1", 276001, 2, 4)
        self.assertEqual(accumulated_experience()["P_physical_sweep"]["repeated"], 1920)

    def test_view_first_risk_keeps_common_weights(self):
        t = np.zeros((1, 2, 1, 1, 3, 2))
        t[:, 1] = 2.0
        mu, var = levels_and_variance(t, np.array([[.25, .75]]))
        self.assertTrue(np.all(var == 0.))
        truth = np.array([[[1.]]])
        common = np.array([[[[1.]], [[3.]]]])
        P = score(mu, truth, common)
        R = score(mu * 0., truth, common)
        C = score(mu + 1., truth, common)
        self.assertEqual(P[0]["risk"]["Mix"], 1.)
        self.assertEqual(contrasts({"P": P, "R": R, "C": C})["G1"],
                         {"R-P": 0., "C-P": 2., "C-R": 2.})

    def test_family_weights_are_equal(self):
        rows = [dict(env=f"{f}_{i}", contrast={g: {"R-P": d} for g in ("G1", "G2", "G3")})
                for i, (f, d) in enumerate((("W1", 1.), ("W1", 3.), ("W2", 8.)))]
        result = summarize(rows)["tables"]["equal_family"]["G2"]["R-P"]
        self.assertEqual(result["n_env"], 3)
        self.assertEqual(result["mean"], 5.)

    def test_interrupted_write_preserves_last_complete_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "checkpoint.npz"
            npwrite(p, {"P": np.array([2.])}, {"data": "previous"})
            initial = p.read_bytes()

            def interrupted(f):
                f.write(b"partial")
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                atomically(p, interrupted)
            self.assertEqual(p.read_bytes(), initial)
            self.assertEqual(list(Path(temp).iterdir()), [p])
            with np.load(p, allow_pickle=False) as z:
                self.assertEqual(json.loads(z["meta"].item()), {"data": "previous"})

    def test_model_fixture_rejects_truth_field(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            npwrite(p / "W1_276001.npz", {"S": np.zeros(1), "Q": np.zeros(1),
                    "signs": np.zeros(1), "Y": np.zeros(1)}, {})
            with self.assertRaisesRegex(ValueError, "unexpected field"):
                read_input(p, "W1", 276001)


if __name__ == "__main__":
    unittest.main()
