"""Disposable fixtures verify 015 exact telescoping Bayes, Laplace-probit, 8-family worlds, and audit seal."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit_world
from .policy import AdaptiveFamily, fit_logistic_laplace, laplace_probit_predict, logsumexp
from .run import HERE, ROOT, collect_world
from .world import World15


class Inquiry015ContractTests(unittest.TestCase):
    def test_telescoping_within_family_marginal_likelihood_exact(self):
        # Verify prod_t P(B_t | B_<t) == sum_s P(s) prod_t P(B_t | s) to 1e-12
        priors = {"a": math.log(0.6), "b": math.log(0.4)}
        fam = AdaptiveFamily("test", ["a", "b"], priors)
        g_a = [0.8] * 64
        g_b = [0.2] * 64
        batches = [([0, 1, 2], [1, 1, 0]), ([3, 4, 5], [1, 0, 1])]
        cum_log_p = 0.0
        for xs, ys in batches:
            fam.predict_grid({"a": g_a, "b": g_b}, {"a": 1.0, "b": 1.0})
            cum_log_p += fam.update_exact_batch_log_marginal(xs, ys)
        # Direct joint marginal over all 6 obs: 4 ones, 2 zeros
        ll_a = priors["a"] + 4 * math.log(0.8) + 2 * math.log(0.2)
        ll_b = priors["b"] + 4 * math.log(0.2) + 2 * math.log(0.8)
        direct = logsumexp([ll_a, ll_b])
        self.assertAlmostEqual(cum_log_p, direct, places=12)

    def test_laplace_probit_shrinks_uncertain_predictions_and_bounds_deff(self):
        X = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0]]
        y = [1, 0, 1, 0]
        w, sigma, d_eff, _ = fit_logistic_laplace(X, y, l2=1.0)
        self.assertGreater(d_eff, 0.0)
        self.assertLessEqual(d_eff, 3.0)
        p_lap = laplace_probit_predict(w, sigma, [1.0, 1.0, 1.0])
        p_map = 1.0 / (1.0 + math.exp(-sum(a * b for a, b in zip(w, [1.0, 1.0, 1.0]))))
        self.assertLess(abs(p_lap - 0.5), abs(p_map - 0.5))

    def test_all_eight_families_world_properties(self):
        for fam in ("additive_comp", "nonadditive_comp", "mixed_comp", "partial_scope",
                    "missing_source", "source_shift", "independent_raw", "true_iid_null"):
            w = World15.generate(f"fix15-{fam}", fam, 20)
            self.assertEqual(len(w.live), 44)
            self.assertEqual(len(w.sealed), 20)
            self.assertFalse(set(w.live) & set(w.sealed))
            if fam in ("additive_comp", "mixed_comp"):
                self.assertGreaterEqual(len(w.true_extrap_contexts), 4)
                for x in w.live:
                    f1, g1 = w.factors(x, 1)
                    b2 = (x >> w.axes[4]) & 1
                    self.assertNotEqual((f1, g1, b2), w.extrap_triple)
            if fam == "missing_source":
                for x in range(64):
                    self.assertEqual(w.probability(x, 1, 0), 0.5)
                    self.assertEqual(w.probability(x, 1, 1), 0.5)

    def test_disposable_fixture_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix15-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (
                ("fix15-a", "additive_comp"),
                ("fix15-x", "nonadditive_comp"),
                ("fix15-u", "missing_source"),
                ("fix15-n", "true_iid_null"),
            ):
                row = collect_world(output, stage, ident, fam, c)
                self.assertEqual(row["replay_probes"], 64)
                res = audit_world(output, ident, fam, c, row)
                self.assertEqual(set(res["targets"]), {"2", "3"})
                with self.assertRaisesRegex(ValueError, "world archive seal"):
                    audit_world(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
