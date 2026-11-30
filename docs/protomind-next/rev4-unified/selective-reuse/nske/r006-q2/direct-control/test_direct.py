"""Exact boundary, fit compatibility and cohort tests using frozen implementation."""
import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from direct_run import model_inputs
from followup import preassign


class DirectControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.torch, cls.u, _ = model_inputs(Path(os.environ["Q2_FROZEN_PACKAGE"]))

    def test_gru_support_is_independent_at_boundaries(self):
        from d_reset import segmented_encode

        t, u = self.torch, self.u
        m = u.make(u.R4).eval()
        x = t.linspace(-.8, .8, 27, dtype=t.float64).reshape(1, 9, 3)
        fn = segmented_encode(u.encode, (4, 5))
        with t.no_grad():
            before = fn(m.k1.gru, x)
            self.assertTrue(t.equal(before[:, :4], u.encode(m.k1.gru, x[:, :4])))
            self.assertTrue(t.equal(before[:, 4:], u.encode(m.k1.gru, x[:, 4:])))
            changed = x.clone()
            changed[:, :4, :2] += 2.
            self.assertTrue(t.equal(before[:, 4:], fn(m.k1.gru, changed)[:, 4:]))
            self.assertGreater(float((before[:, 4:] - u.encode(m.k1.gru, x)[:, 4:]).abs().max()), 1e-9)

    def test_hmm_forward_and_smoother_reset(self):
        from d_reset import segmented_filter

        t, u = self.torch, self.u
        lt = t.linspace(-.8, .8, 40, dtype=t.float64).reshape(1, 10, 2, 2).log_softmax(-1)
        emission = lt.square().sin()
        op = segmented_filter(u.log_filter, (4, 6))
        result = op(lt, emission, smooth=True)
        for value, axis, first, second in zip(result, (-1, -2, -3),
                u.log_filter(lt[..., :4, :, :], emission[..., :4, :, :], smooth=True),
                u.log_filter(lt[..., 4:, :, :], emission[..., 4:, :, :], smooth=True)):
            self.assertTrue(t.equal(value, t.cat((first, second), dim=axis)))
        changed = emission.clone()
        changed[..., 4:, 0, 0] += 3.
        self.assertTrue(t.equal(result[2][..., :4, :, :], op(lt, changed, smooth=True)[2][..., :4, :, :]))
        changed = emission.clone()
        changed[..., :4, 0, 0] += 3.
        self.assertTrue(t.equal(result[1][..., 4:, :], op(lt, changed, smooth=True)[1][..., 4:, :]))

    def test_one_episode_is_exact_and_methods_are_restored(self):
        from d_reset import adaptation, current_grid

        t, u = self.torch, self.u
        m = u.make(u.R4).eval().requires_grad_(False)
        support = t.linspace(-.6, .8, 2*12*3, dtype=t.float64).reshape(2, 12, 3)
        with t.no_grad():
            original, _ = m.adapt(support, None)
            single, _ = adaptation(m, support, (12,))
            separate, _ = adaptation(m, support, (4, 8))
            alternate, _ = current_grid(m, support, (4, 8), separate)
        self.assertTrue(t.equal(original.log_weights, single.log_weights))
        self.assertTrue(t.equal(original.parent.k2_w, single.parent.k2_w))
        self.assertEqual(separate.kinds, ("null", "transition", "base"))
        self.assertTrue(t.equal(separate.log_weights, alternate.log_weights))
        self.assertTrue(t.equal(separate.k2_operator, alternate.k2_operator))
        self.assertNotIn("adapt", vars(m.k1))
        self.assertNotIn("fit", vars(m.k2))
        with self.assertRaises(ValueError):
            adaptation(m, support, (4, 7))


class Assignment(unittest.TestCase):
    def test_campaign_selects_by_identity_regardless_of_order_or_effect(self):
        from followup import STRATA

        rows = [dict(env_tag=f"{family}-{role}-{i}", family=family, archive_role=role, status="VALID",
                     store_sha256="store", ledger_head="ledger", checkpoint_sha256="checkpoint", result=i)
                for family, role in STRATA for i in range(12)]
        rows.extend(dict(row, env_tag="extra-" + row["env_tag"]) for row in rows[:4])
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "inv.csv"
            def run(rs):
                with f.open("w", newline="", encoding="utf-8") as h:
                    writer = csv.DictWriter(h, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rs)
                return preassign(f)["choices"]
            expected = run(rows)
            self.assertEqual(len(expected), 8)
            self.assertEqual(expected, run([dict(r, result=-r["result"]) for r in rows[::-1]]))

    def test_merge_binds_public_input_and_uses_paired_weights(self):
        from direct_run import digest, jwrite, npwrite
        from followup import ARMS, MODEL, full_code_identity, merge

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            env = "SRPD-W1-fixture"
            choice = {"env": env}
            jwrite(out / "ASSIGNMENT.json", dict(choices=[choice], cohort="fixture"))
            public = out / f"{env}.public.npz"
            npwrite(public, dict(W=np.array([[.5, .5]])), {})
            truth = np.zeros((3, 1, 1))
            level = np.zeros((3, 5, 1, 1, 3))
            nodal = level[..., None] + np.array([-1., 1.])
            npwrite(out / f"{env}.evaluator.npz", dict(truth=truth, archived_P=level,
                    archived_P_mix_nodes=nodal[..., 0, :], archived_wbar=np.ones(level.shape[:-1])),
                    dict(choice=choice, public_sha256=digest(public)))
            path = out / f"{env}_m{MODEL}.forecast.npz"
            arms = dict(zip(ARMS, (nodal, nodal + .25, nodal + .5, nodal + .125)))
            npwrite(path, arms, dict(identity=dict(public_sha256=digest(public), env=env, code=full_code_identity())))
            args = SimpleNamespace(inputs=out, out=out)
            merge(args)
            scored = json.loads((out / "Q1_FOLLOWUP.json").read_text())["environments"][env]
            self.assertEqual(scored["status"], "PAIRED_ALL_ARMS")
            self.assertAlmostEqual(scored["contrast"]["G3"]["D_reset"], .125**2)
            self.assertEqual(scored["archive_vs_paired_mix_node_maxabs"], 0.)
            npwrite(public, dict(W=np.array([[.4, .6]])), {})
            with self.assertRaisesRegex(ValueError, "archive inputs"):
                merge(args)


if __name__ == "__main__":
    unittest.main()
