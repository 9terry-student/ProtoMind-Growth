"""Unit and disposable fixture contract tests for H-B-INQUIRY-020:
1. Exact marginalization vs brute-force reference + order invariance
2. Strictly prequential (zero-lookahead) scope revision
3. Beta-Bernoulli cell-epistemic IG separating unobserved vs irreducible 0.5 noise
4. Disposable fixture collect + independent audit across Exp A, B, C
"""
import json
import math
from pathlib import Path
import tempfile
import unittest

from inquiry_010.core import logprob
from inquiry_010.run import source_bytes
from .evaluate import audit_chain
from .inference import (
    build_normalized_bindings,
    cell_epistemic_ig,
    coherent_binding_prob,
    discover_coherent_invariants,
    evaluate_coherent_bindings,
    logsumexp_list,
    strict_prequential_scoped_revision,
)
from .run import HERE, ROOT, collect_chain


class Inquiry020ContractTests(unittest.TestCase):
    def test_exact_marginalization_and_order_invariance(self):
        # Small 2-ary exact fixture: verify normalized prior sum == 1, exact marginal evidence, and order invariance
        c1 = [[10, 9], [10, 1], [10, 1], [10, 9]]
        c2 = [[10, 1], [10, 9], [10, 9], [10, 1]]  # output-flipped exact match
        rels = [
            {"rid": "R_W1", "world_idx": 1, "arity": 2, "counts": c1},
            {"rid": "R_W2", "world_idx": 2, "arity": 2, "counts": c2},
        ]
        invs, _ = discover_coherent_invariants(rels, min_marg_bf=1.0, min_effect=0.4)
        self.assertEqual(len(invs), 1)
        self.assertEqual(invs[0]["origin_type"], "MULTI_WORLD_INVARIANT")

        cvecs = {"W3_C0": [(x >> 0) & 1 for x in range(64)], "W3_C1": [(x >> 1) & 1 for x in range(64)]}
        bds_fwd, d_fwd = build_normalized_bindings(invs, [(1.0, cvecs, False)], shrinkage_grid=(0.5, 1.0), reverse_order=False)
        bds_rev, d_rev = build_normalized_bindings(invs, [(1.0, cvecs, False)], shrinkage_grid=(0.5, 1.0), reverse_order=True)
        self.assertAlmostEqual(sum(b["prior_prob"] for b in bds_fwd), 1.0, places=10)
        self.assertEqual(d_fwd["dropped_prior_mass"], 0.0)
        self.assertEqual(len(bds_fwd), len(bds_rev))

        obs = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1)) for x in range(16)]
        ev_fwd = evaluate_coherent_bindings(bds_fwd, obs, top_k_pred=None)
        ev_rev = evaluate_coherent_bindings(bds_rev, obs, top_k_pred=None)
        self.assertAlmostEqual(ev_fwd["marg_log_ev"], ev_rev["marg_log_ev"], places=10)
        for p1, p2 in zip(ev_fwd["grid"], ev_rev["grid"]):
            self.assertAlmostEqual(p1, p2, places=10)

        # Brute-force reference marginal log-evidence check
        ref_terms = []
        for b in bds_fwd:
            st = {}
            ll = math.log(b["prior_prob"])
            for x, y in obs:
                ll += logprob(coherent_binding_prob(b, x, st), y)
                c = b["idx64"][x]
                n, o = st.get(c, (0, 0))
                st[c] = (n + 1, o + y)
            ref_terms.append(ll)
        self.assertAlmostEqual(ev_fwd["marg_log_ev"], logsumexp_list(ref_terms), places=10)

    def test_strict_prequential_zero_lookahead(self):
        # Verify step-t binding choice in evaluate_coherent_bindings depends ONLY on obs[:t]
        c1 = [[10, 9], [10, 1], [10, 1], [10, 9]]
        invs = [{
            "iid": "I001", "origin_type": "MULTI_WORLD_INVARIANT", "arity": 2,
            "alignments": [{"weight": 1.0, "pooled_counts": c1}],
        }]
        cvecs = {"W3_C0": [(x >> 0) & 1 for x in range(64)], "W3_C1": [(x >> 1) & 1 for x in range(64)]}
        bds, _ = build_normalized_bindings(invs, [(1.0, cvecs, False)], shrinkage_grid=(1.0,))
        obs_a = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1)) for x in range(24)]
        obs_b = obs_a[:12] + [(x, 1 - y) for x, y in obs_a[12:]]
        ev_a = evaluate_coherent_bindings(bds, obs_a)
        ev_b = evaluate_coherent_bindings(bds, obs_b)
        # First 13 step-t choices (t=0..12, depending on obs[:t] <= 12) MUST be bit-identical!
        self.assertEqual(ev_a["preq_best_idx_at_t"][:13], ev_b["preq_best_idx_at_t"][:13])

    def test_cell_epistemic_ig_separates_unobserved_from_irreducible_noise(self):
        ig_unobs = cell_epistemic_ig(0, 0)
        ig_small = cell_epistemic_ig(2, 1)
        ig_noisy = cell_epistemic_ig(40, 20)
        self.assertGreater(ig_unobs, 0.15)
        self.assertGreater(ig_unobs, ig_small)
        self.assertGreater(ig_small, ig_noisy)
        self.assertLess(ig_noisy, 0.02)

    def test_disposable_fixture_exp_abc_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix20-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("inference.py", HERE / "inference.py"),
                ("invariant019.py", ROOT / "inquiry_019/invariant.py"),
                ("compress.py", ROOT / "inquiry_018/compress.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix20-s01", "scarce_shared"), ("fix20-x01", "cross_arity_shared"), ("fix20-n01", "iid_null")):
                row = collect_chain(output, stage, ident, fam, c)
                res = audit_chain(output, ident, fam, c, row)
                self.assertEqual(set(res["exp_a"]), set(c["exp_a_policies"]))
                with self.assertRaisesRegex(ValueError, "chain archive seal"):
                    audit_chain(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
