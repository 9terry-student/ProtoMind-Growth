"""Disposable contract tests for H-B-INQUIRY-019: count-preserving invariants, outside-orbit proof, non-circular source gate, and fixture collect+audit."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit_chain
from .invariant import (
    binarize_counts,
    build_outside_orbit_shuffled_invariant,
    discover_count_preserving_invariants,
    min_orbit_hamming,
    pair_pool_log_bf,
    transform_counts,
)
from .policy import SourceConceptTracker, _select_best_scope_revision
from .run import HERE, ROOT, collect_chain


class Inquiry019ContractTests(unittest.TestCase):
    def test_count_preserving_unobserved_vs_genuine_half_and_outside_orbit_proof(self):
        # Unobserved cell (n=0) contributes 0 to Bayes factor, unlike genuine 0.5 (n=10, o=5)
        c1 = [[10, 9], [10, 1], [10, 1], [10, 9], [10, 1], [10, 9], [10, 9], [0, 0]]
        c2 = [[10, 9], [10, 1], [10, 1], [10, 9], [10, 1], [10, 9], [10, 9], [10, 5]]
        bf_unobs, nj_unobs = pair_pool_log_bf(c1, c2)
        self.assertEqual(nj_unobs, 7)

        c1_half = list(c1[:-1]) + [[10, 5]]
        bf_half, nj_half = pair_pool_log_bf(c1_half, c2)
        self.assertEqual(nj_half, 8)
        self.assertGreater(bf_half, bf_unobs)

        # Hidden symmetry transform of 4-ary bent kernel (u0 & u1) ^ (u2 & u3)
        k4_c1 = []
        for idx in range(16):
            u0, u1, u2, u3 = (idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
            v = (u0 & u1) ^ (u2 & u3)
            k4_c1.append([12, 11] if v else [12, 1])
        k4_c2 = transform_counts(k4_c1, 4, (2, 0, 3, 1), [1, 0, 1, 0], 1)
        rels = [
            {"rid": "R_W1", "world_idx": 1, "arity": 4, "counts": k4_c1},
            {"rid": "R_W2", "world_idx": 2, "arity": 4, "counts": k4_c2},
        ]
        invs = discover_count_preserving_invariants(rels, min_pool_bf=1.2, min_effect=0.4, top_m=3)
        self.assertEqual(len(invs), 1)
        self.assertEqual(invs[0]["arity"], 4)
        self.assertGreater(invs[0]["sharing_posterior"], 0.99)

        # Outside-orbit perturbation MUST have min Hamming >= 2 over ALL 768 symmetries!
        pert = build_outside_orbit_shuffled_invariant(invs[0], seed_key="test-k4")
        dist = min_orbit_hamming(binarize_counts(pert["primary_counts"]), binarize_counts(invs[0]["primary_counts"]), 4)
        self.assertGreaterEqual(dist, 2)
        self.assertEqual(dist, pert["min_orbit_hamming"])

    def test_non_circular_source_gate_and_scope_gate_blocks_surface_trap(self):
        gates = {"source_log_margin": 2.995732273553991, "source_effect": 0.3, "min_verify_n": 10}
        # Only 6 verify points -> MUST stay PROVISIONAL even if perfect
        tr = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1)) for x in range(8)]
        va = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1)) for x in range(8, 14)]
        st = SourceConceptTracker(1, tr, va, gates)
        self.assertEqual(st.status, "PROVISIONAL_CONCEPT")
        self.assertIsNone(st.approved_vec)
        # Adding 10 alternating extra probes expands verify_obs to 11 -> independent approval
        for idx, x in enumerate(range(14, 24)):
            st.add_extra_obs(x, ((x >> 0) & 1) ^ ((x >> 1) & 1))
        self.assertEqual(st.status, "APPROVED_CONCEPT")
        self.assertEqual(len(st.verify_obs), 11)

        # Scope gate: unrelated surface trap has near-0 valid-region gain -> blocked under scope_gated=True
        fake_binding = {
            "idx64": tuple(x & 7 for x in range(64)),
            "cell_counts": [[10, 9] if ((i >> 2) & 1) else [10, 1] for i in range(8)],
            "point_probs": [0.9 if ((i >> 2) & 1) else 0.1 for i in range(8)],
            "prior_eta": 0.5,
            "use_counts": True,
        }
        # Unrelated target depends on bit 5 instead of bit 2
        trap_obs = [(x, (x >> 5) & 1) for x in range(32)]
        self.assertIsNone(_select_best_scope_revision(fake_binding, trap_obs, True, True, 12, 2.5))

        # Genuine scoped exception: bit 2 holds when bit 5 == 0, negated when bit 5 == 1
        exc_obs = [(x, ((x >> 2) & 1) ^ ((x >> 5) & 1)) for x in range(48)]
        sc = _select_best_scope_revision(fake_binding, exc_obs, True, True, 12, 2.5)
        self.assertIsNotNone(sc)
        self.assertGreaterEqual(sc["valid_log_gain"], 2.5)

    def test_disposable_fixture_collect_and_audit_scarce_and_null(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix19-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("invariant.py", HERE / "invariant.py"),
                ("compress.py", ROOT / "inquiry_018/compress.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix19-s", "scarce_source_rescue"), ("fix19-x", "scarce_4ary_extrap"), ("fix19-n", "iid_null")):
                row = collect_chain(output, stage, ident, fam, c)
                res = audit_chain(output, ident, fam, c, row)
                self.assertEqual(set(res["w3"]), set(c["policies"]))
                with self.assertRaisesRegex(ValueError, "chain archive seal"):
                    audit_chain(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
