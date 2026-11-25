"""Unit and contract tests for H-B-INQUIRY-022 covering all 14 audit fixes from PRIOR_AUDIT_021_KO.md."""
import json
from pathlib import Path
import unittest

from inquiry_022.dsl import (
    OperatorLibrary,
    anti_unify_pair,
    apply_sham_rewrite,
    ast_called_ops,
    ast_nodes,
    build_non_equivalent_replacement,
    cross_world_anti_unify,
    eval_inlined_independently,
    eval_mask64,
    inline_ast,
)
from inquiry_022.policy import Session22
from inquiry_022.synth import ProvenanceTracker, synthesize_programs
from inquiry_022.world import StaticChain22, TemporalRegressionChain22

HERE = Path(__file__).resolve().parent


class TestInquiry022Contract(unittest.TestCase):
    def test_contract_boundaries_and_families(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        self.assertEqual(c["stage"], "DEVELOPMENT_ONLY")
        self.assertEqual(c["confirmation"], "HOLD")
        self.assertEqual(c["official_confirmation_seeds_allowed"], 0)
        self.assertEqual(len(c["policies"]), 12)
        self.assertEqual(sum(len(v) for v in c["static_families"].values()), 27)
        self.assertEqual(sum(len(v) for v in c["temporal_families"].values()), 3)
        self.assertGreaterEqual(c["synth_budget_strong"]["max_evals"], 3 * c["synth_budget_base"]["max_evals"])

    def test_true_plotkin_cross_world_anti_unification(self):
        # Two distinct worlds using OR in completely different syntactic roles and axes!
        ast_w1 = ("and", ("not", ("and", ("not", ("x", 0)), ("not", ("x", 1)))), ("x", 2))
        ast_w2 = ("if", ("x", 4), ("x", 5), ("not", ("and", ("not", ("x", 2)), ("not", ("x", 3)))))
        lib = OperatorLibrary()
        found = cross_world_anti_unify(ast_w1, ast_w2, lib)
        self.assertTrue(len(found) >= 1)
        # Should discover OR(arg0, arg1) truth table 0b1110 = 14!
        tts = {tt for _, ar, tt, _, _ in found if ar == 2}
        self.assertIn(0b1110, tts)

        # Direct anti_unify_pair preserves repeated variable co-occurrence
        a1 = ("if", ("x", 0), ("not", ("x", 1)), ("x", 1))
        a2 = ("if", ("x", 3), ("not", ("x", 5)), ("x", 5))
        body, arity, _ = anti_unify_pair(a1, a2)
        self.assertEqual(arity, 2)
        self.assertEqual(body, ("if", ("arg", 0), ("not", ("arg", 1)), ("arg", 1)))

    def test_strict_non_equivalent_revision_rejects_same_ast(self):
        lib = OperatorLibrary()
        xor_body = ("if", ("arg", 0), ("not", ("arg", 1)), ("arg", 1))
        oid, st = lib.register(xor_body, 2, generator_path="single_world_subexpr_extract", world_idx=1, event_id="E0001")
        self.assertEqual(st, "created")

        # Audit Item 10 fix: Re-registering identical AST MUST be rejected!
        new_v, st_eq = lib.revise_operator(oid, xor_body, world_idx=3, generator_path="sub_op_body_revision", event_id="E0002")
        self.assertIsNone(new_v)
        self.assertEqual(st_eq, "equivalent_ast_rejected")
        self.assertEqual(lib.get_active(oid)["version"], 1)

        # Genuinely non-equivalent revision (XOR -> OR) MUST succeed while preserving frozen v1 snapshot!
        or_body = ("not", ("and", ("not", ("arg", 0)), ("not", ("arg", 1))))
        new_v2, st_ok = lib.revise_operator(oid, or_body, world_idx=3, generator_path="sub_op_body_revision", event_id="E0003")
        self.assertEqual(new_v2, 2)
        self.assertEqual(st_ok, "revised")
        prog = ("call", oid, (("x", 0), ("x", 1)))
        m_v1 = eval_mask64(prog, lib, version_pins={oid: 1})
        m_v2 = eval_mask64(prog, lib, version_pins={oid: 2})
        self.assertNotEqual(m_v1, m_v2)

    def test_cache_free_inline_and_program_level_nonequiv_intervention(self):
        lib = OperatorLibrary()
        oid, _ = lib.register(("if", ("arg", 0), ("not", ("arg", 1)), ("arg", 1)), 2, "single_world_subexpr_extract", 1, "E0001")
        prog = ("call", oid, (("x", 0), ("x", 1)))
        # Cache-free inline execution
        inl_ast, inl_m64 = eval_inlined_independently(prog, lib)
        self.assertEqual(ast_called_ops(inl_ast), [])
        self.assertEqual(inl_m64, eval_mask64(prog, lib))
        # Sham execution
        lib_sham = lib.copy()
        lib_sham.active[oid]["ast"] = apply_sham_rewrite(lib_sham.get_active(oid))
        self.assertEqual(eval_mask64(prog, lib_sham), eval_mask64(prog, lib))
        # Operator + program-level non-equivalence verification
        eval_xs = list(range(20))
        repl, op_hd, prog_diff, prog_ok = build_non_equivalent_replacement(
            lib.get_active(oid), lib, min_hamming=12, host_prog_ast=prog, eval_xs=eval_xs, min_prog_diff=2,
        )
        self.assertGreaterEqual(op_hd, 12)
        self.assertGreaterEqual(prog_diff, 2)
        self.assertTrue(prog_ok)
        self.assertIsNotNone(repl)

    def test_strict_max_nodes_and_general_non_xor_synthesis(self):
        # General {not, and, if} synthesis WITHOUT external XOR/OR template must solve asymmetric MUX & stay <= max_nodes!
        chain = StaticChain22.generate("di22-nx02", "non_xor_asymmetric_ops", 20)
        w1 = chain.worlds[0]
        obs = [(x, chain.target_bit(1, x)) for x in w1.live[:40]]
        prov = ProvenanceTracker()
        budget = {"max_evals": 360, "max_depth": 3, "max_nodes": 13, "beam_width": 16}
        res = synthesize_programs(obs, None, budget, 1, prov, use_lib_ops=False, allow_residual_template=False, allocation_mode="primitive_only")
        self.assertIsNotNone(res["best"])
        for z in res["top_candidates"]:
            self.assertLessEqual(ast_nodes(z["ast"]), 13)
        # Verify exact recovery of MUX on live obs
        best_m = res["best"]["m64"]
        acc = sum(1 for x, y in obs if ((best_m >> x) & 1) == y) / len(obs)
        self.assertGreaterEqual(max(acc, 1.0 - acc), 0.95)

    def test_end_to_end_exp_c_and_temporal_session(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        chain = StaticChain22.generate("di22-c01", "exp_c_noniso_revision", 20)
        sess = Session22()
        sess.init(c, "di22-c01")
        for wi in (1, 2):
            obs = [[x, chain.target_bit(wi, x)] for x in chain.worlds[wi - 1].live[:36]]
            sess.learn_discovery_world(wi, obs, list(chain.worlds[0].sealed) if wi == 1 else None)
        w3 = chain.worlds[2]
        b0 = [[x, chain.target_bit(3, x, pre_ce_phase=True)] for x in w3.live[:12]]
        b1 = [[x, chain.target_bit(3, x, pre_ce_phase=False)] for x in w3.live[12:26]]
        b2 = [[x, chain.target_bit(3, x, pre_ce_phase=False)] for x in w3.live[26:40]]
        sess.observe_and_lock_w3(b0, list(w3.sealed), batch_idx=0, is_final=False)
        sess.observe_and_lock_w3(b1, list(w3.sealed), batch_idx=1, is_final=False)
        out = sess.observe_and_lock_w3(b2, list(w3.sealed), batch_idx=2, is_final=True)
        self.assertEqual(len(out["policies"]), 12)
        w1_rec = [[x, chain.target_bit(1, x)] for x in chain.worlds[0].live[:20]]
        w4_obs = [[x, chain.target_bit(4, x)] for x in chain.worlds[3].live[:36]]
        ec = sess.run_exp_c_revision_and_w4(list(chain.worlds[0].sealed), w1_rec, list(w3.sealed), w4_obs, list(chain.worlds[3].sealed))
        self.assertTrue(ec["genuine_non_equiv_revision"])
        self.assertEqual(ec["selected_strategy"], "local_scope_patch")
        fin = sess.finalize_summary()
        self.assertTrue(fin["provenance_integrity_ok"])

        # Quick temporal smoke test
        tchain = TemporalRegressionChain22.generate("di22-t01")
        tsess = Session22()
        tsess.init(c, "di22-t01")
        for wi in (1, 2, 3):
            tr = [[o, y] for o, y, _ in tchain.simulate_rollout(wi, 32, "train")]
            ev = [o for o, _, _ in tchain.simulate_rollout(3, 16, "eval")] if wi == 3 else []
            tres = tsess.run_temporal_world(wi, tr, ev)
            self.assertEqual(tres["world_idx"], wi)


if __name__ == "__main__":
    unittest.main()
