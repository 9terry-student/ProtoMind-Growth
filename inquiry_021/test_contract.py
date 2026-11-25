"""Unit and disposable fixture contract tests for H-B-INQUIRY-021:
1. Inline functional equivalence + Level >= 2 multi-layer executable operator dependency DAG
2. All 4 causal interventions (non-equiv replacement, restore, sham, inline)
3. Counterexample-driven invention of XOR from pure {x_i, not, and} -> 4-bit parity reuse within 320 evals
4. Disposable end-to-end static + stateful delayed temporal collect & audit
"""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .dsl import (
    OperatorLibrary,
    apply_sham_rewrite,
    ast_called_ops,
    build_non_equivalent_replacement,
    eval_mask64,
    inline_ast,
)
from .evaluate import audit_static_chain, audit_temporal_chain
from .run import HERE, ROOT, collect_static_chain, collect_temporal_chain
from .synth import extract_and_register_operators, predict_from_synth, synthesize_programs


class Inquiry021ContractTests(unittest.TestCase):
    def test_inline_equivalence_multilayer_level2_and_causal_interventions(self):
        lib = OperatorLibrary()
        # Level-1 operator in pure {arg, not, and}: XOR(a0, a1)
        xor_body = ("and", ("not", ("and", ("arg", 0), ("arg", 1))), ("not", ("and", ("not", ("arg", 0)), ("not", ("arg", 1)))))
        op1, st1 = lib.register(xor_body, 2, cause="counterexample_repair", world_idx=1)
        self.assertEqual(st1, "created")
        self.assertEqual(lib.get_active(op1)["level"], 1)

        # Level-2 operator DIRECTLY calling OP_1: XOR(XOR(a0, a1), a2)
        op2_body = ("call", op1, (("call", op1, (("arg", 0), ("arg", 1))), ("arg", 2)))
        op2, st2 = lib.register(op2_body, 3, cause="multilayer_composition", world_idx=2)
        self.assertEqual(st2, "created")
        self.assertEqual(lib.get_active(op2)["level"], 2)
        self.assertEqual(lib.get_active(op2)["parent_ops"], [op1])

        # Program calling Level-2 operator: exact bit-for-bit inline equivalence
        prog = ("call", op2, (("x", 0), ("x", 1), ("x", 2)))
        inlined = inline_ast(prog, lib)
        self.assertEqual(ast_called_ops(inlined), [])
        self.assertEqual(eval_mask64(prog, lib), eval_mask64(inlined, {}))

        # Causal interventions on OP_1: non-equiv substitution changes output by >= 12 bits, restore & sham == 0 diff
        orig_m = eval_mask64(prog, lib)
        repl_ast, hd = build_non_equivalent_replacement(lib.get_active(op1), lib, min_hamming=12)
        self.assertGreaterEqual(hd, 12)
        lib_sub = lib.copy()
        lib_sub.active[op1]["ast"] = repl_ast
        self.assertGreaterEqual((eval_mask64(prog, lib_sub) ^ orig_m).bit_count(), 12)
        lib_sub.active[op1]["ast"] = lib.get_active(op1)["ast"]
        self.assertEqual(eval_mask64(prog, lib_sub), orig_m)
        lib_sham = lib.copy()
        lib_sham.active[op1]["ast"] = apply_sham_rewrite(lib_sham.get_active(op1))
        self.assertEqual(eval_mask64(prog, lib_sham), orig_m)

    def test_counterexample_invents_xor_from_minimal_not_and_and_reuses_for_4bit_parity(self):
        lib = OperatorLibrary()
        budget = {"max_evals": 320, "max_depth": 2, "max_nodes": 7, "beam_width": 14}
        # W1: 2-bit XOR on x0, x1 (NO XOR primitive in Core!)
        obs1 = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1)) for x in range(44)]
        s1 = synthesize_programs(obs1, lib, budget, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        _, m1 = predict_from_synth(s1, lib)
        reg1 = extract_and_register_operators(m1["best_ast"], lib, world_idx=1, n_obs=44, min_gain_vs_null=2.0, gain_vs_null=m1["best_gain_vs_null"])
        self.assertGreaterEqual(len(reg1), 1)
        self.assertGreaterEqual(len(lib.order), 1)

        # W2: 3-bit parity -> Level-2 operator calling OP_1!
        obs2 = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1) ^ ((x >> 2) & 1)) for x in range(44)]
        s2 = synthesize_programs(obs2, lib, budget, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        _, m2 = predict_from_synth(s2, lib)
        extract_and_register_operators(m2["best_ast"], lib, world_idx=2, n_obs=44, min_gain_vs_null=2.0, gain_vs_null=m2["best_gain_vs_null"])
        self.assertGreaterEqual(max(e["level"] for e in lib.active.values()), 2)

        # W3: 4-bit parity within SAME 320-eval base budget (29 nodes in {not,and}, tiny with OP_1/OP_2!)
        obs3 = [(x, ((x >> 0) & 1) ^ ((x >> 1) & 1) ^ ((x >> 2) & 1) ^ ((x >> 3) & 1)) for x in range(44)]
        s3_lg = synthesize_programs(obs3, lib, budget, use_lib_ops=True, allow_ce_repair=True, ce_rounds=1)
        s3_fb = synthesize_programs(obs3, None, budget, use_lib_ops=False, allow_ce_repair=False)
        self.assertGreater(s3_lg["best"][0], s3_fb["best"][0] + 5.0)

    def test_disposable_fixture_static_and_temporal_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix21-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("dsl.py", HERE / "dsl.py"),
                ("synth.py", HERE / "synth.py"),
                ("inference020.py", ROOT / "inquiry_020/inference.py"),
                ("invariant019.py", ROOT / "inquiry_019/invariant.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix21-d01", "deep_multilayer_comp"), ("fix21-p01", "partial_and_revision"), ("fix21-n01", "iid_null")):
                row = collect_static_chain(output, stage, ident, fam, c)
                res = audit_static_chain(output, ident, fam, c, row)
                self.assertEqual(set(res["w3"]), set(c["policies"]))
                with self.assertRaisesRegex(ValueError, "chain archive seal"):
                    audit_static_chain(output, ident, fam, c, {**row, "sha256": "bad"})
            trow = collect_temporal_chain(output, stage, "fix21-t01", "stateful_delayed_temporal", c)
            tres = audit_temporal_chain(output, "fix21-t01", "stateful_delayed_temporal", c, trow)
            self.assertIn("LIBRARY-GROWTH", tres["t3_rollout"])


if __name__ == "__main__":
    unittest.main()
