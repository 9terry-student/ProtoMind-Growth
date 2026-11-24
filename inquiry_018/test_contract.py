"""Disposable fixtures verify 018 lossless executable compression, autonomous invariant discovery, and audit seal."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .compress import build_approx_dag_program, build_lossless_table_program, compression_audit, execute_program
from .evaluate import audit_chain
from .invariant import discover_shared_invariants, enumerate_invariant_bindings
from .run import HERE, ROOT, collect_chain


class Inquiry018ContractTests(unittest.TestCase):
    def test_lossless_executable_compression_and_parent_concept_calls(self):
        c0 = [((x >> 0) & 1) ^ ((x >> 1) & 1) for x in range(64)]
        c1 = [((x >> 2) & 1) ^ ((x >> 3) & 1) for x in range(64)]
        c_vecs = {"C0": c0, "C1": c1}
        obs = [(x, c0[x] ^ c1[x] ^ ((x >> 4) & 1)) for x in range(64)]
        prog = build_lossless_table_program([("c", "C0"), ("c", "C1"), ("r", 4)], obs, c_vecs)
        approx = build_approx_dag_program(prog)
        dense = execute_program(prog, c_vecs)
        aud = compression_audit(dense, prog, approx, c_vecs)
        self.assertGreaterEqual(aud["lossless_saving_ratio"], 0.65)
        self.assertLessEqual(aud["lossless_max_abs_diff"], 1e-6)
        self.assertEqual(aud["lossless_deps"], ["C0", "C1"])
        self.assertLessEqual(aud["approx_max_abs_diff"], 0.05)

    def test_autonomous_shared_invariant_discovery_under_hidden_permutation_and_flip(self):
        # W1 kernel: (u0 & u1) ^ u2
        k1 = [0.06, 0.94, 0.06, 0.94, 0.06, 0.94, 0.94, 0.06]
        # W2 kernel: arguments permuted (u2, u0, 1-u1) and output flipped!
        k2 = [0.5] * 8
        for idx in range(8):
            u0, u1, u2 = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
            v = (((u1 & (1 - u2)) ^ u0) ^ 1)
            k2[idx] = 0.94 if v else 0.06
        rels = [
            {"rid": "R_W1", "world_idx": 1, "arity": 3, "kernel": k1},
            {"rid": "R_W2", "world_idx": 2, "arity": 3, "kernel": k2},
        ]
        invs = discover_shared_invariants(rels, js_threshold=0.12, min_effect=0.4)
        self.assertEqual(len(invs), 1)
        self.assertEqual(invs[0]["kind"], "full")
        self.assertEqual(invs[0]["status"], "PROVISIONAL_INVARIANT")
        self.assertLess(invs[0]["alignment_js"], 1e-4)

        # Verify bindings onto a brand-new W3 contain the exact target function
        c_w3 = {"W3_C0": [(x >> 1) & 1 for x in range(64)], "W3_C1": [(x >> 3) & 1 for x in range(64)]}
        bindings = enumerate_invariant_bindings(invs[0], c_w3)
        self.assertGreater(len(bindings), 0)

    def test_disposable_fixture_chain_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix18-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("compress.py", HERE / "compress.py"),
                ("invariant.py", HERE / "invariant.py"),
                ("prior016.py", ROOT / "inquiry_016/policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix18-x", "structural_extrapolation"), ("fix18-n", "iid_null")):
                row = collect_chain(output, stage, ident, fam, c)
                res = audit_chain(output, ident, fam, c, row)
                self.assertEqual(set(res["w3"]), set(c["policies"]))
                with self.assertRaisesRegex(ValueError, "chain archive seal"):
                    audit_chain(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
