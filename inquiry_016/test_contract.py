"""Disposable fixtures verify 016 2-bit conjunctive exception rescue, new-base scope, and audit seal."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit_world
from .policy import PREDS_1BIT, PREDS_2BIT, fit_residual_scope
from .run import HERE, ROOT, collect_world


class Inquiry016ContractTests(unittest.TestCase):
    def test_2bit_conjunctive_exception_recovers_quadrant_and_negation(self):
        # Base hypothesis holds on 75%, flips on (bit4==1 AND bit5==1)
        base = [0.92 if ((x & 1) ^ ((x >> 1) & 1)) else 0.08 for x in range(64)]
        obs = []
        for x in range(64):
            y_base = (x & 1) ^ ((x >> 1) & 1)
            in_exc = ((x >> 4) & 1) == 1 and ((x >> 5) & 1) == 1
            y = 1 - y_base if in_exc else y_base
            obs.append((x, y))
        grid, info = fit_residual_scope(obs, PREDS_2BIT, {"REMAP": base}, [], False)
        self.assertEqual(info["predicate"], "b4==1&b5==1")
        self.assertEqual(info["valid_base"], "REMAP")
        self.assertEqual(info["exception_rescue"], "NEG_REMAP")
        # Quadrant (b4=1, b5=1, x=48+1=49 -> y_base=1 -> flipped to 0)
        self.assertLess(grid[49], 0.15)
        # Non-exception (b4=0, b5=1, x=32+1=33 -> y_base=1 -> preserved at 1)
        self.assertGreater(grid[33], 0.85)

    def test_1bit_new_base_with_subconcept_exception(self):
        c0 = [((x >> 0) & 1) ^ ((x >> 1) & 1) for x in range(64)]
        c1 = [((x >> 2) & 1) ^ ((x >> 3) & 1) for x in range(64)]
        obs = []
        for x in range(64):
            if ((x >> 5) & 1) == 0:
                y = c0[x] ^ c1[x]
            else:
                y = 1 - c1[x]
            obs.append((x, y))
        grid, info = fit_residual_scope(obs, PREDS_1BIT, {}, [c0, c1], True)
        self.assertEqual(info["predicate"], "b5==1")
        self.assertEqual(info["valid_base"], "NEW_COMP_BASE")
        self.assertEqual(info["exception_rescue"], "SUB_C1")

    def test_disposable_fixture_collect_and_audit(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix16-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (
                ("core.py", HERE / "policy.py"),
                ("prior015.py", ROOT / "inquiry_015/policy.py"),
                ("prior014.py", ROOT / "inquiry_014/policy.py"),
                ("prior.py", ROOT / "inquiry_010/core.py"),
            ):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (("fix16-j", "conjunctive_exception"), ("fix16-n", "true_iid_null")):
                row = collect_world(output, stage, ident, fam, c)
                self.assertEqual(row["replay_probes"], 80)
                res = audit_world(output, ident, fam, c, row)
                self.assertEqual(set(res["targets"]), {"2", "3"})
                with self.assertRaisesRegex(ValueError, "world archive seal"):
                    audit_world(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
