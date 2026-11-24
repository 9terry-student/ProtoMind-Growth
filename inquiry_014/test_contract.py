"""Disposable fixtures verify 014 world generation, scope rescue, extrapolation, and evaluator seal."""
import json
from pathlib import Path
import tempfile
import unittest

from inquiry_010.run import source_bytes
from .evaluate import audit_world
from .policy import fit_comp_factor_grid, fit_scope_rescue_grid
from .run import HERE, ROOT, collect_world
from .world import World14


class Inquiry014ContractTests(unittest.TestCase):
    def test_extrapolation_world_has_zero_live_occurrences_of_heldout_triple(self):
        w = World14.generate("fix14-c", "compositional_extrapolation", 20)
        self.assertGreaterEqual(len(w.extrap_contexts), 4)
        self.assertTrue(set(w.extrap_contexts) <= set(w.sealed))
        for x in w.live:
            f1, g1 = w.factors(x, 1)
            b2 = (x >> w.axes[4]) & 1
            self.assertNotEqual((f1, g1, b2), w.extrap_triple)

    def test_scope_rescue_recovers_hidden_split_bit(self):
        # Bit 5 partitions between hyp A (on bit5=0) and hyp B (on bit5=1)
        hA = [0.92 if (x & 1) else 0.08 for x in range(64)]
        hB = [0.08 if (x & 1) else 0.92 for x in range(64)]
        obs = []
        for x in range(64):
            y = (1 if (x & 1) else 0) if ((x >> 5) & 1) == 0 else (0 if (x & 1) else 1)
            if x % 2 == 0 or x % 3 == 0:
                obs.append((x, y))
        grid, info = fit_scope_rescue_grid(obs, {"ARCHIVE": hA, "REMAP": hB, "NULL": [0.5] * 64})
        self.assertEqual(info["split_bit"], 5)
        self.assertEqual(info["branch_0"], "ARCHIVE")
        self.assertEqual(info["branch_1"], "REMAP")
        self.assertGreater(grid[1], 0.85)
        self.assertLess(grid[33], 0.15)

    def test_comp_factor_extrapolates_to_unseen_concept_triple(self):
        # Concept 0 = bit0^bit1, Concept 1 = bit2^bit3, extra = bit4
        c0 = [((x >> 0) & 1) ^ ((x >> 1) & 1) for x in range(64)]
        c1 = [((x >> 2) & 1) ^ ((x >> 3) & 1) for x in range(64)]
        reg = {
            0: {"version": 1, "format": "table", "value": c0},
            1: {"version": 1, "format": "table", "value": c1},
        }
        # Hold out ALL contexts where (c0, c1, bit4) == (1, 1, 1)
        obs = []
        held = []
        for x in range(64):
            b4 = (x >> 4) & 1
            if (c0[x], c1[x], b4) == (1, 1, 1):
                held.append(x)
                continue
            y = 1 if (c0[x] + c1[x] + b4) >= 2 else 0
            obs.append((x, y))
        grid, info = fit_comp_factor_grid(obs, reg, l2=1.0)
        self.assertEqual(info["extra_bit"], 4)
        for x in held:
            self.assertGreater(grid[x], 0.85)

    def test_disposable_fixture_collect_and_audit_all_four_families(self):
        c = json.loads((HERE / "contract.json").read_bytes())
        with tempfile.TemporaryDirectory(prefix="fix14-") as work:
            output = Path(work)
            stage = output / "wire"
            stage.mkdir()
            for name, path in (("core.py", HERE / "policy.py"), ("prior.py", ROOT / "inquiry_010/core.py")):
                (stage / name).write_bytes(source_bytes(path))
            for ident, fam in (
                ("fix14-s", "scope_exception"),
                ("fix14-c", "compositional_extrapolation"),
                ("fix14-t", "shift_transfer"),
                ("fix14-n", "true_iid_null"),
            ):
                row = collect_world(output, stage, ident, fam, c)
                self.assertEqual(row["replay_probes"], 64)
                res = audit_world(output, ident, fam, c, row)
                self.assertEqual(set(res["targets"]), {"2", "3"})
                with self.assertRaisesRegex(ValueError, "world archive seal"):
                    audit_world(output, ident, fam, c, {**row, "sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
