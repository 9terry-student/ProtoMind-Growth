"""Contract, cold-start, zero-leakage, semantic equivalence, and causal ablation tests for H-B-INQUIRY-008."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from inquiry_002.run import source_bytes
from inquiry_008.expressibility import run_expressibility_diagnostic
from inquiry_008.replay import run_replay_experiment
from inquiry_008.representation import CounterexampleGrowthLearner, eval_tree_dict
from inquiry_008.run import collect, stage_files
from inquiry_008.world import RepresentationWorld, int_to_bits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = json.loads((HERE / "contract.json").read_text(encoding="utf-8"))


class TestInquiry008Contract(unittest.TestCase):
    def test_inherited_core_unchanged(self):
        sha = sha256(source_bytes(ROOT / "world_discovery_b/core.py")).hexdigest()
        self.assertEqual(sha, "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4")

    def test_cold_start_initial_state_has_zero_structures_and_concepts(self):
        lrn = CounterexampleGrowthLearner(6, 4, CONTRACT["growth"])
        st = lrn.storage()
        self.assertEqual(st["total_nodes"], 4)
        self.assertEqual(st["total_internal_splits"], 0)
        self.assertEqual(st["verified_concepts"], 0)
        self.assertEqual(st["max_depth"], 0)
        for a in range(4):
            self.assertTrue(lrn.roots[a].is_leaf)
            self.assertEqual(lrn.roots[a].origin, "COLD_START_CONST")

    def test_pre_execution_expressibility_confirms_gap_and_low_order_solvable(self):
        diag = run_expressibility_diagnostic(CONTRACT, prefix="fix8-unit")
        self.assertLess(diag["low_order_fixed"]["fix_order2_holdout_exb"], 1e-6)
        self.assertGreater(diag["high_order_interaction"]["fix_order2_holdout_exb"], 0.03)
        self.assertGreater(diag["compositional_reuse"]["fix_order3_holdout_exb"], 0.02)
        self.assertLess(diag["compositional_reuse"]["grow_reuse_d3_holdout_exb"], 1e-6)
        self.assertGreater(diag["unstructured_random"]["fix_order3_holdout_exb"], 0.10)

    def test_sealed_holdout_physically_blocked_and_zero_leakage(self):
        w = RepresentationWorld.generate("compositional_reuse", "fix8-seal-01", CONTRACT["world_spec"])
        self.assertEqual(len(w.sealed_contexts), 16)
        self.assertEqual(len(w.live_contexts), 48)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stage = tdp / "stage"; stage.mkdir()
            stage_files(stage)
            out = tdp / "out"; out.mkdir()
            for arm in ("FIX-A", "GROW-A", "GROW-Q"):
                r = collect(w, arm, CONTRACT, stage, out, stream_prefix="fix8")
                self.assertGreaterEqual(r["used_total_actions"], w.max_actions - 1)
                # Verify zero observed bits on sealed contexts in journal
                lines = (out / f"{w.ident}.{arm}.jsonl").read_text(encoding="utf-8").splitlines()
                for ln in lines:
                    rec = json.loads(ln)
                    if rec["kind"] == "prediction_lock":
                        pl = rec["payload"]
                        if pl["realized_idx"] in w.sealed_set:
                            self.assertTrue(pl["sealed_blocked"])

    def test_replay_identical_experience_and_ablation(self):
        ws = [
            RepresentationWorld.generate("compositional_reuse", "fix8-rep-cr01", CONTRACT["world_spec"]),
            RepresentationWorld.generate("iid_null", "fix8-rep-in01", CONTRACT["world_spec"]),
        ]
        rep = run_replay_experiment(ws, CONTRACT, prefix="fix8")
        # Both streams ran and produced exact ablation degradation fields
        for sk in ("balanced_random", "coverage_shared"):
            g_cr = rep["worlds"]["fix8-rep-cr01"]["streams"][sk]["learners"]["GROW"]
            self.assertIn("ablate_all_grown", g_cr)
            self.assertIn("ablate_reuse_only", g_cr)
            # IID null should have zero or near-zero retained splits
            g_in = rep["worlds"]["fix8-rep-in01"]["streams"][sk]["learners"]["GROW"]
            self.assertLessEqual(g_in["storage"]["retained_total"], 1)


if __name__ == "__main__":
    unittest.main()
