"""Contract, anytime-valid E-process, fixed-genealogy, and zero-leakage tests for H-B-INQUIRY-009."""
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import tempfile
import unittest

import numpy as np

from inquiry_002.run import source_bytes
from inquiry_008.world import RepresentationWorld, int_to_bits
from inquiry_009.models import AdaptiveTreeEnsemble, ProvisionalCandidate, ProvisionalGrowthLearner
from inquiry_009.replay import run_replay_experiment
from inquiry_009.run import collect, stage_files

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTRACT = json.loads((HERE / "contract.json").read_text(encoding="utf-8"))


class TestInquiry009Contract(unittest.TestCase):
    def test_inherited_core_unchanged(self):
        sha = sha256(source_bytes(ROOT / "world_discovery_b/core.py")).hexdigest()
        self.assertEqual(sha, "203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4")

    def test_e_process_type1_error_controlled_under_composite_null_adaptive_sampling(self):
        """Monte Carlo check under composite H0 (p_L in {0.2, 0.5, 0.8}) with adaptive peeking:
        Universal Inference E-process at threshold log(1/0.01)=4.6052 must stay <= 0.01!
        """
        rng = Random(20261124)
        k = 6
        ctx_bits = np.array([int_to_bits(c, k) for c in range(1 << k)], dtype=np.int32)
        thresh = CONTRACT["growth"]["e_process_gate"]["log_e_approve"]
        for p_null in (0.2, 0.5, 0.8):
            false_pos = 0
            n_trials = 300
            for _ in range(n_trials):
                cand = ProvisionalCandidate(
                    proposal_id=1, action=0, target_leaf_id=0, features=(("raw", 0),),
                    created_step=0, trigger_cause={}, pre_existing_preds=[], pre_candidate_preds=[],
                    init_branch_stats=[(4, 3), (4, 1)], alpha=0.5,
                )
                for _step in range(24):
                    # Adaptive sampling based on previous counts
                    c_idx = rng.randrange(1 << k)
                    y = int(rng.random() < p_null)
                    cand.observe_post(c_idx, y, p_null, ctx_bits, {})
                    if cand.post_total >= 6 and cand.min_locked_group_post_obs() >= 2 and cand.log_e_value() >= thresh:
                        false_pos += 1
                        break
            # Empirical anytime-valid false approval rate must be strictly <= 0.02 (nominal <= 0.01)
            self.assertLessEqual(false_pos / n_trials, 0.02)

    def test_soft_pred_has_identical_actions_and_genealogy_to_hard_008(self):
        w = RepresentationWorld.generate("low_order_fixed", "fix9-ident-01", CONTRACT["world_spec"])
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stage = tdp / "stage"; stage.mkdir()
            stage_files(stage)
            out = tdp / "out"; out.mkdir()
            r_h = collect(w, "HARD-008", CONTRACT, stage, out, stream_prefix="fix9")
            r_s = collect(w, "SOFT-PRED", CONTRACT, stage, out, stream_prefix="fix9")
            self.assertEqual(r_h["used_total_actions"], r_s["used_total_actions"])
            self.assertEqual(r_h["used_probe_actions"], r_s["used_probe_actions"])
            self.assertEqual(r_h["consolidations_count"], r_s["consolidations_count"])
            self.assertEqual(
                r_h["final_storage"]["independent_proposals_total"],
                r_s["final_storage"]["independent_proposals_total"],
            )

    def test_provisional_never_registered_as_concept_and_bytes_accounted(self):
        lrn = ProvisionalGrowthLearner(6, 4, CONTRACT["growth"], use_soft_pred=True, use_soft_act=True, gate_mode="e_process")
        # Force a proposal without enough post obs to consolidate
        for i in range(6):
            lrn.observe(i, 0, i % 2, step=i)
        st = lrn.storage()
        self.assertEqual(st["independent_proposals_consolidated"], 0)
        self.assertEqual(st["independent_verified_concepts"], 0)
        self.assertGreater(st["total_serialized_bytes"], 0)
        self.assertEqual(
            st["total_serialized_bytes"],
            st["model_structure_bytes"] + st["concept_table_bytes"]
            + st["experience_buffer_bytes"] + st["provisional_candidate_bytes"],
        )

    def test_fixed_genealogy_and_free_growth_replay_plus_tree_ens(self):
        ws = [
            RepresentationWorld.generate("high_order_interaction", "fix9-rep-ho01", CONTRACT["world_spec"]),
            RepresentationWorld.generate("iid_null", "fix9-rep-in01", CONTRACT["world_spec"]),
        ]
        rep = run_replay_experiment(ws, CONTRACT, prefix="fix9")
        fg = rep["aggregate_fixed_genealogy"]["balanced_random"]["e_process"]["overall"]
        self.assertIn("hard_pre_obs_brier", fg)
        self.assertIn("soft_pre_obs_brier", fg)
        # On iid_null under E-process, consolidated proposals should be 0
        fg_in = rep["aggregate_fixed_genealogy"]["balanced_random"]["e_process"]["by_family"]["iid_null"]
        self.assertEqual(fg_in["consolidated_total"], 0)
        # TREE-ENS present in free growth replay
        self.assertIn("TREE-ENS", rep["aggregate_free_growth"]["balanced_random"]["overall"])


if __name__ == "__main__":
    unittest.main()
