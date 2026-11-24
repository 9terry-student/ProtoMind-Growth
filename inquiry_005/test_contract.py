"""Contract tests for H-B-INQUIRY-005 on disposable fixture worlds only."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from world_discovery_b.core import Cells
from .core_worker import DirectReach, Inquiry, expected_brier_reduction_grid
from .evaluate import arm_score, panel, reachability_calibration, voi_alignment
from .run import CONTRACT, collect, stage_files, write_new
from .world import CONDITIONS, World


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(CONTRACT.read_bytes())

    def test_six_fresh_environment_families_and_oscillating_drift(self):
        b = World.generate("blocked", "fix-b01")
        l1 = World.generate("low_prob_varied", "fix-l01")
        l4 = World.generate("low_prob_varied", "fix-l04")
        d1 = World.generate("drifting_oscillating", "fix-d01")
        d3 = World.generate("drifting_oscillating", "fix-d03")
        r = World.generate("rare_high_value", "fix-r01")
        m = World.generate("mixed_noise", "fix-m01")
        n = World.generate("iid_null", "fix-n01")
        self.assertTrue(b.is_joint_blocked(100))
        self.assertLess(l1.true_joint_reachability(30), l4.true_joint_reachability(30))
        # Oscillating drift flips multiple times
        self.assertEqual([d1.is_joint_blocked(s) for s in (30, 100, 150, 180)], [True, False, True, False])
        self.assertEqual([d3.is_joint_blocked(s) for s in (30, 100, 150, 180)], [False, True, False, True])
        self.assertEqual(len(r.discoverable_actions()), 3)
        self.assertEqual(len(m.discoverable_actions()), 2)
        self.assertEqual(len(n.discoverable_actions()), 0)

    def test_exact_one_step_expected_brier_reduction_positive_and_monotone(self):
        cells = Cells()
        off = [0.0] * len(cells.evidence)
        voi0, _, _, _ = expected_brier_reduction_grid(cells, off)
        self.assertGreater(voi0[3][0], 0.002)
        # Observing repeated identical noise reduces expected Brier gain
        for k in range(20):
            cells.observe(list(CONDITIONS[k % 4]), 0, k % 2)
        voi1, _, _, _ = expected_brier_reduction_grid(cells, off)
        self.assertLess(voi1[0][0], voi0[0][0] * 0.25)

    def test_calibrated_reach_separates_mean_from_ucb_and_detects_drift(self):
        dr = DirectReach(self.c["reachability"], self.c["slots"])
        for step in range(24, 36):
            dr.observe_target(3, False, step)
        at_36 = dr.estimate_calibrated(3, 0.75, 36)
        at_120 = dr.estimate_calibrated(3, 0.75, 120)
        # Mean stays calibrated low (does NOT artificially drift back up), while UCB grows with time
        self.assertAlmostEqual(at_36["mean"], at_120["mean"], places=10)
        self.assertLess(at_36["mean"], 0.06)
        self.assertGreater(at_120["ucb"], at_36["ucb"] * 2.0)
        # Drift detection after regime switch from open -> blocked
        dr2 = DirectReach(self.c["reachability"], self.c["slots"])
        for s in range(24, 34):
            dr2.observe_target(3, True, s)
        self.assertFalse(dr2.drift_suspected(3))
        for s in range(72, 78):
            dr2.observe_target(3, False, s)
        self.assertTrue(dr2.drift_suspected(3))

    def test_question_gate_stops_hammering_blocked_joint(self):
        c = copy.deepcopy(self.c)
        c.update(epochs=4, checkpoints=[0, 24, 120])
        world = World.generate("blocked", "disposable-blk-di5-02")  # even -> joint
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir()
            stage_files(stage)
            sh = panel(world, world.score_grid(), c, "fix-sh")
            og = panel(world, [list(x) for x in CONDITIONS], c, "fix-og")
            res = {}
            for arm in ("Q-R-STOP", "Q-G", "Q-GP"):
                rec = collect(world, arm, c, stage, root, "fix")
                tag = f"{world.ident}.{arm}"
                write_new(root / f"{tag}.resource.json", rec)
                scored, _, _, _ = arm_score(root, world, arm, c, {tag: rec["journal_sha256"]}, sh, og, "fix")
                res[arm] = scored
            # Question execution value gate dramatically reduces impossible joint repeats vs Q-R-STOP
            self.assertLess(
                res["Q-GP"]["counts"].get("impossible_joint_requests", 0),
                res["Q-R-STOP"]["counts"].get("impossible_joint_requests", 0),
            )
            self.assertLessEqual(
                res["Q-GP"]["counts"].get("recheck_probes", 0),
                c["rare_protection"]["max_recheck_probes_per_condition"],
            )

    def test_full_wire_replay_and_calibration_audits_across_all_six_arms(self):
        c = copy.deepcopy(self.c)
        c.update(epochs=2, checkpoints=[0, 24, 72])
        world = World.generate("rare_high_value", "disposable-rare-di5-01")
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir()
            stage_files(stage)
            sh = panel(world, world.score_grid(), c, "fix-sh")
            og = panel(world, [list(x) for x in CONDITIONS], c, "fix-og")
            for arm in c["arms"]:
                rec = collect(world, arm, c, stage, root, "fix")
                tag = f"{world.ident}.{arm}"
                write_new(root / f"{tag}.resource.json", rec)
                scored, rp, vh, va = arm_score(root, world, arm, c, {tag: rec["journal_sha256"]}, sh, og, "fix")
                self.assertEqual(rec["used_total_actions"] + rec["unused_actions"], 72 * 4)
                self.assertGreater(reachability_calibration(rp)["n"], 0)
                self.assertGreater(voi_alignment(va)["n"], 0)
