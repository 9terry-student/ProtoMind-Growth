"""Contract tests for H-B-INQUIRY-006 on disposable fixture worlds only."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from world_discovery_b.core import Cells
from .core_worker import DirectReach, expected_brier_reduction_grid, long_horizon_residual_value
from .evaluate import arm_score, panel
from .run import CONTRACT, collect, stage_files, write_new
from .world import CONDITIONS, World


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(CONTRACT.read_bytes())

    def test_long_horizon_separates_underlearned_learnable_from_pure_noise(self):
        # Learnable parity after 3 observations/cell on 00,01,10 (small 1-step VoI, large residual value)
        c_learn = Cells()
        off = [0.0] * len(c_learn.evidence)
        for _ in range(3):
            for x, y in (((0, 0, 0, 0), 0), ((0, 1, 0, 0), 1), ((1, 0, 0, 0), 1)):
                c_learn.observe(x, 0, y)
                c_learn.observe(x, 1, 1 - y)
        voi_l, mem_l, cnt_l, w_l, _ = expected_brier_reduction_grid(c_learn, off)
        cal_open = [{"mean": 0.80, "std": 0.1, "ucb": 0.95, "attempts": 10, "hits": 8, "dt": 0, "drift_suspected": False} for _ in range(4)]
        lh_learn = long_horizon_residual_value(mem_l, cnt_l, w_l, cal_open, 144, self.c["long_horizon"], 0.08)
        self.assertFalse(lh_learn["stop_recommended"])
        self.assertGreater(lh_learn["predicted_residual_brier"], self.c["long_horizon"]["min_residual_brier_total"])

        # Pure IID noise after 6 balanced observations/cell -> constant mask dominates -> stops cleanly
        c_null = Cells()
        for k in range(6):
            for ctx in CONDITIONS:
                for a in range(4):
                    c_null.observe(list(ctx), a, k % 2)
        _, mem_n, cnt_n, w_n, _ = expected_brier_reduction_grid(c_null, off)
        lh_null = long_horizon_residual_value(mem_n, cnt_n, w_n, cal_open, 144, self.c["long_horizon"], 0.08)
        self.assertTrue(lh_null["stop_recommended"])
        self.assertLess(lh_null["predicted_residual_brier"], lh_learn["predicted_residual_brier"] * 0.25)

    def test_short_horizon_routing_stops_blocked_joint_repeats_while_preserving_horizon(self):
        c = copy.deepcopy(self.c)
        c.update(epochs=4, checkpoints=[0, 24, 120])
        world = World.generate("blocked", "disposable-blk-di6-02")
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir()
            stage_files(stage)
            sh = panel(world, world.score_grid(), c, "fix-sh")
            og = panel(world, [list(x) for x in CONDITIONS], c, "fix-og")
            res = {}
            for arm in ("Q-R-STOP", "Q-ROUTE", "Q-2H-P"):
                rec = collect(world, arm, c, stage, root, "fix")
                tag = f"{world.ident}.{arm}"
                write_new(root / f"{tag}.resource.json", rec)
                scored, _, _, _, _ = arm_score(root, world, arm, c, {tag: rec["journal_sha256"]}, sh, og, "fix")
                res[arm] = scored
            self.assertLess(
                res["Q-2H-P"]["counts"].get("impossible_joint_requests", 0),
                res["Q-R-STOP"]["counts"].get("impossible_joint_requests", 0),
            )
            self.assertLess(
                res["Q-ROUTE"]["counts"].get("impossible_joint_requests", 0),
                res["Q-R-STOP"]["counts"].get("impossible_joint_requests", 0),
            )

    def test_full_wire_replay_and_horizon_locks_across_all_eight_arms(self):
        c = copy.deepcopy(self.c)
        c.update(epochs=2, checkpoints=[0, 24, 72])
        world = World.generate("rare_high_value", "disposable-rare-di6-01")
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
                scored, rp, vh, va, lh = arm_score(root, world, arm, c, {tag: rec["journal_sha256"]}, sh, og, "fix")
                self.assertEqual(rec["used_total_actions"] + rec["unused_actions"], 72 * 4)
                self.assertEqual(len(lh), 2)
