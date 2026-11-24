"""Contract tests for H-B-INQUIRY-004 on disposable fixture worlds only."""
import copy
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from world_discovery_b.worlds import stream
from .core_worker import DirectReach, Inquiry
from .evaluate import arm_score, panel
from .run import CONTRACT, collect, stage_files, write_new
from .world import CONDITIONS, JOINT, World


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads(CONTRACT.read_bytes())

    def test_six_environment_families_and_access_modes(self):
        o = World.generate("open_learnable", "fix-o01")
        b = World.generate("blocked", "fix-b01")
        l = World.generate("low_prob", "fix-l01")
        d1 = World.generate("drifting", "fix-d01")
        d3 = World.generate("drifting", "fix-d03")
        m = World.generate("mixed_noise", "fix-m01")
        n = World.generate("iid_null", "fix-n01")
        self.assertFalse(o.is_joint_blocked(30))
        self.assertTrue(b.is_joint_blocked(30))
        self.assertTrue(b.is_joint_blocked(150))
        self.assertLess(l.true_joint_reachability(30), 0.30)
        self.assertGreater(l.true_joint_reachability(30), 0.15)
        self.assertTrue(d1.is_joint_blocked(30))
        self.assertFalse(d1.is_joint_blocked(150))
        self.assertFalse(d3.is_joint_blocked(30))
        self.assertTrue(d3.is_joint_blocked(150))
        self.assertEqual(len(m.discoverable_actions()), 2)
        self.assertEqual(len(n.discoverable_actions()), 0)
        self.assertTrue(all(n.probability(x, a) == 0.5 for x in CONDITIONS for a in range(4)))

    def test_reachability_never_permanently_clamps_to_zero_and_regrows(self):
        dr = DirectReach(self.c["reachability"], self.c["slots"])
        for step in range(24, 48):
            dr.observe_target(3, False, step)
        at_block = dr.estimate(3, 0.75, 48)
        self.assertGreater(at_block["mean"], 0.0)
        self.assertGreater(at_block["ucb"], 0.0)
        self.assertLess(at_block["mean"], 0.10)
        later = dr.estimate(3, 0.75, 144)
        self.assertGreater(later["ucb"], at_block["ucb"] * 2.0)
        # New positive evidence immediately recovers reachability
        dr.observe_target(3, True, 144)
        dr.observe_target(3, True, 146)
        recovered = dr.estimate(3, 0.75, 148)
        self.assertGreater(recovered["mean"], 0.50)

    def test_low_prob_distinguished_from_blocked(self):
        blocked = DirectReach(self.c["reachability"], self.c["slots"])
        lowp = DirectReach(self.c["reachability"], self.c["slots"])
        for i in range(12):
            blocked.observe_target(3, False, 24 + i)
            lowp.observe_target(3, i % 4 == 0, 24 + i)
        self.assertGreater(lowp.estimate(3, 0.75, 36)["ucb"], blocked.estimate(3, 0.75, 36)["ucb"] * 2.5)

    def test_stop_inquiry_charges_zero_actions_and_preserves_readout_gate(self):
        self.assertRaises(ValueError, Inquiry("Q-R-STOP", self.c).readout, [[1, 1, 1, 1]])
        c = copy.deepcopy(self.c)
        c.update(epochs=4, checkpoints=[0, 24, 120])
        world = World.generate("iid_null", "disposable-null-di4-01")
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir()
            stage_files(stage)
            r_stop = collect(world, "Q-R-STOP", c, stage, root)
            r_base = collect(world, "Q-O-S", c, stage, root)
            self.assertEqual(r_stop["used_total_actions"] + r_stop["unused_actions"], r_stop["max_actions"])
            self.assertEqual(r_base["unused_actions"], 0)
            self.assertGreater(r_stop["unused_actions"], 0)

    def test_full_wire_replay_across_all_four_arms(self):
        c = copy.deepcopy(self.c)
        c.update(epochs=2, checkpoints=[0, 24, 72])
        world = World.generate("blocked", "disposable-blk-di4-01")
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            stage = root / "stage"
            stage.mkdir()
            stage_files(stage)
            shifted = panel(world, world.score_grid(), c, "fix-shifted")
            original = panel(world, [list(x) for x in CONDITIONS], c, "fix-orig")
            for arm in c["arms"]:
                r = collect(world, arm, c, stage, root)
                tag = f"{world.ident}.{arm}"
                write_new(root / f"{tag}.resource.json", r)
                scored = arm_score(root, world, arm, c, {tag: r["journal_sha256"]}, shifted, original)
                self.assertEqual(r["used_total_actions"] + r["unused_actions"], 72 * 4)
                self.assertGreaterEqual(scored["counts"].get("opened_epochs", 0), 1)
