"""Tests on disposable fixtures, separate from the cohort in contract.json."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from .core_worker import Inquiry
from .evidence import assess, fisher_two_sided
from .evaluate import score_arm
from .run import CONTRACT, HERE, ROOT, collect
from .world import World, stream
from world_discovery_b.run import write_new


def fixture_counts(a, b, matches=True, n=8):
    return [{"condition": i, "matched": matches, "bit": int(j < value)}
            for i, value in enumerate((a, b)) for j in range(n)]


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.contract = json.loads(CONTRACT.read_bytes())
        self.gate = self.contract["gate"]
        self.plan = {"models": [0, 3], "predictions": [[0.5, 0.5], [0.94, 0.06]]}

    def test_two_agreeing_trials_and_noisy_mismatch_do_not_reject(self):
        self.assertEqual(assess(self.plan, fixture_counts(2, 0, n=2), self.gate)["verdict"], "ABSTAIN")
        self.assertEqual(assess(self.plan, fixture_counts(5, 3), self.gate)["verdict"], "ABSTAIN")
        self.assertEqual(assess(self.plan, fixture_counts(8, 0, False), self.gate)["reason"],
                         "UNREPRODUCIBLE_CONDITION")

    def test_repeat_can_conditionally_revise(self):
        result = assess(self.plan, fixture_counts(8, 0), self.gate)
        self.assertEqual((result["verdict"], result["winner"], result["rejected"]), ("REVISE", 3, 0))
        self.assertAlmostEqual(fisher_two_sided(8, 0, 8), 2 / 12870)
        self.assertEqual(assess(self.plan, fixture_counts(0, 8), self.gate)["verdict"], "ABSTAIN")

    def test_approval_does_not_imply_a_rejection(self):
        result = assess({"models": [3, 0], "predictions": [[0.94, 0.06], [0.5, 0.5]]},
                        fixture_counts(8, 0), self.gate)
        self.assertEqual((result["verdict"], result["winner"], result["rejected"]), ("APPROVE", 3, None))

    def test_setup_reproducibility_and_hidden_state(self):
        family = World.generate("actuator", "disposable-actuator")
        sample = stream(family.ident, "fixture")
        self.assertEqual(family.setup([1, 0, 3, 1], sample), [1, 0, 3, 0])
        self.assertEqual(family.setup([1, 0, 2, 1], sample), [1, 0, 2, 1])
        self.assertEqual(family.probability([1, 0, 4, 0], family.order[0]), 0.5)
        self.assertEqual({family.observe([1, 0, 4, 0], family.order[0], sample) for _ in range(64)}, {0, 1})
        parity = World.generate("parity", "disposable-parity")
        action = parity.order[0]
        self.assertEqual(parity.probability([0, 0, 0, 0], action), parity.probability([1, 1, 0, 0], action))
        self.assertNotEqual(parity.probability([0, 1, 0, 0], action), parity.probability([1, 1, 0, 0], action))

    def test_evaluation_is_terminal(self):
        core = Inquiry("Q-R", self.gate, 1, 1, 1, [0, 1])
        with self.assertRaises(ValueError):
            core.readout([[1, 1, 0, 0]])
        core.begin([0, 0, 0, 0])
        core.choose([0, 0, 0, 0], 0)
        core.observe(1)
        core.end()
        self.assertIn(1, core.readout([[1, 1, 0, 0]]))
        with self.assertRaises(ValueError):
            core.readout([[1, 1, 0, 0]])

    def test_placebo_and_active_replay_with_paid_setups(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root / "stage"
            stage.mkdir()
            for source, target in ((HERE / "core_worker.py", "core.py"),
                                   (HERE / "evidence.py", "evidence.py"),
                                   (ROOT / "world_discovery_b/core.py", "prior.py")):
                shutil.copyfile(source, stage / target)
            self.contract.update(blocks=3, checkpoints=[0, 2, 3])
            world = World.generate("parity", "disposable-wire")
            routes = []
            for arm in ("Q-P", "A-R"):
                tag = f"{world.ident}.{arm}"
                receipt = collect(world, arm, self.contract, stage, root)
                write_new(root / f"{tag}.resource.json", receipt)
                replay = score_arm(root, world, arm, self.contract, {tag: receipt["journal_sha256"]})
                routes.append(replay["effective_policy_sha256"])
                self.assertEqual(receipt["setup_actions"], 48)
                self.assertEqual(receipt["probe_actions"], 48)
                self.assertEqual(receipt["repeat_setup_attempts"], 15)
                self.assertEqual(receipt["matched_repeat_setups"], 15)
            self.assertEqual(routes[0], routes[1])
