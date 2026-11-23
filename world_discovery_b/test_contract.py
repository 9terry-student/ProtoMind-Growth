"""Contract checks on disposable fixtures, outside the development worlds."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .core import Cells, Neural, Policy, question_from
from .record import Journal, verified_records
from .worlds import World, stream


class ContractTests(unittest.TestCase):
    def test_cold_start_and_revision(self):
        learner = Cells()
        context = [1, 0, 2, 1]
        self.assertEqual(learner.storage()["cells_used"], 0)
        self.assertTrue(all(p == 0.5 for row in learner.member_predictions(context) for p in row))
        snapshot = learner.snapshot()
        learner.observe(context, 2, 1)
        self.assertEqual(snapshot.counts(context, 2), [(0, 0)] * 11)
        self.assertEqual(learner.counts(context, 2), [(1, 1)] * 11)

    def test_same_state_question_removal_changes_routed_action(self):
        inquiry = Policy("question")
        ablated = Policy("ablated")
        for policy in (inquiry, ablated):
            for cue, action, bit in [(0, 0, 1)] * 3 + [(1, 0, 0)] * 3 + [(0, 1, 0)] * 3:
                policy.learner.observe([cue, 0, 0, 0], action, bit)
            policy.visits = [6, 3, 0, 0]
        x = [1, 0, 0, 0]
        full = inquiry.choose(x, 12, None)
        cut = ablated.choose(x, 12, None)
        self.assertEqual(full["members"], cut["members"])
        self.assertEqual(full["action"], 1)
        self.assertEqual(full["coverage_action"], cut["action"])
        self.assertNotEqual(full["action"], cut["action"])
        self.assertIsNone(cut["question"])
        self.assertTrue(question_from(x, full["weights"], full["members"], full["visits"]))

    def test_world_structure_and_hidden_readout(self):
        gate = World.generate("context_gate", "disposable-gate")
        switch = World.generate("history_switch", "disposable-switch")
        null = World.generate("iid_null", "disposable-null")
        for world in (gate, switch, null):
            self.assertNotIn((1, 1), world.training_inputs(60))
            self.assertEqual(len(world.future_inputs()), 8)
        gate_action = gate.order[0]
        self.assertEqual(gate.probability([1, 1, gate.order[0], 0], gate_action),
                         gate.probability([1, 1, gate.order[1], 0], gate_action))
        switch_action = switch.order[0]
        self.assertNotEqual(switch.probability([1, 1, switch.order[0], 0], switch_action),
                            switch.probability([1, 1, switch.order[1], 0], switch_action))
        self.assertEqual({null.probability(x, a) for x in null.future_inputs() for a in range(4)}, {0.5})
        same_draw = stream(null.world_id, "fixture").random()
        self.assertEqual(len({null.outcome(x, a, same_draw)
                              for x in null.future_inputs() for a in range(4)}), 1)

    def test_neural_learns_and_snapshot_stays_fixed(self):
        model = Neural()
        positive = [0, 1, 0, 1]
        negative = [0, 0, 0, 1]
        snapshot = model.snapshot()
        frozen = snapshot.member_predictions(positive)
        for _ in range(20):
            model.observe(positive, 1, 1)
            model.observe(negative, 1, 0)
        self.assertEqual(snapshot.member_predictions(positive), frozen)
        self.assertGreater(min(model.member_predictions(positive)[1]), 0.8)
        self.assertLess(max(model.member_predictions(negative)[1]), 0.2)

    def test_prediction_tampering_breaks_the_chain(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ledger.jsonl"
            journal = Journal(path)
            lock = journal.append("prediction_lock", {"prediction": 0.2})
            journal.append("observation", {"lock": lock, "bit": 1})
            records = list(verified_records(path))
            self.assertEqual(records[1]["payload"]["lock"], records[0]["sha256"])
            path.write_bytes(path.read_bytes().replace(b"0.2", b"0.8"))
            with self.assertRaises(ValueError):
                list(verified_records(path))

    def test_staged_worker_rejects_early_readout(self):
        worker = Path(__file__).with_name("core.py")
        requests = [{"op": "init", "arm": "question"}, {"op": "readout", "contexts": [[1, 1, 0, 0]]}]
        result = subprocess.run([sys.executable, "-I", "-B", str(worker)], text=True,
                                input="".join(json.dumps(x) + "\n" for x in requests),
                                capture_output=True, timeout=5, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("before the end of interaction", result.stderr)
