import unittest

from .contracts import (
    FACTORIAL, RETENTION_ARMS, RetentionOutcome, View, public_views, relation_decision,
    retention_decision, retention_schedule,
)


class ContractTest(unittest.TestCase):
    def test_schedule_pairs_A_and_evidence(self):
        s = retention_schedule([["transition1"], ["transition2"]], "a" * 64, 2)
        rows = {a["name"]: a for a in s["arms"]}
        self.assertEqual(rows["NATIVE"]["B_sequence"], rows["RESET_ADAM"]["B_sequence"])
        self.assertEqual(rows["REVERSE"]["B_sequence"], rows["REVERSE_RESET_ADAM"]["B_sequence"])
        self.assertNotEqual(rows["NATIVE"]["B_sequence"], rows["REVERSE"]["B_sequence"])
        with self.assertRaises(ValueError):
            retention_schedule([], "a" * 64, 2)

    def test_retention_is_a_joint_gate_with_interaction(self):
        arms = {a.name: RetentionOutcome(.125, .125, .375, 1, .2) for a in RETENTION_ARMS}
        arms["FRESH"] = RetentionOutcome(.125, .125, .5, .5, .35)
        self.assertTrue(retention_decision(arms)["native_pass"])
        for name, delta in zip(FACTORIAL, (.125, .0625, .03125, 0)):
            arms[name] = RetentionOutcome(.125, .125+delta, .375, 1, .2)
        result = retention_decision(arms)
        self.assertFalse(result["native_pass"])
        self.assertEqual(result["A_error_contrasts"]["interaction"], .03125)
        arms["REVERSE"] = RetentionOutcome(.25, .25, .375, 1, .2)
        with self.assertRaises(ValueError):
            retention_decision(arms)

    def test_public_views_apply_only_declared_factors_and_hide_maps(self):
        output = public_views([([0, 1], 2, [5, 6])], [1, 0], [2, 0, 1])
        self.assertEqual(output[View.NATIVE][0]["action"], 2)
        self.assertEqual(output[View.SENSOR_ONLY][0]["action"], 2)
        self.assertEqual(output[View.ACTION_ONLY][0]["outcome"], [5, 6])
        self.assertEqual(output[View.SENSOR_AND_ACTION][0],
                         {"observation": [1, 0], "action": 0, "outcome": [6, 5]})
        with self.assertRaises(ValueError):
            public_views([], [0, 0], [2, 0, 1])

    def test_relation_failures_cannot_drop_from_denominator(self):
        pool = {"status": "RELATION_REQUIRED_WORLD_POOL_VERIFIED", "eligible": [2, 3, 5],
                "candidate_count": 9}
        yes = {"relation_learned": True, "intact_succeeded": True, "slot_removed_succeeded": False}
        no = dict.fromkeys(yes, False)
        self.assertEqual(relation_decision(pool, {2: yes, 3: yes, 5: no})["conditional_denominator"], 3)
        self.assertEqual(relation_decision(pool, {2: yes, 3: no, 5: no})["status"], "HOLD")
        with self.assertRaises(ValueError):
            relation_decision(pool, {2: yes, 3: yes})
