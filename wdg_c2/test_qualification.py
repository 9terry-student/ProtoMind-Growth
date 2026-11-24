from unittest import TestCase

from .qualification import Goal, Trial, adjudicate, qualify


LIMITS = dict.fromkeys(Goal, 4)


class QualificationTest(TestCase):
    def test_relation_on_last_allowed_search(self):
        def evaluate(attempt, active):
            return Trial({g: {"at": attempt} for g in active
                          if g != Goal.RELATION_REQUIRED or attempt == 3}, {})
        row = qualify(122, LIMITS, evaluate)
        self.assertEqual(row["goals"][Goal.RELATION_REQUIRED]["attempts"], 4)
        self.assertEqual(row["goals"][Goal.RELATION_REQUIRED]["status"], "QUALIFIED")
        self.assertEqual(row["trace"][-1]["active"], [Goal.RELATION_REQUIRED])

    def test_one_type_absent_and_other_types_stop(self):
        row = qualify(123, LIMITS, lambda i, active: Trial(
            {g: {} for g in active - {Goal.FALSE_CONTEXT}}, {}))
        self.assertEqual(row["goals"][Goal.FALSE_CONTEXT]["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(row["goals"][Goal.FALSE_CONTEXT]["attempts"], 4)
        self.assertEqual(row["goals"][Goal.RELATION_REQUIRED]["attempts"], 1)

    def test_all_early(self):
        row = qualify(124, LIMITS, lambda i, active: Trial(dict.fromkeys(active, {}), {}))
        self.assertEqual(len(row["trace"]), 1)
        self.assertTrue(all(g["status"] == "QUALIFIED" for g in row["goals"].values()))

    def test_budgets_are_independent(self):
        limits = LIMITS | {Goal.NULL: 1, Goal.WRONG_RELATION: 2}
        row = qualify(125, limits, lambda i, active: Trial({}, {}))
        self.assertEqual({k: v["attempts"] for k, v in row["goals"].items()}, limits)
        self.assertTrue(all(g["status"] == "BUDGET_EXHAUSTED" for g in row["goals"].values()))

    def test_evaluator_error_holds_even_after_qualification(self):
        def broken(attempt, active):
            if attempt:
                raise RuntimeError("physics malfunction")
            return Trial({Goal.RELATION_REQUIRED: {}}, {})
        row = qualify(126, LIMITS, broken)
        self.assertEqual(row["status"], "EVALUATOR_ERROR")
        self.assertIn("RuntimeError", row["error"]["type"])
        self.assertEqual(adjudicate([row])["hold_reason"], "EVALUATOR_ERROR")

    def test_insufficient_goals_hold(self):
        row = qualify(127, LIMITS, lambda i, active: Trial(dict.fromkeys(active, {}), {}))
        self.assertEqual(adjudicate([row])["hold_reason"], "INSUFFICIENT_RELATION_REQUIRED_ROOTS")
        self.assertEqual(adjudicate([row, row | {"root": 128}])["status"],
                         "RELATION_REQUIRED_WORLD_POOL_VERIFIED")

    def test_invalid_evaluator_report_cannot_admit_inactive_type(self):
        row = qualify(129, LIMITS, lambda i, active: Trial({"unexpected": {}}, {}))
        self.assertEqual(row["status"], "EVALUATOR_ERROR")
