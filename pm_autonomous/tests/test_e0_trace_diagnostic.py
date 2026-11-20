import pytest

from tools.audit_e0_pilot_trace import audit_seed


def trace(missing=None):
    observation, response = [0.0], [2.0]
    rule = {"action": 0, "target": 0, "sensor": 0, "cut": 1.0, "delta": [2.0, 2.0]}
    question = {"id": "question", "source": "PROTOMIND_CORE_GENERATED", "state_sha256": "pre",
                "generated_at": 0, "observation": observation, "rule": rule, "key": "key",
                "interventions": [0], "predictions": [0.0, 2.0]}
    decision = {"step": 0, "state_sha256": "pre", "input": observation,
                "questions": [] if missing == "question" else [question],
                "effective": question, "selected_id": question["id"], "action": 0, "draw": 0,
                "predictions": {"routed": [[0.0]]}}
    if missing == "action":
        del decision["action"]
    outcome = {"step": 0, "executed_question_id": question["id"], "observation": response,
               "comparisons": [{"key": "key", "effect": 4.0}],
               "updates": [] if missing == "promotion" else [{"claim": "0:0", "candidate_key": "key", "rule": rule}]}
    records = [
        ("common_checkpoint", {"knowledge": {}}), ("restore", {"arm": "A"}),
        ("reset", {"observation": observation}), ("decision", decision), ("outcome", outcome),
        ("final_checkpoint", {"checkpoint": {"knowledge": {"0:0": rule}, "samples": [[observation, 0, response]]}}),
    ]
    if missing != "reuse":
        for index in range(2):
            records.extend([
                ("evaluation_prediction", {"index": index, "action": 0, "input": [float(index)],
                                           "applied_rules": ["0:0"], "baseline": [[0.0]], "routed": [[index + 2.0]]}),
                ("evaluation_outcome", {"index": index, "observation": [index + 2.0]}),
            ])
    return records + [("restore", {"arm": arm}) for arm in "BCD"]


def test_trace_has_separate_promotion_and_heldout_counts():
    counts = audit_seed(trace())
    assert counts["selected"] == counts["action_response"] == counts["selected_with_linked_promotion"] == 1
    assert counts["new_rules_applied_in_heldout"] == counts["new_rules_meeting_heldout_pilot_criterion"] == 1


@pytest.mark.parametrize(("missing", "count"), [
    ("question", "core_question_record"), ("action", "action_response"),
    ("promotion", "selected_with_linked_promotion"), ("reuse", "new_rules_applied_in_heldout"),
])
def test_trace_keeps_denominator_when_a_link_is_missing(missing, count):
    counts = audit_seed(trace(missing))
    assert counts["selected"] == 1
    assert counts[count] == 0
    assert counts["new_rules_meeting_heldout_pilot_criterion"] == int(missing in {"question", "action"})
