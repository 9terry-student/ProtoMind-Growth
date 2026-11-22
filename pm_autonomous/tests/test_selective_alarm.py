from pathlib import Path

from pm_autonomous.e0_inquiry_core import InquiryCore
from pm_autonomous.research_runner import inspect_research_source
from pm_autonomous.selective_alarm_assay import ARMS, REGIMES, alarm_events, run_root
from pm_autonomous.selective_alarm_development import assemble_worker
from pm_autonomous.selective_alarm_scoring import assess


def block(side_rows, error):
    return [(*row, error) for row in side_rows]


def test_fresh_confirmation_uses_no_future_or_reused_feedback():
    a = block([(0, -.7, 1.), (0, -.6, 1.), (1, .6, -1.), (1, .7, -1.)], .10)
    bounds = [(-1, -.3), (.3, 1)]
    prefix = alarm_events([a, a], 2, bounds)["alarms"]
    assert prefix["original"] == 8 and prefix["supported_signed"] is None
    assert alarm_events([a, a, a], 2, bounds)["alarms"]["supported_signed"] == 12
    good_prediction = block([row[:3] for row in a], -.10)
    rejected = alarm_events([a, a, good_prediction], 2, bounds)["alarms"]
    assert rejected["delayed"] == 12 and rejected["fresh_loss"] is None


def test_warm_support_and_signed_evidence_separate_ablations():
    a = block([(0, -.2, 1.), (0, -.1, 1.), (1, .1, -1.), (1, .2, -1.)], .1)
    y = alarm_events([a, a, a], 2, [(-1, -.3), (.3, 1)])
    assert y["alarms"]["fresh_loss"] == y["alarms"]["fresh_signed"] == 12
    assert y["alarms"]["supported_signed"] is y["alarms"]["no_alarm"] is None
    assert y["insufficient_context_checks"] == 1


def test_actual_core_and_alarm_are_invariant_to_evaluation_labels():
    before = run_root(InquiryCore, 1)
    after = run_root(InquiryCore, 1, evaluation_transform=lambda blocks: [
        [(obs, [[x + 3 for x in vector] for vector in result]) for obs, result in block] for block in blocks])
    assert len({x["initial_sha256"] for x in before["regimes"].values()}) == 1
    for regime in REGIMES:
        first, second = before["regimes"][regime], after["regimes"][regime]
        assert first["feedback_count"] == second["feedback_count"] == 96
        assert first["distinct_observations"] and second["distinct_observations"]
        assert first["learning_sha256"] == second["learning_sha256"]
        for arm in ARMS:
            a, b = first["arms"][arm], second["arms"][arm]
            assert a["errors"] != b["errors"]
            assert {k: v for k, v in a.items() if k != "errors"} == {k: v for k, v in b.items() if k != "errors"}


def test_fewer_false_alarms_do_not_rescue_an_inactive_detector():
    roots = list(range(24))

    def trial(detect):
        return {"mode": "DEVELOPMENT", "input_sha256": "input", "roots": [
            {"root": root, "selected_rule": True, "regimes": {
                regime: {"initial_sha256": "same", "feedback_count": 96, "distinct_observations": True,
                         "arms": {arm: {"alarm": 8 if arm == "original" else 12 if (
                             arm == "supported_signed" and detect and regime == "persistent") else None,
                             "errors": [{"sse": 1.0, "n": 108}] * 8, "evidence_checks": 0,
                             "stored_checkpoints": 8, "access_checkpoints": 8,
                             "stored_by_checkpoint": [True]*8, "access_by_checkpoint": [True]*8} for arm in ARMS}}
                for regime in REGIMES}} for root in roots]}

    a = trial(False)
    b = trial(True)
    assert assess(roots, a, a, "input")["assessment"] == "FALSIFIED"
    assert assess(roots, b, b, "input")["assessment"] == "SUPPORTED"
    assert assess(roots, a, b, "input")["assessment"] == "INCONCLUSIVE"


def test_compiled_source_uses_only_frozen_worker_dependencies():
    root = Path(__file__).resolve().parents[1]
    assembled = assemble_worker((root / "counterevidence_assay.py").read_text(encoding="utf-8"),
                                (root / "selective_alarm_assay.py").read_text(encoding="utf-8"))
    assert "pm_autonomous.counterevidence_assay import" not in assembled
    assert inspect_research_source(assembled)
