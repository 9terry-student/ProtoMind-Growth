from fractions import Fraction

import pytest

from pm_autonomous.core import load_json
from pm_autonomous.e0_phase4_analysis import classify_reuse, exact_power, indexed
from pm_autonomous.e0_phase4_candidate import PROTOCOL, verified_bytes
from pm_autonomous.e0_phase4_core import RetrievalCore
from pm_autonomous.e0_inquiry_core import digest


def test_route_controls_use_and_no_gain():
    core = RetrievalCore(6, 5)
    rule = {"action": 2, "target": 2, "sensor": 0, "cut": 0, "delta": [0.05, 0.5]}
    key = digest(rule)
    core.verified = {key: rule}
    not_retrieved = core.route([-1, 0, 0, 0, 0, 0])
    forced = core.route([-1, 0, 0, 0, 0, 0], mode="forced")
    used = core.route([1, 0, 0, 0, 0, 0])
    blocked = core.route([1, 0, 0, 0, 0, 0], mode="blocked")
    assert not_retrieved["used_rule"] is None and not not_retrieved["rules"][0]["retrieved"]
    assert forced["used_rule"] == key
    assert used["used_rule"] == key and used["action"] == 2
    assert blocked["used_rule"] is None
    row = used["rules"][0]
    # Fixed negative outcome. The actual selected rule worsens the target forecast.
    assert classify_reuse(True, True, 0.0, row["baseline"], row["prediction"], .0025) == "used_no_gain"
    assert classify_reuse(True, False, 0.0, 0.0, 1.0, .0025) == "retrieved_not_used"
    with pytest.raises(RuntimeError, match="unretrieved"):
        classify_reuse(False, True, 0.0, 0.0, 1.0, .0025)


def test_verification_cannot_supply_unformed_knowledge():
    core = RetrievalCore(6, 5)
    core.open_formation(core.checkpoint())
    with pytest.raises(ValueError, match="Core-formed"):
        core.verify({"unknown": True})


def test_aggregate_rejects_duplicate_and_missing_rows():
    event = {"world": "formation", "seed": "reuse"}
    with pytest.raises(RuntimeError, match="missing, duplicate"):
        indexed([event, event], ("world", "seed"), [("formation", "reuse")])
    with pytest.raises(RuntimeError, match="missing, duplicate"):
        indexed([], ("world", "seed"), [("formation", "reuse")])


def test_original_byte_hash_binds_even_identical_json_objects(tmp_path):
    from hashlib import sha256

    path = tmp_path / "fixture.json"
    first = b'{"a":1}\n'
    expected = sha256(first).hexdigest()
    path.write_bytes(first)
    assert verified_bytes(path, expected) == first
    path.write_bytes(b'{ "a" : 1 }\n')
    with pytest.raises(RuntimeError, match="original byte digest mismatch"):
        verified_bytes(path, expected)


def test_power_is_sensitive_to_true_effect_at_the_observed_effect_floor():
    planning = load_json(PROTOCOL)["planning"]
    power = exact_power(planning)
    edge = exact_power(planning, favorable="0.225", unfavorable="0.075")
    assert power["family_joint_lower_bound"] > float(Fraction(planning["minimum_family_power"]))
    assert edge["joint"] == pytest.approx(0.523800963672)
    assert edge["family_joint_lower_bound"] == 0

def test_official_scope_rejected_before_reading_experiment_sources():
    from pm_autonomous.e0_phase4_candidate import isolated_protocol

    with pytest.raises(RuntimeError, match="official experiment rejected"):
        isolated_protocol(b'{"scope":"FIXED_PUBLIC_SYNTHETIC_ONLY","execution_authorized":true}')


def test_reviewer_missing_or_inconsistent_findings_rejected():
    from pm_autonomous.e0_phase4_analysis import compare_review

    summary = {"reuse_by_mode": {"natural": dict.fromkeys(
        ("not_retrieved", "retrieved_not_used", "used_with_gain", "used_no_gain"), 0)},
        "verification_pass_occurrences": 1, "verification_fail_occurrences": 2, "admitted_distinct_rules": 1,
        "natural_positive_distinct_rules": 0, "mechanism_action_differences": {"A": 0, "F": 0}}
    with pytest.raises(RuntimeError, match="INDEPENDENT_REVIEW_MISMATCH"):
        compare_review(summary, {"passed": 99})
