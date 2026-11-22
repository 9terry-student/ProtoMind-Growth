import json

from p18_m1b.core import UnifiedCausalConceptCore
from p18_m1b.interface import AttestedConceptCore
from p18_m1b.interface_runs import run


def test_real_remap_retires_old_authority_then_recovers():
    row = run(18441000)
    assert row["old_certificate_sealed"] and row["post_remap_attestation_detected"] and row["new_certificate_sealed"]
    assert all(g["decision"]["action"] is None for g in row["remap_goal_panel"])
    assert sum(g["delivered"] for g in row["requalified_goal_panel"]) >= 12
    assert {g["decision"]["interface_epoch"] for g in row["requalified_goal_panel"]
            if g["decision"]["action"] is not None} == {2}
    assert sum(g["sandbox_actions"] for g in row["old_goal_panel"]) == 16 * 16
    resumed = AttestedConceptCore.restore(json.loads(json.dumps(row["checkpoint"])))
    assert resumed.goal_lease is None and resumed.interface_state == "REQUALIFICATION_REQUIRED"
    assert resumed.interface_history[0]["epoch"] == 1
    before = row["requalified_goal_panel"][0]
    assert resumed.plan_goal(before["observation"], *before["goal"])["action"] is None
    assert not resumed.start_challenge(space="changed-public-space", block_id="different",
                                       goal=before["goal"], goal_observation=before["observation"], step=9999)
    assert resumed.interface_state == "UNKNOWN"
    assert resumed.begin_reidentification(step=9999, public_space="changed-public-space")
    assert resumed.config["observation_space"] == "changed-public-space"
    assert resumed.records == {}


def test_legacy_revised_record_is_eligible_for_new_evidence_only():
    core = UnifiedCausalConceptCore(3, 2, episodic=False, legacy_matched=True)
    core.memory["0:2"] = {"status": "REVISED", "live_model": {"op": "THRESHOLD_1D", "s1": 0, "cut1": 0.0,
                          "m0": -0.8, "m1": 0.7}, "action": 0, "target": 2, "prospective_evidence": {}}
    core._inherit_online_records()
    rec = core.records["0:2"]
    assert rec["epistemic_status"] == "PREDICTIVE_ONLY"
    assert rec["qualification_scope"] is None
