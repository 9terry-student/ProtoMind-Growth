"""Regression checks for capability binding and evidence applicability."""
from dataclasses import replace

import pytest

from p18_m1d.atomic import AtomicProvider, ContractError
from p18_m1d.certificates import EvidenceBank, pins_for
from p18_m1d.contract_trials import concurrent_remap
from p18_m1d.safety_trials import DirectionWorld, PIN, SECOND, lease_for, mechanisms


class GraphFixture:
    def __init__(self):
        self.records = {
            "top": self.record("top", 1, [("source", 1)]),
            "source": self.record("source", 1, [("primitive", 1)]),
            "primitive": self.record("primitive", 1, []),
        }

    @staticmethod
    def record(key, rev, depends):
        return {"concept_id": key, "rule_id": key, "revision_id": rev,
                "depends_on": depends, "status": "LIVE"}

    def _available(self, node):
        return node["status"] == "LIVE" and all(
            self.records.get(k, {}).get("revision_id") == v for k, v in node["depends_on"])


def test_mechanism_matrix_and_serialization():
    assert len(mechanisms()) == 14
    assert concurrent_remap()["post"] == (0.0, 0.4)


def test_dispatch_rejects_different_action_and_consumes_lease():
    p = AtomicProvider(DirectionWorld())
    p.replace_live_revisions((PIN, SECOND))
    lease = lease_for(p, p.observe())
    with pytest.raises(ContractError, match="STATE_OR_ACTION_CHANGED"):
        p.dispatch(lease, 1)
    with pytest.raises(ContractError, match="LEASE_UNKNOWN_OR_CONSUMED"):
        p.dispatch(lease, 0)
    assert p.actions_sent == 0


def test_exact_evidence_can_answer_weaker_goal_in_same_context():
    # Unit fixture for proof consumption, not an empirical effect claim.
    p = AtomicProvider(DirectionWorld(), state_contract="OBSERVABLE_MARKOV")
    origin = p.observe()
    core = GraphFixture()
    evidence = EvidenceBank()
    info = {"plan": {"claim": "top", "routes": [[]], "action": 0, "goal": [1, 1, 0.5]},
            "evaluation": {"qualified": True, "conditional_success_lower": 0.79,
                           "interaction_lower": 0.37, "locked_forecast_mse": 0.01},
            "blocks": [{} for _ in range(16)]}
    evidence.publish(core, origin, info)
    repeated = replace(origin, episode=origin.episode + 1)
    assert evidence.lookup(core, repeated, (1, 1, 0.4), True)
    assert evidence.lookup(core, repeated, (1, 1, 0.6), True) is None
    assert evidence.lookup(core, repeated, (1, -1, 0.4), True) is None
    assert evidence.lookup(core, repeated, (1, 1, 0.4), False) is None
    assert evidence.lookup(core, replace(origin, values=(0.0001, 0.0)), (1, 1, 0.4), True) is None
    assert evidence.lookup(core, replace(origin, session="restored"), (1, 1, 0.4), True) is None
    core.records["primitive"]["revision_id"] = 2
    assert pins_for(core, "top") == ()
    assert evidence.lookup(core, repeated, (1, 1, 0.4), True) is None
