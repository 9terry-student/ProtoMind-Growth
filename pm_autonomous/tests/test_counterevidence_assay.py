from copy import deepcopy

from pm_autonomous.counterevidence_assay import (
    ARMS, REGIMES, Policy, Rule, native_step, public_prediction, purge_target, run_root, train_arm, withdrawal_core_type,
)
from pm_autonomous.counterevidence_scoring import assess, custody_valid
from pm_autonomous.e0_inquiry_core import InquiryCore


def window(policy, signal, count=4):
    for index in range(count):
        x = (-1, 1)[index % 2]
        obs = (x, 0.0, 0.0)
        policy.before_feedback(obs, 0, 0.0)
        policy.after_feedback(0, (x, 0.0, signal * x))


def test_alarms_revise_and_relearn_only_with_fresh_validation_windows():
    old = Rule(0, 0.0, (-1.0, 1.0))
    retained, revise, withdraw, dormant = [Policy(arm, (0, 2, old)) for arm in ARMS]
    for policy in (retained, revise, withdraw, dormant):
        window(policy, -1)
        assert policy.active == old
        window(policy, -1)
    assert retained.active == old and retained.events == ["alarm"]
    assert revise.active is None and revise.structure == (0, 0)
    assert withdraw.active is withdraw.cached is withdraw.structure is withdraw.candidate is None
    assert withdraw.fit == withdraw.window == []
    assert dormant.active is None and dormant.cached == old
    for policy in (revise, withdraw):
        window(policy, -1, 8)
        assert policy.state == "validate" and policy.active is None and policy.candidate != old
        window(policy, -1)
        assert policy.state == "active" and policy.active.deltas == (1.0, -1.0)
    window(dormant, 1)
    assert dormant.active is None and dormant.cached == old
    window(dormant, -1)
    window(dormant, 1)
    assert dormant.active is None and dormant.cached == old
    window(dormant, 1)
    assert dormant.active == old and dormant.cached is None


def test_withdraw_mask_blocks_even_poisoned_native_paths():
    core = withdrawal_core_type(InquiryCore)(3, 3)
    core.knowledge["0:2"] = {"action": 0, "target": 2, "sensor": 0, "cut": 0.0, "delta": (-1, 1)}
    core.knowledge["1:1"] = {"action": 1, "target": 1, "sensor": 0, "cut": 0.0, "delta": (-4, 4)}
    obs = [0.5, 1.0, 3.0]
    withdrawn = public_prediction(core, "withdraw", 0, 2, None, obs)
    core.knowledge["0:2"]["delta"] = [-99, 999]
    core.receipts["0:2:0"] = {"rule": deepcopy(core.knowledge["0:2"]), "sides": [0, 1], "refutations": 0}
    assert public_prediction(core, "withdraw", 0, 2, None, obs) == withdrawn
    assert withdrawn[0][2] == 3.0 and withdrawn[1][1] == 5.0
    assert public_prediction(core, "retain", 0, 2, None, obs)[0][2] == 1002.0
    purge_target(core, 0, 2)
    core.withdrawn_claim = "0:2"
    core.samples = [[[x, 0.0, 0.0], 0, [x, 0.0, float(x)]] for x in [-1, 1] * 4]
    assert "0:2" not in core.knowledge and "0:2:0" not in core.receipts
    assert core.predict(obs)["routed"] == withdrawn
    assert any(row["rule"]["target"] == 2 for row in InquiryCore._candidates(core, obs, core.predict(obs)))
    decision = core.prepare(obs, 0)
    assert "0:2" not in decision["predictions"]["applied_rules"]
    assert "1:1" in decision["predictions"]["applied_rules"]
    assert not any(row["rule"]["action"] == 0 and row["rule"]["target"] == 2 for row in decision["candidates"])
    core.act("E", 0, None)
    core.observe([0.5, 1.0, 3.0])
    assert "0:2" not in core.knowledge and "0:2:0" not in core.receipts
    assert core.predict(obs)["routed"][1][1] == 5.0


def test_evaluation_label_mutation_cannot_change_core_or_policy():
    first = run_root(InquiryCore, 1)

    def shifted(blocks):
        return [[(obs, [[x + 7 for x in target] for target in labels]) for obs, labels in block] for block in blocks]

    second = run_root(InquiryCore, 1, evaluation_transform=shifted)
    assert custody_valid(first["cells"]) and custody_valid(second["cells"])
    assert first["distinct_observations"] and second["distinct_observations"]
    for regime in REGIMES:
        for arm in ARMS:
            original, updated = first["cells"][regime][arm], second["cells"][regime][arm]
            assert original["errors"] != updated["errors"]
            assert {k: v for k, v in original.items() if k != "errors"} == {
                k: v for k, v in updated.items() if k != "errors"}


def test_other_rules_keep_routing_and_learning_after_withdrawal():
    component = withdrawal_core_type(InquiryCore)
    core = component(3, 3)
    core.knowledge["0:2"] = {"action": 0, "target": 2, "sensor": 0, "cut": 0.0, "delta": (-1, 1)}
    for index in range(10):
        x = (-1.0, 1.0)[index % 2]
        native_step(core, index, (x, 0.0, 0.0), 1, (x, 0.0, x))
    old_other = deepcopy(core.knowledge["1:2"])
    purge_target(core, 0, 2)
    core.withdrawn_claim = "0:2"
    for index in range(30):
        action = index % 3
        x = (-1.0, 1.0)[(index // 3) % 2]
        native_step(core, 10 + index, (x, 0.0, 0.0), action, (x, 0.0, x))
    assert "0:2" not in core.knowledge and not any(key.startswith("0:2:") for key in core.receipts)
    assert core.knowledge["1:2"] == old_other and "2:2" in core.knowledge
    table = core.predict([1.0, 0.0, 0.0])
    assert {"1:2", "2:2"} <= set(table["applied_rules"])


def matched_learning_fixture():
    core = InquiryCore(3, 3)
    old = Rule(0, 0.0, (-1.0, 1.0))
    core.knowledge["0:2"] = {"action": 0, "target": 2, "sensor": 0, "cut": 0.0, "delta": old.deltas}
    initial = core.checkpoint()
    stream = []
    for index in range(96):
        action = index % 3
        x = (-1.0, 1.0)[(index // 3) % 2]
        obs = (x, 0.0, 0.0)
        stream.append((obs, action, (x, 0.0, -x if action == 0 else x)))
    witness = {}
    for arm in ARMS:
        snaps, diagnostics, start, trajectory = train_arm(InquiryCore, initial, arm, (0, 2, old), stream)
        state = snaps[-1][0]
        witness[arm] = {"initial_sha256": start, "trajectory_sha256": trajectory,
                        "learned_untargeted_claims": sorted(k for k in state["knowledge"] if k != "0:2"),
                        "target_receipts": sum(k.startswith("0:2:") for k in state["receipts"]),
                        "deactivated": "deactivated" in diagnostics["events"]}
    return witness


def test_paired_arms_match_when_other_claims_actually_form():
    witness = matched_learning_fixture()
    assert len({arm["initial_sha256"] for arm in witness.values()}) == 1
    assert len({arm["trajectory_sha256"] for arm in witness.values()}) == 1
    assert all(arm["learned_untargeted_claims"] == ["1:2", "2:2"] for arm in witness.values())
    assert witness["withdraw"]["deactivated"] and witness["withdraw"]["target_receipts"] == 0


def test_scoring_distinguishes_falsification_and_replay_failure():
    roots = list(range(12))
    per_root = []
    for root in roots:
        cell = {"observations": 96, "matched_actions": 96, "initial_sha256": "same",
                "unselected_trajectory_sha256": "same", "events": [],
                "errors": [{"sse": 12.0, "n": 108} for _ in range(8)]}
        row = {regime: {arm: deepcopy(cell) for arm in ARMS} for regime in REGIMES}
        for block in row["persistent"]["revise"]["errors"][4:]:
            block["sse"] = 2.0
        per_root.append({"root": root, "selected_rule": root < 10, "distinct_observations": True, "cells": row})
    output = {"roots": per_root, "mode": "DEVELOPMENT", "input_sha256": "fixture"}
    verdict = assess(roots, output, deepcopy(output), "fixture")
    assert verdict["A"]["assessment"] == "SUPPORTED"
    assert verdict["B"]["assessment"] == "FALSIFIED"
    for row in per_root:
        for block in row["cells"]["stable"]["revise"]["errors"][:4]:
            block["sse"] = 40.0
    assert assess(roots, output, deepcopy(output), "fixture")["A"]["assessment"] == "FALSIFIED"
    for row in per_root:
        for block in row["cells"]["stable"]["revise"]["errors"][:4]:
            block["sse"] = 12.0
    for row in per_root[:2]:
        row["cells"]["stable"]["revise"]["events"] = ["deactivated"]
    assert assess(roots, output, deepcopy(output), "fixture")["A"]["assessment"] == "FALSIFIED"
    assert assess(roots, output, {}, "fixture")["A"]["assessment"] == "INCONCLUSIVE"
