"""Synthetic, observation-only causal development assay for the pinned InquiryCore."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from protomind_inquiry_core import InquiryCore


def hash_value(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_world(seed, case):
    rng = random.Random(seed)
    sensor = rng.randrange(3)
    target = 3
    signal_action = rng.randrange(3)
    cutoff = rng.uniform(-0.50, 0.50)
    signal = rng.uniform(0.30, 1.10)
    direction = rng.choice((-1, 1))
    noise_scale = rng.uniform(0.018, 0.13)
    offsets = [rng.uniform(-0.12, 0.12) for _ in range(3)]
    distractor = (signal_action + 1) % 3
    distractor_sensor = (sensor + 1) % 3

    def observations(n, shift=0.0):
        return [[rng.uniform(-1, 1) + shift for _ in range(4)] for _ in range(n)]

    warm = observations(24)
    train = observations(28)
    test = observations(24, 0.42 if case == "shifted_observations" else 0)
    draws = [rng.randrange(3) for _ in train]
    noise = [[rng.gauss(0, noise_scale) for _ in range(3)] for _ in range(len(warm) + len(train) + len(test))]

    def transition(obs, action, index):
        delta = offsets[action] + noise[index][action]
        if action == signal_action:
            delta += direction * signal * (1 if obs[sensor] >= cutoff else -1)
        if case == "distractor_competition" and action == distractor:
            delta += 0.55 * signal * (1 if obs[distractor_sensor] >= 0.1 else -1)
        result = obs.copy()
        result[target] += delta
        return result

    warm_core = InquiryCore(4, 3)
    for step, obs in enumerate(warm):
        chosen = warm_core.decide(obs, step, "E", step % 3)
        warm_core.observe(transition(obs, chosen["action"], step))
    initial = warm_core.checkpoint()
    scores, trajectory, trace = {}, [], {}
    passed = not {tuple(obs) for obs in warm + train}.intersection(tuple(obs) for obs in test)
    for name, policy in (("natural", "A"), ("question_removed", "B"),
                         ("question_replaced", "C"), ("random", "E")):
        core = InquiryCore.restore(copy.deepcopy(initial))
        counts = dict.fromkeys(("observed", "questions_generated", "question_actions", "feedback_observed",
                                "verified_updates", "later_reuse", "same_state_trials", "action_changes",
                                "substitution_changes"), 0)
        for i, obs in enumerate(train):
            step = len(warm) + i
            if name == "natural":
                checkpoint = core.checkpoint()
                removed = InquiryCore.restore(copy.deepcopy(checkpoint)).decide(obs, step, "B", draws[i])
                replaced = InquiryCore.restore(copy.deepcopy(checkpoint)).decide(obs, step, "C", draws[i])
            decision = core.decide(obs, step, policy, draws[i])
            action = decision["action"]
            output = transition(obs, action, step)
            feedback = core.observe(output)
            counts["observed"] += 1
            counts["feedback_observed"] += 1
            counts["questions_generated"] += len(decision["questions"])
            counts["question_actions"] += int(feedback["executed_question_id"] is not None)
            counts["verified_updates"] += len(feedback["updates"])
            if name == "natural":
                same = decision["state_sha256"] == removed["state_sha256"] == replaced["state_sha256"]
                passed = passed and same
                counts["same_state_trials"] += int(same)
                counts["action_changes"] += int(same and action != removed["action"])
                counts["substitution_changes"] += int(same and action != replaced["action"])
                trajectory.append({
                    "step": step, "core_state_sha256": decision["state_sha256"],
                    "question_id": feedback["executed_question_id"], "action": action,
                    "question_removed_action": removed["action"], "same_state": same,
                    "question_replaced_action": replaced["action"],
                    "observation_sha256": hash_value(obs), "feedback_sha256": hash_value(output),
                    "verified_updates": len(feedback["updates"]), "post_state_sha256": feedback["post_state_sha256"],
                })

        errors, baseline_errors = [], []
        for i, obs in enumerate(test):
            prediction = core.predict(obs)
            counts["later_reuse"] += len(prediction["applied_rules"])
            step = len(warm) + len(train) + i
            for action in range(3):
                observed = transition(obs, action, step)[target]
                errors.append((prediction["routed"][action][target] - observed) ** 2)
                baseline_errors.append((prediction["baseline"][action][target] - observed) ** 2)
        scores[name] = math.fsum(errors) / len(errors)
        if name == "random":
            scores["simple_learner"] = math.fsum(baseline_errors) / len(baseline_errors)
        if name == "natural":
            trace = counts
    trace["control_outcomes"] = {name: value for name, value in scores.items() if name != "natural"}
    return scores["natural"], scores["question_removed"], trace, trajectory, passed


def main():
    blob = Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == sys.argv[2]
    data = json.loads(blob)
    contract = data["core_contract"]
    assert contract["schema"] == "pm_continuous_cpu_core_causal_assay_v1"
    assert len(data["dev_seeds"]) == 8
    runs, traces = [], []
    controls = True
    for seed in data["dev_seeds"]:
        treatment, control, trace, decisions, passed = run_world(seed, contract["case"])
        runs.append({"seed": seed, "treatment": treatment, "control": control,
                     "delta": treatment - control, "observations": 72, "core_trace": trace})
        traces.append(decisions)
        controls = controls and passed
    treatment = math.fsum(row["treatment"] for row in runs) / len(runs)
    control = math.fsum(row["control"] for row in runs) / len(runs)
    wins = sum(row["delta"] < -1e-12 for row in runs)
    ties = sum(abs(row["delta"]) <= 1e-12 for row in runs)
    changed = sum(row["core_trace"]["action_changes"] > 0 for row in runs)
    substituted = sum(row["core_trace"]["substitution_changes"] > 0 for row in runs)
    artifact = Path(sys.argv[3]) / "core_causal_trace.json"
    artifact.write_text(json.dumps(traces, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "input_sha256": sys.argv[2], "treatment_metrics": {
            "heldout_mse": treatment, "changed_roots": changed, "substitution_changed_roots": substituted,
        },
        "control_metrics": {"heldout_mse": control}, "comparison": {
            "primary_metric": "heldout_mse", "higher_is_better": False, "treatment_mean": treatment,
            "control_mean": control, "delta": treatment - control, "wins": wins, "ties": ties,
            "losses": len(runs) - wins - ties,
        }, "per_seed": runs, "controls_passed": controls,
        "falsifier_triggered": control - treatment < contract["minimum_mse_gain"]
                              or wins < contract["minimum_root_wins"]
                              or changed < contract["minimum_roots_with_action_change"],
        "falsifier_detail": "Checked preregistered MSE gain, paired root wins, and same-state action differences.",
    }))


if __name__ == "__main__":
    main()
