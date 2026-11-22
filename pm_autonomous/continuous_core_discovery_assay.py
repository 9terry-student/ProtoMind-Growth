"""Frozen synthetic assay. InquiryCore receives only numeric observations and actions."""

import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from protomind_inquiry_core import InquiryCore


def average(values):
    return math.fsum(values) / len(values)


def make_world(seed, budget):
    rng = random.Random(seed)
    sensor, target = rng.randrange(2), 2
    signal_action = rng.randrange(3)
    strength = rng.uniform(0.4, 0.85) * rng.choice([-1, 1])
    cutoff = rng.uniform(-0.15, 0.15)
    offsets = [rng.uniform(-0.18, 0.18) for _ in range(3)]
    sizes = [budget[key] for key in ("warm_observations", "new_observations", "heldout_observations")]
    observations = [[[rng.uniform(-1, 1) for _ in range(3)] for _ in range(size)] for size in sizes]

    def transition(obs, action, reversed_rule=False):
        delta = offsets[action]
        if action == signal_action:
            delta += strength * (1 if obs[sensor] >= cutoff else -1) * (-1 if reversed_rule else 1)
        return [obs[0], obs[1], obs[target] + delta]

    return observations, transition


def score(core, heldout, transition, reverse):
    errors, pooled_errors, regret = [], [], []
    for obs in heldout:
        learned = core.predict(obs)
        actual = [transition(obs, a, reverse)[2] for a in range(core.actions)]
        predictions = [row[2] for row in learned["routed"]]
        selected = max(range(core.actions), key=lambda a: (predictions[a], -a))
        regret.append(max(actual) - actual[selected])
        errors.extend((estimate - actual[a]) ** 2 for a, estimate in enumerate(predictions))
        pooled_errors.extend((row[2] - actual[a]) ** 2 for a, row in enumerate(learned["baseline"]))
    return {"mse": average(errors), "pooled_mse": average(pooled_errors), "regret": average(regret)}


def train_fixed(core, observations, transition, reverse=False):
    trace = []
    for step, obs in enumerate(observations):
        decision = core.decide(obs, step, "E", step % core.actions)
        observed = core.observe(transition(obs, decision["action"], reverse))
        trace.append([decision["state_sha256"], decision["action"], observed["post_state_sha256"],
                      len(observed["updates"])])
    return trace


def revision_routing(initial, train, heldout, transition):
    stable, reverse = [InquiryCore.restore(copy.deepcopy(initial)) for _ in range(2)]
    stable_trace = train_fixed(stable, train, transition)
    reversed_trace = train_fixed(reverse, train, transition, True)
    sentinel = score(stable, heldout, transition, False)
    endpoints = score(reverse, heldout, transition, True)
    evidence = {
        "action_changes": 0, "questions_generated": 0, "initial_rules": len(initial["knowledge"]),
        "stable_verified_updates": stable.revision - initial["revision"],
        "treatment_verified_updates": reverse.revision - initial["revision"],
        "retained_rules": sum(reverse.knowledge.get(k) == rule for k, rule in initial["knowledge"].items()),
        "revised_existing_rules": sum(k in reverse.knowledge and reverse.knowledge[k] != rule
                                     for k, rule in initial["knowledge"].items()),
        "stable_routed_mse": sentinel["mse"], "stable_masked_mse": sentinel["pooled_mse"],
        "treatment_prediction_mse": endpoints["mse"], "control_prediction_mse": endpoints["pooled_mse"],
        "treatment_planning_regret_secondary": endpoints["regret"],
        "equal_observation_counts": len(stable_trace) == len(reversed_trace) == len(train),
    }
    return endpoints["mse"], endpoints["pooled_mse"], evidence, [stable_trace, reversed_trace]


def train_questions(core, observations, transition, coverage):
    trace = []
    visits = [sum(row[1] == a for row in core.samples) for a in range(core.actions)]
    for step, obs in enumerate(observations):
        prepared = core.prepare(obs, step)
        questions = prepared["questions"]
        native = prepared["selected"]
        alternative = min(questions, key=lambda q: (visits[q["interventions"][0]], -q["score"], q["id"])) if questions else None
        chosen = alternative if coverage else native
        decision = core.act("A", step % core.actions, chosen)
        action = decision["action"]
        visits[action] += 1
        observed = core.observe(transition(obs, action))
        trace.append([decision["state_sha256"], observed["post_state_sha256"], action, len(questions),
                      bool(native and native["interventions"] != alternative["interventions"]),
                      len(observed["updates"]), chosen["id"] if chosen else None])
    return trace


def question_priority(initial, train, heldout, transition):
    natural, coverage = [InquiryCore.restore(copy.deepcopy(initial)) for _ in range(2)]
    treatment_trace = train_questions(natural, train, transition, False)
    control_trace = train_questions(coverage, train, transition, True)
    treatment = score(natural, heldout, transition, False)
    control = score(coverage, heldout, transition, False)
    evidence = {
        "action_changes": sum(row[4] for row in treatment_trace),
        "questions_generated": sum(row[3] for row in treatment_trace), "initial_rules": len(initial["knowledge"]),
        "treatment_verified_updates": sum(row[5] for row in treatment_trace),
        "control_verified_updates": sum(row[5] for row in control_trace),
        "treatment_prediction_mse": treatment["mse"], "control_prediction_mse": control["mse"],
        "treatment_planning_regret": treatment["regret"], "control_planning_regret": control["regret"],
        "equal_observation_counts": len(treatment_trace) == len(control_trace) == len(train),
    }
    return treatment["regret"], control["regret"], evidence, [treatment_trace, control_trace]


def main():
    blob = Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == sys.argv[2]
    packet = json.loads(blob)
    contract = packet["core_contract"]
    assert contract["schema"] == "pm_continuous_cpu_director_core_v1"
    runners = {"knowledge_revision_routing": revision_routing, "question_priority_regret": question_priority}
    design = contract["design"]
    seeds = packet["dev_seeds"]
    assert len(seeds) == contract["seed_count"] and len(set(seeds)) == len(seeds)
    rows, traces = [], []
    for seed in seeds:
        (warm, train, heldout), transition = make_world(seed, design["budget"])
        assert not ({tuple(obs) for obs in warm + train} & {tuple(obs) for obs in heldout})
        assert not ({tuple(obs) for obs in warm} & {tuple(obs) for obs in train})
        core = InquiryCore(3, 3)
        warm_trace = train_fixed(core, warm, transition)
        treatment, control, diagnostics, paths = runners[contract["case"]](core.checkpoint(), train, heldout, transition)
        rows.append({"seed": seed, "observations": len(heldout), "treatment": treatment, "control": control,
                     "delta": treatment - control, "diagnostics": diagnostics})
        traces.append([warm_trace, paths])
    treatment, control = [average([r[arm] for r in rows]) for arm in ("treatment", "control")]
    wins = sum(r["delta"] < -1e-12 for r in rows)
    ties = sum(abs(r["delta"]) <= 1e-12 for r in rows)
    losses = len(rows) - wins - ties
    direction = -1 if contract["metric_direction"] == "treatment_better" else 1
    paired_wins = wins if direction == -1 else losses
    diagnostics = [r["diagnostics"] for r in rows]
    exposed = (sum(row["initial_rules"] > 0 for row in diagnostics) >= 6
               if contract["case"] == "knowledge_revision_routing"
               else sum(row["questions_generated"] > 0 for row in diagnostics) >= 6)
    controls = exposed and all(row["equal_observation_counts"] for row in diagnostics)
    falsified = direction * (treatment - control) < design["gain"] or paired_wins < contract["minimum_paired_wins"]
    detail = "Directional primary endpoint and paired-root wins tested independently of action changes."
    if design.get("regime_specificity"):
        stable_gap = average([row["stable_routed_mse"] - row["stable_masked_mse"] for row in diagnostics])
        falsified = falsified or direction * ((treatment - control) - stable_gap) <= 0
        detail += " The directional reversal gap was compared with the matched stable-world gap."
    artifact = Path(sys.argv[3]) / "core_causal_trace.json"
    artifact.write_text(json.dumps(traces, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "input_sha256": sys.argv[2],
        "treatment_metrics": {design["metric"]: treatment, "changed_roots": sum(d["action_changes"] > 0 for d in diagnostics),
                              "prediction_mse": average([d["treatment_prediction_mse"] for d in diagnostics])},
        "control_metrics": {design["metric"]: control,
                            "prediction_mse": average([d["control_prediction_mse"] for d in diagnostics])},
        "comparison": {"primary_metric": design["metric"], "higher_is_better": False,
                       "treatment_mean": treatment, "control_mean": control, "delta": treatment - control,
                       "wins": wins, "ties": ties, "losses": losses},
        "per_seed": rows, "controls_passed": controls,
        "falsifier_triggered": falsified, "falsifier_detail": detail,
    }))


if __name__ == "__main__":
    main()
