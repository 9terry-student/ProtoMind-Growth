"""Independent public-interface verifier. Does not import Core or Origin."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from math import comb, isclose, isfinite
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import process_time_ns

SCHEMA = "pm_e0_self_inquiry_v1"
SOURCE = "PROTOMIND_CORE_GENERATED"
EXHAUSTED = object()


class Mismatch(ValueError):
    pass


def need(condition, where):
    if not condition:
        raise Mismatch(where)


def fingerprint(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def equivalent(actual, expected):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            equivalent(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            equivalent(observed, value) for observed, value in zip(actual, expected))
    if isinstance(expected, float):
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-12)
    return type(actual) is type(expected) and actual == expected


class Trace:
    def __init__(self, entries, location):
        self.entries = iter(entries)
        self.location = location
        self.index = 0

    def read(self, command, **payload):
        position = f"{self.location}/{self.index}/{command}"
        row = next(self.entries, None)
        need(isinstance(row, list) and len(row) == 2, position + ": missing response")
        need(fingerprint(row[0]) == fingerprint({"command": command, **payload}),
             position + ": input mismatch or nonpublic field")
        self.index += 1
        return row[1]

    def done(self):
        need(next(self.entries, EXHAUSTED) is EXHAUSTED, self.location + ": extra response")


def agree(observed, expected, where):
    need(equivalent(observed, expected), where)
    return observed


def public(state, np):
    x, y, z, u, v = state
    return np.float32([x, y, z, u, v, 0.45 * x * y + 0.45 * z]).tolist()


def reset(trace, seed, np):
    rng = np.random.Generator(np.random.PCG64(seed))
    rng.uniform(-1, 1, 5)
    rng.choice([-1, 1])
    values = rng.uniform(-1, 1, 5).tolist()
    mode = int(rng.choice([-1, 1]))
    expected = {"observation": public(values, np), "state": values, "mode": mode,
                "tick": 0, "rng": rng.bit_generator.state}
    return agree(trace.read("reset", seed=seed), expected, trace.location + ": Origin reset")


def advance(trace, state, action, np):
    x, y, _, _, _ = state["state"]
    move = (
        [0.46, 0.23 * x, -0.10 * y, 0, 0],
        [-0.42, -0.25 * x, 0.15 * y, 0.14, 0],
        [0.10 * y, 0.47 * (2 * int(x >= 0) - 1), 0.34, 0, -0.13],
        [0.10 * y, 0.42 * (2 * int(x >= -0.22) - 1), -0.34, 0, 0.18],
        [0, 0, 0.18 * x, -0.39, 0.37 * y],
    )[action]
    values = [min(1.3, max(-1.3, 0.8 * value + delta))
              for value, delta in zip(state["state"], move)]
    expected = {**state, "observation": public(values, np), "state": values, "tick": state["tick"] + 1}
    return agree(trace.read("step", action=action), expected, trace.location + ": Origin step or RNG drift")


def empty(plan):
    return {"schema": SCHEMA, "width": plan["width"], "actions": plan["action_count"],
            "samples": [], "receipts": {}, "knowledge": {}, "revision": 0}


def observations(state, obs):
    need(len(obs) == state["width"] and all(type(v) in (float, int) and isfinite(v) for v in obs),
         "invalid public observation")


def predict(state, obs):
    observations(state, obs)
    by_action = defaultdict(list)
    for index, (before, action, after) in enumerate(state["samples"]):
        observations(state, before)
        observations(state, after)
        need(type(action) is int and 0 <= action < state["actions"], "historical action outside contract")
        by_action[action].append((index, before, [y - x for x, y in zip(before, after)]))
    baseline = []
    for action in range(state["actions"]):
        rows = by_action[action]
        baseline.append([v + (mean(sample[2][j] for sample in rows) if rows else 0)
                         for j, v in enumerate(obs)])
    routed = [row[:] for row in baseline]
    for rule in state["knowledge"].values():
        j = rule["target"]
        routed[rule["action"]][j] = obs[j] + rule["delta"][obs[rule["sensor"]] >= rule["cut"]]
    return {"baseline": baseline, "routed": routed, "applied_rules": sorted(state["knowledge"])}, by_action


def diagnose(state, obs, margin):
    table, rows = predict(state, obs)
    eligible, rejected = [], {}
    coordinates = range(state["width"])
    for a, s, t in product(range(state["actions"]), coordinates, coordinates):
        key = f"{a}:{t}:{s}"
        history = rows[a]
        ordered = sorted(history, key=lambda row: row[1][s])
        boundaries = [i for i in range(2, len(history) - 1) if ordered[i-1][1][s] < ordered[i][1][s]]
        if len(history) < 4:
            rejected[key] = "INSUFFICIENT_HISTORY"
            continue
        if not boundaries:
            rejected[key] = "NO_BALANCED_BOUNDARY"
            continue
        if f"{a}:{t}" in state["knowledge"]:
            rejected[key] = "TARGET_ALREADY_KNOWN"
            continue
        previous = state["receipts"].get(key, {"sides": [], "refutations": 0})
        pooled = table["baseline"][a][t]
        if "rule" in previous:
            rule, evidence = previous["rule"], previous["evidence"]
        else:
            i = min(boundaries, key=lambda boundary: (abs(len(history) / 2 - boundary), boundary))
            groups = [ordered[:i], ordered[i:]]
            residuals = [[row[2][t] for row in group] for group in groups]
            deltas = [mean(group) for group in residuals]
            rule = {"action": a, "target": t, "sensor": s,
                    "cut": mean([ordered[i-1][1][s], ordered[i][1][s]]), "delta": deltas}
            improvements = [(delta - pooled + obs[t]) ** 2 - (delta - deltas[side]) ** 2
                            for side, group in enumerate(residuals) for delta in group]
            evidence = {"anchor_indices": [group[len(group)//2][0] for group in groups],
                        "support_indices": sorted(row[0] for row in history), "residual_gain": mean(improvements)}
        side = int(obs[s] >= rule["cut"])
        conditional = obs[t] + rule["delta"][side]
        gap = abs(pooled - conditional)
        if gap < 0.10 or evidence["residual_gain"] < margin:
            rejected[key] = "GAP_BELOW_MINIMUM" if gap < 0.10 else "RESIDUAL_GAIN_BELOW_MINIMUM"
            continue
        eligible.append({"key": key, "rule": rule, "local_side": side, "predictions": [pooled, conditional],
                         "evidence": {**evidence, "prediction_gap": gap},
                         "score": gap * (2 if side not in previous["sides"] else 1) / (1 + previous["refutations"])})
    return table, eligible, rejected, rows


def questions(candidates, obs, step, state, margin):
    origin = fingerprint(state)
    return [{
        **candidate, "id": fingerprint([origin, step, candidate]), "source": SOURCE, "generated_at": step,
        "state_sha256": origin, "observation": obs, "revision": state["revision"],
        "interventions": [candidate["rule"]["action"]], "status": "generated",
        "verification": {"operation": "compare_squared_error", "margin": margin,
                         "target": candidate["rule"]["target"]},
    } for candidate in candidates]


def selection(arm, generated, size):
    chosen = max(generated, key=lambda q: q["score"], default=None)
    if arm == "D":
        return {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0], "target": 0}
    if arm in ("B", "E", "F") or chosen is None:
        return None
    if arm == "A":
        return chosen
    if arm == "A_FORM":
        return {**chosen, "wording": "Compare the two forecasts under the proposed intervention."}
    swapped = {**chosen, "predictions": chosen["predictions"][::-1]}
    if arm == "A_CONTENT":
        pooled, conditional = chosen["predictions"]
        return {**chosen, "predictions": [pooled, pooled + (pooled - conditional)]}
    candidates = [q for q in generated if q["interventions"] != chosen["interventions"]]
    replacement = max(candidates, key=lambda q: q["score"]) if candidates else {
        **swapped, "interventions": [(chosen["interventions"][0] + 1) % size]}
    return {**replacement, "source": "SUBSTITUTED_CONTROL", "parent_id": chosen["id"]}


def distance(obs, forecast):
    return sum((x - y) ** 2 for x, y in zip(obs, forecast))


def default_action(obs, table):
    return max(range(len(table)), key=lambda action: distance(obs, table[action]))


def choose(policy, effective, draw, obs, table, history):
    if effective is not None:
        return effective["interventions"][0]
    if policy == "E":
        return draw
    if policy == "F":
        scores = []
        for action, forecast in enumerate(table):
            samples = history[action][-8:]
            forecast_delta = [y - x for x, y in zip(obs, forecast)]
            scores.append(mean(distance(forecast_delta, row[2]) / len(obs) for row in samples) if samples else 0)
        return scores.index(max(scores))
    return default_action(obs, table)


def decision(trace, state, table, history, obs, step, policy, draw, effective, generated):
    action = choose(policy, effective, draw, obs, table["routed"], history)
    need(type(action) is int and 0 <= action < state["actions"], trace.location + ": invalid action")
    chosen = max(generated, key=lambda q: q["score"], default=None)
    payload = {"policy": policy, "draw": draw, "effective": effective}
    actual = trace.read("act", **payload)
    expected = {**payload, "step": step, "state_sha256": fingerprint(state), "input": obs, "action": action,
                "revision": state["revision"], "predictions": table, "questions": generated,
                "selected_id": chosen["id"] if chosen else None, "policy_input_sha256": fingerprint(payload),
                "selection_status": "selected" if effective else "none"}
    return agree(actual, expected, trace.location + ": policy decision")


def observe(trace, state, candidates, outcome, reply, margin):
    action = outcome["action"]
    post = deepcopy(state)
    updates, comparisons, disposition = [], [], {}
    actual = trace.read("observe", obs=reply)
    relevant = [c for c in candidates if c["rule"]["action"] == action]
    need(len(actual["comparisons"]) == len(relevant), trace.location + ": candidate attrition")
    for candidate, observed in zip(relevant, actual["comparisons"]):
        key, rule, side = candidate["key"], candidate["rule"], candidate["local_side"]
        target = rule["target"]
        before, after = candidate["predictions"]
        gain = (reply[target] - before)**2 - (reply[target] - after)**2
        comparisons.append(agree(observed, {"key": key, "effect": gain, "local_side": side},
                                 trace.location + ": formation comparison"))
        bucket = post["receipts"].setdefault(key, {"sides": [], "refutations": 0})
        claim = f"{action}:{target}"
        if gain <= -margin:
            bucket["refutations"] += 1
            status = "REFUTED"
        elif gain < margin:
            status = "INSUFFICIENT_FORMATION_GAIN"
        else:
            bucket.setdefault("rule", rule)
            bucket.setdefault("evidence", {k: v for k, v in candidate["evidence"].items() if k != "prediction_gap"})
            bucket["sides"] = sorted(set(bucket["sides"]) | {side})
            if claim in post["knowledge"]:
                status = "TARGET_ALREADY_UPDATED"
            elif bucket["refutations"]:
                status = "PRIOR_REFUTATION"
            elif len(bucket["sides"]) != 2:
                status = "MISSING_FORMATION_SIDE"
            else:
                status = "CORE_UPDATED"
                post["revision"] += 1
                post["knowledge"][claim] = rule
                updates.append({"claim": claim, "candidate_key": key, "revision": post["revision"], "rule": rule})
        disposition[key] = status
    post["samples"].append([outcome["input"], action, reply])
    actual = agree(actual, {"step": outcome["step"], "observation": reply, "comparisons": comparisons,
                            "updates": updates, "revision": post["revision"],
                            "executed_question_id": outcome["selected_id"] if outcome["policy"] == "A" else None,
                            "post_state_sha256": fingerprint(post)}, trace.location + ": learning update")
    return post, actual, disposition


def prepare(trace, state, obs, step, table, candidates, margin, *, generate=True):
    args = {} if generate else {"generate": False}
    actual = trace.read("prepare", obs=obs, step=step, **args)
    # Question IDs bind the exact serialized values of the independently checked diagnosis.
    witnessed = agree(actual["candidates"], candidates, trace.location + ": candidate enumeration")
    generated = questions(witnessed, obs, step, state, margin) if generate else []
    selected = max(generated, key=lambda row: row["score"], default=None)
    status = "NOT_REQUESTED" if not generate else "GENERATED" if selected else "ABANDONED_NO_CANDIDATE"
    expected = {"state_sha256": fingerprint(state), "predictions": table, "candidates": witnessed,
                "questions": generated, "selected": selected, "generation_status": status}
    agree(actual, expected, trace.location + ": question generation")
    need(fingerprint(actual["questions"]) == fingerprint(generated), trace.location + ": question provenance")
    return witnessed, generated


def warmup(raw, plan, np):
    state = empty(plan)
    margin = plan["minimum_mse_gain"]
    dims = {"width": state["width"], "actions": state["actions"]}
    cold = Trace(raw["cold"], "cold")
    agree(cold.read("init", **dims), state, "cold: initial checkpoint")
    zero = [0] * state["width"]
    table, candidates, _, _ = diagnose(state, zero, margin)
    prepare(cold, state, zero, 0, table, candidates, margin)
    cold.done()
    need(len(raw["warmup"]) == plan["warmup_blocks"], "warmup completeness")
    count = plan["warmup_steps_per_block"]
    for block, row in enumerate(raw["warmup"]):
        trace = Trace(row["core"], f"warmup/{block}/core")
        env = Trace(row["world"], f"warmup/{block}/world")
        if block == 0:
            agree(trace.read("init", **dims), state, "warmup: initial checkpoint")
        offset = int(block == 0)
        schedule = [["core", 0]] if offset else []
        schedule.append(["world", 0])
        for index in range(count):
            initial = offset + index * 3
            schedule.extend([["core", initial], ["core", initial + 1], ["world", index + 1], ["core", initial + 2]])
        if block == plan["warmup_blocks"] - 1:
            schedule.append(["core", offset + count * 3])
        need(row["order"] == schedule, "warmup: interleaving or budget")
        snapshot = reset(env, plan["warmup_first_seed"] + block, np)
        for offset in range(count):
            obs = snapshot["observation"]
            step = block * count + offset
            draw = (3 * step + block) % state["actions"]
            table, candidates, _, history = diagnose(state, obs, margin)
            candidates, _ = prepare(trace, state, obs, step, table, candidates, margin, generate=False)
            outcome = decision(trace, state, table, history, obs, step, "E", draw, None, [])
            snapshot = advance(env, snapshot, outcome["action"], np)
            state, _, _ = observe(trace, state, candidates, outcome, snapshot["observation"], margin)
        if block == plan["warmup_blocks"] - 1:
            need(fingerprint(trace.read("checkpoint")) == fingerprint(state), "warmup checkpoint mismatch")
        trace.done()
        env.done()
    need(fingerprint(raw["common"]) == fingerprint(state), "frozen common state mismatch")
    return state


def evaluations(raw, plan, np):
    seeds = plan["heldout_seeds"] + plan["reuse_seeds"]
    training = list(range(plan["warmup_first_seed"], plan["warmup_first_seed"] + plan["warmup_blocks"]))
    universe = training + plan["paired_seeds"] + seeds
    need(len(set(universe)) == len(universe), "training and evaluator seeds overlap")
    expected = list(product(seeds, range(plan["action_count"])))
    need(len(raw["evaluation"]) == len(expected), "missing evaluation truth")
    cases = {}
    for (seed, action), row in zip(expected, raw["evaluation"]):
        trace = Trace(row, f"evaluation/{seed}/{action}")
        before = reset(trace, seed, np)
        after = advance(trace, before, action, np)
        trace.done()
        cases[seed, action] = (before["observation"], after["observation"])
    return cases


def score(rule, obs, truth, denied):
    target = rule["target"]
    side = int(obs[rule["sensor"]] >= rule["cut"])
    baseline = denied[rule["action"]][target]
    predicted = obs[target] + rule["delta"][side]
    return side, (truth[target] - baseline)**2 - (truth[target] - predicted)**2


def qualify(raw, plan, np):
    need(set(raw) == {"cold", "warmup", "episodes", "evaluation", "common", "forbidden_field"}, "raw schema")
    random_draws = Random(plan["policy_draw_seed"])
    need(plan["policy_draws"] == [random_draws.randrange(plan["action_count"]) for _ in plan["paired_seeds"]],
         "registered policy draw mismatch")
    need(plan["action_budget"] == 1 and plan["execution_authorized"] is False, "fixture scope")
    common = warmup(raw, plan, np)
    cases = evaluations(raw, plan, np)
    forbidden = raw["forbidden_field"]
    need(forbidden["request"] == {"command": "prepare", "obs": [0] * plan["width"], "step": 0,
                                  "evaluation_truth": "FORBIDDEN_FIELD"}
         and forbidden["exit_code"] == 1 and "unexpected keyword argument 'evaluation_truth'" in forbidden["stderr"],
         "illegal Core field was not rejected")
    inputs = list(product(range(len(plan["paired_seeds"])), plan["arms"]))
    need(len(raw["episodes"]) == len(inputs), "missing paired episode")
    reports, verified_rules, pair_origin, original_order = [], {}, {}, {}
    step_base = plan["warmup_blocks"] * plan["warmup_steps_per_block"]
    margin = plan["minimum_mse_gain"]
    for (index, arm), row in zip(inputs, raw["episodes"]):
        location = f"episode/{index}/{arm}"
        need(row["arm"] == arm, location + ": unexpected arm")
        trace, env = Trace(row["core"], location + "/core"), Trace(row["world"], location + "/world")
        need(row["order"] == [["world", 0], ["core", 0], ["core", 1], ["core", 2],
                              ["world", 1], ["core", 3], ["core", 4]], location + ": act/reply order or budget")
        snapshot = reset(env, plan["paired_seeds"][index], np)
        need(fingerprint(pair_origin.setdefault(index, snapshot)) == fingerprint(snapshot),
             location + ": paired state or RNG changed")
        obs = snapshot["observation"]
        need(fingerprint(trace.read("restore", checkpoint=common)) == fingerprint(common),
             location + ": initial Core state")
        table, candidates, rejected, history = diagnose(common, obs, margin)
        step = step_base + index
        candidates, generated = prepare(trace, common, obs, step, table, candidates, margin)
        effective = selection(arm, generated, plan["action_count"])
        expected_keys = sorted(effective or {})
        need(sorted(row["wire_keys"]) == expected_keys, location + ": question wire field set")
        if arm == "A":
            original_order[index] = row["wire_keys"]
        if arm == "A_FORM" and effective:
            need(row["wire_keys"] == ["wording", *reversed(original_order[index])],
                 location + ": question presentation order")
        policy = arm if len(arm) == 1 else "A"
        outcome = decision(trace, common, table, history, obs, step, policy, plan["policy_draws"][index],
                           effective, generated)
        action = outcome["action"]
        after = advance(env, snapshot, action, np)
        post, update, formation = observe(trace, common, candidates, outcome, after["observation"], margin)
        need(fingerprint(trace.read("checkpoint")) == fingerprint(post), location + ": post-checkpoint")
        trace.done()
        env.done()
        compared = {item["key"]: item for item in update["comparisons"]}
        reviewed = []
        for candidate in candidates:
            key, rule = candidate["key"], candidate["rule"]
            if key not in compared:
                rejected[key] = "INTERVENTION_NOT_TAKEN"
                continue
            details = []
            for seed in plan["heldout_seeds"]:
                public_obs, truth = cases[seed, action]
                predicted, _ = predict(common, public_obs)
                side, gain = score(rule, public_obs, truth, predicted["routed"])
                details.append({"seed": seed, "side": side, "gain": gain})
            reason = []
            if compared[key]["effect"] <= margin:
                reason.append("FORMATION_GAIN_BELOW_MINIMUM")
            if len({item["side"] for item in details}) != 2:
                reason.append("HELDOUT_MISSING_SIDE")
            if mean(item["gain"] for item in details) <= margin:
                reason.append("HELDOUT_GAIN_BELOW_MINIMUM")
            identifier = fingerprint(rule)
            if not reason:
                verified_rules[identifier] = rule
            reviewed.append({"key": key, "rule_sha256": identifier, "formation": formation[key],
                             "formation_gain": compared[key]["effect"], "heldout": details,
                             "heldout_mean_gain": mean(item["gain"] for item in details),
                             "verified": not reason, "reasons": reason})
        need(len(reviewed) + len(rejected) == plan["action_count"] * plan["width"] ** 2,
             location + ": incomplete candidate dispositions")
        reports.append({"index": index, "arm": arm, "action": action, "question_id": outcome["selected_id"],
                        "delivered_sha256": fingerprint(effective), "core_updates": len(update["updates"]),
                        "screened_out": rejected, "reviewed": reviewed})
    return {"status": "RECALCULATED", "episodes": reports, "verified_rules": [verified_rules[k] for k in sorted(verified_rules)]}


def reuse_results(raw, qualified, evidence, plan, np):
    cases = evaluations(raw, plan, np)
    expected = list(product(qualified["verified_rules"], plan["reuse_seeds"]))
    need(len(evidence["pairs"]) == len(expected), "reuse pair omitted or added")
    state = raw["common"]
    rows = []
    for (rule, seed), pair in zip(expected, evidence["pairs"]):
        key = fingerprint(rule)
        need(pair["rule_sha256"] == key and pair["seed"] == seed, "reuse pair binding")
        obs, truth = cases[seed, rule["action"]]
        claim = f"{rule['action']}:{rule['target']}"
        need(claim not in state["knowledge"], "unverified overwrite in reuse arm")
        allow = {**state, "knowledge": {**state["knowledge"], claim: rule}}
        trace = Trace(pair["core"], f"reuse/{key}/{seed}")
        actions = []
        for partition in (state, allow):
            need(fingerprint(trace.read("restore", checkpoint=partition)) == fingerprint(partition),
                 trace.location + ": rule access state mismatch")
            table, _ = predict(partition, obs)
            action = default_action(obs, table["routed"])
            agree(trace.read("reuse_action", obs=obs), {"predictions": table, "action": action},
                  trace.location + ": rule application or action mismatch")
            actions.append(action)
        trace.done()
        side, gain = score(rule, obs, truth, predict(state, obs)[0]["routed"])
        rows.append({"rule_sha256": key, "seed": seed, "side": side, "gain": gain,
                     "deny_action": actions[0], "allow_action": actions[1]})
    return rows


def exact_power():
    # Conservative family planning value at the first Holm cutoff.
    total = 240
    power, joint = 0.0, 0.0
    for discordance in range(1, total + 1):
        cumulative = 0
        alternative, joint_alternative = 0.0, 0.0
        for favorable in range(discordance, -1, -1):
            count = comb(discordance, favorable)
            cumulative += count
            if cumulative / 2**discordance > 0.05 / 3:
                break
            likelihood = count * (5/6)**favorable * (1/6)**(discordance - favorable)
            alternative += likelihood
            if 2 * favorable - discordance >= 36:
                joint_alternative += likelihood
        weight = comb(total, discordance) * 0.30**discordance * 0.70**(total - discordance)
        power += weight * alternative
        joint += weight * joint_alternative
    return {"comparison_power_significance_only": power,
            "all_three_lower_bound_significance_only": max(0, 1 - 3 * (1 - power)),
            "comparison_power_with_minimum_observed_effect": joint,
            "all_three_lower_bound_with_minimum_observed_effect": max(0, 1 - 3 * (1 - joint)),
            "assumes_complete_valid_pairs": True}


def summarize(qualified, rows, plan):
    episodes = qualified["episodes"]
    by_arm = {(row["index"], row["arm"]): row for row in episodes}
    indexes = range(len(plan["paired_seeds"]))
    controls = plan["arms"][1:]
    differences = {arm: sum(by_arm[index, "A"]["action"] != by_arm[index, arm]["action"] for index in indexes)
                   for arm in controls}
    actionable = [row for row in rows
                  if row["gain"] > plan["minimum_mse_gain"] and row["deny_action"] != row["allow_action"]]
    positive = {row["rule_sha256"] for row in actionable}
    endpoints, rule_count, formation_sets = {}, Counter(), {}
    for episode in episodes:
        key = (episode["index"], episode["arm"])
        identifiers = {review["rule_sha256"] for review in episode["reviewed"] if review["verified"]}
        endpoints[key] = bool(identifiers & positive)
        rule_count[episode["arm"]] += len(identifiers)
        formation_sets[key] = identifiers
    af_sets = sum(formation_sets[index, "A"] != formation_sets[index, "F"] for index in indexes)
    endpoint_diff = {arm: sum(endpoints[index, "A"] != endpoints[index, arm] for index in indexes)
                     for arm in controls}
    question_contribution = any(by_arm[index, "A"]["action"] != by_arm[index, "B"]["action"]
                                and by_arm[index, "A"]["reviewed"] for index in indexes)
    return {
        "status": "RECALCULATED", "verdict": "NEEDS_MORE_EVIDENCE", "scientific_promotion": False,
        "mechanism": "MECHANISM_NOT_DISTINGUISHED" if not differences["F"] and not af_sets
        else "MECHANISM_UNCONFIRMED",
        "core_checker": "AGREEMENT_ON_FROZEN_PUBLIC_TRANSCRIPTS",
        "evaluation_boundary": "FORBIDDEN_FIELD_REJECTED",
        "semantic_contribution": "NO_ACTION_EFFECT_OBSERVED" if not differences["A_CONTENT"] else "UNCONFIRMED",
        "paired_observations": len(indexes),
        "raw_world_evaluation_rows": (len(plan["heldout_seeds"]) + len(plan["reuse_seeds"])) * plan["action_count"],
        "candidate_dispositions": sum(len(row["reviewed"]) + len(row["screened_out"]) for row in episodes),
        "candidate_comparisons": sum(len(row["reviewed"]) for row in episodes),
        "action_difference_from_A": differences, "verified_set_A_F_difference": af_sets,
        "per_arm_verified_candidate_counts": {arm: rule_count[arm] for arm in plan["arms"]},
        "unique_verified_rules": len(qualified["verified_rules"]), "reuse_pairs": len(rows),
        "reuse_action_changes": sum(row["allow_action"] != row["deny_action"] for row in rows),
        "reuse_action_changes_with_prediction_gain": len(actionable),
        "endpoint_differences_from_A": endpoint_diff,
        "endpoint_positive_by_arm": {arm: sum(endpoints[index, arm] for index in indexes) for arm in plan["arms"]},
        "claims": {
            "question_generated": "OBSERVED_SYNTHETIC" if any(by_arm[index, "A"]["question_id"] for index in indexes)
            else "UNCONFIRMED",
            "question_changed_action": "OBSERVED_SYNTHETIC" if differences["B"] else "UNCONFIRMED",
            "question_action_changed_candidate_evidence": "OBSERVED_SYNTHETIC" if question_contribution else "UNCONFIRMED",
            "question_caused_new_candidate_generation": "UNCONFIRMED",
            "independent_validation": "OBSERVED_SYNTHETIC" if qualified["verified_rules"] else "UNCONFIRMED",
            "interventional_reuse": "OBSERVED_SYNTHETIC" if positive else "UNCONFIRMED",
            "natural_reuse": "NOT_MEASURED", "better_than_no_question": "UNCONFIRMED",
            "not_explained_by_random_or_direct_error": "UNCONFIRMED",
        },
        "power_planning": exact_power(),
    }


def evaluate(custody, stage):
    import numpy as np

    need(np.__version__ == "2.4.4", "independent evaluator runtime mismatch")
    plan, raw = custody["protocol"], custody["measure"]["result"]
    qualified = qualify(raw, plan, np)
    if stage == "qualify":
        return qualified
    need(fingerprint(qualified) == fingerprint(custody["qualify"]["result"]), "qualification receipt disagrees")
    rows = reuse_results(raw, qualified, custody["reuse"]["result"], plan, np)
    return {**summarize(qualified, rows, plan), "reuse_rows": rows,
            "raw_sha256": fingerprint(raw), "qualification_sha256": fingerprint(qualified),
            "reuse_sha256": fingerprint(custody["reuse"]["result"])}


if __name__ == "__main__":
    sys.path.insert(0, "/deps")
    request = json.loads(sys.stdin.readline())
    try:
        need(request in ({"command": "qualify"}, {"command": "replay"}), "invalid evaluator request")
        result = evaluate(json.loads(Path("/custody/input.json").read_bytes()), request["command"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        result = {"status": "INDEPENDENT_CHECK_MISMATCH", "verdict": "REJECT",
                  "mismatch": f"{type(exc).__name__}: {exc}", "scientific_promotion": False}
    print(json.dumps({"result": result, "cpu_ns": process_time_ns()}, allow_nan=False), flush=True)
