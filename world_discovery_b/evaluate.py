"""Independent scorer and replay auditor. Contains no learner or policy imports."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import psutil

from .record import canonical, digest, verified_records
from .worlds import World, stream


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def brier(p, truth):
    return (p - truth) ** 2


def log_loss(p, truth):
    return -truth * math.log(p) - (1 - truth) * math.log1p(-p)


def bernoulli(probabilities, count):
    return len(probabilities) == count and all(
        type(p) in (int, float) and 0 < p < 1 for p in probabilities
    )


def sign_margin(a, b, actual):
    return log_loss(a, actual) - log_loss(b, actual)


def arm_score(output, world, arm, contract, locks):
    tag = f"{world.world_id}.{arm}"
    path = output / f"{tag}.jsonl"
    receipt = read(output / f"{tag}.receipt.json")
    expected_sha = sha256(path.read_bytes()).hexdigest()
    require(locks[tag] == receipt["file_sha256"] == expected_sha, f"journal file hash: {tag}")
    chain = list(verified_records(path))
    count = contract["training_steps"]
    require(len(chain) == 2 + 3 * count, f"journal length: {tag}")
    require(chain[-1]["sha256"] == receipt["journal_tip"], f"journal tip: {tag}")
    require(chain[0]["kind"] == "initial" and chain[0]["payload"]["arm"] == arm, f"init: {tag}")
    require(receipt["training_actions"] == receipt["training_observations"] == count, f"budget: {tag}")
    require(receipt["worker_cpu_seconds"] <= contract["limits"]["worker_cpu_seconds"]
            and receipt["worker_peak_rss_bytes"] <= contract["limits"]["worker_peak_rss_bytes"],
            f"resource violation: {tag}")
    history = list(world.reset_context())
    questions, selected, online, next_update = [], [], [], []
    prior, refutation = None, None
    uniforms = stream(world.world_id, "disturbances-v1")
    order = world.warmup()
    for step, cue in enumerate(world.training_inputs(count)):
        lock, obs, change = chain[1 + 3 * step:4 + 3 * step]
        require([item["kind"] for item in (lock, obs, change)] ==
                ["prediction_lock", "observation", "revision"], f"causal chronology: {tag}:{step}")
        row, observation, revision = (item["payload"] for item in (lock, obs, change))
        require(all(item["step"] == step for item in (row, observation, revision))
                and observation["lock"] == revision["lock"] == lock["sha256"], f"paired chain: {tag}:{step}")
        context, action = row["context"], row["action"]
        require(context == [*cue, *history] and action in range(4), f"observable history: {tag}:{step}")
        forced = order[(step + step // 4) % 4] if step < contract["warmup_steps"] else None
        require(row["forced_action"] == forced and forced in (None, action), f"shared warmup: {tag}:{step}")
        require(bernoulli(row["predictions"], 4), f"valid pre-outcome predictions: {tag}:{step}")
        bit = observation["bit"]
        draw = uniforms.random()
        require(bit == world.outcome(context, action, draw), f"physical replay: {tag}:{step}")
        truth = world.probability(context, action)
        current = row["predictions"][action]
        selected.append(int(world.kind != "iid_null" and truth == 0.5))
        online.append({"brier": brier(current, bit), "excess_brier": brier(current, truth),
                       "log_loss": log_loss(current, bit)})

        update_gain = None
        if prior is not None:
            stale = row["before_previous_update"][action]
            update_gain = {"step": step, "expected": brier(stale, truth) - brier(current, truth),
                           "realized": brier(stale, bit) - brier(current, bit)}
            if forced is None:
                next_update.append(update_gain)

        question = row["question"]
        if question is not None:
            require(arm == "question" and forced is None and question["context"] == context
                    and question["action"] == action and question["parent_refutation_step"] == refutation,
                    f"question provenance: {tag}:{step}")
            first, second = question["models"]
            require(first != second and question["predictions"] ==
                    [row["members"][action][first], row["members"][action][second]],
                    f"question forecasts: {tag}:{step}")
            pa, pb = question["predictions"]
            alt = row["coverage_action"]
            qa, qb = (row["members"][alt][i] for i in (first, second))
            alt_truth = world.probability(context, alt)
            alt_outcome = world.outcome(context, alt, draw)
            actual_log_margin = sign_margin(pa, pb, bit)
            expect = sign_margin(pa, pb, truth)
            alt_expect = sign_margin(qa, qb, alt_truth)
            expected_contradiction = (pa if bit else 1 - pa) <= 0.25 and (pb if bit else 1 - pb) >= 0.5
            require(math.isclose(actual_log_margin, revision["log_bayes_factor_for_second"],
                                 rel_tol=1e-9, abs_tol=1e-12)
                    and expected_contradiction == revision["counterevidence"],
                    f"evidence replay: {tag}:{step}")
            old_pair, new_pair = revision["weights_before"], revision["weights_after"]
            log_odds_change = math.log(new_pair[second] / new_pair[first]) - math.log(
                old_pair[second] / old_pair[first])
            require(math.isclose(log_odds_change, actual_log_margin / 2, abs_tol=1e-10),
                    f"revision replay: {tag}:{step}")
            questions.append({
                "step": step, "prediction_lock": lock["sha256"], "selected": action,
                "same_state_ablated": alt, "same_state_generic": row["generic_action"],
                "action_changed_by_question": action != alt,
                "realized_pair_log_odds_second": actual_log_margin,
                "same_state_ablated_pair_log_odds_second": sign_margin(qa, qb, alt_outcome),
                "actual_observation": bit, "paired_counterfactual_observation": alt_outcome,
                "oracle_expected_pair_separation": abs(expect),
                "paired_ablated_expected_pair_separation": abs(alt_expect),
                "oracle_preferred_prediction_received_support": actual_log_margin * expect > 0,
                "counterevidence": expected_contradiction, "revision_log_odds_second": log_odds_change,
                "parent_refutation_step": refutation, "follow_up_gain": update_gain if refutation is not None else None,
            })
        else:
            require(not revision["counterevidence"], f"unattributed counterevidence: {tag}:{step}")
            if arm in ("question", "ablated") and forced is None:
                require(action == row["coverage_action"], f"coverage fallback: {tag}:{step}")
        refutation = step if revision["counterevidence"] else None
        prior, history = row, [action, bit]
    future = chain[-1]
    require(future["kind"] == "heldout_lock" and future["payload"]["contexts"] == world.future_inputs(),
            f"held-out prediction lock: {tag}")
    forecast = future["payload"]["forecasts"]
    require(sorted(map(int, forecast)) == contract["future_checkpoints"], f"readout checkpoints: {tag}")
    contexts = future["payload"]["contexts"]
    require(all(context[:2] == [1, 1] for context in contexts), f"held-out conjunction: {tag}")
    cases = [(context, action, world.probability(context, action))
             for context in contexts for action in range(4)]
    oracle = stream(world.world_id, "prospective-readout-v1")
    samples = [[int(oracle.random() < p) for _ in range(8)] for _, _, p in cases]
    heldout = {}
    for step, matrix in forecast.items():
        require(len(matrix) == len(contexts) and all(bernoulli(row, 4) for row in matrix),
                f"held-out matrix: {tag}:{step}")
        predictions = [p for row in matrix for p in row]
        point = list(zip(predictions, cases, samples))
        heldout[step] = {
            "excess_brier": mean(brier(pred, p) for pred, (_, _, p), _ in point),
            "brier": mean(brier(pred, bit) for pred, _, bits in point for bit in bits),
            "log_loss": mean(log_loss(pred, bit) for pred, _, bits in point for bit in bits),
            "correct_direction": (mean(int((pred > 0.5) == (p > 0.5)) if pred != 0.5 else 0.5
                                       for pred, (_, _, p), _ in point if p != 0.5)
                                  if world.kind != "iid_null" else None),
        }
    curve = [heldout[str(step)]["excess_brier"] for step in contract["future_checkpoints"]]
    follow_ups = [q["follow_up_gain"] for q in questions if q["follow_up_gain"] is not None]
    return {
        "arm": arm, "family": world.kind, "world_id": world.world_id, "heldout": heldout,
        "checkpoint_average_excess_brier": mean(curve),
        "heldout_gain_24_to_72": curve[1] - curve[-1],
        "mean_previous_update_gain": mean(x["expected"] for x in next_update),
        "online_brier": mean(x["brier"] for x in online),
        "noise_probe_fraction_post_warmup": (mean(selected[contract["warmup_steps"]:])
                                             if world.kind != "iid_null" else None),
        "questions": questions, "counterevidence_count": sum(q["counterevidence"] for q in questions),
        "questions_after_counterevidence": len(follow_ups),
        "nonpositive_followup_gain_steps": [x["step"] for x in follow_ups if x["expected"] <= 0],
        "resource": receipt, "final_storage": chain[-2]["payload"]["storage"],
        "heldout_lock": future["sha256"],
        "private_cases_after_lock": [
            {"context": context, "action": action, "p": p, "draws": bits}
            for (context, action, p), bits in zip(cases, samples)
        ],
    }


def mean_present(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def summarize(worlds, arms, final):
    families = {}
    comparisons = []
    counts = Counter()
    for ident, group in worlds.items():
        inquiry = group["question"]
        for arm in arms[1:]:
            control = group[arm]
            diff = control["heldout"][final]["excess_brier"] - inquiry["heldout"][final]["excess_brier"]
            comparisons.append({
                "world": ident, "family": inquiry["family"], "control": arm,
                "question_improvement": diff,
                "question_minus_control_cpu_seconds": inquiry["resource"]["worker_cpu_seconds"]
                - control["resource"]["worker_cpu_seconds"],
                "question_improvement_when_not_using_more_cpu": diff > 0 and
                inquiry["resource"]["worker_cpu_seconds"] <= control["resource"]["worker_cpu_seconds"],
            })
            if diff <= 0:
                counts[f"{arm}_matches_or_beats_question"] += 1
        for question in inquiry["questions"]:
            if not question["action_changed_by_question"]:
                counts["question_does_not_change_action"] += 1
            if question["follow_up_gain"] is not None and question["follow_up_gain"]["expected"] <= 0:
                counts["followup_question_no_prediction_gain"] += 1
        if inquiry["family"] == "iid_null" and inquiry["questions"]:
            counts["nonlearnable_world_with_questions"] += 1
    for family in sorted({group["question"]["family"] for group in worlds.values()}):
        families[family] = {}
        for arm in arms:
            rows = [g[arm] for g in worlds.values() if g[arm]["family"] == family]
            questions = [q for row in rows for q in row["questions"]]
            families[family][arm] = {
                "world_count": len(rows),
                "final_excess_brier": mean(r["heldout"][final]["excess_brier"] for r in rows),
                "final_observed_brier": mean(r["heldout"][final]["brier"] for r in rows),
                "final_log_loss": mean(r["heldout"][final]["log_loss"] for r in rows),
                "final_direction_accuracy": mean_present(r["heldout"][final]["correct_direction"] for r in rows),
                "checkpoint_average_excess_brier": mean(r["checkpoint_average_excess_brier"] for r in rows),
                "heldout_gain_24_to_72": mean(r["heldout_gain_24_to_72"] for r in rows),
                "mean_previous_update_gain": mean(r["mean_previous_update_gain"] for r in rows),
                "post_warmup_noise_fraction": mean_present(r["noise_probe_fraction_post_warmup"] for r in rows),
                "question_count": len(questions),
                "actions_changed_by_question": sum(q["action_changed_by_question"] for q in questions),
                "pair_support_aligned_with_oracle": sum(q["oracle_preferred_prediction_received_support"]
                                                        for q in questions),
                "counterevidence_count": sum(r["counterevidence_count"] for r in rows),
                "linked_followups": sum(r["questions_after_counterevidence"] for r in rows),
                "followup_no_expected_gain": sum(len(r["nonpositive_followup_gain_steps"]) for r in rows),
                "mean_world_pair_separation_gain": mean_present(
                    mean(q["oracle_expected_pair_separation"] - q["paired_ablated_expected_pair_separation"]
                         for q in row["questions"]) if row["questions"] else None for row in rows),
                "worker_cpu_seconds": sum(r["resource"]["worker_cpu_seconds"] for r in rows),
                "worker_peak_rss_bytes": max(r["resource"]["worker_peak_rss_bytes"] for r in rows),
            }
    return families, comparisons, dict(counts)


def main(output):
    start = time.process_time()
    manifest = read(output / "manifest.json")
    collection = read(output / "collection.json")
    require(digest(manifest) == collection["manifest_sha256"] and collection["status"] == "COLLECTED",
            "collection seal absent or mismatched")
    for name, expected in manifest["sha256"].items():
        require(sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == expected,
                f"source pin mismatch: {name}")
    contract = manifest["contract"]
    require(contract["stage"] == "DEVELOPMENT_ONLY", "independent confirmation disabled")
    require(contract == read(Path(__file__).with_name("contract.json")), "contract bytes mismatch")
    arms = contract["arms"]
    worlds = {}
    for family, ident in manifest["independent_units"]:
        require(ident not in worlds and ident in contract["development_ids"][family], "world unit mismatch")
        world = World.generate(family, ident)
        worlds[ident] = {arm: arm_score(output, world, arm, contract, collection["journals"]) for arm in arms}
    require(len(worlds) == sum(map(len, contract["development_ids"].values()))
            and len(collection["journals"]) == len(worlds) * len(arms), "missing or extraneous arm")
    families, comparisons, counts = summarize(worlds, arms, str(contract["training_steps"]))
    result = {"status": "DEV_TESTED", "confirmation": contract["confirmation"],
              "independent_worlds": len(worlds), "families": families,
              "paired_world_contrasts": comparisons, "counterevidence_counts": counts, "worlds": worlds,
              "resource": {"training_actions": sum(
                  row["resource"]["training_actions"] for group in worlds.values() for row in group.values()),
                  "evaluator_cpu_seconds": time.process_time() - start,
                  "evaluator_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
                  "heldout_unique_outcome_draws": len(worlds) * 4 * 8 * 8}}
    with (output / "evaluation.json").open("xb") as target:
        target.write(canonical(result) + b"\n")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m world_discovery_b.evaluate COLLECTED_ATTEMPT_DIRECTORY")
    result = main(Path(sys.argv[1]).resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "independent_worlds", "counterevidence_counts", "resource")}, indent=2))
