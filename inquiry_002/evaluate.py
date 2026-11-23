"""Read-only replay of development journals, followed by a separate held-out scoring step."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import psutil

from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .evidence import assess, loss
from .run import source_bytes
from .world import World


ROOT = Path(__file__).resolve().parent.parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def brier(p, y):
    return (p-y)**2


def valid(values, n):
    return len(values) == n and all(type(p) in (int, float) and 0 < p < 1 for p in values)


def avg(values):
    values = list(values)
    return mean(values) if values else None


def panel_score(probabilities, oracle, outcomes):
    return {"brier": mean(brier(p, bit) for p, bits in zip(probabilities, outcomes) for bit in bits),
            "log_loss": mean(loss(p, bit) for p, bits in zip(probabilities, outcomes) for bit in bits),
            "expected_excess_brier": mean(brier(p, truth) for p, truth in zip(probabilities, oracle)),
            "expected_log_loss": mean(loss(p, truth) for p, truth in zip(probabilities, oracle))}


def scoped_score(plan, review, world, settings, draws, threshold):
    action = plan["action"]
    oracle = [world.probability(x, action) for x in plan["contexts"]]
    realized = [[world.observe(x, action, settings) for _ in range(draws)] for x in plan["contexts"]]
    contrast = [p[0] - p[1] for p in plan["predictions"]]
    true_gap = oracle[0] - oracle[1]
    effect = abs(true_gap) >= threshold["oracle_min_effect"]
    adequacy = [effect and gap * true_gap > 0 and max(abs(p - truth) for p, truth in zip(row, oracle))
                <= threshold["oracle_bad_calibration"] for gap, row in zip(contrast, plan["predictions"])]
    oracle_risks = [mean(loss(p, truth) for p, truth in zip(row, oracle)) for row in plan["predictions"]]
    winner = plan["models"].index(review["winner"]) if review["winner"] is not None else None
    accepted = winner is not None
    revision = review["verdict"] == "REVISE"
    return {
        "oracle": oracle, "independent_scope_draws": realized, "has_oracle_effect": effect,
        "adequate_locked_candidates": adequacy, "oracle_log_losses_for_candidates": oracle_risks,
        "false_structural_approval": accepted and (not effect or true_gap * contrast[winner] <= 0),
        "bad_calibration_approval": accepted and not adequacy[winner],
        "wrong_rejection": revision and oracle_risks[0] <= oracle_risks[1] + 1e-12,
        "correct_rejection": revision and oracle_risks[0] > oracle_risks[1] + 1e-12,
        "before_gate": panel_score(review["before"], oracle, realized),
        "after_gate": panel_score(review["after"], oracle, realized),
    }


def score_arm(output, world, arm, contract, seals):
    tag = f"{world.ident}.{arm}"
    file = output / f"{tag}.jsonl"
    resource = read(output / f"{tag}.resource.json")
    require(sha256(file.read_bytes()).hexdigest() == seals[tag] == resource["journal_sha256"],
            f"journal checksum: {tag}")
    records = iter(verified_records(file))

    def take(kind):
        record = next(records)
        require(record["kind"] == kind, f"ledger order for {tag}: {kind}")
        return record["payload"], record["sha256"]

    initial, _ = take("init")
    require(initial["arm"] == arm and initial["world"] == world.ident
            and initial["storage"]["cells_used"] == 0, f"cold start: {tag}")
    settings = stream(world.ident, "ri2-develop-setup")
    outcomes = stream(world.ident, "ri2-develop-probe")
    scope_rng = stream(world.ident, "ri2-post-lock-scope-audit")
    journal_shape, blocks, followups = [], [], []
    known = set()
    probes = setups = repeats = matched = noise = question_alloc = question_noise = 0
    block_size = contract["trials_per_block"]
    warmup = contract["warmup_blocks"]
    parent = None
    last_offset = [0.0] * 11
    for block in range(contract["blocks"]):
        plan = theory = None
        repeats_in_block, samples = [], []
        for trial in range(block_size):
            setup, setup_hash = take("setup_intent")
            measured, _ = take("setup_observation")
            repeated = plan is not None and plan["repeat"] is not None
            intended = plan["repeat"]["contexts"][trial % 2] if repeated else None
            require((setup["block"], setup["trial"], setup["request"], setup["action_cost"]) ==
                    (block, trial, intended, 1) and measured["setup_lock"] == setup_hash,
                    f"setup chronology: {tag}:{block}:{trial}")
            require(intended is None or tuple(intended) in known, f"unobserved repeat request: {tag}")
            context = measured["context"]
            require(context == world.setup(intended, settings), f"setup replay: {tag}:{block}:{trial}")
            setups += 1
            known.add(tuple(context))
            if trial == 0:
                plan, theory = take("theory_lock")
                require(plan["block"] == block and plan["anchor"] == context, f"theory scope: {tag}")
                require(not plan["question_used"] or
                        (arm in ("Q-R", "Q-U") and plan["question"] is not None), f"question route: {tag}")
                if arm in ("A-R", "Q−"):
                    require(plan["raw_question"] is None and plan["question"] is None, f"question removal: {tag}")
                repeat_plan = plan["repeat"]
                if repeat_plan is not None:
                    require(arm in contract["repeat_arms"] and block >= warmup
                            and repeat_plan["contexts"][0] == context
                            and repeat_plan["contexts"][1] != context
                            and tuple(repeat_plan["contexts"][1]) in known
                            and repeat_plan["action"] == plan["first_action"]
                            and repeat_plan["models"][0] != repeat_plan["models"][1]
                            and all(valid(row, 2) for row in repeat_plan["predictions"]),
                            f"repeat theory: {tag}:{block}")
                    if plan["question_used"]:
                        require(repeat_plan["models"] == plan["question"]["models"],
                                f"question candidates routed: {tag}:{block}")
            prediction, lock = take("prediction_lock")
            observed, _ = take("probe_observation")
            require(observed["prediction_lock"] == lock and prediction["context"] == context
                    and prediction["theory"] == theory and prediction["action_cost"] == 1
                    and (prediction["block"], prediction["trial"]) == (block, trial)
                    and valid([prediction["current_p"]], 1), f"prospective lock: {tag}")
            action = prediction["action"]
            bit = observed["bit"]
            require(action in range(4) and bit == world.observe(context, action, outcomes), f"probe replay: {tag}")
            probes += 1
            if block < warmup:
                require(action == trial % 4, f"common warmup: {tag}")
            if block >= warmup and trial == 0:
                expected = (plan["question"]["action"] if plan["question_used"]
                            else plan["coverage"] if arm == "Q−" else plan["active"])
                require(action == expected == plan["first_action"], f"first action causal route: {tag}")
            condition = trial % 2 if plan["repeat"] is not None else None
            match = condition is not None and plan["repeat"]["contexts"][condition] == context
            require(prediction["condition"] == condition and prediction["match"] == match and
                    prediction["fixed_pair_p"] == ([r[condition] for r in plan["repeat"]["predictions"]]
                                                     if match else None),
                    f"repeat predictions differ from theory: {tag}:{block}:{trial}")
            if condition is not None:
                require(action == plan["repeat"]["action"], f"repeat action: {tag}")
            if intended is not None:
                repeats += 1
                matched += int(match)
                repeats_in_block.append({"requested": intended, "realized": context, "match": match, "lock": lock})
            samples.append({"condition": condition, "matched": match, "bit": bit})
            truth = world.probability(context, action)
            if block >= warmup:
                noise += int(truth == 0.5)
            if plan["question_used"] and (trial == 0 or condition is not None):
                question_alloc += 1
                question_noise += int(truth == 0.5)
            if trial == 0 and plan["followup"] is not None:
                link = plan["followup"]
                require(parent is not None and link["parent_block"] == parent["block"]
                        and link["parent_verdict"] == parent["verdict"], f"followup: {tag}")
                before, after = (link[f"same_action_{route}_revision_p"] for route in ("without", "with"))
                followups.append({**link, "block": block, "prediction_lock": lock, "bit": bit,
                                  "oracle": truth, "gain_expected_brier": brier(before, truth) - brier(after, truth),
                                  "gain_observed_brier": brier(before, bit) - brier(after, bit),
                                  "gain_expected_log_loss": loss(before, truth) - loss(after, truth)})
            journal_shape.append([context, action, prediction["current_p"], prediction["fixed_pair_p"], bit])
        review, _ = take("revision")
        require(review["block"] == block and review["theory"] == theory, f"revision link: {tag}")
        scope = None
        if plan["repeat"] is not None:
            expected = assess(plan["repeat"], samples, contract["gate"])
            require(all(review[key] == value for key, value in expected.items()), f"gate replay: {tag}:{block}")
            derived = last_offset.copy()
            if expected["winner"] is not None:
                derived[expected["winner"]] += min(contract["gate"]["max_weight_adjustment"], expected["ll_delta"])
            require(derived == review["adjustment"], f"revision weight: {tag}")
            if expected["verdict"] == "ABSTAIN":
                require(review["before"] == review["after"], f"abstention changed locked knowledge: {tag}")
            scope = scoped_score(plan["repeat"], review, world, scope_rng, contract["holdout_draws"],
                                 contract["diagnostics"])
        else:
            require(review["verdict"] in ("NOT_TESTED", "ABSTAIN") and review["adjustment"] == last_offset,
                    f"unscheduled revision: {tag}")
        last_offset = review["adjustment"]
        parent = review if review["verdict"] in ("APPROVE", "REVISE") else None
        blocks.append({"plan": plan, "revision": review, "scope": scope, "repeats": repeats_in_block})
        journal_shape.append([plan["repeat"], {key: value for key, value in review.items() if key != "theory"}])
    pending, tail = take("heldout_lock")
    require(next(records, None) is None and tail == resource["terminal_hash"], f"terminal lock: {tag}")
    require(pending["contexts"] == world.readout_inputs() and not known.intersection(map(tuple, pending["contexts"])),
            f"unseen evaluation grid: {tag}")
    require(set(map(int, pending["forecasts"])) == set(contract["checkpoints"]), f"checkpoint pin: {tag}")
    require(setups == probes == resource["setup_actions"] == resource["probe_actions"]
            == resource["setup_observations"] == resource["probe_outcomes"] ==
            contract["blocks"] * block_size and repeats == resource["repeat_setup_attempts"]
            and matched == resource["matched_repeat_setups"], f"actual budget replay: {tag}")
    require(resource["worker_cpu_seconds"] <= contract["limits"]["worker_cpu_seconds"]
            and resource["worker_peak_rss_bytes"] <= contract["limits"]["worker_peak_rss_bytes"],
            f"resource limit: {tag}")
    heldout = stream(world.ident, "ri2-post-lock-heldout")
    cases = [(context, action) for context in pending["contexts"] for action in range(4)]
    oracle = [world.probability(x, a) for x, a in cases]
    realized = [[world.observe(x, a, heldout) for _ in range(contract["holdout_draws"])] for x, a in cases]
    panels = {}
    for step, matrix in pending["forecasts"].items():
        require(len(matrix) * 4 == len(cases) and all(valid(row, 4) for row in matrix), f"heldout: {tag}")
        panels[step] = panel_score([p for row in matrix for p in row], oracle, realized)
    return {"family": world.family, "arm": arm, "world": world.ident, "panels": panels,
            "heldout_truth": [{"context": x, "action": a, "probability": p, "draws": bits}
                              for (x, a), p, bits in zip(cases, oracle, realized)],
            "blocks": blocks, "followups": followups, "noise_probes_after_warmup": noise,
            "probes_allocated_by_question": question_alloc, "noise_probes_allocated_by_question": question_noise,
            "effective_policy_sha256": digest(journal_shape), "resource": resource,
            "storage": blocks[-1]["revision"]["storage"], "heldout_lock": tail}


def aggregate(rows, end, mid):
    blocks = [b for r in rows for b in r["blocks"]]
    plans = [b["plan"] for b in blocks]
    tested = [b for b in blocks if b["scope"] is not None]
    scopes = [b["scope"] for b in tested]
    corrected = [q for r in rows for q in r["followups"]]
    reasons = Counter(b["revision"]["reason"] for b in tested if b["revision"]["verdict"] == "ABSTAIN")
    def gather(key):
        return sum(r["resource"][key] for r in rows)
    return {
        "n_worlds": len(rows), "final_brier": avg(r["panels"][end]["brier"] for r in rows),
        "final_log_loss": avg(r["panels"][end]["log_loss"] for r in rows),
        "final_expected_excess_brier": avg(r["panels"][end]["expected_excess_brier"] for r in rows),
        "brier_gain_mid_to_final": avg(r["panels"][mid]["brier"]-r["panels"][end]["brier"] for r in rows),
        "log_gain_mid_to_final": avg(r["panels"][mid]["log_loss"]-r["panels"][end]["log_loss"] for r in rows),
        "raw_questions": sum(p["raw_question"] is not None for p in plans),
        "eligible_questions": sum(p["question"] is not None for p in plans),
        "questions_used": sum(p["question_used"] for p in plans),
        "question_changed_first_action": sum(p["question_used"] and p["first_action"] != p["active"] for p in plans),
        "probes_allocated_by_question": sum(r["probes_allocated_by_question"] for r in rows),
        "noise_probes_allocated_by_question": sum(r["noise_probes_allocated_by_question"] for r in rows),
        "noise_probes_after_warmup": sum(r["noise_probes_after_warmup"] for r in rows),
        "repeat_blocks": len(tested), "fully_reproduced_blocks": len(tested)-reasons["UNREPRODUCIBLE_CONDITION"],
        "verdicts": dict(Counter(b["revision"]["verdict"] for b in tested)),
        "abstain_reasons": dict(reasons),
        "oracle_effect_scopes": sum(s["has_oracle_effect"] for s in scopes),
        "no_adequate_candidate_on_effect": sum(s["has_oracle_effect"] and not any(s["adequate_locked_candidates"])
                                              for s in scopes),
        "abstained_with_effect_and_adequate_candidate": sum(
            b["revision"]["verdict"] == "ABSTAIN" and any(b["scope"]["adequate_locked_candidates"])
            for b in tested),
        "false_structural_approvals": sum(s["false_structural_approval"] for s in scopes),
        "bad_calibration_approvals": sum(s["bad_calibration_approval"] for s in scopes),
        "wrong_rejections": sum(s["wrong_rejection"] for s in scopes),
        "correct_rejections": sum(s["correct_rejection"] for s in scopes),
        "mean_scoped_gate_brier_gain": avg(s["before_gate"]["brier"]-s["after_gate"]["brier"] for s in scopes),
        "mean_scoped_gate_log_gain": avg(s["before_gate"]["log_loss"]-s["after_gate"]["log_loss"] for s in scopes),
        "confirmed_followups": len(corrected), "followup_question_changed": sum(q["question_changed"] for q in corrected),
        "nonpositive_followup_expected_brier": sum(q["gain_expected_brier"] <= 0 for q in corrected),
        "mean_followup_expected_brier_gain": avg(q["gain_expected_brier"] for q in corrected),
        "setup_actions": gather("setup_actions"), "probe_actions": gather("probe_actions"),
        "repeat_setup_attempts": gather("repeat_setup_attempts"),
        "matched_repeat_setups": gather("matched_repeat_setups"),
        "worker_cpu_seconds": gather("worker_cpu_seconds"),
        "worker_peak_rss_bytes": max(r["resource"]["worker_peak_rss_bytes"] for r in rows),
    }


def main(output):
    manifest = read(output / "manifest.json")
    seal = read(output / "collection.json")
    start = time.process_time()
    require(seal["status"] == "COLLECTED" and seal["manifest_sha256"] == digest(manifest), "collection seal")
    require(all(sha256(source_bytes(ROOT / path)).hexdigest() == checksum
                for path, checksum in manifest["sha256"].items()), "collector source mismatch")
    contract = manifest["contract"]
    require(contract == read(ROOT / "inquiry_002/contract.json") and contract["stage"] == "DEVELOPMENT_ONLY",
            "development contract mismatch")
    rows, pairs, summaries, placebo = {}, [], {}, {}
    end, mid = str(contract["blocks"]), str(contract["checkpoints"][-2])
    for family, identities in contract["families"].items():
        for ident in identities:
            require(ident not in rows, "independent world already seen")
            world = World.generate(family, ident)
            group = {arm: score_arm(output, world, arm, contract, seal["journal_sha256"]) for arm in contract["arms"]}
            rows[ident] = group
            placebo[ident] = group["A-R"]["effective_policy_sha256"] == group["Q-P"]["effective_policy_sha256"]
            base = group["Q-R"]
            for arm in contract["arms"][1:]:
                alt = group[arm]
                d = {score: alt["panels"][end][score] - base["panels"][end][score]
                     for score in ("brier", "log_loss", "expected_excess_brier")}
                added_cpu = base["resource"]["worker_cpu_seconds"] - alt["resource"]["worker_cpu_seconds"]
                pairs.append({"world": ident, "family": family, "control": arm, "improvement": d,
                              "extra_worker_cpu_seconds": added_cpu,
                              "improves_both_at_no_more_cpu": d["brier"]>0 and d["log_loss"]>0 and added_cpu<=0})
        summaries[family] = {arm: aggregate([rows[i][arm] for i in identities], end, mid)
                             for arm in contract["arms"]}
    require(len(seal["journal_sha256"]) == len(rows)*len(contract["arms"]) and all(placebo.values()),
            "incomplete cohort or active and placebo routes diverged")
    result = {"stage": "DEV_TESTED", "independent_worlds": len(rows), "families": summaries, "worlds": rows,
              "placebo_active_trajectory_equal": placebo, "paired_world_effects": pairs,
              "evaluator_cpu_seconds": time.process_time()-start,
              "evaluator_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None)}
    write_new(output / "evaluation.json", result)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_002.evaluate COLLECTED_ATTEMPT")
    result = main(Path(sys.argv[1]).resolve())
    print(json.dumps({key: result[key] for key in ("stage", "independent_worlds", "evaluator_cpu_seconds")}))
