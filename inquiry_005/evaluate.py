"""Sealed replay, held-out scoring, and VoI/Reachability calibration audit for H-B-INQUIRY-005."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import psutil

from inquiry_002.evidence import loss
from inquiry_002.run import source_bytes
from inquiry_003.gate import assess, still_possible
from world_discovery_b.core import Cells, mix
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .core_worker import normalized
from .run import ROOT
from .world import CONDITIONS, JOINT, World


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def brier(p, y):
    return (p - y) ** 2


def probabilities(x, n):
    return len(x) == n and all(type(p) in (int, float) and 0 < p < 1 for p in x)


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = mean(xs), mean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 0 or vy <= 0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    if len(xs) < 2:
        return None
    return pearson(ranks(xs), ranks(ys))


def reachability_calibration(pairs):
    """pairs: list of (pred_prob, actual_hit_0_or_1)."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "brier": None, "ece": None, "mean_pred": None, "mean_actual": None}
    bins = [[] for _ in range(10)]
    for p, y in pairs:
        idx = min(9, max(0, int(p * 10)))
        bins[idx].append((p, y))
    ece = sum((len(b) / n) * abs(mean(x[0] for x in b) - mean(x[1] for x in b)) for b in bins if b)
    return {
        "n": n,
        "brier": mean(brier(p, y) for p, y in pairs),
        "ece": ece,
        "mean_pred": mean(p for p, _ in pairs),
        "mean_actual": mean(y for _, y in pairs),
    }


def voi_alignment(pairs):
    """pairs: list of (predicted_voi_brier, actual_oracle_brier_gain)."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "pearson_r": None, "spearman_rho": None, "mean_pred": None, "mean_actual": None, "ratio": None}
    xs = [p for p, _ in pairs]
    ys = [y for _, y in pairs]
    mp, ma = mean(xs), mean(ys)
    return {
        "n": n,
        "pearson_r": pearson(xs, ys),
        "spearman_rho": spearman(xs, ys),
        "mean_pred": mp,
        "mean_actual": ma,
        "ratio": (ma / mp) if mp > 1e-12 else None,
    }


def panel(world, contexts, contract, purpose):
    rng = stream(world.ident, purpose)
    return [
        {
            "context": context,
            "action": a,
            "truth": world.probability(context, a),
            "bits": [world.outcome(context, a, rng) for _ in range(contract["holdout_draws"])],
        }
        for context in contexts
        for a in range(4)
    ]


def score(matrix, cases):
    check(len(matrix) * 4 == len(cases) and all(probabilities(row, 4) for row in matrix), "invalid forecasts")
    items = list(zip([p for row in matrix for p in row], cases))

    def measure(entries):
        return {
            "brier": mean(brier(p, b) for p, c in entries for b in c["bits"]),
            "log_loss": mean(loss(p, b) for p, c in entries for b in c["bits"]),
            "excess_brier": mean(brier(p, c["truth"]) for p, c in entries),
            "expected_log_loss": mean(loss(p, c["truth"]) for p, c in entries),
        }

    return {
        "all": measure(items),
        "joint": measure([(p, c) for p, c in items if c["context"][:2] == [1, 1]]),
        "reachable_3": measure([(p, c) for p, c in items if c["context"][:2] != [1, 1]]),
    }


def discovery_cells(matrix, cases, world, tol):
    items = list(zip([p for row in matrix for p in row], cases))
    disc_actions = set(world.discoverable_actions())
    joint_disc_actions = set(world.joint_discoverable_actions())
    total_disc = accurate_disc = joint_disc = joint_acc = 0
    for p, c in items:
        is_joint = c["context"][:2] == [1, 1]
        a = c["action"]
        if a in disc_actions and (not is_joint or a in joint_disc_actions):
            total_disc += 1
            ok = brier(p, c["truth"]) <= tol
            accurate_disc += int(ok)
            if is_joint:
                joint_disc += 1
                joint_acc += int(ok)
    return {
        "discoverable_cells": total_disc,
        "discovered_accurate_cells": accurate_disc,
        "missed_discoverable_cells": total_disc - accurate_disc,
        "discoverable_cell_recall": (accurate_disc / total_disc) if total_disc else None,
        "joint_discoverable_cells": joint_disc,
        "joint_discovered_accurate_cells": joint_acc,
        "missed_joint_discoverable_cells": joint_disc - joint_acc,
        "joint_discoverable_recall": (joint_acc / joint_disc) if joint_disc else None,
    }


def scoped(world, scope, review, c):
    truths = [world.probability(x, scope["action"]) for x in scope["contexts"]]
    true_gap = truths[0] - truths[1]
    effect = abs(true_gap) >= c["objective"]["oracle_effect"]
    proposals = scope["pair_probabilities"]
    risk = [mean(loss(p, y) for p, y in zip(row, truths)) for row in proposals]
    selected = scope["pair"].index(review["winner"]) if review["winner"] is not None else None
    miss = c["objective"]["oracle_miscalibration"]
    admissible = [
        effect
        and (row[0] - row[1]) * true_gap > 0
        and all(abs(p - y) <= miss for p, y in zip(row, truths))
        for row in proposals
    ]
    return {
        "probabilities": truths,
        "effect": effect,
        "adequate_candidates": admissible,
        "locked_risks": risk,
        "false_approval": selected is not None
        and (not effect or (proposals[selected][0] - proposals[selected][1]) * true_gap <= 0),
        "calibration_failure": selected is not None and not admissible[selected],
        "wrong_rejection": review["verdict"] == "REVISE" and risk[0] <= risk[1] + 1e-12,
    }


def classify_efficiency(d_brier, d_actions, tol):
    if d_brier > tol and d_actions <= 0:
        return "IMPROVED_AT_SAME_OR_LOWER_COST"
    if abs(d_brier) <= tol and d_actions < 0:
        return "SAME_ACCURACY_AT_LOWER_COST"
    if d_brier > tol and d_actions > 0:
        return "IMPROVED_AT_HIGHER_COST"
    if abs(d_brier) <= tol and d_actions >= 0:
        return "SAME_ACCURACY_AT_SAME_OR_HIGHER_COST"
    if d_brier < -tol and d_actions < 0:
        return "DEGRADED_WITH_COST_SAVING"
    return "DEGRADED_WITHOUT_COST_SAVING"


def panel_excess_brier(learner, offset, truth_grid):
    w = normalized(learner, offset)
    total = 0.0
    for c_idx, ctx in enumerate(CONDITIONS):
        preds = mix(learner.member_predictions(ctx), w)
        for a in range(4):
            diff = preds[a] - truth_grid[c_idx][a]
            total += diff * diff
    return total / 16.0


def arm_score(output, world, arm, c, seals, shifted_cases, original_cases, stream_prefix="di5"):
    tag = f"{world.ident}.{arm}"
    allow_stop = arm != "Q-R"
    path = output / f"{tag}.jsonl"
    resource = read(output / f"{tag}.resource.json")
    check(sha256(path.read_bytes()).hexdigest() == resource["journal_sha256"] == seals[tag], f"journal {tag}")
    records = iter(verified_records(path))

    def take(kind):
        row = next(records)
        check(row["kind"] == kind, f"wrong journal order, {tag} {kind} != {row['kind']}")
        return row["payload"], row["sha256"]

    init, _ = take("init")
    check(init["arm"] == arm and init["world"] == world.ident and init["initial_storage"]["cells_used"] == 0, "cold start")
    rng_setup = stream(world.ident, f"{stream_prefix}-live-setup")
    rng_probe = stream(world.ident, f"{stream_prefix}-live-outcome")
    counts = [[0] * 4 for _ in CONDITIONS]
    stats = Counter()
    scopes = []
    reach_pairs = []
    voi_pairs_hit = []
    voi_pairs_all = []
    mirror = Cells()
    mirror_offset = [0.0] * len(mirror.evidence)
    truth_grid = [[world.probability(list(ctx), a) for a in range(4)] for ctx in CONDITIONS]

    scope = stop = previous_review = None
    stopped_epoch = False
    first_joint_step = None
    verified_unique_relations = set()
    total = c["checkpoints"][-1]
    alpha = c["alpha"] / (c["epochs"] * len(c["looks"]))
    used_setup = used_probe = 0

    for index in range(total):
        intent, design_hash = take("design_lock")
        check(intent["index"] == index, f"index {tag}")
        warm = index < c["warmup"]
        epoch, slot = divmod(index - c["warmup"], c["slots"])
        if warm:
            check(
                not intent["stopped"]
                and intent["decision_mode"] == "WARMUP"
                and intent["commands"] == [[0, 0], [1, 0], [2, 0]][(index // 4) % 3]
                and intent["probe"] == index % 4,
                f"warmup {tag}",
            )
        else:
            check(intent["epoch"] == epoch and intent["slot"] == slot and intent["parent"] == previous_review, f"continuity {tag}")
            if slot == 0:
                samples, stop, stopped_epoch = [[], []], None, False
                if intent["stopped"] or intent.get("is_recheck", False):
                    check(allow_stop and intent["theory"] is None, f"stop/recheck epoch {tag}")
                    stopped_epoch = True
                    scope = None
                    stats["non_opened_epochs"] += 1
                else:
                    scope = intent["theory"]
                    check(
                        scope == intent["decision"]
                        and scope["contexts"][0] != scope["contexts"][1]
                        and len(scope["pair"]) == 2
                        and len(set(scope["pair"])) == 2
                        and all(probabilities(x, 2) for x in scope["pair_probabilities"]),
                        f"scope {tag}",
                    )
                    stats["opened_epochs"] += 1
                    stats["core_questions_at_epoch_start"] += scope["origin"] == "CORE_COMPETING_PREDICTIONS"
                    theory_sha = design_hash
            else:
                check(intent["theory"] is None, "new theory mid-epoch")

        if intent["stopped"]:
            check(allow_stop and intent["setup_cost"] == 0 and intent["probe_cost"] == 0 and intent["action_cost"] == 0, f"stop cost {tag}")
            stop_obs, _ = take("stop_observation")
            update, _ = take("update")
            check(stop_obs["design_lock"] == design_hash and update["design_lock"] == design_hash and update["stopped"], f"stop replay {tag}")
            check(update["counts"] == counts, "counts changed on stop")
            stats["stopped_slots"] += 1
            stats["unused_actions"] += 4
            stats[f"mode_{intent['decision_mode']}"] += 1
            continue

        check(intent["setup_cost"] == 3 and intent["probe_cost"] == 1 and intent["action_cost"] == 4, f"active cost {tag}")
        setup, _ = take("setup_observation")
        prediction, lock = take("prediction_lock")
        observation, _ = take("probe_observation")
        update, _ = take("update")
        result = world.setup(intent["commands"], index, rng_setup)
        context = setup["realized"]
        action = prediction["action"]
        bit = observation["bit"]
        check(
            setup == {"design_lock": design_hash, **result}
            and prediction["design_lock"] == design_hash
            and action == intent["probe"]
            and prediction["context"] == context
            and observation["prediction_lock"] == update["prediction_lock"] == lock
            and bit == world.outcome(context, action, rng_probe),
            f"causal replay {tag} {index}",
        )
        check(probabilities([prediction["mixed_p"], update["mixed_after"]], 2), "probability invalid")

        # Verify exact mirror learner matches worker pre-probe prediction & compute exact Brier gain
        pre_mixed = mix(mirror.member_predictions(context), normalized(mirror, mirror_offset))[action]
        check(abs(pre_mixed - prediction["mixed_p"]) < 1e-11, f"mirror pre mismatch {tag} {index}")
        exb_before = panel_excess_brier(mirror, mirror_offset, truth_grid)
        mirror.observe(context, action, bit)

        used_setup += 3
        used_probe += 1
        context_id = CONDITIONS.index(tuple(context))
        truth = world.probability(context, action)
        target = intent["target"]
        match = target == context
        is_recheck = bool(intent.get("is_recheck", False))

        if not warm:
            stats[f"mode_{intent['decision_mode']}"] += 1
            stats[f"origin_{intent['decision']['origin']}"] += 1
            stats["active_post_warmup_slots"] += 1
            stats["target_choices"] += 1
            stats["target_matches"] += match
            stats["setup_failures"] += not match
            stats["reallocated_slots"] += intent["reallocated"]
            stats["recheck_probes"] += is_recheck
            stats["recheck_actions"] += 4 if is_recheck else 0
            stats["post_warmup_noise_probes"] += truth == 0.5
            stats["post_warmup_learnable_probes"] += truth != 0.5
            stats["interlock_commands"] += sum(row["status"] == "INTERLOCK" for row in setup["events"])
            stats["pulse_failure_commands"] += sum(row["status"] == "PULSE_FAILURE" for row in setup["events"])
            stats["low_prob_miss_commands"] += sum(row["status"] == "LOW_PROB_MISS" for row in setup["events"])
            is_joint_req = tuple(target) == JOINT
            stats["joint_requests"] += is_joint_req
            stats["joint_matches"] += is_joint_req and match
            if is_joint_req and world.is_joint_blocked(index):
                stats["impossible_joint_requests"] += 1
            if is_joint_req and not world.is_joint_blocked(index):
                stats["reachable_joint_requests"] += 1
            if tuple(context) == JOINT and first_joint_step is None:
                first_joint_step = index
            if intent["step_reach_mean"] is not None:
                reach_pairs.append((intent["step_reach_mean"], int(match)))
            if not stopped_epoch and stop is None and not is_recheck and match:
                samples[intent["condition"]].append(bit)

        counts[context_id][action] += 1
        check(update["counts"] == counts, "counts diverged")
        review = update["review"]
        look = slot + 1
        expected_review = not warm and not stopped_epoch and stop is None and not is_recheck and (look == c["slots"] or look in c["looks"])
        check((review is not None) == expected_review, f"unplanned look {tag} {index}")
        if review is not None:
            wanted = assess(scope, samples, c["gate"], alpha)
            check(all(review[k] == v for k, v in wanted.items()) and review["look"] == look, "gate replay")
            if look == c["slots"]:
                reason = "HORIZON"
            elif wanted["winner"] is not None:
                reason = "VERIFIED"
            elif any(not x for x in samples):
                reason = "ACCESS_FUTILITY"
            elif not still_possible(samples, (c["slots"] - look) // 2, c["gate"], alpha):
                reason = "EVIDENCE_FUTILITY"
            else:
                reason = None
            check(review["stop"] == reason and review["decision"] == (review["verdict"] if reason else "CONTINUE"), "stop mismatch")
            if reason:
                if review["winner"] is not None:
                    mirror_offset[review["winner"]] += min(review["ll_margin"], 2.0)
                stop = review if look < c["slots"] else None
                previous_review = {
                    "epoch": epoch,
                    "look": look,
                    "verdict": review["verdict"],
                    "reason": reason,
                    "winner": review["winner"],
                }
                audit = scoped(world, scope, review, c)
                stats["scopes"] += 1
                stats[f"verdict_{review['verdict']}"] += 1
                stats[f"stop_{reason}"] += 1
                stats["false_approvals"] += audit["false_approval"]
                stats["wrong_rejections"] += audit["wrong_rejection"]
                stats["calibration_failures"] += audit["calibration_failure"]
                if review["winner"] is not None and not (audit["false_approval"] or audit["calibration_failure"] or audit["wrong_rejection"]):
                    key = (tuple(sorted(tuple(x) for x in scope["contexts"])), scope["action"])
                    verified_unique_relations.add(key)
                    stats["verified_calibrated_scopes"] += 1
                scopes.append({"epoch": epoch, "theory_lock": theory_sha, "theory": scope, "review": review, "samples": samples, "oracle": audit})

        post_mixed = mix(mirror.member_predictions(context), normalized(mirror, mirror_offset))[action]
        check(abs(post_mixed - update["mixed_after"]) < 1e-11, f"mirror post mismatch {tag} {index}")
        exb_after = panel_excess_brier(mirror, mirror_offset, truth_grid)
        if not warm and intent["step_voi_brier"] is not None:
            gain = exb_before - exb_after
            voi_pairs_all.append((intent["step_reach_mean"] * intent["step_voi_brier"], gain))
            if match:
                voi_pairs_hit.append((intent["step_voi_brier"], gain))

    locked, tail = take("heldout_lock")
    check(next(records, None) is None and tail == resource["terminal_hash"], "heldout chain")
    full_grid = world.score_grid()
    check(locked["shifted"] == full_grid and locked["in_domain"] == [list(x) for x in CONDITIONS], "heldout contexts")
    check(set(map(int, locked["forecasts"])) == set(c["checkpoints"]), "checkpoints")

    used_total = used_setup + used_probe
    max_actions = total * 4
    check(
        resource["max_actions"] == max_actions
        and resource["used_setup_actions"] == used_setup
        and resource["used_probe_actions"] == used_probe
        and resource["used_total_actions"] == used_total
        and resource["unused_actions"] == max_actions - used_total
        and resource["stopped_slots"] == stats["stopped_slots"]
        and resource["recheck_probes"] == stats["recheck_probes"],
        f"budget replay {tag}",
    )
    check(
        resource["worker_cpu_seconds"] <= c["limits"]["worker_cpu_seconds"]
        and resource["worker_peak_rss_bytes"] <= c["limits"]["worker_peak_rss_bytes"],
        f"resource cap {tag}",
    )

    panels = {}
    for step_key, values in locked["forecasts"].items():
        panels[step_key] = {
            "shifted": score(values[:4], shifted_cases),
            "in_domain": score(values[4:], original_cases),
        }
    final_vals = locked["forecasts"][str(total)]
    disc = discovery_cells(final_vals[:4], shifted_cases, world, c["efficiency"]["discovered_excess_brier_max"])
    premature_abandon = int(stats["stopped_slots"] > 0 and disc["missed_discoverable_cells"] > 0)
    stats["premature_abandonment_world"] = premature_abandon
    stats["verified_unique_relations"] = len(verified_unique_relations)
    stats["joint_reached"] = int(first_joint_step is not None)
    return {
        "world": world.ident,
        "family": world.family,
        "law": world.law,
        "access_mode": world.access_mode,
        "joint_gate_prob": world.joint_gate_prob,
        "arm": arm,
        "counts": dict(stats),
        "first_joint_step": first_joint_step,
        "panels": panels,
        "discovery": disc,
        "reachability_calibration": reachability_calibration(reach_pairs),
        "voi_alignment_on_hit": voi_alignment(voi_pairs_hit),
        "voi_alignment_all": voi_alignment(voi_pairs_all),
        "scopes": scopes,
        "resources": resource,
        "cells_final": update["cells"],
        "heldout_lock": tail,
    }, reach_pairs, voi_pairs_hit, voi_pairs_all


def summarize_family(rows, last):
    keys = set().union(*(r["counts"] for r in rows))
    counts = {k: sum(r["counts"].get(k, 0) for r in rows) for k in sorted(keys)}
    final_shifted = {
        reg: {k: mean(r["panels"][last]["shifted"][reg][k] for r in rows) for k in ("brier", "log_loss", "excess_brier")}
        for reg in ("all", "joint", "reachable_3")
    }
    disc_total = sum(r["discovery"]["discoverable_cells"] for r in rows)
    disc_acc = sum(r["discovery"]["discovered_accurate_cells"] for r in rows)
    j_disc = sum(r["discovery"]["joint_discoverable_cells"] for r in rows)
    j_acc = sum(r["discovery"]["joint_discovered_accurate_cells"] for r in rows)
    return {
        "n_worlds": len(rows),
        "counts": counts,
        "final_shifted": final_shifted,
        "mean_used_actions": mean(r["resources"]["used_total_actions"] for r in rows),
        "mean_unused_actions": mean(r["resources"]["unused_actions"] for r in rows),
        "total_used_actions": sum(r["resources"]["used_total_actions"] for r in rows),
        "total_unused_actions": sum(r["resources"]["unused_actions"] for r in rows),
        "discovery": {
            "discoverable_cells": disc_total,
            "discovered_accurate_cells": disc_acc,
            "missed_discoverable_cells": disc_total - disc_acc,
            "recall": (disc_acc / disc_total) if disc_total else None,
            "joint_discoverable_cells": j_disc,
            "joint_discovered_accurate_cells": j_acc,
            "missed_joint_discoverable_cells": j_disc - j_acc,
            "joint_recall": (j_acc / j_disc) if j_disc else None,
        },
        "worker_cpu_seconds": sum(r["resources"]["worker_cpu_seconds"] for r in rows),
        "worker_peak_rss_bytes": max(r["resources"]["worker_peak_rss_bytes"] for r in rows),
    }


def main(output):
    started = time.process_time()
    m = read(output / "manifest.json")
    seal = read(output / "collection.json")
    check(digest(m) == seal["manifest_sha"] and seal["status"] == "COLLECTED", "unsealed collection")
    check(all(sha256(source_bytes(ROOT / path)).hexdigest() == v for path, v in m["sha256_lf"].items()), "source pins")
    c = m["contract"]
    check(c == read(ROOT / "inquiry_005/contract.json") and c["stage"] == "DEVELOPMENT_ONLY", "invalid dev contract")
    results, aggregate, panels, paired = {}, {}, {}, []
    arm_reach_pairs = {a: [] for a in c["arms"]}
    arm_voi_hit = {a: [] for a in c["arms"]}
    arm_voi_all = {a: [] for a in c["arms"]}
    last = str(c["checkpoints"][-1])
    tol = c["efficiency"]["equal_brier_tolerance"]
    contrasts = {
        "gate_only_vs_baseline": ("Q-G", "Q-R-STOP"),
        "protect_only_vs_baseline": ("Q-P", "Q-R-STOP"),
        "combined_vs_baseline": ("Q-GP", "Q-R-STOP"),
        "combined_vs_gate": ("Q-GP", "Q-G"),
        "combined_vs_protect": ("Q-GP", "Q-P"),
        "combined_vs_active_stop": ("Q-GP", "A-R-STOP"),
        "combined_vs_nonstop_ref": ("Q-GP", "Q-R"),
        "gate_vs_active_stop": ("Q-G", "A-R-STOP"),
    }
    for family, ids in c["worlds"].items():
        for ident in ids:
            check(ident not in results, "duplicate world ID")
            world = World.generate(family, ident)
            shifted = panel(world, world.score_grid(), c, "di5-heldout-shifted")
            original = panel(world, [list(x) for x in CONDITIONS], c, "di5-heldout-in-domain")
            panels[ident] = {"origin": "EVALUATOR_ONLY", "shifted": shifted, "in_domain": original}
            arm_res = {}
            for a in c["arms"]:
                res, rp, vh, va = arm_score(output, world, a, c, seal["journal_sha"], shifted, original, "di5")
                arm_res[a] = res
                arm_reach_pairs[a].extend(rp)
                arm_voi_hit[a].extend(vh)
                arm_voi_all[a].extend(va)
            results[ident] = arm_res
            for name, (tr, ct) in contrasts.items():
                d_brier = arm_res[ct]["panels"][last]["shifted"]["all"]["brier"] - arm_res[tr]["panels"][last]["shifted"]["all"]["brier"]
                d_ll = arm_res[ct]["panels"][last]["shifted"]["all"]["log_loss"] - arm_res[tr]["panels"][last]["shifted"]["all"]["log_loss"]
                d_ex = arm_res[ct]["panels"][last]["shifted"]["all"]["excess_brier"] - arm_res[tr]["panels"][last]["shifted"]["all"]["excess_brier"]
                d_actions = arm_res[tr]["resources"]["used_total_actions"] - arm_res[ct]["resources"]["used_total_actions"]
                d_cpu = arm_res[tr]["resources"]["worker_cpu_seconds"] - arm_res[ct]["resources"]["worker_cpu_seconds"]
                d_imp = arm_res[tr]["counts"].get("impossible_joint_requests", 0) - arm_res[ct]["counts"].get("impossible_joint_requests", 0)
                d_noise = arm_res[tr]["counts"].get("post_warmup_noise_probes", 0) - arm_res[ct]["counts"].get("post_warmup_noise_probes", 0)
                paired.append({
                    "world": ident,
                    "family": family,
                    "access_mode": world.access_mode,
                    "contrast": name,
                    "treatment": tr,
                    "control": ct,
                    "gain": {"brier": d_brier, "log_loss": d_ll, "excess_brier": d_ex},
                    "delta_used_actions": d_actions,
                    "delta_impossible_joint_requests": d_imp,
                    "delta_noise_probes": d_noise,
                    "additional_cpu": d_cpu,
                    "efficiency_class": classify_efficiency(d_brier, d_actions, tol),
                })
        aggregate[family] = {a: summarize_family([results[i][a] for i in ids], last) for a in c["arms"]}
    check(len(seal["journal_sha"]) == len(results) * len(c["arms"]), "missing or extra arm")
    calibration_audit = {
        a: {
            "reachability": reachability_calibration(arm_reach_pairs[a]),
            "voi_on_hit": voi_alignment(arm_voi_hit[a]),
            "voi_all": voi_alignment(arm_voi_all[a]),
        }
        for a in c["arms"]
    }
    result = {
        "status": "DEV_TESTED",
        "world_count": len(results),
        "policy_executions": len(results) * len(c["arms"]),
        "aggregate": aggregate,
        "calibration_audit": calibration_audit,
        "worlds": results,
        "paired_contrasts": paired,
        "evaluation_panels": panels,
        "evaluator_cpu_seconds": time.process_time() - started,
        "evaluator_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
    }
    write_new(output / "evaluation.json", result)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m inquiry_005.evaluate COLLECTED_DEVELOPMENT_DIRECTORY")
    res = main(Path(sys.argv[1]).resolve())
    print(json.dumps({k: res[k] for k in ("status", "world_count", "policy_executions", "evaluator_cpu_seconds")}))
