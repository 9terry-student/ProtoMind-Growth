"""Sealed replay, held-out scoring, and Two-Horizon (short & long) calibration audit for H-B-INQUIRY-006."""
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
from inquiry_005.evaluate import (
    brier,
    check,
    classify_efficiency,
    discovery_cells,
    panel,
    panel_excess_brier,
    probabilities,
    reachability_calibration,
    read,
    scoped,
    score,
    voi_alignment,
)
from world_discovery_b.core import Cells, mix
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .core_worker import normalized
from .run import ROOT
from .world import CONDITIONS, JOINT, World


def arm_score(output, world, arm, c, seals, shifted_cases, original_cases, stream_prefix="di6"):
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
    # Locked long-horizon residual predictions at every epoch boundary (and at first STOP_INQUIRY)
    epoch_residual_preds = []  # list of (step, pred_residual, exb_at_step)
    first_stop_pred_residual = None
    first_stop_exb = None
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
        cur_exb = panel_excess_brier(mirror, mirror_offset, truth_grid)

        if not warm and slot == 0 and intent["step_residual_brier"] is not None:
            epoch_residual_preds.append((index, intent["step_residual_brier"], cur_exb))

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
            if first_stop_pred_residual is None:
                first_stop_pred_residual = intent["step_residual_brier"]
                first_stop_exb = cur_exb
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

        pre_mixed = mix(mirror.member_predictions(context), normalized(mirror, mirror_offset))[action]
        check(abs(pre_mixed - prediction["mixed_p"]) < 1e-11, f"mirror pre mismatch {tag} {index}")
        exb_before = cur_exb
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

    final_exb = panel_excess_brier(mirror, mirror_offset, truth_grid)
    long_horizon_pairs = [(pred, exb_t - final_exb) for _, pred, exb_t in epoch_residual_preds]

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
        "first_stop_predicted_residual": first_stop_pred_residual,
        "first_stop_exb": first_stop_exb,
        "final_exb": final_exb,
        "panels": panels,
        "discovery": disc,
        "reachability_calibration": reachability_calibration(reach_pairs),
        "short_voi_alignment_hit": voi_alignment(voi_pairs_hit),
        "long_horizon_alignment": voi_alignment(long_horizon_pairs),
        "scopes": scopes,
        "resources": resource,
        "cells_final": update["cells"],
        "heldout_lock": tail,
    }, reach_pairs, voi_pairs_hit, voi_pairs_all, long_horizon_pairs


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
    check(c == read(ROOT / "inquiry_006/contract.json") and c["stage"] == "DEVELOPMENT_ONLY", "invalid dev contract")
    results, aggregate, panels, paired = {}, {}, {}, []
    arm_reach = {a: [] for a in c["arms"]}
    arm_vhit = {a: [] for a in c["arms"]}
    arm_vall = {a: [] for a in c["arms"]}
    arm_long = {a: [] for a in c["arms"]}
    stop_loss_audit = {a: [] for a in c["arms"]}
    last = str(c["checkpoints"][-1])
    tol = c["efficiency"]["equal_brier_tolerance"]
    contrasts = {
        "route_only_vs_baseline": ("Q-ROUTE", "Q-R-STOP"),
        "stop_only_vs_baseline": ("Q-STOP", "Q-R-STOP"),
        "two_horizon_vs_baseline": ("Q-2H", "Q-R-STOP"),
        "pair_brier_ablation": ("Q-2H-PB", "Q-2H"),
        "rare_protect_added": ("Q-2H-P", "Q-2H"),
        "full_vs_baseline": ("Q-2H-P", "Q-R-STOP"),
        "question_vs_active_2hp": ("Q-2H-P", "A-2H-P"),
        "full_vs_nonstop_ref": ("Q-2H-P", "Q-R"),
    }
    for family, ids in c["worlds"].items():
        for ident in ids:
            check(ident not in results, "duplicate world ID")
            world = World.generate(family, ident)
            shifted = panel(world, world.score_grid(), c, "di6-heldout-shifted")
            original = panel(world, [list(x) for x in CONDITIONS], c, "di6-heldout-in-domain")
            panels[ident] = {"origin": "EVALUATOR_ONLY", "shifted": shifted, "in_domain": original}
            arm_res = {}
            for a in c["arms"]:
                res, rp, vh, va, lh = arm_score(output, world, a, c, seal["journal_sha"], shifted, original, "di6")
                arm_res[a] = res
                arm_reach[a].extend(rp)
                arm_vhit[a].extend(vh)
                arm_vall[a].extend(va)
                arm_long[a].extend(lh)
            results[ident] = arm_res
            ref_qr = arm_res["Q-R"]
            for a in c["arms"]:
                if arm_res[a]["first_stop_predicted_residual"] is not None:
                    lost_brier_vs_qr = max(0.0, arm_res[a]["final_exb"] - ref_qr["final_exb"])
                    lost_cells_vs_qr = max(
                        0,
                        ref_qr["discovery"]["discovered_accurate_cells"]
                        - arm_res[a]["discovery"]["discovered_accurate_cells"],
                    )
                    stop_loss_audit[a].append({
                        "world": ident,
                        "family": family,
                        "predicted_residual_at_stop": arm_res[a]["first_stop_predicted_residual"],
                        "lost_exb_vs_qr": lost_brier_vs_qr,
                        "lost_cells_vs_qr": lost_cells_vs_qr,
                    })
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
            "reachability": reachability_calibration(arm_reach[a]),
            "short_voi_hit": voi_alignment(arm_vhit[a]),
            "short_voi_all": voi_alignment(arm_vall[a]),
            "long_horizon_residual": voi_alignment(arm_long[a]),
            "stop_vs_lost_discovery": {
                "n_stopped_worlds": len(stop_loss_audit[a]),
                "mean_pred_residual_at_stop": mean(x["predicted_residual_at_stop"] for x in stop_loss_audit[a]) if stop_loss_audit[a] else None,
                "mean_lost_exb_vs_qr": mean(x["lost_exb_vs_qr"] for x in stop_loss_audit[a]) if stop_loss_audit[a] else None,
                "total_lost_cells_vs_qr": sum(x["lost_cells_vs_qr"] for x in stop_loss_audit[a]),
            },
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
        raise SystemExit("usage: python -m inquiry_006.evaluate COLLECTED_DEVELOPMENT_DIRECTORY")
    res = main(Path(sys.argv[1]).resolve())
    print(json.dumps({k: res[k] for k in ("status", "world_count", "policy_executions", "evaluator_cpu_seconds")}))
