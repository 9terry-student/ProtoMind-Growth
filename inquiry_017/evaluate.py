"""Independent evaluator for H-B-INQUIRY-017 continual 4-phase experiments."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

from inquiry_010.run import source_bytes
from inquiry_011.evaluate import check, read
from inquiry_012.evaluate import scores_for_forecast
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .run import PINS, ROOT
from .world import World17


def audit_world(folder, ident, family, c, resource):
    world = World17.generate(ident, family, c["nsealed"])
    raw = folder / (ident + ".jsonl")
    check(sha256(raw.read_bytes()).hexdigest() == resource["sha256"], "world archive seal")
    live_set, sealed_set = set(world.live), set(world.sealed)
    check(not (live_set & sealed_set) and len(live_set) + len(sealed_set) == 64, "permanent sealed partition")

    all_pols = list(c["replay_policies"]) + list(c["online_policies"])
    # Pre-generate independent sealed holdout panels for Phases 1..4, actions 2 & 3
    panels = {}
    for phase in range(1, c["n_phases"] + 1):
        for a in (2, 3):
            rng = stream(ident, f"di17-heldout/{phase}/{a}")
            panels[(phase, a)] = [[int(rng.random() < world.probability(x, a, phase)) for _ in range(c["draws"])] for x in world.sealed]

    sealed_index = {x: i for i, x in enumerate(world.sealed)}
    extrap_p2_idx = [sealed_index[x] for x in world.true_extrap_p2]

    replay_locks, online_locks = {}, {}
    replay_seen = {(p, a): set() for p in range(1, c["n_phases"] + 1) for a in (2, 3)}
    online_seen = {(pol, p, a): set() for pol in c["online_policies"] for p in range(1, c["n_phases"] + 1) for a in (2, 3)}
    replay_count, online_counts, src_count = 0, Counter(), 0

    zero_shot = {}       # (phase, pol, a) -> scores
    traj_ll = {}         # (phase, pol, a) -> list of batch sealed log_loss [b0, b1, b2, b3, final]
    phase_end_scores = {}
    tag, data, digest = None, None, None

    for row in verified_records(raw):
        tag, data, digest = row["kind"], row["payload"], row["sha256"]
        if tag == "phase_start":
            src_count += data["source_probes"]
        elif tag == "zero_shot_lock":
            ph = data["phase"]
            for pol, amap in data["predictions"].items():
                for a_str, preds in amap.items():
                    zero_shot[(ph, pol, int(a_str))] = scores_for_forecast(preds, panels[(ph, int(a_str))])
        elif tag == "replay_lock":
            ph, a, b, xs = data["phase"], data["action"], data["batch"], data["contexts"]
            lottery = list(world.live)
            stream(ident, f"di17-lottery/{ph}/{a}").shuffle(lottery)
            bs = c["adapt_batch_size"]
            check(xs == lottery[b * bs : (b + 1) * bs], "prelocked replay batch")
            check(set(xs) <= live_set and not (replay_seen[(ph, a)] & set(xs)), "disjoint live replay")
            replay_seen[(ph, a)].update(xs)
            replay_locks[digest] = (ph, a, xs)
            for pol, prec in data["pred"].items():
                sc = scores_for_forecast(prec["sealed"], panels[(ph, a)])
                traj_ll.setdefault((ph, pol, a), []).append(sc["log_loss"])
        elif tag == "replay_observed":
            ph, a, xs = replay_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di17-adapt/{ph}/{a}/{x}").random() < world.probability(x, a, ph)) for x in xs]
            check(data["bits"] == bits, "replay outcomes")
            replay_count += len(bits)
        elif tag == "online_lock":
            ph, pol, a, xs = data["phase"], data["policy"], data["action"], data["contexts"]
            check(len(xs) == c["adapt_batch_size"] and len(set(xs)) == len(xs), "online batch size")
            check(set(xs) <= live_set and not (online_seen[(pol, ph, a)] & set(xs)), "disjoint live online")
            online_seen[(pol, ph, a)].update(xs)
            online_locks[digest] = (ph, pol, a, xs)
            sc = scores_for_forecast(data["sealed"], panels[(ph, a)])
            traj_ll.setdefault((ph, pol, a), []).append(sc["log_loss"])
        elif tag == "online_observed":
            ph, pol, a, xs = online_locks.pop(data["lock"])
            bits = [int(stream(ident, f"di17-adapt/{ph}/{a}/{x}").random() < world.probability(x, a, ph)) for x in xs]
            check(data["bits"] == bits, "online outcomes")
            online_counts[pol] += len(bits)
        elif tag == "phase_end":
            ph = data["phase"]
            for pol, amap in data["readout"].items():
                for a_str, rec in amap.items():
                    a = int(a_str)
                    sc = scores_for_forecast(rec["mixture"], panels[(ph, a)])
                    ab_sc = scores_for_forecast(rec["ablate_concepts"], panels[(ph, a)])
                    traj_ll.setdefault((ph, pol, a), []).append(sc["log_loss"])
                    ext_sc = None
                    if ph == 2 and a == 2 and extrap_p2_idx:
                        ext_sc = scores_for_forecast([rec["mixture"][i] for i in extrap_p2_idx], [panels[(2, 2)][i] for i in extrap_p2_idx])
                    # Probes needed to reach target_loss_threshold (8, 16, 24, 32, or 40 if never reached)
                    t_curve = traj_ll[(ph, pol, a)]  # [0_probes, 8_probes, 16_probes, 24_probes, 32_probes]
                    probes_to_thr = 40
                    for idx_p, val in enumerate(t_curve):
                        if val <= c["target_loss_threshold"]:
                            probes_to_thr = idx_p * c["adapt_batch_size"]
                            break
                    phase_end_scores[(ph, pol, a)] = {
                        "final": sc,
                        "ablate_concepts": ab_sc,
                        "causal_concept_delta": ab_sc["log_loss"] - sc["log_loss"],
                        "zero_shot": zero_shot[(ph, pol, a)],
                        "cum_traj_ll": mean(t_curve),
                        "traj_ll": t_curve,
                        "probes_to_thr": probes_to_thr,
                        "extrap_p2": ext_sc,
                        "map_hypothesis": rec["map_hypothesis"],
                        "struct_weight": rec["struct_weight"],
                        "promoted_derived": rec["promoted_derived_cid"] is not None,
                    }

    check(tag == "terminal_lock" and digest == resource["tip"] and data["contexts"] == list(world.sealed), "terminal seal")
    check(not replay_locks and not online_locks, "closed observation locks")
    expected_r = c["n_phases"] * 2 * c["adapt_batches"] * c["adapt_batch_size"]
    check(
        replay_count == resource["replay_probes"] == expected_r
        and dict(online_counts) == resource["online_probes"] == dict.fromkeys(c["online_policies"], expected_r)
        and src_count == resource["source_probes"]
        and src_count + replay_count + sum(online_counts.values()) == resource["probes"] == resource["settings"],
        "resource coverage",
    )

    # Retroactive Phase-1 retention at end of Phase 4
    retention = {}
    for pol, amap in data["retention_p1"].items():
        p1_end = mean(phase_end_scores[(1, pol, a)]["final"]["log_loss"] for a in (2, 3))
        p4_ret = mean(scores_for_forecast(amap[str(a)], panels[(1, a)])["log_loss"] for a in (2, 3))
        retention[pol] = {"p1_end_ll": p1_end, "p4_ret_ll": p4_ret, "forgetting_delta": p4_ret - p1_end}

    # Structure results cleanly by phase/policy
    by_phase = {str(ph): {pol: {str(a): phase_end_scores[(ph, pol, a)] for a in (2, 3)} for pol in all_pols} for ph in range(1, c["n_phases"] + 1)}
    return {
        "family": family,
        "phases": by_phase,
        "retention": retention,
        "diagnostics": data["diagnostics"],
        "resource": resource,
    }


def agg(worlds, ids, policies, phases, field="final", metric="log_loss", action_filter=None):
    out = {}
    for pol in policies:
        vals = []
        for wid in ids:
            wvals = []
            for ph in phases:
                for a_str, rec in worlds[wid]["phases"][str(ph)][pol].items():
                    if action_filter and a_str not in action_filter:
                        continue
                    v = rec[field]
                    if v is None:
                        continue
                    wvals.append(v[metric] if isinstance(v, dict) else v)
            if wvals:
                vals.append(mean(wvals))
        out[pol] = mean(vals) if vals else None
    return out


def evaluate(folder):
    start = time.process_time()
    manifest, collection, release = (read(folder / n) for n in ("manifest.json", "collection.json", "CPU_RELEASE.json"))
    check(
        collection["manifest_sha256"] == sha256((folder / "manifest.json").read_bytes()).hexdigest()
        and release["status"] == "RELEASED"
        and manifest["lease"] == release["lease"],
        "collection seal",
    )
    check(set(manifest["pinned_lf"]) == set(PINS), "code pin roster")
    for n, h in manifest["pinned_lf"].items():
        blob = subprocess.check_output(["git", "show", manifest["code_commit"] + ":" + n], cwd=ROOT)
        check(sha256(source_bytes(ROOT / n)).hexdigest() == sha256(blob).hexdigest() == h, "pinned source")

    c = manifest["contract"]
    all_pols = list(c["replay_policies"]) + list(c["online_policies"])
    worlds = {}
    for family, ids in c["families"].items():
        for name in ids:
            res = read(folder / f"{name}.resource.json")
            check(res == collection["roster"][name], "resource receipt")
            worlds[name] = audit_world(folder, name, family, c, res)
    check(len(worlds) == 16 and set(worlds) == set(collection["roster"]), "exact 16-world roster")

    fams = c["families"]
    transfer_12 = [w for k in ("persistent_shared", "partial_shared", "sensor_remapped", "compositional_expansion", "recurring_exceptions", "disappear_reappear") for w in fams[k]]
    comp_4 = fams["persistent_shared"] + fams["compositional_expansion"]
    stale_8 = fams["disappear_reappear"] + fams["recurring_exceptions"] + fams["independent_no_common"] + fams["shift_to_iid_null"]
    all_16 = list(worlds.keys())

    summary = {
        "transfer12_p234_final_ll": agg(worlds, transfer_12, all_pols, (2, 3, 4), "final", "log_loss"),
        "transfer12_p234_final_brier": agg(worlds, transfer_12, all_pols, (2, 3, 4), "final", "brier"),
        "transfer12_p234_cum_traj_ll": agg(worlds, transfer_12, all_pols, (2, 3, 4), "cum_traj_ll"),
        "transfer12_p234_zero_shot_ll": agg(worlds, transfer_12, all_pols, (2, 3, 4), "zero_shot", "log_loss"),
        "transfer12_p234_probes_to_thr": agg(worlds, transfer_12, all_pols, (2, 3, 4), "probes_to_thr"),
        "comp4_p234_final_ll": agg(worlds, comp_4, all_pols, (2, 3, 4), "final", "log_loss"),
        "comp4_p2_extrap_ll": agg(worlds, comp_4, all_pols, (2,), "extrap_p2", "log_loss", {"2"}),
        "recurring_p34_cum_traj_ll": agg(worlds, fams["recurring_exceptions"], all_pols, (3, 4), "cum_traj_ll"),
        "recurring_p34_final_ll": agg(worlds, fams["recurring_exceptions"], all_pols, (3, 4), "final", "log_loss"),
        "disappear_p4_final_ll": agg(worlds, fams["disappear_reappear"], all_pols, (4,), "final", "log_loss"),
        "disappear_p4_cum_traj_ll": agg(worlds, fams["disappear_reappear"], all_pols, (4,), "cum_traj_ll"),
        "stale8_p234_final_ll": agg(worlds, stale_8, all_pols, (2, 3, 4), "final", "log_loss"),
        "indep_p234_final_ll": agg(worlds, fams["independent_no_common"], all_pols, (2, 3, 4), "final", "log_loss"),
        "null_p34_final_ll": agg(worlds, fams["shift_to_iid_null"], all_pols, (3, 4), "final", "log_loss"),
        "by_family_p234_final_ll": {fam: agg(worlds, ids, all_pols, (2, 3, 4), "final", "log_loss") for fam, ids in fams.items()},
        "by_family_p234_cum_traj_ll": {fam: agg(worlds, ids, all_pols, (2, 3, 4), "cum_traj_ll") for fam, ids in fams.items()},
        "retention_forgetting_16w": {pol: mean(worlds[w]["retention"][pol]["forgetting_delta"] for w in all_16) for pol in all_pols},
        "causal_concept_removal_delta_transfer12": agg(worlds, transfer_12, all_pols, (2, 3, 4), "causal_concept_delta"),
        "diagnostics_mean_16w": {
            pol: {
                k: mean(worlds[w]["diagnostics"][pol][k] for w in all_16)
                for k in ("n_concepts", "n_derived_concepts", "n_relations", "n_scopes", "n_failures", "n_store_queries", "active_duplicate_ratio", "store_bytes", "replay_buffer_bytes", "recalled_relations")
            }
            for pol in all_pols
        },
    }

    null_dom = sum(
        1 for w in fams["shift_to_iid_null"] for ph in (3, 4) for a in ("2", "3")
        if worlds[w]["phases"][str(ph)]["CONTINUAL_FULL"][a]["struct_weight"] > 0.5
    )
    summary["null_p34_false_struct_dom_continual_full"] = null_dom

    crit = c["criteria"]
    t = "CONTINUAL_FULL"
    l1 = (
        summary["transfer12_p234_final_ll"][t] + crit["l1_min_gain_vs_reset"] <= summary["transfer12_p234_final_ll"]["RESET"]
        and summary["transfer12_p234_cum_traj_ll"][t] + crit["l1_min_gain_vs_reset"] <= summary["transfer12_p234_cum_traj_ll"]["RESET"]
        and summary["transfer12_p234_final_brier"][t] < summary["transfer12_p234_final_brier"]["RESET"]
        and all(
            summary["transfer12_p234_final_ll"][t] + crit["l1_min_gain_vs_continual_baselines"] <= summary["transfer12_p234_final_ll"][b]
            and summary["transfer12_p234_cum_traj_ll"][t] + crit["l1_min_gain_vs_continual_baselines"] <= summary["transfer12_p234_cum_traj_ll"][b]
            and summary["transfer12_p234_final_brier"][t] < summary["transfer12_p234_final_brier"][b]
            for b in ("WEIGHT_CARRY", "REPLAY_MEMORY", "STRONG_CONTINUAL_RAW")
        )
    )
    l2 = (
        summary["comp4_p234_final_ll"][t] + crit["l2_comp_min_gain_vs_no_comp"] <= summary["comp4_p234_final_ll"]["NO_COMPOSITION"]
        and summary["comp4_p2_extrap_ll"][t] < summary["comp4_p2_extrap_ll"]["RESET"]
        and summary["recurring_p34_cum_traj_ll"][t] < summary["recurring_p34_cum_traj_ll"]["NO_FAILURE_MEMORY"]
        and summary["recurring_p34_cum_traj_ll"][t] < summary["recurring_p34_cum_traj_ll"]["NO_SCOPE_MEMORY"]
        and summary["disappear_p4_final_ll"][t] + crit["l2_recall_min_gain_vs_reset_and_weight"] <= summary["disappear_p4_final_ll"]["RESET"]
        and summary["disappear_p4_final_ll"][t] + crit["l2_recall_min_gain_vs_reset_and_weight"] <= summary["disappear_p4_final_ll"]["WEIGHT_CARRY"]
        and summary["stale8_p234_final_ll"][t] + crit["l2_stale_min_gain_vs_stale"] <= summary["stale8_p234_final_ll"]["STALE_CARRY"]
    )
    l3 = (
        summary["retention_forgetting_16w"][t] <= crit["l3_max_retention_forgetting"]
        and summary["causal_concept_removal_delta_transfer12"][t] >= crit["l3_min_causal_concept_removal_delta"]
        and summary["diagnostics_mean_16w"][t]["active_duplicate_ratio"] <= crit["l3_max_active_duplicate_ratio"]
    )
    l4 = (
        summary["indep_p234_final_ll"][t] <= summary["indep_p234_final_ll"]["RESET"] + crit["l4_indep_max_neg_transfer_vs_reset"]
        and summary["indep_p234_final_ll"][t] + crit["l4_indep_min_gain_vs_stale"] <= summary["indep_p234_final_ll"]["STALE_CARRY"]
        and summary["null_p34_final_ll"][t] <= 0.6931471805599453 + crit["l4_null_max_excess_over_uniform"]
        and summary["null_p34_final_ll"][t] + crit["l4_null_min_gain_vs_stale"] <= summary["null_p34_final_ll"]["STALE_CARRY"]
        and null_dom <= crit["l4_null_max_false_struct_dom"]
    )
    checks = {
        "l1_continual_advantage_over_all_baselines": l1,
        "l2_four_causal_ablations": l2,
        "l3_retention_causal_removal_and_zero_dups": l3,
        "l4_negative_transfer_and_null_refusal": l4,
    }
    write_new(
        folder / "evaluation.json",
        {
            "summary": summary,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "worlds": worlds,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
