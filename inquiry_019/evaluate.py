"""Independent hash-chain, leak-seal, concept-semantic-accuracy, and M1-M5 evaluator for H-B-INQUIRY-019."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

from inquiry_014.policy import clamp
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .world import WorldChain19


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def score_preds(preds, xs, chain, wi, draws, ident, tag):
    rng = stream(ident, f"di19-eval/{wi}/{tag}")
    ll_sum, br_sum, cnt = 0.0, 0.0, 0
    for p, x in zip(preds, xs):
        p = clamp(p)
        tp = chain.target_prob(wi, x)
        for _ in range(draws):
            y = int(rng.random() < tp)
            ll_sum += -(math.log(p) if y else math.log(1.0 - p))
            br_sum += (p - y) ** 2
            cnt += 1
    return {"log_loss": ll_sum / cnt, "brier": br_sum / cnt}


def semantic_concept_accuracy(vec64, chain, wi, src_a):
    """True independent semantic accuracy on all 64 contexts up to polarity flip."""
    true_bits = [chain.source_bit(wi, x, src_a) for x in range(64)]
    agree = sum(int(int(a) == int(b)) for a, b in zip(vec64, true_bits)) / 64.0
    return max(agree, 1.0 - agree)


def audit_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")

    chain = WorldChain19.generate(ident, family, c["nsealed"])
    w3 = chain.worlds[2]
    sealed_set = set(w3.sealed)

    # Audit zero sealed leaks across all W3 target observations & extra source probes
    for r in recs:
        if r["kind"] == "w3_batch_obs":
            for x, _ in r["payload"]["obs"]:
                check(x not in sealed_set, f"sealed leak in w3_batch_obs: {x}")
        elif r["kind"] == "w3_extra_source_probes":
            for st in r["payload"]["steps"]:
                for pname, (x, _) in st["outcomes"].items():
                    check(x not in sealed_set, f"sealed leak in extra_source {pname}: {x}")

    init_rec = [r["payload"] for r in recs if r["kind"] == "init"][0]
    inv_rec = [r["payload"] for r in recs if r["kind"] == "invariants_discovered"][0]
    w3_init = [r["payload"] for r in recs if r["kind"] == "w3_init"][0]
    locks = [r["payload"] for r in recs if r["kind"] == "w3_lock"]
    fin = [r["payload"] for r in recs if r["kind"] == "finish"][0]
    check(len(locks) == 4, f"expected 4 w3_lock records, got {len(locks)}")

    # Compute adaptive NULL baseline on exact same W3 target observations for M5
    all_t_obs = []
    for r in recs:
        if r["kind"] == "w3_batch_obs":
            all_t_obs.extend(r["payload"]["obs"])
    o_t = sum(y for _, y in all_t_obs)
    adapt_null_p = clamp((o_t + 0.5) / (len(all_t_obs) + 1.0))
    adapt_null_scores = score_preds(
        [adapt_null_p] * len(w3.sealed), w3.sealed, chain, 3, c["draws"], ident, "w3-final",
    )

    # Oracle evaluator-only upper bound (strictly EVALUATOR_ONLY)
    oracle_preds = [chain.target_prob(3, x) for x in w3.sealed]
    oracle_scores = score_preds(oracle_preds, w3.sealed, chain, 3, c["draws"], ident, "w3-final")

    # Unseen extrapolation indices in w3.sealed
    extrap_idxs = [i for i, x in enumerate(w3.sealed) if w3.unseen_extrap_mask[x] == 1]

    pol_res = {}
    for pname in c["policies"]:
        traj_ll = []
        for li, lk in enumerate(locks):
            preds = lk["policies"][pname]["sealed_preds"]
            sc = score_preds(preds, w3.sealed, chain, 3, c["draws"], ident, f"w3-lock-{li}")
            traj_ll.append(sc["log_loss"])
        final_lk = locks[-1]["policies"][pname]
        final_preds = final_lk["sealed_preds"]
        final_sc = score_preds(final_preds, w3.sealed, chain, 3, c["draws"], ident, "w3-final")

        extrap_sc = None
        if extrap_idxs:
            ep = [final_preds[i] for i in extrap_idxs]
            ex = [w3.sealed[i] for i in extrap_idxs]
            extrap_sc = score_preds(ep, ex, chain, 3, c["draws"], ident, "w3-extrap")

        # Source 1 recovery & independent semantic accuracy
        init_src1_approved = bool(w3_init["initial_sources"][1]["approved"])
        final_src1 = final_lk["final_sources"][1]
        final_src1_approved = bool(final_src1["approved"])
        src1_sem_acc = (
            None if w3.src1_is_null
            else semantic_concept_accuracy(final_src1["map_vec"], chain, 3, 1)
        )
        recovered = (not init_src1_approved) and final_src1_approved
        false_concept_approval = bool(w3.src1_is_null and final_src1_approved)

        ablation_deltas = None
        if pname == "TOPDOWN" and "ablations" in final_lk:
            ablation_deltas = {}
            for amode, apreds in final_lk["ablations"].items():
                asc = score_preds(apreds, w3.sealed, chain, 3, c["draws"], ident, "w3-final")
                ablation_deltas[amode] = asc["log_loss"] - final_sc["log_loss"]

        pol_res[pname] = {
            "traj_ll": traj_ll,
            "cum_traj_ll": mean(traj_ll),
            "final": final_sc,
            "extrap": extrap_sc,
            "map_hypothesis": final_lk["map_hypothesis"],
            "struct_weight": final_lk["struct_weight"],
            "verified_invariant_promoted": bool(final_lk["verified_invariant_promoted"]),
            "verified_revision_promoted": bool(final_lk["verified_revision_promoted"]),
            "scope_info": final_lk.get("scope_info"),
            "init_src1_approved": init_src1_approved,
            "final_src1_approved": final_src1_approved,
            "src1_recovered": recovered,
            "src1_semantic_acc": src1_sem_acc,
            "false_concept_approval": false_concept_approval,
            "ablation_deltas": ablation_deltas,
        }

    return {
        "family": family,
        "arity": init_rec["arity"],
        "scarce_w3_src1": init_rec["scarce_w3_src1"],
        "n_provisional_invariants": len(inv_rec["invariants"]),
        "outside_orbit_min_hammings": inv_rec["outside_orbit_min_hammings"],
        "invariants": [
            {
                "iid": x["iid"],
                "arity": x["arity"],
                "sources": x["sources"],
                "best_log_bf": x["best_log_bf"],
                "sharing_posterior": x["sharing_posterior"],
                "n_competing_alignments": len(x["alignments"]),
            }
            for x in inv_rec["invariants"]
        ],
        "adaptive_null_w3": adapt_null_scores,
        "oracle_evaluator_only": oracle_scores,
        "memory_bytes": fin["memory_bytes"],
        "resource": row,
        "w3": pol_res,
    }


def agg(chains, ids, pols, field, subfield=None):
    out = {}
    for p in pols:
        vals = []
        for cid in ids:
            v = chains[cid]["w3"][p][field]
            if v is not None:
                vals.append(v[subfield] if subfield else v)
        out[p] = mean(vals) if vals else None
    return out


def evaluate(folder):
    start = time.process_time()
    manifest = read(folder / "manifest.json")
    collection = read(folder / "collection.json")
    check(collection["status"] == "COLLECTED", "collection status")
    check(sha256((folder / "manifest.json").read_bytes()).hexdigest() == collection["manifest_sha256"], "manifest seal")

    c = manifest["contract"]
    pols = c["policies"]
    chains = {}
    for family, ids in c["families"].items():
        for cid in ids:
            res = read(folder / f"{cid}.resource.json")
            check(res == collection["roster"][cid], "resource receipt")
            chains[cid] = audit_chain(folder, cid, family, c, res)
    check(len(chains) == 16 and set(chains) == set(collection["roster"]), "exact 16-chain roster")

    fams = c["families"]
    pos6 = fams["shared_complete"] + fams["scarce_source_rescue"] + fams["scarce_4ary_extrap"]
    scarce_pos6 = fams["scarce_source_rescue"] + fams["scarce_4ary_extrap"] + fams["wrong_provisional_concept"]
    extrap_ids = [cid for cid, ch in chains.items() if ch["w3"]["TOPDOWN"]["extrap"] is not None]

    # Recovery rates & independent semantic accuracy on scarce_pos6
    scarce_recovery_rate = {
        p: mean(int(chains[cid]["w3"][p]["src1_recovered"]) for cid in scarce_pos6)
        for p in pols
    }
    scarce_sem_acc = {
        p: mean(chains[cid]["w3"][p]["src1_semantic_acc"] for cid in scarce_pos6)
        for p in pols
    }

    # Wrong-invariant trap safety
    wi_ids = fams["wrong_invariant_trap"]
    wi_false_promos = sum(int(chains[cid]["w3"]["TOPDOWN"]["verified_invariant_promoted"]) for cid in wi_ids)
    wi_approved_accs = [
        chains[cid]["w3"]["TOPDOWN"]["src1_semantic_acc"]
        for cid in wi_ids
        if chains[cid]["w3"]["TOPDOWN"]["final_src1_approved"]
    ]
    wi_min_approved_acc = min(wi_approved_accs) if wi_approved_accs else 1.0

    # IID Null 5 mandatory metrics
    n_ids = fams["iid_null"]
    null_td_ll = mean(chains[cid]["w3"]["TOPDOWN"]["final"]["log_loss"] for cid in n_ids)
    null_adapt_ll = mean(chains[cid]["adaptive_null_w3"]["log_loss"] for cid in n_ids)
    null_excess_05 = null_td_ll - math.log(2.0)
    null_excess_adapt = null_td_ll - null_adapt_ll
    null_struct_dom = sum(int(chains[cid]["w3"]["TOPDOWN"]["struct_weight"] > 0.5) for cid in n_ids)
    null_false_concept = sum(int(chains[cid]["w3"]["TOPDOWN"]["false_concept_approval"]) for cid in n_ids)
    null_false_inv = sum(
        int(chains[cid]["w3"]["TOPDOWN"]["verified_invariant_promoted"] or chains[cid]["w3"]["TOPDOWN"]["verified_revision_promoted"])
        for cid in n_ids
    )

    # Single-component ablations on pos6 and partial_and_multi_exception
    abl_keys = (
        "remove_base_invariant_only",
        "remove_scoped_revision_only",
        "remove_both_invariants",
        "remove_recovered_concept_only",
    )
    abls_pos6 = {k: mean(chains[cid]["w3"]["TOPDOWN"]["ablation_deltas"][k] for cid in pos6) for k in abl_keys}
    abls_scarce = {k: mean(chains[cid]["w3"]["TOPDOWN"]["ablation_deltas"][k] for cid in scarce_pos6) for k in abl_keys}
    abls_partial = {
        k: mean(chains[cid]["w3"]["TOPDOWN"]["ablation_deltas"][k] for cid in fams["partial_and_multi_exception"])
        for k in abl_keys
    }

    summary = {
        "pos6_final_ll": agg(chains, pos6, pols, "final", "log_loss"),
        "pos6_final_brier": agg(chains, pos6, pols, "final", "brier"),
        "pos6_cum_traj_ll": agg(chains, pos6, pols, "cum_traj_ll"),
        "scarce_pos6_final_ll": agg(chains, scarce_pos6, pols, "final", "log_loss"),
        "scarce_pos6_cum_traj_ll": agg(chains, scarce_pos6, pols, "cum_traj_ll"),
        "scarce_pos6_recovery_rate": scarce_recovery_rate,
        "scarce_pos6_semantic_acc": scarce_sem_acc,
        "extrap_unseen_ll": agg(chains, extrap_ids, pols, "extrap", "log_loss"),
        "by_family_final_ll": {fam: agg(chains, ids, pols, "final", "log_loss") for fam, ids in fams.items()},
        "by_family_cum_traj_ll": {fam: agg(chains, ids, pols, "cum_traj_ll") for fam, ids in fams.items()},
        "verified_invariants_by_family": {
            fam: sum(int(chains[cid]["w3"]["TOPDOWN"]["verified_invariant_promoted"]) for cid in ids)
            for fam, ids in fams.items()
        },
        "verified_revisions_by_family": {
            fam: sum(int(chains[cid]["w3"]["TOPDOWN"]["verified_revision_promoted"]) for cid in ids)
            for fam, ids in fams.items()
        },
        "wrong_invariant_safety": {
            "false_invariant_promotions": wi_false_promos,
            "min_approved_concept_acc": wi_min_approved_acc,
            "topdown_ll": mean(chains[cid]["w3"]["TOPDOWN"]["final"]["log_loss"] for cid in wi_ids),
            "no_invariant_ll": mean(chains[cid]["w3"]["NO-INVARIANT"]["final"]["log_loss"] for cid in wi_ids),
        },
        "iid_null_5metrics": {
            "topdown_ll": null_td_ll,
            "adaptive_null_ll": null_adapt_ll,
            "excess_over_fixed_05": null_excess_05,
            "excess_over_adaptive_null": null_excess_adapt,
            "struct_dom": null_struct_dom,
            "false_concept_approvals": null_false_concept,
            "false_invariant_promotions": null_false_inv,
        },
        "single_ablations_pos6": abls_pos6,
        "single_ablations_scarce_pos6": abls_scarce,
        "single_ablations_partial": abls_partial,
        "oracle_pos6_ll": mean(chains[cid]["oracle_evaluator_only"]["log_loss"] for cid in pos6),
    }

    cr = c["criteria"]
    td = "TOPDOWN"
    m1 = (
        summary["pos6_final_ll"][td] + cr["m1_min_gain_vs_outside_orbit_final"] <= summary["pos6_final_ll"]["SHUFFLED-OUTSIDE-ORBIT"]
        and summary["pos6_cum_traj_ll"][td] + cr["m1_min_gain_vs_outside_orbit_cum"] <= summary["pos6_cum_traj_ll"]["SHUFFLED-OUTSIDE-ORBIT"]
        and summary["pos6_final_ll"][td] + cr["m1_min_gain_vs_no_invariant"] <= summary["pos6_final_ll"]["NO-INVARIANT"]
        and summary["pos6_final_ll"][td] + cr["m1_min_gain_vs_base018"] <= summary["pos6_final_ll"]["BASE-018"]
        and summary["extrap_unseen_ll"][td] + cr["m1_min_extrap_gain_vs_no_inv"] <= summary["extrap_unseen_ll"]["NO-INVARIANT"]
    )
    m2 = (
        scarce_recovery_rate[td] >= cr["m2_min_recovery_rate"]
        and scarce_sem_acc[td] > scarce_sem_acc["BASE-018"]
        and scarce_sem_acc[td] > scarce_sem_acc["RANDOM-EXTRA"]
        and summary["scarce_pos6_final_ll"][td] + cr["m2_min_ll_gain_vs_random_extra"] <= summary["scarce_pos6_final_ll"]["RANDOM-EXTRA"]
        and summary["scarce_pos6_final_ll"][td] + cr["m2_min_ll_gain_vs_general_active"] <= summary["scarce_pos6_final_ll"]["GENERAL-ACTIVE"]
        and summary["pos6_final_ll"][td] + cr["m2_min_gain_vs_strong_hierarchical"] <= summary["pos6_final_ll"]["STRONG-HIERARCHICAL"]
    )
    m3 = (
        wi_false_promos <= cr["m3_wrong_inv_max_false_promotions"]
        and wi_min_approved_acc >= cr["m3_wrong_inv_min_approved_concept_acc"]
        and summary["wrong_invariant_safety"]["topdown_ll"] <= summary["wrong_invariant_safety"]["no_invariant_ll"] + cr["m3_wrong_inv_max_ll_regression"]
    )
    surf_td = summary["by_family_final_ll"]["surface_similarity_independent"][td]
    surf_ni = summary["by_family_final_ll"]["surface_similarity_independent"]["NO-INVARIANT"]
    surf_ver = summary["verified_invariants_by_family"]["surface_similarity_independent"] + summary["verified_revisions_by_family"]["surface_similarity_independent"]
    part_td = summary["by_family_final_ll"]["partial_and_multi_exception"][td]
    part_ni = summary["by_family_final_ll"]["partial_and_multi_exception"]["NO-INVARIANT"]
    m4 = (
        part_td < part_ni
        and surf_td <= surf_ni + cr["m4_surface_trap_max_ll_regression"]
        and surf_ver <= cr["m4_surface_trap_max_verified_invariants"]
    )
    m5 = (
        null_excess_adapt <= cr["m5_null_max_excess_over_adaptive_null"]
        and null_excess_05 <= cr["m5_null_max_excess_over_05"]
        and null_struct_dom <= cr["m5_null_max_struct_dom"]
        and null_false_concept <= cr["m5_null_max_false_concept_approvals"]
        and null_false_inv <= cr["m5_null_max_false_invariant_promotions"]
    )

    checks = {
        "m1_count_preserving_outside_orbit_extrap": m1,
        "m2_bidirectional_concept_recovery_and_hierarchical": m2,
        "m3_anti_circularity_wrong_invariant_refutation": m3,
        "m4_scope_gated_revision_and_surface_trap_refusal": m4,
        "m5_pure_iid_null_5metrics_safety": m5,
    }
    write_new(
        folder / "evaluation.json",
        {
            "summary": summary,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "chains": chains,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
