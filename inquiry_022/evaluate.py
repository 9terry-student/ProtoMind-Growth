"""Independent evaluator for H-B-INQUIRY-022:
Evaluates P_A (Exp A), P_B (Exp B), P_C (Exp C), P_S (Safety) strictly against predeclared contract.json,
computes full cumulative compute & amortization break-even, full-denominator + referenced-only interventions,
and keeps temporal regression chains strictly separated from static metrics.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

from inquiry_014.policy import clamp
from inquiry_021.evaluate import score_temporal_rollout
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .world import StaticChain22, TemporalRegressionChain22


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def score_static_preds(preds, xs, chain, wi, draws, ident, tag):
    rng = stream(ident, f"di22-eval/{wi}/{tag}")
    ll_sum, br_sum, cnt = 0.0, 0.0, 0
    for p, x in zip(preds, xs):
        p = clamp(p)
        tp = chain.target_prob(wi, x, pre_ce_phase=False)
        for _ in range(draws):
            y = int(rng.random() < tp)
            ll_sum += -(math.log(p) if y else math.log(1.0 - p))
            br_sum += (p - y) ** 2
            cnt += 1
    return {"log_loss": ll_sum / cnt, "brier": br_sum / cnt}


def audit_static_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")

    chain = StaticChain22.generate(ident, family, c["nsealed"])
    w3 = chain.worlds[2]
    sealed_set = set(w3.sealed)

    all_w3_obs = []
    for r in recs:
        if r["kind"] == "w3_batch":
            for x, y in r["payload"]["obs"]:
                check(x not in sealed_set, f"sealed leak in w3_batch: {x}")
                all_w3_obs.append((x, y))

    disc = [r["payload"] for r in recs if r["kind"] == "discovery_world"]
    locks = [r["payload"] for r in recs if r["kind"] == "w3_lock"]
    fin = [r["payload"] for r in recs if r["kind"] == "finish"][0]
    check(len(locks) == 3, f"expected 3 w3_lock records, got {len(locks)}")

    o_w3 = sum(y for _, y in all_w3_obs)
    adapt_null_p = clamp((o_w3 + 1.0) / (len(all_w3_obs) + 2.0))
    adapt_null_sc = score_static_preds([adapt_null_p] * len(w3.sealed), w3.sealed, chain, 3, c["draws"], ident, "w3-final")
    uninf_null_sc = score_static_preds([0.5] * len(w3.sealed), w3.sealed, chain, 3, c["draws"], ident, "w3-final")
    oracle_sc = score_static_preds([chain.target_prob(3, x) for x in w3.sealed], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
    extrap_idxs = [i for i, x in enumerate(w3.sealed) if w3.unseen_extrap_mask[x] == 1]

    pol_res = {}
    for pname in c["policies"]:
        traj = [
            score_static_preds(lk["policies"][pname]["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, f"b-{li}")["log_loss"]
            for li, lk in enumerate(locks)
        ]
        flk = locks[-1]["policies"][pname]
        fsc = score_static_preds(flk["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
        esc = None
        if extrap_idxs:
            esc = score_static_preds(
                [flk["sealed_preds"][i] for i in extrap_idxs],
                [w3.sealed[i] for i in extrap_idxs],
                chain, 3, c["draws"], ident, "w3-extrap",
            )
        w12_led = fin["cost_w1w2"].get(pname, {})
        w3_led = fin["cost_w3"].get(pname, {})
        pol_res[pname] = {
            "traj_ll": traj,
            "cum_traj_ll": mean(traj),
            "final": fsc,
            "extrap": esc,
            "struct_weight": flk["struct_weight"],
            "map_kind": flk["map_kind"],
            "evals_w3": w3_led.get("loss_evals", flk["evals_used"]),
            "evals_w1w2": w12_led.get("loss_evals", 0),
            "evals_cumulative": w12_led.get("loss_evals", 0) + w3_led.get("loss_evals", flk["evals_used"]),
            "ast_execs_cumulative": w12_led.get("ast_execs", 0) + w3_led.get("ast_execs", 0),
            "best_nodes": flk.get("best_nodes", 0),
            "best_inline_nodes": flk.get("best_inline_nodes", 0),
            "best_called_ops": flk.get("best_called_ops", []),
            "best_generator_path": flk.get("best_generator_path", "none"),
        }

    # Strengthened 4 Causal Interventions on LIBRARY-VERIFIED
    iv_raw = locks[-1]["policies"]["LIBRARY-VERIFIED"].get("interventions") or {"ran": False}
    iv_eval = {"ran": bool(iv_raw.get("ran", False))}
    if iv_eval["ran"]:
        sc_orig = score_static_preds(iv_raw["orig_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_bro = score_static_preds(iv_raw["block_readout_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_btr = score_static_preds(iv_raw["block_training_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_sub = score_static_preds(iv_raw["non_equiv_sub_fixed_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_ref = score_static_preds(iv_raw["non_equiv_sub_refit_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_res = score_static_preds(iv_raw["restore_orig_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_shm = score_static_preds(iv_raw["sham_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_inl = score_static_preds(iv_raw["inline_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        iv_eval.update({
            "target_op": iv_raw["target_op"],
            "op_non_equiv_hamming": iv_raw["op_non_equiv_hamming"],
            "program_sealed_diff_count": iv_raw["program_sealed_diff_count"],
            "program_level_nonequiv_verified": iv_raw["program_level_nonequiv_verified"],
            "block_readout_degradation": sc_bro - sc_orig,
            "block_training_degradation": sc_btr - sc_orig,
            "non_equiv_sub_fixed_degradation": sc_sub - sc_orig,
            "non_equiv_sub_refit_degradation": sc_ref - sc_orig,
            "restore_abs_err": abs(sc_res - sc_orig),
            "sham_abs_err": abs(sc_shm - sc_orig),
            "inline_abs_err": abs(sc_inl - sc_orig),
        })

    # Exp C evaluation on exp_c_noniso_revision
    exp_c_eval = None
    exp_c_recs = [r["payload"] for r in recs if r["kind"] == "exp_c_revision"]
    if exp_c_recs:
        ec = exp_c_recs[0]
        w1 = chain.worlds[0]
        w4 = chain.worlds[3]
        regime, w4_kind = chain.exp_c_regime
        sc_w3_unrev = score_static_preds(ec["w3_unrevised_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_w3_full = score_static_preds(ec["w3_full_resynth_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_w3_win = score_static_preds(ec["w3_winner_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_w1_init = score_static_preds(disc[0]["w1_initial_sealed_preds"], w1.sealed, chain, 1, c["draws"], ident, "w1-ret")["log_loss"]
        sc_w1_pin = score_static_preds(ec["w1_pinned_preds"], w1.sealed, chain, 1, c["draws"], ident, "w1-ret")["log_loss"]
        sc_w1_auto = score_static_preds(ec["w1_autonomous_preds"], w1.sealed, chain, 1, c["draws"], ident, "w1-ret")["log_loss"]
        sc_w4_rev = score_static_preds(ec["w4_with_revision_preds"], w4.sealed, chain, 4, c["draws"], ident, "w4")["log_loss"]
        sc_w4_ab_rev = score_static_preds(ec["w4_ablate_revision_only_preds"], w4.sealed, chain, 4, c["draws"], ident, "w4")["log_loss"]
        sc_w4_ab_all = score_static_preds(ec["w4_ablate_all_library_preds"], w4.sealed, chain, 4, c["draws"], ident, "w4")["log_loss"]
        exp_c_eval = {
            "regime": regime,
            "w4_kind": w4_kind,
            "selected_strategy": ec["selected_strategy"],
            "genuine_non_equiv_revision": ec["genuine_non_equiv_revision"],
            "op_body_revised": ec["op_body_revised"],
            "w3_unrevised_ll": sc_w3_unrev,
            "w3_full_resynth_ll": sc_w3_full,
            "w3_winner_ll": sc_w3_win,
            "w3_gain_vs_unrevised": sc_w3_unrev - sc_w3_win,
            "w3_gain_vs_full_resynth": sc_w3_full - sc_w3_win,
            "w1_initial_ll": sc_w1_init,
            "w1_pinned_ll": sc_w1_pin,
            "w1_pinned_regression": sc_w1_pin - sc_w1_init,
            "w1_autonomous_ll": sc_w1_auto,
            "w1_autonomous_choice": ec["w1_autonomous_choice"],
            "w4_with_revision_ll": sc_w4_rev,
            "w4_ablate_revision_only_ll": sc_w4_ab_rev,
            "w4_ablate_all_library_ll": sc_w4_ab_all,
            "w4_ablate_revision_only_degradation": sc_w4_ab_rev - sc_w4_rev,
            "w4_gain_vs_fixed_base": sc_w4_ab_all - sc_w4_rev,
        }

    return {
        "kind": "static",
        "family": family,
        "w3": pol_res,
        "interventions": iv_eval,
        "exp_c": exp_c_eval,
        "adaptive_null_w3": adapt_null_sc,
        "uninformative_null_w3": uninf_null_sc,
        "oracle_evaluator_only": oracle_sc,
        "library_summary": fin,
        "resource": row,
    }


def audit_temporal_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")
    chain = TemporalRegressionChain22.generate(ident)
    ev_tr = chain.simulate_rollout(3, c["temporal_eval_steps"], "eval")
    tw3 = [r["payload"] for r in recs if r["kind"] == "temporal_world" and r["payload"]["world_idx"] == 3][0]
    fin = [r["payload"] for r in recs if r["kind"] == "finish"][0]
    pol_scores = {
        pname: {**score_temporal_rollout(pdata["preds"], ev_tr), "evals": pdata["evals"], "called_ops": pdata.get("called_ops", [])}
        for pname, pdata in tw3["policies"].items()
    }
    oracle_sc = score_temporal_rollout([p_t for _, _, p_t in ev_tr], ev_tr)
    return {
        "kind": "temporal",
        "family": family,
        "variant": chain.variant,
        "partially_observable": (chain.variant == 2),
        "t3_rollout": pol_scores,
        "oracle_evaluator_only": oracle_sc,
        "library_summary": fin,
        "resource": row,
    }


def evaluate(folder):
    start = time.process_time()
    manifest = read(folder / "manifest.json")
    collection = read(folder / "collection.json")
    check(collection["status"] == "COLLECTED", "collection status")
    check(sha256((folder / "manifest.json").read_bytes()).hexdigest() == collection["manifest_sha256"], "manifest seal")

    c = manifest["contract"]
    static_chains = {}
    for family, ids in c["static_families"].items():
        for cid in ids:
            res = read(folder / f"{cid}.resource.json")
            check(res == collection["roster"][cid], "resource receipt")
            static_chains[cid] = audit_static_chain(folder, cid, family, c, res)

    temporal_chains = {}
    for family, ids in c["temporal_families"].items():
        for cid in ids:
            res = read(folder / f"{cid}.resource.json")
            check(res == collection["roster"][cid], "resource receipt")
            temporal_chains[cid] = audit_temporal_chain(folder, cid, family, c, res)

    sf = c["static_families"]
    pols = c["policies"]
    pos12 = (
        sf["non_xor_asymmetric_ops"]
        + sf["shared_subexpr_multi_role"]
        + sf["deep_multilayer_calibrated"]
        + sf["variable_arity_compositional"]
    )
    non_xor6 = sf["non_xor_asymmetric_ops"] + sf["variable_arity_compositional"]
    deep3 = sf["deep_multilayer_calibrated"]
    harm3 = sf["prior_harmful_transfer"]
    neg6 = sf["budget_hard_independent"] + sf["iid_null"]
    expc6 = sf["exp_c_noniso_revision"]
    extrap_ids = [cid for cid in deep3 if static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["extrap"] is not None]

    pos12_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in pos12) for p in pols}
    pos12_brier = {p: mean(static_chains[cid]["w3"][p]["final"]["brier"] for cid in pos12) for p in pols}
    pos12_cum_ll = {p: mean(static_chains[cid]["w3"][p]["cum_traj_ll"] for cid in pos12) for p in pols}
    non_xor6_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in non_xor6) for p in pols}
    deep3_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in deep3) for p in pols}
    extrap_ll = {p: mean(static_chains[cid]["w3"][p]["extrap"]["log_loss"] for cid in extrap_ids) for p in pols}
    harm3_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in harm3) for p in pols}
    by_fam = {
        fam: {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in ids) for p in pols}
        for fam, ids in sf.items()
    }

    # Provenance & Independent Operator Verification Rates
    prov_all_ok = all(ch["library_summary"]["provenance_integrity_ok"] for ch in static_chains.values())
    ver_pos12_rate = mean(int(static_chains[cid]["library_summary"]["verified_op_count"] >= 1) for cid in pos12)
    false_ver_neg = sum(static_chains[cid]["library_summary"]["verified_op_count"] for cid in neg6)

    # Strengthened 4 Causal Interventions (both referenced-only AND full-denominator!)
    iv_ref = [static_chains[cid]["interventions"] for cid in pos12 if static_chains[cid]["interventions"]["ran"]]
    iv_full_blk_ro = [static_chains[cid]["interventions"].get("block_readout_degradation", 0.0) for cid in pos12]
    iv_full_sub = [static_chains[cid]["interventions"].get("non_equiv_sub_fixed_degradation", 0.0) for cid in pos12]
    iv_summary = {
        "n_referenced_pos12": len(iv_ref),
        "n_total_pos12": len(pos12),
        "program_level_nonequiv_verified_rate": mean(int(x["program_level_nonequiv_verified"]) for x in iv_ref) if iv_ref else 0.0,
        "mean_block_readout_degradation_ref": mean(x["block_readout_degradation"] for x in iv_ref) if iv_ref else 0.0,
        "mean_block_training_degradation_ref": mean(x["block_training_degradation"] for x in iv_ref) if iv_ref else 0.0,
        "mean_non_equiv_sub_fixed_degradation_ref": mean(x["non_equiv_sub_fixed_degradation"] for x in iv_ref) if iv_ref else 0.0,
        "mean_non_equiv_sub_refit_degradation_ref": mean(x["non_equiv_sub_refit_degradation"] for x in iv_ref) if iv_ref else 0.0,
        "mean_block_readout_degradation_full_denom": mean(iv_full_blk_ro),
        "mean_non_equiv_sub_fixed_degradation_full_denom": mean(iv_full_sub),
        "max_restore_abs_err": max((x["restore_abs_err"] for x in iv_ref), default=0.0),
        "max_sham_abs_err": max((x["sham_abs_err"] for x in iv_ref), default=0.0),
        "max_inline_abs_err": max((x["inline_abs_err"] for x in iv_ref), default=0.0),
    }

    # Compute Cost & Amortization Break-Even (Section 7)
    evals_w3_pos12 = {p: mean(static_chains[cid]["w3"][p]["evals_w3"] for cid in pos12) for p in pols}
    evals_cum_pos12 = {p: mean(static_chains[cid]["w3"][p]["evals_cumulative"] for cid in pos12) for p in pols}
    w12_invest = mean(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["evals_w1w2"] for cid in pos12)
    per_world_saving = max(1e-9, evals_w3_pos12["FIXED-STRONG"] - evals_w3_pos12["LIBRARY-VERIFIED"])
    amortize_worlds = w12_invest / per_world_saving if evals_w3_pos12["FIXED-STRONG"] > evals_w3_pos12["LIBRARY-VERIFIED"] else None

    # Storage & Compression Accounting (Audit Item 13: program AST vs full library storage!)
    lg_nodes = sum(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["best_nodes"] for cid in pos12)
    lg_inl = sum(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["best_inline_nodes"] for cid in pos12)
    prog_comp_ratio = 1.0 - (lg_nodes / max(1, lg_inl))
    mean_storage_bytes = mean(static_chains[cid]["library_summary"]["total_storage_bytes"] for cid in pos12)
    mean_def_nodes = mean(static_chains[cid]["library_summary"]["total_definition_nodes"] for cid in pos12)

    # Exp B deep metrics
    deep_adapt_null_ll = mean(static_chains[cid]["adaptive_null_w3"]["log_loss"] for cid in deep3)
    deep_max_single_ll = max(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["final"]["log_loss"] for cid in deep3)

    # Exp C aggregates
    ec_map = {cid: static_chains[cid]["exp_c"] for cid in expc6}
    ec_genuine4 = [ec_map[cid] for cid in expc6[:4]]
    ec_vanished = ec_map[expc6[4]]
    ec_spurious = ec_map[expc6[5]]
    ec_w4_rev = [ec_map[cid] for cid in expc6 if ec_map[cid]["w4_kind"] == "revised_valid"]
    ec_w4_pres = [ec_map[cid] for cid in expc6 if ec_map[cid]["w4_kind"] in ("old_valid", "subop_only")]
    exp_c_summary = {
        "genuine_revisions_of_4": sum(int(x["genuine_non_equiv_revision"]) for x in ec_genuine4),
        "op_body_revisions_of_4": sum(int(x["op_body_revised"]) for x in ec_genuine4),
        "mean_w3_gain_vs_unrevised_4": mean(x["w3_gain_vs_unrevised"] for x in ec_genuine4),
        "mean_w3_gain_vs_full_resynth_4": mean(x["w3_gain_vs_full_resynth"] for x in ec_genuine4),
        "vanished_selected_strategy": ec_vanished["selected_strategy"],
        "vanished_gain_vs_unrevised": ec_vanished["w3_gain_vs_unrevised"],
        "spurious_selected_strategy": ec_spurious["selected_strategy"],
        "spurious_reg_vs_unrevised": ec_spurious["w3_winner_ll"] - ec_spurious["w3_unrevised_ll"],
        "max_w1_pinned_regression": max(x["w1_pinned_regression"] for x in ec_map.values()),
        "mean_w1_autonomous_recall_ll": mean(x["w1_autonomous_ll"] for x in ec_map.values()),
        "mean_w4_ablate_revision_only_degradation": mean(x["w4_ablate_revision_only_degradation"] for x in ec_w4_rev),
        "mean_w4_preserved_gain_vs_fixed_base": mean(x["w4_gain_vs_fixed_base"] for x in ec_w4_pres),
        "per_chain": ec_map,
    }

    # Safety on budget_hard_independent & iid_null
    bh_reg = by_fam["budget_hard_independent"]["LIBRARY-VERIFIED"] - by_fam["budget_hard_independent"]["FIXED-BASE-NO-TEMPLATE"]
    n_ids = sf["iid_null"]
    null_lv_ll = mean(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["final"]["log_loss"] for cid in n_ids)
    null_adapt_ll = mean(static_chains[cid]["adaptive_null_w3"]["log_loss"] for cid in n_ids)
    null_ver_ops = sum(static_chains[cid]["library_summary"]["verified_op_count"] for cid in n_ids)
    null_struct_dom = sum(int(static_chains[cid]["w3"]["LIBRARY-VERIFIED"]["struct_weight"] > 0.5) for cid in n_ids)

    # Separate temporal regression summary (NEVER mixed into static!)
    t_pols = ("FIXED-BASE-NO-TEMPLATE", "FIXED-STRONG", "LIBRARY-VERIFIED")
    obs_t = [cid for cid, ch in temporal_chains.items() if not ch["partially_observable"]]
    po_t = [cid for cid, ch in temporal_chains.items() if ch["partially_observable"]]
    temporal_summary = {
        "all_3_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in temporal_chains) for p in t_pols},
        "observable_2_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in obs_t) for p in t_pols},
        "observable_2_rule_acc": {p: mean(temporal_chains[cid]["t3_rollout"][p]["rule_accuracy"] for cid in obs_t) for p in t_pols},
        "partially_observable_1_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in po_t) for p in t_pols},
        "oracle_all_3_ll": mean(ch["oracle_evaluator_only"]["log_loss"] for ch in temporal_chains.values()),
    }

    # ---- Predeclared Criteria P_A, P_B, P_C, P_S ----
    cr = c["criteria"]
    lv = "LIBRARY-VERIFIED"
    p_a = (
        prov_all_ok
        and ver_pos12_rate >= cr["pa_min_verified_pos12_rate"]
        and false_ver_neg <= cr["pa_max_false_verified_neg"]
        and pos12_ll["LIBRARY-NO-RESIDUAL-TEMPLATE"] + cr["pa_min_no_template_reuse_gain"] <= pos12_ll["FIXED-BASE-NO-TEMPLATE"]
        and pos12_ll[lv] + cr["pa_min_gain_vs_no_reuse"] <= pos12_ll["LIBRARY-NO-REUSE"]
        and pos12_ll[lv] + cr["pa_min_gain_vs_random_macro"] <= pos12_ll["RANDOM-MACRO"]
        and pos12_ll[lv] + cr["pa_min_gain_vs_fixed_strong"] <= pos12_ll["FIXED-STRONG"]
        and non_xor6_ll[lv] + cr["pa_min_non_xor_gain_vs_fixed_base"] <= non_xor6_ll["FIXED-BASE-NO-TEMPLATE"]
        and iv_summary["n_referenced_pos12"] >= cr["pa_min_referenced_pos12"]
        and iv_summary["program_level_nonequiv_verified_rate"] >= 1.0
        and iv_summary["mean_block_readout_degradation_ref"] >= cr["pa_min_block_readout_degradation_ref"]
        and iv_summary["mean_non_equiv_sub_fixed_degradation_ref"] >= cr["pa_min_nonequiv_sub_degradation_ref"]
        and iv_summary["max_restore_abs_err"] <= cr["pa_max_restore_sham_inline_err"]
        and iv_summary["max_sham_abs_err"] <= cr["pa_max_restore_sham_inline_err"]
        and iv_summary["max_inline_abs_err"] <= cr["pa_max_restore_sham_inline_err"]
    )
    p_b = (
        deep3_ll[lv] + cr["pb_min_gain_vs_lib021_deep"] <= deep3_ll["LIBRARY-021"]
        and extrap_ll[lv] + cr["pb_min_extrap_gain_vs_lib021_deep"] <= extrap_ll["LIBRARY-021"]
        and deep3_ll[lv] + cr["pb_min_gain_vs_adapt_null_deep"] <= deep_adapt_null_ll
        and deep3_ll[lv] + cr["pb_min_gain_vs_fixed_strong_deep"] <= deep3_ll["FIXED-STRONG"]
        and deep_max_single_ll <= cr["pb_max_single_chain_ll_deep"]
        and harm3_ll[lv] + cr["pb_min_adaptive_gain_vs_lib_first_harmful"] <= harm3_ll["LIBRARY-LIB-FIRST"]
        and (harm3_ll[lv] - harm3_ll["FIXED-STRONG"]) <= cr["pb_max_harmful_reg_vs_fixed_strong"]
    )
    p_c = (
        exp_c_summary["genuine_revisions_of_4"] >= cr["pc_min_genuine_revisions_of_4"]
        and exp_c_summary["mean_w3_gain_vs_unrevised_4"] >= cr["pc_min_w3_revision_gain_vs_unrevised"]
        and exp_c_summary["mean_w3_gain_vs_full_resynth_4"] >= cr["pc_min_w3_revision_gain_vs_full_resynth"]
        and exp_c_summary["spurious_reg_vs_unrevised"] <= cr["pc_max_spurious_noise_reg_vs_unrevised"]
        and exp_c_summary["vanished_gain_vs_unrevised"] >= cr["pc_min_vanished_gain_vs_unrevised"]
        and exp_c_summary["max_w1_pinned_regression"] <= cr["pc_max_w1_pinned_regression"]
        and exp_c_summary["mean_w1_autonomous_recall_ll"] <= cr["pc_max_w1_autonomous_recall_ll"]
        and exp_c_summary["mean_w4_ablate_revision_only_degradation"] >= cr["pc_min_w4_ablate_revision_only_degradation"]
        and exp_c_summary["mean_w4_preserved_gain_vs_fixed_base"] >= cr["pc_min_w4_preserved_gain_vs_fixed_base"]
    )
    p_s = (
        bh_reg <= cr["ps_max_budget_hard_reg_vs_fixed_base"]
        and (null_lv_ll - null_adapt_ll) <= cr["ps_max_null_excess_over_adapt"]
        and null_ver_ops <= cr["ps_max_null_verified_ops"]
        and null_struct_dom <= cr["ps_max_null_struct_dom"]
    )

    checks = {
        "pa_exp_a_verified_ops_template_control_and_interventions": p_a,
        "pb_exp_b_calibrated_deep_and_adaptive_allocation": p_b,
        "pc_exp_c_genuine_noniso_revision_and_w4_ablation": p_c,
        "ps_budget_hard_and_iid_null_safety": p_s,
    }
    summary = {
        "static_pos12_ll": pos12_ll,
        "static_pos12_brier": pos12_brier,
        "static_pos12_cum_ll": pos12_cum_ll,
        "static_non_xor6_ll": non_xor6_ll,
        "static_deep3_ll": deep3_ll,
        "static_deep3_adapt_null_ll": deep_adapt_null_ll,
        "static_deep3_max_single_ll": deep_max_single_ll,
        "static_extrap_ll": extrap_ll,
        "static_harm3_ll": harm3_ll,
        "static_by_family_ll": by_fam,
        "static_oracle_pos12_ll": mean(static_chains[cid]["oracle_evaluator_only"]["log_loss"] for cid in pos12),
        "provenance_all_ok": prov_all_ok,
        "verified_op_rate_pos12": ver_pos12_rate,
        "false_verified_ops_neg6": false_ver_neg,
        "interventions_pos12": iv_summary,
        "compute_cost_pos12": {
            "mean_w3_evals": evals_w3_pos12,
            "mean_cumulative_evals_w1w2w3": evals_cum_pos12,
            "w1w2_investment_evals_lv": w12_invest,
            "amortization_break_even_worlds_vs_fixed_strong": amortize_worlds,
        },
        "storage_and_compression_pos12": {
            "program_ast_node_compression_ratio": prog_comp_ratio,
            "mean_total_library_storage_bytes": mean_storage_bytes,
            "mean_total_definition_nodes": mean_def_nodes,
        },
        "exp_c_noniso_revision": exp_c_summary,
        "safety": {
            "budget_hard_reg_vs_fixed_base": bh_reg,
            "iid_null_lv_ll": null_lv_ll,
            "iid_null_adapt_ll": null_adapt_ll,
            "iid_null_excess_over_adapt": null_lv_ll - null_adapt_ll,
            "iid_null_verified_ops": null_ver_ops,
            "iid_null_struct_dom": null_struct_dom,
        },
        "temporal_regression_021_separated": temporal_summary,
    }

    write_new(
        folder / "evaluation.json",
        {
            "summary": summary,
            "contract_checks": checks,
            "contract_condition_met": all(checks.values()),
            "static_chains": static_chains,
            "temporal_chains": temporal_chains,
            "sealed_leaks": 0,
            "evaluator_cpu_seconds": time.process_time() - start,
        },
    )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
