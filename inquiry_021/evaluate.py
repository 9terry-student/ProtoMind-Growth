"""Independent evaluator for H-B-INQUIRY-021 (9 causal controls, 4 operator interventions, Exp C genealogy, and separate temporal rollout eval)."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import time

from inquiry_014.policy import clamp
from world_discovery_b.record import verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream
from .world import StatefulDelayedTemporalChain21, StaticChain21


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def score_static_preds(preds, xs, chain, wi, draws, ident, tag):
    rng = stream(ident, f"di21-eval/{wi}/{tag}")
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


def score_temporal_rollout(preds, eval_trace):
    ll_sum, br_sum, acc_sum = 0.0, 0.0, 0.0
    for p, (_, y, p_true) in zip(preds, eval_trace):
        p = clamp(p)
        ll_sum += -(math.log(p) if y else math.log(1.0 - p))
        br_sum += (p - y) ** 2
        acc_sum += int((p >= 0.5) == (p_true >= 0.5))
    n = len(eval_trace)
    return {"log_loss": ll_sum / n, "brier": br_sum / n, "rule_accuracy": acc_sum / n}


def audit_static_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")

    chain = StaticChain21.generate(ident, family, c["nsealed"])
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
    adapt_null_p = clamp((o_w3 + 0.5) / (len(all_w3_obs) + 1.0))
    adapt_null_sc = score_static_preds([adapt_null_p] * len(w3.sealed), w3.sealed, chain, 3, c["draws"], ident, "w3-final")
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
        pol_res[pname] = {
            "traj_ll": traj,
            "cum_traj_ll": mean(traj),
            "final": fsc,
            "extrap": esc,
            "struct_weight": flk["struct_weight"],
            "map_kind": flk["map_kind"],
            "evals_used": flk["evals_used"],
            "dedup_pruned": flk["dedup_pruned"],
            "max_depth_reached": flk["max_depth_reached"],
            "best_nodes": flk.get("best_nodes", 0),
            "best_inline_nodes": flk.get("best_inline_nodes", 0),
            "best_called_ops": flk.get("best_called_ops", []),
            "promoted_ops": flk.get("promoted_ops", []),
        }

    # Audit 4 causal interventions on LIBRARY-GROWTH referenced operators
    iv_raw = locks[-1]["policies"]["LIBRARY-GROWTH"].get("interventions") or {"ran": False}
    iv_eval = {"ran": bool(iv_raw.get("ran", False))}
    if iv_eval["ran"]:
        sc_orig = score_static_preds(iv_raw["orig_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_blk = score_static_preds(iv_raw["block_use_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_sub = score_static_preds(iv_raw["non_equiv_sub_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_res = score_static_preds(iv_raw["restore_orig_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_shm = score_static_preds(iv_raw["sham_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_inl = score_static_preds(iv_raw["inline_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        iv_eval.update({
            "target_op": iv_raw["target_op"],
            "non_equiv_hamming": iv_raw["non_equiv_hamming"],
            "block_degradation": sc_blk - sc_orig,
            "non_equiv_sub_degradation": sc_sub - sc_orig,
            "restore_abs_err": abs(sc_res - sc_orig),
            "sham_abs_err": abs(sc_shm - sc_orig),
            "inline_abs_err": abs(sc_inl - sc_orig),
        })

    # Audit Exp C revision + W1 snapshot retention + W4 reuse on partial_and_revision
    exp_c_eval = None
    exp_c_recs = [r["payload"] for r in recs if r["kind"] == "exp_c_revision"]
    if exp_c_recs:
        ec = exp_c_recs[0]
        w1 = chain.worlds[0]
        w4 = chain.worlds[3]
        sc_w3_unrev = score_static_preds(ec["w3_unrevised_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_w3_rev = score_static_preds(ec["w3_revised_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"]
        sc_w1_init = score_static_preds(disc[0]["w1_initial_sealed_preds"], w1.sealed, chain, 1, c["draws"], ident, "w1-ret")["log_loss"]
        sc_w1_ret = score_static_preds(ec["w1_retained_preds"], w1.sealed, chain, 1, c["draws"], ident, "w1-ret")["log_loss"]
        sc_w4_lg = score_static_preds(ec["w4_library_growth_preds"], w4.sealed, chain, 4, c["draws"], ident, "w4-reuse")["log_loss"]
        sc_w4_fb = score_static_preds(ec["w4_fixed_base_preds"], w4.sealed, chain, 4, c["draws"], ident, "w4-reuse")["log_loss"]
        exp_c_eval = {
            "revision_applied": ec["revision_applied"],
            "revision_type": ec["revision_type"],
            "w3_unrevised_ll": sc_w3_unrev,
            "w3_revised_ll": sc_w3_rev,
            "w3_revision_gain": sc_w3_unrev - sc_w3_rev,
            "w1_initial_ll": sc_w1_init,
            "w1_retained_ll": sc_w1_ret,
            "w1_retention_regression": sc_w1_ret - sc_w1_init,
            "w4_library_growth_ll": sc_w4_lg,
            "w4_fixed_base_ll": sc_w4_fb,
            "w4_reuse_gain": sc_w4_fb - sc_w4_lg,
            "w4_called_ops": ec["w4_called_ops"],
        }

    return {
        "kind": "static",
        "family": family,
        "w3": pol_res,
        "interventions": iv_eval,
        "exp_c": exp_c_eval,
        "adaptive_null_w3": adapt_null_sc,
        "oracle_evaluator_only": oracle_sc,
        "library_summary": fin,
        "resource": row,
    }


def audit_temporal_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")

    chain = StatefulDelayedTemporalChain21.generate(ident)
    ev_tr = chain.simulate_rollout(3, c["temporal_eval_steps"], "eval")
    tw3 = [r["payload"] for r in recs if r["kind"] == "temporal_world" and r["payload"]["world_idx"] == 3][0]
    fin = [r["payload"] for r in recs if r["kind"] == "finish"][0]

    pol_scores = {}
    for pname, pdata in tw3["policies"].items():
        sc = score_temporal_rollout(pdata["preds"], ev_tr)
        pol_scores[pname] = {**sc, "evals": pdata["evals"], "called_ops": pdata.get("called_ops", [])}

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
    pos12 = sf["repeated_subexpr"] + sf["deep_multilayer_comp"] + sf["hard_beyond_shallow"] + sf["partial_and_revision"]
    deep6 = sf["deep_multilayer_comp"] + sf["hard_beyond_shallow"]
    extrap_ids = [cid for cid in deep6 if static_chains[cid]["w3"]["LIBRARY-GROWTH"]["extrap"] is not None]

    pos12_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in pos12) for p in pols}
    pos12_brier = {p: mean(static_chains[cid]["w3"][p]["final"]["brier"] for cid in pos12) for p in pols}
    pos12_cum = {p: mean(static_chains[cid]["w3"][p]["cum_traj_ll"] for cid in pos12) for p in pols}
    deep6_ll = {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in deep6) for p in pols}
    extrap_ll = {p: mean(static_chains[cid]["w3"][p]["extrap"]["log_loss"] for cid in extrap_ids) for p in pols}
    by_fam = {
        fam: {p: mean(static_chains[cid]["w3"][p]["final"]["log_loss"] for cid in ids) for p in pols}
        for fam, ids in sf.items()
    }

    # Causal intervention aggregates over pos12 chains where an operator was actually referenced
    iv_pos = [static_chains[cid]["interventions"] for cid in pos12 if static_chains[cid]["interventions"]["ran"]]
    iv_summary = {
        "n_referenced_pos12": len(iv_pos),
        "mean_block_degradation": mean(x["block_degradation"] for x in iv_pos) if iv_pos else 0.0,
        "mean_non_equiv_sub_degradation": mean(x["non_equiv_sub_degradation"] for x in iv_pos) if iv_pos else 0.0,
        "max_restore_abs_err": max((x["restore_abs_err"] for x in iv_pos), default=0.0),
        "max_sham_abs_err": max((x["sham_abs_err"] for x in iv_pos), default=0.0),
        "max_inline_abs_err": max((x["inline_abs_err"] for x in iv_pos), default=0.0),
    }

    # Level >= 2 operator invention rate on deep6
    lvl2_rate_deep = mean(int(static_chains[cid]["library_summary"]["max_op_level"] >= 2) for cid in deep6)

    # Exp C aggregates on partial_and_revision
    ec_list = [static_chains[cid]["exp_c"] for cid in sf["partial_and_revision"]]
    exp_c_summary = {
        "n_revised": sum(int(x["revision_applied"]) for x in ec_list),
        "mean_w3_revision_gain": mean(x["w3_revision_gain"] for x in ec_list),
        "max_w1_retention_regression": max(x["w1_retention_regression"] for x in ec_list),
        "mean_w4_reuse_gain": mean(x["w4_reuse_gain"] for x in ec_list),
        "w4_library_growth_ll": mean(x["w4_library_growth_ll"] for x in ec_list),
        "w4_fixed_base_ll": mean(x["w4_fixed_base_ll"] for x in ec_list),
    }

    # Safety on no_common_structure & iid_null
    n_ids = sf["iid_null"]
    null_lg_ll = mean(static_chains[cid]["w3"]["LIBRARY-GROWTH"]["final"]["log_loss"] for cid in n_ids)
    null_adapt_ll = mean(static_chains[cid]["adaptive_null_w3"]["log_loss"] for cid in n_ids)
    null_ver_ops = sum(static_chains[cid]["library_summary"]["verified_op_count"] for cid in n_ids)
    null_struct_dom = sum(int(static_chains[cid]["w3"]["LIBRARY-GROWTH"]["struct_weight"] > 0.5) for cid in n_ids)
    no_comm_reg = by_fam["no_common_structure"]["LIBRARY-GROWTH"] - by_fam["no_common_structure"]["FIXED-BASE"]

    # Compression & eval efficiency on pos12
    lg_nodes = [static_chains[cid]["w3"]["LIBRARY-GROWTH"]["best_nodes"] for cid in pos12]
    lg_inl = [static_chains[cid]["w3"]["LIBRARY-GROWTH"]["best_inline_nodes"] for cid in pos12]
    comp_ratio = 1.0 - (sum(lg_nodes) / max(1, sum(lg_inl)))

    # Separate temporal metrics (NEVER mixed into static averages!)
    t_pols = ("FIXED-BASE", "FIXED-LARGE", "LIBRARY-GROWTH", "STRONG-PROGRAM-SYNTHESIS")
    obs_t_ids = [cid for cid, ch in temporal_chains.items() if not ch["partially_observable"]]
    po_t_ids = [cid for cid, ch in temporal_chains.items() if ch["partially_observable"]]
    temporal_summary = {
        "all_3_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in temporal_chains) for p in t_pols},
        "observable_2_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in obs_t_ids) for p in t_pols},
        "observable_2_rule_acc": {p: mean(temporal_chains[cid]["t3_rollout"][p]["rule_accuracy"] for cid in obs_t_ids) for p in t_pols},
        "partially_observable_1_rollout_ll": {p: mean(temporal_chains[cid]["t3_rollout"][p]["log_loss"] for cid in po_t_ids) for p in t_pols},
        "oracle_all_3_ll": mean(ch["oracle_evaluator_only"]["log_loss"] for ch in temporal_chains.values()),
    }

    # Predeclared independent criteria P_A, P_B, P_C, P_S
    cr = c["criteria"]
    lg = "LIBRARY-GROWTH"
    p_a = (
        pos12_ll[lg] + cr["pa_min_gain_vs_fixed_base"] <= pos12_ll["FIXED-BASE"]
        and pos12_ll[lg] + cr["pa_min_gain_vs_no_reuse"] <= pos12_ll["NO-OPERATOR-REUSE"]
        and pos12_ll[lg] + cr["pa_min_gain_vs_compression_only"] <= pos12_ll["COMPRESSION-ONLY"]
        and pos12_ll[lg] + cr["pa_min_gain_vs_random_macro"] <= pos12_ll["RANDOM-MACRO"]
        and iv_summary["n_referenced_pos12"] >= 6
        and iv_summary["mean_block_degradation"] >= cr["pa_min_block_degradation"]
        and iv_summary["mean_non_equiv_sub_degradation"] >= cr["pa_min_nonequiv_sub_degradation"]
        and iv_summary["max_restore_abs_err"] <= cr["pa_max_restore_or_sham_err"]
        and iv_summary["max_sham_abs_err"] <= cr["pa_max_restore_or_sham_err"]
        and iv_summary["max_inline_abs_err"] <= cr["pa_max_restore_or_sham_err"]
    )
    p_b = (
        deep6_ll[lg] + cr["pb_min_gain_vs_fixed_large_deep"] <= deep6_ll["FIXED-LARGE"]
        and deep6_ll[lg] + cr["pb_min_gain_vs_strong_synth_deep"] <= deep6_ll["STRONG-PROGRAM-SYNTHESIS"]
        and deep6_ll[lg] + cr["pb_min_gain_vs_strong_hier_deep"] <= deep6_ll["STRONG-HIERARCHICAL"]
        and lvl2_rate_deep >= cr["pb_min_level2_op_rate_deep"]
        and extrap_ll[lg] + cr["pb_min_extrap_gain_vs_fixed_base"] <= extrap_ll["FIXED-BASE"]
    )
    p_c = (
        exp_c_summary["mean_w3_revision_gain"] >= cr["pc_min_revision_gain_vs_unrevised"]
        and exp_c_summary["max_w1_retention_regression"] <= cr["pc_max_w1_retention_regression"]
        and exp_c_summary["mean_w4_reuse_gain"] >= cr["pc_min_w4_reuse_gain_vs_fixed_base"]
    )
    p_s = (
        no_comm_reg <= cr["ps_max_no_common_regression_vs_fixed_base"]
        and (null_lg_ll - null_adapt_ll) <= cr["ps_max_null_excess_over_adapt"]
        and null_ver_ops <= cr["ps_max_null_verified_ops"]
        and null_struct_dom <= cr["ps_max_null_struct_dom"]
    )

    checks = {
        "pa_exp_a_operator_invention_reuse_and_interventions": p_a,
        "pb_exp_b_multilayer_synthesis_and_strong_baselines": p_b,
        "pc_exp_c_counterexample_revision_retention_and_w4": p_c,
        "ps_non_common_and_iid_null_safety": p_s,
    }
    summary = {
        "static_pos12_ll": pos12_ll,
        "static_pos12_brier": pos12_brier,
        "static_pos12_cum_ll": pos12_cum,
        "static_deep6_ll": deep6_ll,
        "static_extrap_ll": extrap_ll,
        "static_by_family_ll": by_fam,
        "static_oracle_pos12_ll": mean(static_chains[cid]["oracle_evaluator_only"]["log_loss"] for cid in pos12),
        "interventions_pos12": iv_summary,
        "level2_op_rate_deep6": lvl2_rate_deep,
        "pos12_node_compression_ratio": comp_ratio,
        "pos12_mean_evals": {p: mean(static_chains[cid]["w3"][p]["evals_used"] for cid in pos12) for p in pols},
        "exp_c_partial_revision": exp_c_summary,
        "safety": {
            "no_common_reg_vs_fixed_base": no_comm_reg,
            "iid_null_lg_ll": null_lg_ll,
            "iid_null_adapt_ll": null_adapt_ll,
            "iid_null_excess_over_adapt": null_lg_ll - null_adapt_ll,
            "iid_null_excess_over_05": null_lg_ll - math.log(2.0),
            "iid_null_verified_ops": null_ver_ops,
            "iid_null_struct_dom": null_struct_dom,
        },
        "temporal_stateful_delayed": temporal_summary,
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
