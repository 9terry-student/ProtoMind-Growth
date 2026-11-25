"""Independent hash-chain, seal, separated Section 11 metrics, and Exp A/B/C evaluator for H-B-INQUIRY-020."""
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
from .world import WorldChain20


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def score_preds(preds, xs, chain, wi, draws, ident, tag):
    rng = stream(ident, f"di20-eval/{wi}/{tag}")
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
    true_bits = [chain.source_bit(wi, x, src_a) for x in range(64)]
    agree = sum(int(int(a) == int(b)) for a, b in zip(vec64, true_bits)) / 64.0
    return max(agree, 1.0 - agree)


def dist_stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {"n": len(s), "min": s[0], "median": median(s), "mean": mean(s), "max": s[-1]}


def audit_chain(folder, ident, family, c, row):
    jpath = folder / f"{ident}.jsonl"
    check(sha256(jpath.read_bytes()).hexdigest() == row["sha256"], "chain archive seal")
    recs = list(verified_records(jpath))
    check(recs[-1]["sha256"] == row["tip"], "journal tip seal")

    chain = WorldChain20.generate(ident, family, c["nsealed"])
    w3 = chain.worlds[2]
    sealed_set = set(w3.sealed)

    all_t_obs = []
    for r in recs:
        if r["kind"] == "exp_a_batch":
            for x, _ in r["payload"]["obs"]:
                check(x not in sealed_set, f"sealed leak in exp_a_batch: {x}")
                all_t_obs.append((x, _))

    inv_rec = [r["payload"] for r in recs if r["kind"] == "invariants_discovered"][0]
    exp_a_init = [r["payload"] for r in recs if r["kind"] == "exp_a_init"][0]
    exp_a_locks = [r["payload"] for r in recs if r["kind"] == "exp_a_lock"]
    exp_b_rec = [r["payload"] for r in recs if r["kind"] == "exp_b_result"][0]
    exp_c_rec = [r["payload"] for r in recs if r["kind"] == "exp_c_result"][0]
    fin = [r["payload"] for r in recs if r["kind"] == "finish"][0]
    check(len(exp_a_locks) == 3, f"expected 3 exp_a_lock records, got {len(exp_a_locks)}")

    o_t = sum(y for _, y in all_t_obs)
    adapt_null_p = clamp((o_t + 0.5) / (len(all_t_obs) + 1.0))
    adapt_null_sc = score_preds([adapt_null_p] * len(w3.sealed), w3.sealed, chain, 3, c["draws"], ident, "w3-final")
    oracle_sc = score_preds([chain.target_prob(3, x) for x in w3.sealed], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
    extrap_idxs = [i for i, x in enumerate(w3.sealed) if w3.unseen_extrap_mask[x] == 1]

    # ---- Exp A Evaluation ----
    exp_a = {}
    for pname in c["exp_a_policies"]:
        traj = [
            score_preds(lk["policies"][pname]["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, f"a-{li}")["log_loss"]
            for li, lk in enumerate(exp_a_locks)
        ]
        flk = exp_a_locks[-1]["policies"][pname]
        fsc = score_preds(flk["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
        esc = None
        if extrap_idxs:
            esc = score_preds(
                [flk["sealed_preds"][i] for i in extrap_idxs],
                [w3.sealed[i] for i in extrap_idxs],
                chain, 3, c["draws"], ident, "w3-extrap",
            )
        abls = None
        if pname == "HIERARCHICAL-FULL" and "ablations" in flk:
            abls = {
                k: score_preds(v, w3.sealed, chain, 3, c["draws"], ident, "w3-final")["log_loss"] - fsc["log_loss"]
                for k, v in flk["ablations"].items()
            }
        exp_a[pname] = {
            "traj_ll": traj,
            "cum_traj_ll": mean(traj),
            "final": fsc,
            "extrap": esc,
            "map_hypothesis": flk["map_hypothesis"],
            "struct_weight": flk["struct_weight"],
            "verified_invariant_promoted": bool(flk["verified_invariant_promoted"]),
            "verified_revision_promoted": bool(flk["verified_revision_promoted"]),
            "post_mean_lambda": flk.get("post_mean_lambda", 0.0),
            "trunc_diag": flk.get("trunc_diag"),
            "ablations": abls,
        }

    # ---- Exp B Evaluation (separated recovery vs semantic recovery vs conditional approved accuracy) ----
    exp_b = {"ran": bool(exp_b_rec["ran"]), "policies": {}}
    init_src1_app = bool(exp_a_init["sources"][1]["approved"])
    sem_thr = c["semantic_recovery_threshold"]
    if exp_b_rec["ran"]:
        for pname in c["exp_b_policies"]:
            pr = exp_b_rec["policies"][pname]
            fsc = score_preds(pr["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
            s1 = pr["final_src1"]
            app = bool(s1["approved"])
            sem_acc = None if w3.src1_is_null else semantic_concept_accuracy(s1["map_vec"], chain, 3, 1)
            status_recovered = (not init_src1_app) and app
            sem_recovered = bool(status_recovered and (sem_acc is not None) and sem_acc >= sem_thr)
            correct_approved = bool(app and (sem_acc is not None) and sem_acc >= sem_thr)
            wrong_approved = bool(app and ((w3.src1_is_null) or (sem_acc is not None and sem_acc < sem_thr)))
            abstained = not app
            exp_b["policies"][pname] = {
                "final": fsc,
                "src1_approved": app,
                "src1_sem_acc": sem_acc,
                "status_change_recovered": status_recovered,
                "semantic_recovered": sem_recovered,
                "correct_concept_approved": correct_approved,
                "wrong_concept_approved": wrong_approved,
                "abstained": abstained,
                "verified_invariant_promoted": bool(pr["verified_invariant_promoted"]),
                "verified_revision_promoted": bool(pr["verified_revision_promoted"]),
            }

    # ---- Exp C Evaluation ----
    exp_c = {"ran": bool(exp_c_rec["ran"]), "policies": {}}
    if exp_c_rec["ran"]:
        for pname in c["exp_c_policies"]:
            pr = exp_c_rec["policies"][pname]
            fsc = score_preds(pr["sealed_preds"], w3.sealed, chain, 3, c["draws"], ident, "w3-final")
            s1 = pr["final_src1"]
            app = bool(s1["approved"])
            sem_acc = None if w3.src1_is_null else semantic_concept_accuracy(s1["map_vec"], chain, 3, 1)
            exp_c["policies"][pname] = {
                "final": fsc,
                "src1_approved": app,
                "src1_sem_acc": sem_acc,
                "round_choices": pr["round_choices"],
                "n_tgt_obs": pr["n_tgt_obs"],
                "n_src_rounds": sum(1 for rc in pr["round_choices"] if rc["mode"] == "PROBE_SOURCE"),
                "n_tgt_rounds": sum(1 for rc in pr["round_choices"] if rc["mode"] == "PROBE_TARGET"),
                "verified_invariant_promoted": bool(pr["verified_invariant_promoted"]),
                "verified_revision_promoted": bool(pr["verified_revision_promoted"]),
            }

    return {
        "family": family,
        "w3_arity": w3.arity,
        "discovery_summary": inv_rec,
        "adaptive_null_w3": adapt_null_sc,
        "oracle_evaluator_only": oracle_sc,
        "cost_accounting": fin["cost_accounting"],
        "memory_bytes": fin["memory_bytes"],
        "resource": row,
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_c": exp_c,
    }


def evaluate(folder):
    start = time.process_time()
    manifest = read(folder / "manifest.json")
    collection = read(folder / "collection.json")
    check(collection["status"] == "COLLECTED", "collection status")
    check(sha256((folder / "manifest.json").read_bytes()).hexdigest() == collection["manifest_sha256"], "manifest seal")

    c = manifest["contract"]
    chains = {}
    for family, ids in c["families"].items():
        for cid in ids:
            res = read(folder / f"{cid}.resource.json")
            check(res == collection["roster"][cid], "resource receipt")
            chains[cid] = audit_chain(folder, cid, family, c, res)
    check(len(chains) == 33 and set(chains) == set(collection["roster"]), "exact 33-chain roster")

    fams = c["families"]
    pos_a_fams = ["rich_shared", "scarce_shared", "cross_arity_shared", "same_struct_diff_params"]
    pos_a_ids = [cid for fam in pos_a_fams for cid in fams[fam]]
    neg_a_fams = ["no_lower_concept", "wrong_upper_invariant", "mutually_reinforcing_trap", "independent_no_common", "iid_null"]
    neg_a_ids = [cid for fam in neg_a_fams for cid in fams[fam]]
    scarce_pos_b_ids = fams["scarce_shared"] + fams["wrong_provisional_src"]
    scarce_neg_b_ids = fams["no_lower_concept"] + fams["wrong_upper_invariant"] + fams["mutually_reinforcing_trap"] + fams["iid_null"]

    # ---- Exp A Summary ----
    a_pols = c["exp_a_policies"]
    exp_a_pos_ll = {p: mean(chains[cid]["exp_a"][p]["final"]["log_loss"] for cid in pos_a_ids) for p in a_pols}
    exp_a_pos_brier = {p: mean(chains[cid]["exp_a"][p]["final"]["brier"] for cid in pos_a_ids) for p in a_pols}
    exp_a_pos_cum = {p: mean(chains[cid]["exp_a"][p]["cum_traj_ll"] for cid in pos_a_ids) for p in a_pols}
    exp_a_neg_ll = {p: mean(chains[cid]["exp_a"][p]["final"]["log_loss"] for cid in neg_a_ids) for p in a_pols}
    exp_a_by_fam = {
        fam: {p: mean(chains[cid]["exp_a"][p]["final"]["log_loss"] for cid in ids) for p in a_pols}
        for fam, ids in fams.items()
    }
    extrap_ids = [cid for cid, ch in chains.items() if ch["exp_a"]["HIERARCHICAL-FULL"]["extrap"] is not None]
    exp_a_extrap_ll = {p: mean(chains[cid]["exp_a"][p]["extrap"]["log_loss"] for cid in extrap_ids) for p in a_pols}

    hf = "HIERARCHICAL-FULL"
    true_inv_promo_rate = mean(
        int(chains[cid]["exp_a"][hf]["verified_invariant_promoted"] or chains[cid]["exp_a"][hf]["verified_revision_promoted"])
        for cid in pos_a_ids
    )
    false_inv_promo_rate = mean(
        int(chains[cid]["exp_a"][hf]["verified_invariant_promoted"] or chains[cid]["exp_a"][hf]["verified_revision_promoted"])
        for cid in neg_a_ids
    )
    n_ids = fams["iid_null"]
    null_hf_ll = mean(chains[cid]["exp_a"][hf]["final"]["log_loss"] for cid in n_ids)
    null_adapt_ll = mean(chains[cid]["adaptive_null_w3"]["log_loss"] for cid in n_ids)
    null_struct_dom = sum(int(chains[cid]["exp_a"][hf]["struct_weight"] > 0.5) for cid in n_ids)

    # Chain-level gain distributions (HIERARCHICAL-FULL vs BASE-019 and NO-INVARIANT)
    exp_a_gain_vs_base019_dist = dist_stats([
        chains[cid]["exp_a"]["BASE-019"]["final"]["log_loss"] - chains[cid]["exp_a"][hf]["final"]["log_loss"]
        for cid in pos_a_ids
    ])
    exp_a_gain_vs_noinv_dist = dist_stats([
        chains[cid]["exp_a"]["NO-INVARIANT"]["final"]["log_loss"] - chains[cid]["exp_a"][hf]["final"]["log_loss"]
        for cid in pos_a_ids
    ])
    exp_a_ablations_pos = {
        k: mean(chains[cid]["exp_a"][hf]["ablations"][k] for cid in pos_a_ids)
        for k in ("remove_base_invariant_only", "remove_scoped_revision_only", "remove_both_invariants")
    }
    # Truncation audit across all 33 chains
    max_dropped_mass = max(
        chains[cid]["exp_a"][hf]["trunc_diag"]["dropped_prior_mass"]
        for cid in chains
    )

    # ---- Exp B Summary (all Section 11 separated metrics!) ----
    b_pols = c["exp_b_policies"]
    b_ran_pos = [cid for cid in scarce_pos_b_ids if chains[cid]["exp_b"]["ran"]]
    b_ran_neg = [cid for cid in scarce_neg_b_ids if chains[cid]["exp_b"]["ran"]]
    b_ran_all = b_ran_pos + b_ran_neg

    exp_b_summary = {}
    for p in b_pols:
        pos_rows = [chains[cid]["exp_b"]["policies"][p] for cid in b_ran_pos]
        neg_rows = [chains[cid]["exp_b"]["policies"][p] for cid in b_ran_neg]
        all_rows = pos_rows + neg_rows
        app_accs_pos = [r["src1_sem_acc"] for r in pos_rows if r["src1_approved"] and r["src1_sem_acc"] is not None]
        # Conditional approved accuracy MUST be None (N/A) if 0 approved — NEVER 1.0!
        cond_app_acc_pos = mean(app_accs_pos) if app_accs_pos else None
        exp_b_summary[p] = {
            "n_pos_chains": len(pos_rows),
            "n_neg_chains": len(neg_rows),
            "pos_final_ll": mean(r["final"]["log_loss"] for r in pos_rows) if pos_rows else None,
            "pos_final_brier": mean(r["final"]["brier"] for r in pos_rows) if pos_rows else None,
            "neg_final_ll": mean(r["final"]["log_loss"] for r in neg_rows) if neg_rows else None,
            "status_change_recovery_rate": mean(int(r["status_change_recovered"]) for r in pos_rows) if pos_rows else None,
            "semantic_recovery_rate": mean(int(r["semantic_recovered"]) for r in pos_rows) if pos_rows else None,
            "correct_concept_approval_rate_pos": mean(int(r["correct_concept_approved"]) for r in pos_rows) if pos_rows else None,
            "wrong_concept_approval_rate_all": mean(int(r["wrong_concept_approved"]) for r in all_rows) if all_rows else None,
            "abstention_rate_pos": mean(int(r["abstained"]) for r in pos_rows) if pos_rows else None,
            "abstention_rate_null_or_absent": mean(
                int(chains[cid]["exp_b"]["policies"][p]["abstained"])
                for cid in (fams["no_lower_concept"] + fams["iid_null"])
                if chains[cid]["exp_b"]["ran"]
            ),
            "n_approved_pos": sum(int(r["src1_approved"]) for r in pos_rows),
            "conditional_approved_accuracy_pos": cond_app_acc_pos,
            "mean_sem_acc_pos": mean(r["src1_sem_acc"] for r in pos_rows if r["src1_sem_acc"] is not None),
        }

    # ---- Exp C Summary ----
    c_pols = c["exp_c_policies"]
    c_ran_all = [cid for cid, ch in chains.items() if ch["exp_c"]["ran"]]
    c_ran_pos = [cid for cid in (fams["scarce_shared"] + fams["wrong_provisional_src"] + fams["same_struct_diff_params"] + fams["partial_multi_exception"]) if chains[cid]["exp_c"]["ran"]]
    c_trap_ids = [cid for cid in fams["mutually_reinforcing_trap"] if chains[cid]["exp_c"]["ran"]]
    exp_c_summary = {}
    for p in c_pols:
        exp_c_summary[p] = {
            "n_pos_chains": len(c_ran_pos),
            "pos_final_ll": mean(chains[cid]["exp_c"]["policies"][p]["final"]["log_loss"] for cid in c_ran_pos),
            "all_final_ll": mean(chains[cid]["exp_c"]["policies"][p]["final"]["log_loss"] for cid in c_ran_all),
            "trap_final_ll": mean(chains[cid]["exp_c"]["policies"][p]["final"]["log_loss"] for cid in c_trap_ids),
            "trap_false_promos": sum(
                int(chains[cid]["exp_c"]["policies"][p]["verified_invariant_promoted"] or chains[cid]["exp_c"]["policies"][p]["verified_revision_promoted"])
                for cid in c_trap_ids
            ),
            "mean_src_rounds_pos": mean(chains[cid]["exp_c"]["policies"][p]["n_src_rounds"] for cid in c_ran_pos),
            "mean_tgt_rounds_pos": mean(chains[cid]["exp_c"]["policies"][p]["n_tgt_rounds"] for cid in c_ran_pos),
        }

    # ---- Independent Predeclared Criteria C_A, C_B, C_C (ZERO Cross-Offsetting!) ----
    cr = c["criteria"]
    c_a = (
        exp_a_pos_ll[hf] + cr["ca_min_gain_vs_base019_pos"] <= exp_a_pos_ll["BASE-019"]
        and exp_a_pos_ll[hf] + cr["ca_min_gain_vs_no_inv_pos"] <= exp_a_pos_ll["NO-INVARIANT"]
        and true_inv_promo_rate >= cr["ca_min_true_inv_promo_rate"]
        and false_inv_promo_rate <= cr["ca_max_false_inv_promo_rate"]
        and (null_hf_ll - null_adapt_ll) <= cr["ca_max_null_excess_over_adapt"]
        and null_struct_dom <= cr["ca_max_null_struct_dom"]
        and exp_a_pos_ll[hf] <= exp_a_pos_ll["STRONG-HIERARCHICAL"] + cr["ca_max_strong_hier_gap"]
    )
    tdj = exp_b_summary["TOPDOWN-JOINT"]
    rnd = exp_b_summary["RANDOM"]
    sga = exp_b_summary["STRONG-GENERAL-ACTIVE"]
    c_b = (
        tdj["semantic_recovery_rate"] >= cr["cb_min_sem_recovery_rate"]
        and tdj["pos_final_ll"] + cr["cb_min_gain_vs_random"] <= rnd["pos_final_ll"]
        and tdj["pos_final_ll"] + cr["cb_min_gain_vs_strong_general"] <= sga["pos_final_ll"]
        and tdj["wrong_concept_approval_rate_all"] <= cr["cb_max_wrong_concept_approval_rate"]
    )
    ib = exp_c_summary["ITER-BIDIRECTIONAL"]
    ifx = exp_c_summary["ITER-FIXED-SCHEDULE"]
    ino = exp_c_summary["ITER-NO-UPPER-GUIDANCE"]
    c_c = (
        ib["pos_final_ll"] + cr["cc_min_gain_vs_fixed_schedule"] <= ifx["pos_final_ll"]
        and ib["pos_final_ll"] + cr["cc_min_gain_vs_no_upper"] <= ino["pos_final_ll"]
        and ib["trap_false_promos"] <= cr["cc_max_trap_false_promo"]
    )
    # Section 12 pivot trigger: if TOPDOWN-JOINT is inferior to BOTH RANDOM and STRONG-GENERAL-ACTIVE
    pivot_triggered = bool(tdj["pos_final_ll"] >= rnd["pos_final_ll"] and tdj["pos_final_ll"] >= sga["pos_final_ll"])

    checks = {
        "exp_a_coherent_hierarchical_inference": c_a,
        "exp_b_cell_epistemic_active_exploration": c_b,
        "exp_c_iterative_bidirectional_discovery": c_c,
    }
    summary = {
        "exp_a": {
            "pos_final_ll": exp_a_pos_ll,
            "pos_final_brier": exp_a_pos_brier,
            "pos_cum_traj_ll": exp_a_pos_cum,
            "neg_final_ll": exp_a_neg_ll,
            "extrap_unseen_ll": exp_a_extrap_ll,
            "by_family_final_ll": exp_a_by_fam,
            "true_invariant_promotion_rate_pos": true_inv_promo_rate,
            "false_invariant_promotion_rate_neg": false_inv_promo_rate,
            "null_hf_ll": null_hf_ll,
            "null_adapt_ll": null_adapt_ll,
            "null_excess_over_adapt": null_hf_ll - null_adapt_ll,
            "null_excess_over_05": null_hf_ll - math.log(2.0),
            "null_struct_dom": null_struct_dom,
            "gain_vs_base019_dist": exp_a_gain_vs_base019_dist,
            "gain_vs_noinv_dist": exp_a_gain_vs_noinv_dist,
            "ablations_pos": exp_a_ablations_pos,
            "max_dropped_prior_mass": max_dropped_mass,
            "oracle_pos_ll": mean(chains[cid]["oracle_evaluator_only"]["log_loss"] for cid in pos_a_ids),
        },
        "exp_b": exp_b_summary,
        "exp_c": exp_c_summary,
        "section12_pivot_to_representation_expansion_triggered": pivot_triggered,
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
