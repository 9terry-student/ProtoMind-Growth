"""Experiment A (Section 6): Two-Part Identical-Experience Replay for H-B-INQUIRY-009.

  Part A1 — Fixed-Genealogy Replay:
    On identical observation streams AND identical candidate proposal/verification genealogy,
    directly swaps ONLY hard-commit prediction vs soft provisional model-average prediction
    (both under legacy_008 gate: HARD-008 vs SOFT-PRED, and under E-process gate: HARD-GATE vs SOFT-PRED-GATE).
    Isolates the exact causal effect of hard-commit delay on pre-obs online loss & checkpoint sealed holdout loss.

  Part A2 — Free-Growth Replay:
    Provides the identical observation stream to all 8 representation learners
    (HARD-008, HARD-GATE, SOFT-PRED, SOFT-GATE, RAND-SOFT, TREE-A, TREE-ENS, FIX-BIG-A).
"""
import math
import time
import numpy as np

from inquiry_007.learner import StructuralSubsetLearner
from inquiry_008.replay import generate_sealed_experience_stream, score_sealed_panel
from inquiry_008.representation import AdaptiveTreeBaseline
from .models import AdaptiveTreeEnsemble, ProvisionalGrowthLearner, byte_footprint_for_any_learner

EPS = 1e-6


def _pre_obs_loss(p_pred, y):
    p = min(max(float(p_pred), EPS), 1.0 - EPS)
    b = (y - p) ** 2
    ll = -(math.log(p) if y else math.log(1.0 - p))
    return b, ll


def _make_replay_learner(name, k, n_actions, contract):
    if name == "FIX-BIG-A":
        return StructuralSubsetLearner(k, n_actions, contract["fix_big_learner"])
    if name == "TREE-A":
        return AdaptiveTreeBaseline(k, n_actions, contract["tree_baseline"])
    if name == "TREE-ENS":
        return AdaptiveTreeEnsemble(k, n_actions, contract["tree_ensemble"])
    if name == "HARD-008":
        return ProvisionalGrowthLearner(
            k, n_actions, contract["growth"], use_soft_pred=False, use_soft_act=False, gate_mode="legacy_008", random_proposals=False
        )
    if name == "HARD-GATE":
        return ProvisionalGrowthLearner(
            k, n_actions, contract["growth"], use_soft_pred=False, use_soft_act=False, gate_mode="e_process", random_proposals=False
        )
    if name == "SOFT-PRED":
        return ProvisionalGrowthLearner(
            k, n_actions, contract["growth"], use_soft_pred=True, use_soft_act=False, gate_mode="legacy_008", random_proposals=False
        )
    if name == "SOFT-GATE":
        return ProvisionalGrowthLearner(
            k, n_actions, contract["growth"], use_soft_pred=True, use_soft_act=True, gate_mode="e_process", random_proposals=False
        )
    if name == "RAND-SOFT":
        return ProvisionalGrowthLearner(
            k, n_actions, contract["growth"], use_soft_pred=True, use_soft_act=True, gate_mode="e_process", random_proposals=True
        )
    raise ValueError(name)


def run_replay_experiment(worlds, contract, prefix="di9"):
    t0 = time.perf_counter()
    k = int(contract["world_spec"]["n_sensors"])
    stream_kinds = ("balanced_random", "coverage_shared")
    cp_fracs = contract["checkpoint_fractions"]

    fixed_gen_rows = {sk: {"legacy_008": [], "e_process": []} for sk in stream_kinds}
    free_rows = {sk: {ln: [] for ln in contract["replay_free_learners"]} for sk in stream_kinds}
    per_world = {}

    for w in worlds:
        sealed_panel = w.sealed_holdout_panel(draws=int(contract["holdout_draws"]), prefix=prefix)
        disc_actions = w.discoverable_actions()
        per_world[w.ident] = {"family": w.family, "streams": {}}

        for sk in stream_kinds:
            obs, used_act = generate_sealed_experience_stream(w, sk, prefix=prefix)
            n_obs = len(obs)
            cp_steps = {f"{int(round(f*100))}": max(1, int(round(f * n_obs))) for f in cp_fracs}

            # --- Part A1: Fixed-Genealogy Replay (EXACT SAME tree/proposals, hard vs soft readout!) ---
            fg_out = {}
            for gate_mode in ("legacy_008", "e_process"):
                lrn = ProvisionalGrowthLearner(
                    k, w.n_actions, contract["growth"],
                    use_soft_pred=True, use_soft_act=False, gate_mode=gate_mode, random_proposals=False,
                )
                hard_onl_b = hard_onl_ll = soft_onl_b = soft_onl_ll = 0.0
                active_prov_steps = 0
                hard_prov_b = soft_prov_b = 0.0
                cp_hard = {}
                cp_soft = {}
                for step_i, (c, a, y, _, _) in enumerate(obs, 1):
                    p_hard = float(lrn.predict_consolidated_action(a)[c])
                    p_soft = float(lrn.predict_soft_action(a)[c])
                    hb, hll = _pre_obs_loss(p_hard, y)
                    sb, sll = _pre_obs_loss(p_soft, y)
                    hard_onl_b += hb; hard_onl_ll += hll
                    soft_onl_b += sb; soft_onl_ll += sll
                    if lrn.active_candidates[a]:
                        active_prov_steps += 1
                        hard_prov_b += hb
                        soft_prov_b += sb
                    lrn.observe(c, a, y, step=step_i - 1)
                    for cp_k, target_step in cp_steps.items():
                        if step_i == target_step:
                            cp_hard[cp_k] = score_sealed_panel(lrn.predict_consolidated_grid(), sealed_panel, w.sealed_contexts, disc_actions)["sealed_brier"]
                            cp_soft[cp_k] = score_sealed_panel(lrn.predict_soft_grid(), sealed_panel, w.sealed_contexts, disc_actions)["sealed_brier"]

                sc_hard = score_sealed_panel(lrn.predict_consolidated_grid(), sealed_panel, w.sealed_contexts, disc_actions)
                sc_soft = score_sealed_panel(lrn.predict_soft_grid(), sealed_panel, w.sealed_contexts, disc_actions)
                st = lrn.storage()
                fg_rec = {
                    "world": w.ident,
                    "family": w.family,
                    "hard_sealed_brier": sc_hard["sealed_brier"],
                    "soft_sealed_brier": sc_soft["sealed_brier"],
                    "sealed_gain_soft_over_hard": sc_hard["sealed_brier"] - sc_soft["sealed_brier"],
                    "hard_sealed_ll": sc_hard["sealed_log_loss"],
                    "soft_sealed_ll": sc_soft["sealed_log_loss"],
                    "hard_pre_obs_brier": hard_onl_b / n_obs,
                    "soft_pre_obs_brier": soft_onl_b / n_obs,
                    "pre_obs_gain_soft_over_hard": (hard_onl_b - soft_onl_b) / n_obs,
                    "hard_pre_obs_ll": hard_onl_ll / n_obs,
                    "soft_pre_obs_ll": soft_onl_ll / n_obs,
                    "active_provisional_steps": active_prov_steps,
                    "during_provisional_gain_brier": ((hard_prov_b - soft_prov_b) / active_prov_steps) if active_prov_steps > 0 else 0.0,
                    "checkpoint_hard_brier": cp_hard,
                    "checkpoint_soft_brier": cp_soft,
                    "mean_verification_delay": st["mean_verification_delay"],
                    "mean_candidate_lifetime": st["mean_candidate_lifetime"],
                    "proposals_total": st["independent_proposals_total"],
                    "consolidated_total": st["independent_proposals_consolidated"],
                    "rejected_total": st["independent_proposals_rejected"],
                    "stale_concepts": st["stale_concepts_after_source_retirement"],
                }
                fg_out[gate_mode] = fg_rec
                fixed_gen_rows[sk][gate_mode].append(fg_rec)

            # --- Part A2: Free-Growth Replay across all 8 learners ---
            free_out = {}
            for lname in contract["replay_free_learners"]:
                lrn = _make_replay_learner(lname, k, w.n_actions, contract)
                lt0 = time.process_time()
                onl_b = onl_ll = 0.0
                for step_i, (c, a, y, _, _) in enumerate(obs):
                    p_pre = lrn.predict_cell(c, a)
                    b_i, ll_i = _pre_obs_loss(p_pre, y)
                    onl_b += b_i; onl_ll += ll_i
                    if isinstance(lrn, ProvisionalGrowthLearner):
                        lrn.observe(c, a, y, step=step_i)
                    else:
                        lrn.observe(c, a, y)
                cpu_s = time.process_time() - lt0
                sc = score_sealed_panel(lrn.predict_grid(), sealed_panel, w.sealed_contexts, disc_actions)
                sc_cons = (
                    score_sealed_panel(lrn.predict_consolidated_grid(), sealed_panel, w.sealed_contexts, disc_actions)
                    if isinstance(lrn, ProvisionalGrowthLearner)
                    else sc
                )
                st = lrn.storage()
                if "total_serialized_bytes" not in st:
                    st = {**st, **byte_footprint_for_any_learner(lrn)}
                rec = {
                    "world": w.ident,
                    "family": w.family,
                    "sealed_brier": sc["sealed_brier"],
                    "sealed_log_loss": sc["sealed_log_loss"],
                    "sealed_excess_brier": sc["sealed_excess_brier"],
                    "consolidated_only_sealed_brier": sc_cons["sealed_brier"],
                    "pre_obs_brier": onl_b / n_obs,
                    "pre_obs_ll": onl_ll / n_obs,
                    "cpu_seconds": cpu_s,
                    "storage": st,
                }
                free_out[lname] = rec
                free_rows[sk][lname].append(rec)

            per_world[w.ident]["streams"][sk] = {
                "used_actions": used_act,
                "n_obs": n_obs,
                "fixed_genealogy": fg_out,
                "free_growth": free_out,
            }

    # Aggregate Part A1 & Part A2
    def _agg_fg(rows):
        if not rows:
            return {}
        n = len(rows)
        delays = [r["mean_verification_delay"] for r in rows if r["mean_verification_delay"] is not None]
        lifes = [r["mean_candidate_lifetime"] for r in rows if r["mean_candidate_lifetime"] is not None]
        cp_keys = list(rows[0]["checkpoint_hard_brier"].keys())
        return {
            "n_worlds": n,
            "hard_sealed_brier": sum(r["hard_sealed_brier"] for r in rows) / n,
            "soft_sealed_brier": sum(r["soft_sealed_brier"] for r in rows) / n,
            "mean_sealed_gain_soft_over_hard": sum(r["sealed_gain_soft_over_hard"] for r in rows) / n,
            "hard_pre_obs_brier": sum(r["hard_pre_obs_brier"] for r in rows) / n,
            "soft_pre_obs_brier": sum(r["soft_pre_obs_brier"] for r in rows) / n,
            "mean_pre_obs_gain_soft_over_hard": sum(r["pre_obs_gain_soft_over_hard"] for r in rows) / n,
            "mean_during_provisional_gain": sum(r["during_provisional_gain_brier"] for r in rows) / n,
            "checkpoint_hard_brier": {ck: sum(r["checkpoint_hard_brier"][ck] for r in rows) / n for ck in cp_keys},
            "checkpoint_soft_brier": {ck: sum(r["checkpoint_soft_brier"][ck] for r in rows) / n for ck in cp_keys},
            "mean_verification_delay": (sum(delays) / len(delays)) if delays else None,
            "mean_candidate_lifetime": (sum(lifes) / len(lifes)) if lifes else None,
            "proposals_total": sum(r["proposals_total"] for r in rows),
            "consolidated_total": sum(r["consolidated_total"] for r in rows),
            "rejected_total": sum(r["rejected_total"] for r in rows),
            "stale_concepts_total": sum(r["stale_concepts"] for r in rows),
        }

    def _agg_free(rows):
        if not rows:
            return {}
        n = len(rows)
        return {
            "n_worlds": n,
            "sealed_brier": sum(r["sealed_brier"] for r in rows) / n,
            "sealed_log_loss": sum(r["sealed_log_loss"] for r in rows) / n,
            "sealed_excess_brier": sum(r["sealed_excess_brier"] for r in rows) / n,
            "consolidated_only_sealed_brier": sum(r["consolidated_only_sealed_brier"] for r in rows) / n,
            "pre_obs_brier": sum(r["pre_obs_brier"] for r in rows) / n,
            "pre_obs_ll": sum(r["pre_obs_ll"] for r in rows) / n,
            "total_cpu_seconds": sum(r["cpu_seconds"] for r in rows),
            "mean_total_serialized_bytes": sum(r["storage"].get("total_serialized_bytes", 0) for r in rows) / n,
            "total_candidate_evaluations": sum(r["storage"].get("candidate_evaluations", 0) for r in rows),
            "proposals_total": sum(r["storage"].get("independent_proposals_total", 0) for r in rows),
            "consolidated_total": sum(r["storage"].get("independent_proposals_consolidated", 0) for r in rows),
            "concepts_total": sum(r["storage"].get("independent_verified_concepts", 0) for r in rows),
            "stale_concepts_total": sum(r["storage"].get("stale_concepts_after_source_retirement", 0) for r in rows),
        }

    non_low = set(contract["efficiency"]["non_low_order_structured_families"])
    agg_fg = {}
    agg_free = {}
    for sk in stream_kinds:
        agg_fg[sk] = {
            gm: {
                "overall": _agg_fg(fixed_gen_rows[sk][gm]),
                "non_low_order_structured": _agg_fg([r for r in fixed_gen_rows[sk][gm] if r["family"] in non_low]),
                "by_family": {
                    fam: _agg_fg([r for r in fixed_gen_rows[sk][gm] if r["family"] == fam])
                    for fam in contract["families"]
                    if any(r["family"] == fam for r in fixed_gen_rows[sk][gm])
                },
            }
            for gm in ("legacy_008", "e_process")
        }
        agg_free[sk] = {
            "overall": {ln: _agg_free(free_rows[sk][ln]) for ln in contract["replay_free_learners"]},
            "non_low_order_structured": {
                ln: _agg_free([r for r in free_rows[sk][ln] if r["family"] in non_low])
                for ln in contract["replay_free_learners"]
            },
            "by_family": {
                fam: {
                    ln: _agg_free([r for r in free_rows[sk][ln] if r["family"] == fam])
                    for ln in contract["replay_free_learners"]
                }
                for fam in contract["families"]
                if any(r["family"] == fam for r in free_rows[sk]["HARD-008"])
            },
        }

    return {
        "experiment": "Experiment A: Fixed-Genealogy + Free-Growth Identical-Experience Replay (Section 6)",
        "wall_seconds": time.perf_counter() - t0,
        "aggregate_fixed_genealogy": agg_fg,
        "aggregate_free_growth": agg_free,
        "worlds": per_world,
    }
