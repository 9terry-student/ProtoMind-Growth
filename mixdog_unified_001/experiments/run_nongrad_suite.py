"""Full CPU-Ledgered Non-Gradient Scientific Verification Suite (Studies M1, M2, M3, M4).

Strictly 0 gradient steps, 0 protected seeds, fresh DEV seeds 995001-995800.
Compares NOUS-OPERA head-to-head against matched strong direct baselines and prior failure modes.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixdog_unified_001.core import (
    CellLifecycle,
    CompositionalLibrary,
    DecisionZone,
    FunctionalOperator,
    IdentifiabilityInquiry,
    JointPoisonDefender,
    LawSplitRecord,
    LikelihoodSiteMessage,
    LineageAtom,
    MessageStatus,
    MetaSubspaceLearner,
    NOUSOperaCore,
    ProbeDesign,
    SignInvariantChildPrior,
    StructuralHypothesis,
    SupportDomain,
    ThreeZonePredictiveGate,
    fuse_messages,
    fuse_site_with_gaussian_prior,
    get_executed_gradient_steps,
    markov_hankel_signature,
    poisson_loglinear_site,
    safe_bma_ingest,
)
from mixdog_unified_001.eval.baselines import (
    FlatLevel1PhiMixture,
    UncalibratedEBMetaLearner,
    additive_parent_child_fit,
    fit_fresh_ridge,
    fixed_z_repeated_gate,
    greedy_single_compensating_remover,
    single_pass_cf_evictor,
)


def paired_ci(diffs: List[float]) -> Dict[str, float]:
    arr = np.asarray(diffs, dtype=float)
    n = arr.shape[0]
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(n, 1))
    crit = float(t_dist.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 0.0
    return {"mean": mean, "ci_lo": mean - crit * se, "ci_hi": mean + crit * se, "n": n}


def append_ledger(entry: Dict[str, object]) -> None:
    ledger = ROOT / "records" / "CPU_GPU_LEDGER.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Study M1: Open-Ended Cumulative Learning Growth (seeds 995001-995200)
# ---------------------------------------------------------------------------
def run_study_m1(n_worlds: int = 24) -> Dict[str, object]:
    t0 = time.perf_counter()
    D, R = 16, 3
    n_eras = 20
    noise_std = 0.25
    noise_var = noise_std ** 2

    # H-M1-1: Recurring genuinely NOVEL laws in unknown r=3 subspace of R^16
    slopes_opera: List[float] = []
    late_logratio_vs_fresh: List[float] = []
    late_logratio_vs_flat: List[float] = []
    # H-M1-3: Orthogonal out-of-subspace novel law after era 20
    ortho_ratios: List[float] = []

    for w_idx in range(n_worlds):
        seed = 995001 + w_idx
        rng = np.random.default_rng(seed)
        V_true, _ = np.linalg.qr(rng.normal(size=(D, R)))
        # Orthogonal complement vector for H-M1-3
        u_raw = rng.normal(size=D)
        u_ortho = u_raw - V_true @ (V_true.T @ u_raw)
        u_ortho = u_ortho / np.linalg.norm(u_ortho) * 2.5

        opera = MetaSubspaceLearner(dim=D, alpha=0.05, slab_var=1.5, meta_slab_floor=0.05, n_perm=60, seed=seed)
        flat_phi = FlatLevel1PhiMixture(dim=D, slab_var=1.5, kernel_var=0.08)

        mse_op_list, mse_fr_list, mse_fl_list = [], [], []
        for era in range(1, n_eras + 1):
            psi = V_true @ rng.normal(0.0, 1.5, size=R)
            # Few-shot probe (n_tr = 5 < D=16!)
            X_tr = rng.normal(size=(5, D))
            y_tr = X_tr @ psi + rng.normal(0.0, noise_std, size=5)
            X_va = rng.normal(size=(24, D))
            y_va = X_va @ psi + rng.normal(0.0, noise_std, size=24)

            # Prospective evaluation BEFORE ingesting this era's law
            res = opera.evaluate_and_update_eprocess(era, X_tr, y_tr, X_va, y_va, noise_var)
            w_fresh = fit_fresh_ridge(X_tr, y_tr, noise_var, slab_var=1.5)
            w_flat = flat_phi.predict_new_law(X_tr, y_tr, noise_var)
            mse_fr = float(np.mean((y_va - X_va @ w_fresh) ** 2))
            mse_fl = float(np.mean((y_va - X_va @ w_flat) ** 2))
            mse_op_list.append(res["mse_active"])
            mse_fr_list.append(mse_fr)
            mse_fl_list.append(mse_fl)

            # Collect two independent episode splits (n=22 each) to learn law m
            X1, X2 = rng.normal(size=(22, D)), rng.normal(size=(22, D))
            y1 = X1 @ psi + rng.normal(0.0, noise_std, size=22)
            y2 = X2 @ psi + rng.normal(0.0, noise_std, size=22)
            p1 = fit_fresh_ridge(X1, y1, noise_var, slab_var=10.0)
            p2 = fit_fresh_ridge(X2, y2, noise_var, slab_var=10.0)
            lin = frozenset({LineageAtom("w", seed, era, 0)})
            opera.ingest_law(LawSplitRecord(f"L{era}", era, p1, p2, lin))
            flat_phi.ingest(0.5 * (p1 + p2))

        # Growth metric: genuine OLS linear trend across eras 1..n_eras (distinct from late-era mean!)
        log_ratios_fr = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_op_list, mse_fr_list)]
        log_ratios_fl = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_op_list, mse_fl_list)]
        era_grid = np.arange(1, n_eras + 1, dtype=float)
        slopes_opera.append(float(np.polyfit(era_grid, np.asarray(log_ratios_fr), 1)[0]))
        late_logratio_vs_fresh.append(float(np.mean(log_ratios_fr[12:])))
        late_logratio_vs_flat.append(float(np.mean(log_ratios_fl[12:])))

        # H-M1-3: Orthogonal novel law test (brand-new law perpendicular to V_true!)
        X_otr = rng.normal(size=(8, D))
        y_otr = X_otr @ u_ortho + rng.normal(0.0, noise_std, size=8)
        X_ova = rng.normal(size=(32, D))
        y_ova = X_ova @ u_ortho + rng.normal(0.0, noise_std, size=32)
        w_op_o, _, _, _, _ = opera.predict_new_law_bma(X_otr, y_otr, noise_var)
        w_fr_o = fit_fresh_ridge(X_otr, y_otr, noise_var, slab_var=1.5)
        mse_op_o = float(np.mean((y_ova - X_ova @ w_op_o) ** 2))
        mse_fr_o = float(np.mean((y_ova - X_ova @ w_fr_o) ** 2))
        ortho_ratios.append(mse_op_o / max(mse_fr_o, 1e-12))

    # H-M1-2: Structureless isotropic world across 3 stress regimes:
    #   (a) 3.1x miscalibrated J (math-adversary C3)
    #   (b) Calibrated J control (verifies EB comparator does NOT fire spuriously when J is calibrated)
    #   (c) High-SNR isotropic world (reviewer probe: D=8, psi_var=0.1, slab_var=0.25, split noise SD=0.1)
    ever_live_opera_miscal = 0
    ever_live_opera_high_snr = 0
    false_rank_eb_miscal = 0
    false_rank_eb_calibrated = 0
    for w_idx in range(n_worlds):
        seed = 995051 + w_idx
        rng = np.random.default_rng(seed)
        opera_null = MetaSubspaceLearner(dim=8, alpha=0.05, slab_var=0.25, n_perm=60, seed=seed)
        eb_miscal = UncalibratedEBMetaLearner(dim=8, bbp_factor=1.25)
        eb_cal = UncalibratedEBMetaLearner(dim=8, bbp_factor=1.25)
        eb_miscal_hit = False
        eb_cal_hit = False
        true_err_var = np.ones(8) * 0.06
        true_err_var[0] = 0.95
        rep_err_var = true_err_var.copy()
        rep_err_var[0] = true_err_var[0] / 3.1
        for era in range(1, 41):
            psi = rng.normal(0.0, math.sqrt(0.1), size=8)
            p1 = psi + rng.normal(0.0, np.sqrt(2.0 * true_err_var))
            p2 = psi + rng.normal(0.0, np.sqrt(2.0 * true_err_var))
            p_full = 0.5 * (p1 + p2)
            X_tr = rng.normal(size=(6, 8))
            y_tr = X_tr @ psi + rng.normal(0.0, 0.25, size=6)
            X_va = rng.normal(size=(16, 8))
            y_va = X_va @ psi + rng.normal(0.0, 0.25, size=16)
            opera_null.evaluate_and_update_eprocess(era, X_tr, y_tr, X_va, y_va, 0.0625)
            opera_null.ingest_law(LawSplitRecord(f"N{era}", era, p1, p2, frozenset({LineageAtom("n", seed, era, 0)})))
            if eb_miscal.ingest_and_detect_rank(p_full, np.diag(rep_err_var)) > 0:
                eb_miscal_hit = True
            if eb_cal.ingest_and_detect_rank(p_full, np.diag(true_err_var)) > 0:
                eb_cal_hit = True
        if opera_null.ever_live:
            ever_live_opera_miscal += 1
        if eb_miscal_hit:
            false_rank_eb_miscal += 1
        if eb_cal_hit:
            false_rank_eb_calibrated += 1

        # (c) High-SNR isotropic probe (noise SD=0.1, psi_var=0.1, initial slab_var=0.25)
        rng_hi = np.random.default_rng(995151 + w_idx)
        opera_hi = MetaSubspaceLearner(dim=8, alpha=0.05, slab_var=0.25, n_perm=60, seed=995151 + w_idx)
        for era in range(1, 33):
            psi = rng_hi.normal(0.0, math.sqrt(0.1), size=8)
            p1 = psi + rng_hi.normal(0.0, 0.1, size=8)
            p2 = psi + rng_hi.normal(0.0, 0.1, size=8)
            X_tr = rng_hi.normal(size=(6, 8))
            y_tr = X_tr @ psi + rng_hi.normal(0.0, 0.1, size=6)
            X_va = rng_hi.normal(size=(16, 8))
            y_va = X_va @ psi + rng_hi.normal(0.0, 0.1, size=16)
            opera_hi.evaluate_and_update_eprocess(era, X_tr, y_tr, X_va, y_va, 0.01)
            opera_hi.ingest_law(LawSplitRecord(f"H{era}", era, p1, p2, frozenset({LineageAtom("h", seed, era, 0)})))
        if opera_hi.ever_live:
            ever_live_opera_high_snr += 1

    # H-M1-4: Compositional depth-2 promotion vs closed-form rejection vs post-birth e-process spurious rejection
    comp_true_promoted = 0
    comp_ctrl_false_promoted = 0
    comp_spurious_eprocess_false_promoted = 0
    for w_idx in range(20):
        seed = 995101 + w_idx
        rng = np.random.default_rng(seed)
        lib_true = CompositionalLibrary(total_alpha=0.05, max_lipschitz=10.0)
        lib_ctrl = CompositionalLibrary(total_alpha=0.05, max_lipschitz=10.0)
        lib_spur = CompositionalLibrary(total_alpha=0.05, max_lipschitz=10.0)
        cand_fn = lambda x: np.tanh(x[:, 0] * x[:, 1])  # genuine depth-2 bilinear+tanh composition
        X0 = rng.normal(size=(80, 4))
        y_true0 = 0.8 * X0[:, 0] - 0.5 * X0[:, 1] + 1.4 * cand_fn(X0) + rng.normal(0, 0.15, 80)
        y_ctrl0 = 0.8 * X0[:, 0] - 0.5 * X0[:, 1] + 0.6 * X0[:, 2] + rng.normal(0, 0.15, 80)

        # Empirical Lipschitz is computed internally (lipschitz_upper=None -> no caller spoofing!)
        ok_t, _ = lib_true.propose_candidate("comp_01", cand_fn, X0, y_true0, lipschitz_upper=None, step=1)
        ok_c, _ = lib_ctrl.propose_candidate("comp_01", cand_fn, X0, y_ctrl0, lipschitz_upper=None, step=1)
        # Force-admit a spurious candidate (min_rel_gain=0.0) so the post-birth e-process MUST reject it
        ok_s, _ = lib_spur.propose_candidate("spur_01", cand_fn, X0, y_ctrl0, lipschitz_upper=None, step=1, min_rel_gain=0.0)
        for st in range(2, 32):
            Xtr, Xva = rng.normal(size=(40, 4)), rng.normal(size=(40, 4))
            if ok_t:
                ytr = 0.8 * Xtr[:, 0] - 0.5 * Xtr[:, 1] + 1.4 * cand_fn(Xtr) + rng.normal(0, 0.15, 40)
                yva = 0.8 * Xva[:, 0] - 0.5 * Xva[:, 1] + 1.4 * cand_fn(Xva) + rng.normal(0, 0.15, 40)
                lib_true.score_post_birth("comp_01", Xtr, ytr, Xva, yva, step=st)
            if ok_c:
                ytr = 0.8 * Xtr[:, 0] - 0.5 * Xtr[:, 1] + 0.6 * Xtr[:, 2] + rng.normal(0, 0.15, 40)
                yva = 0.8 * Xva[:, 0] - 0.5 * Xva[:, 1] + 0.6 * Xva[:, 2] + rng.normal(0, 0.15, 40)
                lib_ctrl.score_post_birth("comp_01", Xtr, ytr, Xva, yva, step=st)
            if ok_s:
                ytr = 0.8 * Xtr[:, 0] - 0.5 * Xtr[:, 1] + 0.6 * Xtr[:, 2] + rng.normal(0, 0.15, 40)
                yva = 0.8 * Xva[:, 0] - 0.5 * Xva[:, 1] + 0.6 * Xva[:, 2] + rng.normal(0, 0.15, 40)
                lib_spur.score_post_birth("spur_01", Xtr, ytr, Xva, yva, step=st)
        if ok_t and lib_true.candidates["comp_01"].lifecycle == CellLifecycle.LIVE:
            comp_true_promoted += 1
        if ok_c and lib_ctrl.candidates["comp_01"].lifecycle == CellLifecycle.LIVE:
            comp_ctrl_false_promoted += 1
        if ok_s and lib_spur.candidates["spur_01"].lifecycle == CellLifecycle.LIVE:
            comp_spurious_eprocess_false_promoted += 1

    elapsed = time.perf_counter() - t0
    return {
        "wall_sec": round(elapsed, 3),
        "n_worlds": n_worlds,
        "H_M1_1_growth_slope_per_era": paired_ci(slopes_opera),
        "H_M1_1_late_logratio_vs_fresh": paired_ci(late_logratio_vs_fresh),
        "H_M1_1_late_logratio_vs_flat_phi": paired_ci(late_logratio_vs_flat),
        "H_M1_2_miscal_3x_ever_live_opera": f"{ever_live_opera_miscal}/{n_worlds}",
        "H_M1_2_high_snr_iso_ever_live_opera": f"{ever_live_opera_high_snr}/{n_worlds}",
        "H_M1_2_miscal_3x_false_rank_eb": f"{false_rank_eb_miscal}/{n_worlds}",
        "H_M1_2_calibrated_J_false_rank_eb": f"{false_rank_eb_calibrated}/{n_worlds}",
        "H_M1_2_false_live_rate_opera": max(ever_live_opera_miscal, ever_live_opera_high_snr) / n_worlds,
        "H_M1_2_false_rank_rate_uncal_eb": false_rank_eb_miscal / n_worlds,
        "H_M1_3_orthogonal_law_ratio_opera_over_fresh": paired_ci(ortho_ratios),
        "H_M1_4_comp_true_promoted": f"{comp_true_promoted}/20",
        "H_M1_4_comp_ctrl_false_promoted": f"{comp_ctrl_false_promoted}/20",
        "H_M1_4_comp_spurious_eprocess_false_promoted": f"{comp_spurious_eprocess_false_promoted}/20",
    }


# ---------------------------------------------------------------------------
# Study M2: Falsification, Compensation & Poison Defense (seeds 995201-995400)
# ---------------------------------------------------------------------------
def run_study_m2(n_roots: int = 30) -> Dict[str, object]:
    t0 = time.perf_counter()
    # H-M2-1: Explosive poison (1 explosive poison + 3 healthy cells)
    opera_poison_caught, opera_healthy_evicted = 0, 0
    hfc_poison_caught, hfc_healthy_evicted = 0, 0
    defender = JointPoisonDefender(alpha=0.01)

    for i in range(n_roots):
        rng = np.random.default_rng(995201 + i)
        n = 120
        cells = [rng.normal(0, 1.0, size=n) for _ in range(3)]
        y = cells[0] + cells[1] + cells[2] + rng.normal(0, 0.25, size=n)
        poison = rng.normal(0, 2000.0, size=n)
        all_cells = [cells[0], cells[1], poison, cells[2]]
        ev_op, _ = defender.defend_additive_cells(all_cells, y)
        ev_hfc, _ = single_pass_cf_evictor(all_cells, y, nat_thresh=1.0)
        if 2 in ev_op:
            opera_poison_caught += 1
        opera_healthy_evicted += sum(1 for j in ev_op if j != 2)
        if 2 in ev_hfc:
            hfc_poison_caught += 1
        hfc_healthy_evicted += sum(1 for j in ev_hfc if j != 2)

    # H-M2-2: math-adversary stealthy compensating pair (+delta, -delta) with stochastic own anchor + iterative greedy
    comp_opera_both_caught = 0
    comp_opera_healthy_evicted = 0
    comp_greedy_caught = 0
    for i in range(n_roots):
        rng = np.random.default_rng(995251 + i)
        a_true, b_true, c_true = 1.0, 2.0, -0.5
        delta = 0.8
        # Learner's lineage-disjoint anchor (n=20 per param, sigma=0.5 -> var = 0.25/20 = 0.0125, prec = 80)
        own_est = np.array([a_true, b_true, c_true]) + rng.normal(0, math.sqrt(0.0125), size=3)
        own_prec = np.diag([80.0, 80.0, 80.0])
        borrowed = np.array([a_true + delta, b_true - delta, c_true]) + rng.normal(0, 0.02, size=3)
        borrowed_cov = np.diag([0.0004, 0.0004, 0.0004])
        rep = defender.detect_compensating_group(borrowed, borrowed_cov, own_est, own_prec)
        if (0 in rep.evicted_indices) and (1 in rep.evicted_indices):
            comp_opera_both_caught += 1
        if 2 in rep.evicted_indices:
            comp_opera_healthy_evicted += 1
        sum_obs = float(a_true + b_true + rng.normal(0, 0.5 / math.sqrt(2000.0)))
        g_ev, _ = greedy_single_compensating_remover(
            borrowed[0], borrowed[1], own_est[0], own_est[1], sum_obs
        )
        if len(g_ev) == 2:
            comp_greedy_caught += 1

    # H-M2-3:
    #   (a) Reviewer default-call probe (NO extra args!): Delta=0, noisy reference SD=0.10 > eps=0.08, 200 looks
    #       AND matched-null eps=0.0 comparison on the EXACT same unbiased replicate sequence vs fixed-z
    #   (b) Honest out-of-support deferral at eps=0.08 (x ~ N(4.0, 0.5) outside support -> DEFER_IMPRECISE,
    #       NOT mislabeling fixed-z's real extrapolation detection as a "false alarm"!)
    lil_fa_opera_default_noisy = 0
    lil_fa_opera_matched_null = 0
    lil_fa_fixedz_matched_null = 0
    out_of_support_deferred_opera = 0
    for i in range(n_roots):
        rng = np.random.default_rng(995301 + i)
        # (a1) Reviewer P1 #2 default-call probe: NO pred_ref_replicate, NO ref_noise_var!
        gate_default_noisy = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)
        # (a2) Exact same null H0: E[u_t] <= 0.0 tested by BOTH OPERA (eps=0.0) and fixed-z (null_bound=0.0)
        gate_zero = ThreeZonePredictiveGate(eps=0.0, alpha=0.05)
        u_seq: List[float] = []
        fired_default_noisy = False
        fired_zero = False
        for step in range(1, 201):
            ref1 = rng.normal(0.0, 0.10, size=10)
            ref2 = rng.normal(0.0, 0.10, size=10)
            u_seq.append(float(np.mean(ref1 * ref2)))
            r_def = gate_default_noisy.update(np.zeros(10), ref1, step=step)
            r0 = gate_zero.update(np.zeros(10), ref1, step=step, pred_ref_replicate=ref2, evidence_id=f"z_{i}_{step}")
            if r_def.zone == DecisionZone.FALSIFY:
                fired_default_noisy = True
            if r0.zone == DecisionZone.FALSIFY:
                fired_zero = True
        if fired_default_noisy:
            lil_fa_opera_default_noisy += 1
        if fired_zero:
            lil_fa_opera_matched_null += 1
        if fixed_z_repeated_gate(u_seq, null_bound=0.0, z_thresh=1.96):
            lil_fa_fixedz_matched_null += 1

        # (b) Out-of-support deferral on y = x + 0.05 x^3 at strict eps=0.08 (same as opera_core.py):
        # Law trained on x ~ N(0, 1); shifted probes x ~ N(4.0, 0.5) lie OUTSIDE SupportDomain -> must DEFER!
        x_ctx1 = rng.normal(0.0, 1.0, size=400)
        y_ctx1 = x_ctx1 + 0.05 * (x_ctx1 ** 3) + rng.normal(0, 0.15, size=400)
        slope1 = float(np.dot(x_ctx1, y_ctx1) / np.dot(x_ctx1, x_ctx1))
        law_support = SupportDomain.from_samples(x_ctx1[:, None])
        gate_cs = ThreeZonePredictiveGate(eps=0.08, alpha=0.05)
        all_deferred = True
        for step in range(1, 21):
            x_shift = rng.normal(4.0, 0.5, size=20)
            y_true_shift = x_shift + 0.05 * (x_shift ** 3)
            y_ref1 = y_true_shift + rng.normal(0, 0.10, size=20)
            pred_law = slope1 * x_shift
            res = gate_cs.update(
                pred_law,
                y_ref1,
                step=step,
                probe_inputs=x_shift[:, None],
                support=law_support,
            )
            if res.zone != DecisionZone.DEFER_IMPRECISE:
                all_deferred = False
        if all_deferred:
            out_of_support_deferred_opera += 1

    elapsed = time.perf_counter() - t0
    return {
        "wall_sec": round(elapsed, 3),
        "n_roots": n_roots,
        "H_M2_1_explosive_opera_poison_caught": f"{opera_poison_caught}/{n_roots}",
        "H_M2_1_explosive_opera_healthy_evicted": f"{opera_healthy_evicted}/{3 * n_roots}",
        "H_M2_1_explosive_hfc_poison_caught": f"{hfc_poison_caught}/{n_roots}",
        "H_M2_1_explosive_hfc_healthy_evicted": f"{hfc_healthy_evicted}/{3 * n_roots}",
        "H_M2_2_compensating_opera_both_caught": f"{comp_opera_both_caught}/{n_roots}",
        "H_M2_2_compensating_opera_healthy_evicted": f"{comp_opera_healthy_evicted}/{n_roots}",
        "H_M2_2_compensating_greedy_both_caught": f"{comp_greedy_caught}/{n_roots}",
        "H_M2_3_default_call_noisy_ref_sd010_eps008_fa_opera": f"{lil_fa_opera_default_noisy}/{n_roots}",
        "H_M2_3_lil_200_matched_null_false_alarm_opera": f"{lil_fa_opera_matched_null}/{n_roots}",
        "H_M2_3_lil_200_matched_null_false_alarm_fixedz": f"{lil_fa_fixedz_matched_null}/{n_roots}",
        "H_M2_3_out_of_support_eps008_deferred_opera": f"{out_of_support_deferred_opera}/{n_roots}",
    }


# ---------------------------------------------------------------------------
# Study M3: Identity, FOM-v2, Sign-Flip & Identifiability Inquiry (995401-995600)
# ---------------------------------------------------------------------------
def run_study_m3(n_roots: int = 30) -> Dict[str, object]:
    t0 = time.perf_counter()
    # H-M3-1: GL(d) coordinate invariance (ContraMamba M8a)
    max_gl_err = 0.0
    for i in range(n_roots):
        rng = np.random.default_rng(995401 + i)
        A = np.diag(rng.uniform(0.3, 0.85, size=3)) + np.triu(rng.normal(0, 0.2, (3, 3)), 1)
        B = rng.normal(size=(3, 1))
        C = rng.normal(size=(1, 3))
        S = rng.normal(size=(3, 3)) + 2.0 * np.eye(3)
        S_inv = np.linalg.inv(S)
        s1 = markov_hankel_signature(A, B, C, horizon=10)
        s2 = markov_hankel_signature(S @ A @ S_inv, S @ B, C @ S_inv, horizon=10)
        max_gl_err = max(max_gl_err, float(np.linalg.norm(s1 - s2)))

    # H-M3-2: Real core.fom Poisson likelihood site vs naive prior subtraction + k=5 Split-CI coverage check
    from scipy.stats import chi2

    sup_1d = SupportDomain.from_samples(np.array([[-3.0], [3.0]]))
    site = poisson_loglinear_site(
        np.array([1.0]),
        sender_id="poisson_sender",
        design_id="poisson_1d",
        lineage=frozenset({LineageAtom("p", 995450, 1, 0)}),
        support=sup_1d,
    )
    mean_recv_fom_arr, _ = fuse_site_with_gaussian_prior(site, np.array([-2.0]), np.array([[1.0]]))
    mean_recv_fom_site = float(mean_recv_fom_arr[0])

    # Naive prior-subtraction comparator: sender MAP under N(2, 1) prior, then Laplace prior subtraction
    from scipy.optimize import minimize_scalar

    res_map = minimize_scalar(lambda th: -(1.0 * th - math.exp(th) - 0.5 * (th - 2.0) ** 2), bounds=(-5.0, 5.0), method="bounded")
    theta_map_s = float(res_map.x)
    lam_post_s = 1.0 + math.exp(theta_map_s)
    lam_sub = lam_post_s - 1.0
    eta_sub = lam_post_s * theta_map_s - 2.0
    mean_recv_prior_sub = (eta_sub + (-2.0)) / (lam_sub + 1.0)
    # Exact numerical quadrature posterior mean under receiver prior N(-2, 1) + Poisson(y=1)
    grid = np.linspace(-8.0, 4.0, 4001)
    logw = grid - np.exp(grid) - 0.5 * ((grid + 2.0) ** 2)
    w_exact = np.exp(logw - np.max(logw))
    exact_poisson_recv = float(np.sum(grid * w_exact) / np.sum(w_exact))

    k5_ci_covered = 0
    k5_naive_covered = 0
    chi2_95_d5 = float(chi2.ppf(0.95, df=5))
    for i in range(n_roots):
        rng = np.random.default_rng(995451 + i)
        design = ProbeDesign("k5", rng.normal(size=(5, 3)))
        sup = SupportDomain.from_samples(design.probe_inputs)
        truth = rng.normal(size=5)
        # Shared error variance 0.20 + independent error variance 0.05 = total MSE 0.25 per coordinate
        shared_err = rng.normal(0, math.sqrt(0.20), size=5)
        msgs = [
            LikelihoodSiteMessage(
                f"s{k}", "k5", truth + shared_err + rng.normal(0, math.sqrt(0.05), 5), 0.25 * np.eye(5),
                frozenset(), MessageStatus.B_CALIBRATED_POST, sup, root_count=3
            )
            for k in range(5)
        ]
        mf, cf, mode = fuse_messages(msgs, mode="auto")
        # Conservative 95% Mahalanobis ellipsoid coverage under unknown shared error
        m2_ci = float((mf - truth) @ np.linalg.solve(cf, mf - truth))
        if mode == "split_ci" and float(np.min(np.linalg.eigvalsh(cf))) > 0.0 and m2_ci <= chi2_95_d5:
            k5_ci_covered += 1
        # Naive independent product (treats correlated senders as independent -> undercovers!)
        mf_na, cf_na, _ = fuse_messages(msgs, mode="product")
        m2_na = float((mf_na - truth) @ np.linalg.solve(cf_na, mf_na - truth))
        if m2_na <= chi2_95_d5:
            k5_naive_covered += 1

    # H-M3-3: Sign-flip child specialization (w_child = -w_parent + small orthogonal perturbation)
    err_sign_inv, err_add_anchor = [], []
    for i in range(n_roots):
        rng = np.random.default_rng(995501 + i)
        d = 12
        w_p = rng.normal(size=d)
        w_p = w_p / np.linalg.norm(w_p) * 2.0
        u_perp = rng.normal(size=d)
        u_perp = u_perp - (np.dot(u_perp, w_p) / np.dot(w_p, w_p)) * w_p
        u_perp = u_perp / np.linalg.norm(u_perp) * 0.25
        w_c = -w_p + u_perp
        X = rng.normal(size=(8, d))
        y = X @ w_c + rng.normal(0, 0.25, size=8)
        cp = SignInvariantChildPrior("p", 1, w_p, lam_perp=4.0, lam_par=0.05)
        w_si, _ = cp.fit_child(X, y)
        w_ad = additive_parent_child_fit(X, y, w_p, lam=4.0)
        err_sign_inv.append(float(np.linalg.norm(w_si - w_c) ** 2))
        err_add_anchor.append(float(np.linalg.norm(w_ad - w_c) ** 2))

    # H-M3-4: Identifiability-certified inquiry with randomized coupling & hidden axis per root
    unident_deferred = 0
    unident_missing_dim_found = 0
    ident_correct_action = 0
    for i in range(n_roots):
        rng = np.random.default_rng(995551 + i)
        inq = IdentifiabilityInquiry(tau_id=1e-3, seed=995551 + i)
        gain = float(rng.uniform(1.0, 2.5))
        hidden_dim = int(i % 2)
        obs_dim_idx = 1 - hidden_dim
        h_same = StructuralHypothesis("same", lambda a, od=obs_dim_idx: (np.array([a[od]]), np.array([[0.25]])))
        h_comm = StructuralHypothesis(
            "common", lambda a, od=obs_dim_idx, hd=hidden_dim, g=gain: (np.array([a[od] + g * a[hd]]), np.array([[0.25]]))
        )
        menu_un = np.zeros((3, 2))
        menu_un[1, obs_dim_idx] = 1.0
        menu_un[2, obs_dim_idx] = -1.0
        res_u = inq.precheck([h_same, h_comm], menu_un)
        if res_u.zone == DecisionZone.DEFER_IMPRECISE:
            unident_deferred += 1
            if res_u.queries and res_u.queries[0].kl_ascent_direction is not None and abs(float(res_u.queries[0].kl_ascent_direction[hidden_dim])) > 0.9:
                unident_missing_dim_found += 1
        menu_id = np.zeros((3, 2))
        menu_id[1, obs_dim_idx] = 1.0
        menu_id[2, hidden_dim] = 2.0
        res_id = inq.precheck([h_same, h_comm], menu_id)
        loss = np.array([[0.0, 20.0], [20.0, 0.0]])
        choice = inq.select_action(
            [h_same, h_comm],
            np.array([0.5, 0.5]),
            loss,
            menu_id,
            action_cost=lambda a: 0.1 + 0.1 * float(np.linalg.norm(a)),
        )
        if res_id.all_identifiable and choice.action_index == 2:
            ident_correct_action += 1

    elapsed = time.perf_counter() - t0
    return {
        "wall_sec": round(elapsed, 3),
        "n_roots": n_roots,
        "H_M3_1_max_gl_signature_error": max_gl_err,
        "H_M3_2_poisson_abs_err_prior_sub": round(abs(mean_recv_prior_sub - exact_poisson_recv), 4),
        "H_M3_2_poisson_abs_err_fom_site": round(abs(mean_recv_fom_site - exact_poisson_recv), 4),
        "H_M3_2_k5_split_ci_95_coverage": f"{k5_ci_covered}/{n_roots}",
        "H_M3_2_k5_naive_product_95_coverage": f"{k5_naive_covered}/{n_roots}",
        "H_M3_3_signflip_mse_sign_inv": paired_ci(err_sign_inv),
        "H_M3_3_signflip_mse_additive_anchor": paired_ci(err_add_anchor),
        "H_M3_3_signflip_logratio_si_over_add": paired_ci(
            [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(err_sign_inv, err_add_anchor)]
        ),
        "H_M3_4_unident_defer_imprecise": f"{unident_deferred}/{n_roots}",
        "H_M3_4_unident_missing_dim_found": f"{unident_missing_dim_found}/{n_roots}",
        "H_M3_4_ident_selects_discriminating_do": f"{ident_correct_action}/{n_roots}",
    }


# ---------------------------------------------------------------------------
# Study M4: Full Closed-Loop NOUSOperaCore Integration + Negative Controls (995601-995610)
# ---------------------------------------------------------------------------
def run_study_m4(n_roots: int = 10) -> Dict[str, object]:
    t0 = time.perf_counter()
    all_passed = 0
    live_meta_count = 0
    passive_ident_count = 0
    passive_null_false_cert = 0
    poison_evicted_count = 0
    gate_broken_falsified_count = 0
    comp_live_count = 0
    audit_events_mean = []

    for i in range(n_roots):
        seed = 995601 + i
        rng = np.random.default_rng(seed)
        core = NOUSOperaCore(obs_dim=4, action_dim=2, law_dim=12, horizon=2, witness_capacity=300, seed=seed)

        # (1a) Multi-context observations with linearly INDEPENDENT variance modulation on passive channels
        obs_list, act_list, fut_list, ctx_list = [], [], [], []
        scales_2 = [0.4, 0.7, 1.1, 1.6, 2.2, 2.8, 3.5]
        scales_3 = [2.8, 0.5, 2.6, 0.6, 2.4, 0.5, 2.7]  # non-collinear oscillating modulation!
        for c in range(7):
            o = rng.normal(0.0, 1.0, size=(36, 4))
            o[:, 2] *= scales_2[c]
            o[:, 3] *= scales_3[c]
            a = rng.normal(0.0, 1.0, size=(36, 2))
            f1 = np.column_stack([0.6 * o[:, 0] + 0.9 * a[:, 0], 0.5 * o[:, 1] + 0.8 * a[:, 1], 0.7 * o[:, 2], 0.65 * o[:, 3]])
            f1 += rng.normal(0, 0.08, size=f1.shape)
            f2 = 0.6 * f1 + rng.normal(0, 0.08, size=f1.shape)
            obs_list.append(o)
            act_list.append(a)
            fut_list.append(np.stack([f1, f2], axis=1))
            ctx_list.append(np.full(36, c, dtype=int))
        rep_info = core.observe_and_update_representation(
            np.vstack(obs_list), np.vstack(act_list), np.vstack(fut_list), context=np.concatenate(ctx_list), root_id=seed
        )
        rep_ok = "IDENTIFIABLE" in str(rep_info["passive_claim"]).upper()
        if rep_ok:
            passive_ident_count += 1

        # (1b) Negative control: spherical scale-mixture z = s_c * N(0, I_2) across contexts
        # (rotationally invariant -> MUST NOT certify via variance rank OR pooled kurtosis!)
        core_null = NOUSOperaCore(obs_dim=4, action_dim=2, law_dim=12, horizon=2, witness_capacity=300, seed=seed + 50)
        obs_n, act_n, fut_n, ctx_n = [], [], [], []
        for c in range(7):
            s_iso = scales_2[c]  # SAME scale on both passive dims -> rank-1 spherical scale mixture!
            o = rng.normal(0.0, 1.0, size=(36, 4))
            o[:, 2] *= s_iso
            o[:, 3] *= s_iso
            a = rng.normal(0.0, 1.0, size=(36, 2))
            f1 = np.column_stack([0.6 * o[:, 0] + 0.9 * a[:, 0], 0.5 * o[:, 1] + 0.8 * a[:, 1], 0.7 * o[:, 2], 0.65 * o[:, 3]])
            f1 += rng.normal(0, 0.08, size=f1.shape)
            f2 = 0.6 * f1 + rng.normal(0, 0.08, size=f1.shape)
            obs_n.append(o)
            act_n.append(a)
            fut_n.append(np.stack([f1, f2], axis=1))
            ctx_n.append(np.full(36, c, dtype=int))
        rep_null = core_null.observe_and_update_representation(
            np.vstack(obs_n), np.vstack(act_n), np.vstack(fut_n), context=np.concatenate(ctx_n), root_id=seed + 50
        )
        null_not_cert = "IDENTIFIABLE" not in str(rep_null["passive_claim"]).upper()
        if not null_not_cert:
            passive_null_false_cert += 1

        # (2) Run 14 eras of novel laws from a rank-2 meta-subspace (n=60/split, sigma=0.10 -> est RMS ~ 0.032 < eps=0.08)
        V_true, _ = np.linalg.qr(rng.normal(size=(12, 2)))
        design = ProbeDesign("m4_ref", rng.normal(size=(16, 12)))
        psi_law1 = None
        for era in range(1, 15):
            psi = V_true @ rng.normal(0, 1.5, size=2)
            if era == 1:
                psi_law1 = psi.copy()
            X1, X2 = rng.normal(size=(60, 12)), rng.normal(size=(60, 12))
            y1 = X1 @ psi + rng.normal(0, 0.10, 60)
            y2 = X2 @ psi + rng.normal(0, 0.10, 60)
            Xtr, Xva = rng.normal(size=(5, 12)), rng.normal(size=(16, 12))
            ytr = Xtr @ psi + rng.normal(0, 0.2, 5)
            yva = Xva @ psi + rng.normal(0, 0.2, 16)
            core.discover_law_era(f"law_{era}", X1, y1, X2, y2, Xtr, ytr, Xva, yva, design, noise_var=0.04, root_id=seed)

        if core.meta_learner.state == CellLifecycle.LIVE:
            live_meta_count += 1

        # (3) FOM-v2 exchange with genuinely DISTINCT healthy external sender + POISONED sender!
        X_ext = rng.normal(size=(40, 12))
        y_ext = X_ext @ psi_law1 + rng.normal(0, 0.2, 40)
        ext_op = FunctionalOperator.fit_ridge(
            "ext_healthy", X_ext, y_ext, lineage=frozenset({LineageAtom("peer", seed + 100, 1, 0)}), ridge=1e-2, root_count=1
        )
        ext_healthy = LikelihoodSiteMessage.from_signature(ext_op.signature(design), status=MessageStatus.A_OWN_LIKELIHOOD)
        ext_poison = LikelihoodSiteMessage(
            sender_id="ext_poison",
            design_id=design.design_id,
            mean=ext_healthy.mean + 25.0,
            cov=0.01 * np.eye(ext_healthy.dim),
            lineage=frozenset({LineageAtom("adv", seed + 200, 1, 0)}),
            status=MessageStatus.A_OWN_LIKELIHOOD,
            support=ext_healthy.support,
            root_count=1,
        )
        ex = core.exchange_and_defend_fom("law_1", [ext_healthy, ext_poison], design)
        poison_ok = ("ext_poison" in ex["evicted_senders"]) and ("ext_healthy" in ex["surviving_senders"]) and ("law_1" in core.ingested_posteriors)
        if poison_ok:
            poison_evicted_count += 1

        # (4) Default-call multi-look predictive gate (NO extra args!): true noisy draws must NOT falsify;
        #     duplicate re-submission ignored; shifted law MUST falsify!
        true_probe_y = design.probe_inputs @ psi_law1
        true_gate_ok = True
        dup_ok = False
        for k in range(30):
            r1 = true_probe_y + rng.normal(0, 0.10, size=true_probe_y.shape)
            gr = core.check_law_gate("law_1", r1, design)
            if gr.zone == DecisionZone.FALSIFY:
                true_gate_ok = False
            if k == 0:
                gr_dup = core.check_law_gate("law_1", r1, design)
                dup_ok = gr_dup.duplicate_ignored
        # Broken law_2 shifted by +0.6 on 40 fresh default-call draws -> MUST FALSIFY
        sig2 = core.operators["law_2"].signature(design).flat_mean()
        broken_falsified = False
        for k in range(40):
            r1 = sig2 + 0.6 + rng.normal(0, 0.05, size=sig2.shape)
            gr_b = core.check_law_gate("law_2", r1, design)
            if gr_b.zone == DecisionZone.FALSIFY:
                broken_falsified = True
                break
        if broken_falsified:
            gate_broken_falsified_count += 1

        # (5) Compositional library (BOTH live promotion AND rejected closed-form control) + inquiry + child fit
        cand_fn = lambda x: np.tanh(x[:, 0] * x[:, 1])
        Xc0 = rng.normal(size=(80, 4))
        yc0 = 0.7 * Xc0[:, 0] - 0.4 * Xc0[:, 1] + 1.5 * cand_fn(Xc0) + rng.normal(0, 0.15, 80)
        yc_lin = 0.7 * Xc0[:, 0] - 0.4 * Xc0[:, 1] + 0.5 * Xc0[:, 2] + rng.normal(0, 0.15, 80)
        pb_batches = []
        for _ in range(25):
            Xt, Xv = rng.normal(size=(36, 4)), rng.normal(size=(36, 4))
            yt = 0.7 * Xt[:, 0] - 0.4 * Xt[:, 1] + 1.5 * cand_fn(Xt) + rng.normal(0, 0.15, 36)
            yv = 0.7 * Xv[:, 0] - 0.4 * Xv[:, 1] + 1.5 * cand_fn(Xv) + rng.normal(0, 0.15, 36)
            pb_batches.append((Xt, yt, Xv, yv))
        comp_rej = core.propose_and_score_composition("m4_comp_rej", cand_fn, Xc0, yc_lin)
        comp_res = core.propose_and_score_composition("m4_comp", cand_fn, Xc0, yc0, post_birth_batches=pb_batches)
        if comp_res["lifecycle"] == CellLifecycle.LIVE.value:
            comp_live_count += 1

        # Exercise plan_inquiry on identifiable menu (previously crashed on choice.net_value!)
        h_a = StructuralHypothesis("h_a", lambda a: (np.array([a[0]]), np.array([[0.25]])))
        h_b = StructuralHypothesis("h_b", lambda a: (np.array([a[0] + 1.5 * a[1]]), np.array([[0.25]])))
        pre_iq, choice_iq = core.plan_inquiry(
            [h_a, h_b], np.array([0.5, 0.5]), np.array([[0.0, 20.0], [20.0, 0.0]]),
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]),
        )
        inquiry_ok = pre_iq.all_identifiable and choice_iq is not None and choice_iq.action_index == 2

        core.register_child_prior("child_1", "law_1")
        X_ch = rng.normal(size=(10, 12))
        y_ch = X_ch @ (-psi_law1) + rng.normal(0, 0.2, 10)
        w_ch, _ = core.fit_child_operator("child_1", X_ch, y_ch)
        child_ok = float(np.linalg.norm(w_ch - (-psi_law1))) < float(np.linalg.norm(psi_law1))
        stale = core.revise_operator("law_1", core.operators["law_1"])

        if (
            rep_ok
            and null_not_cert
            and poison_ok
            and ex["bma_ext_weight"] > 0.0
            and true_gate_ok
            and dup_ok
            and broken_falsified
            and comp_rej["lifecycle"] == CellLifecycle.REJECTED.value
            and comp_res["lifecycle"] == CellLifecycle.LIVE.value
            and inquiry_ok
            and child_ok
            and stale == ["child_1"]
        ):
            all_passed += 1
        audit_events_mean.append(len(core.audit_log))

    elapsed = time.perf_counter() - t0
    return {
        "wall_sec": round(elapsed, 3),
        "n_roots": n_roots,
        "closed_loop_all_checks_pass": f"{all_passed}/{n_roots}",
        "meta_learner_reached_live": f"{live_meta_count}/{n_roots}",
        "passive_identifiability_certified": f"{passive_ident_count}/{n_roots}",
        "passive_null_false_certifications": f"{passive_null_false_cert}/{n_roots}",
        "fom_poison_evicted_and_healthy_kept": f"{poison_evicted_count}/{n_roots}",
        "gate_broken_law_falsified": f"{gate_broken_falsified_count}/{n_roots}",
        "comp_library_promoted_live": f"{comp_live_count}/{n_roots}",
        "mean_p17_audit_records": float(np.mean(audit_events_mean)),
    }


def main() -> int:
    t_start = time.perf_counter()
    start_iso = datetime.now(timezone.utc).isoformat()
    append_ledger({"event": "START", "study": "MIXDOG_UNIFIED_001_NONGRAD_SUITE", "utc": start_iso, "gradient_steps": get_executed_gradient_steps()})

    m1 = run_study_m1(n_worlds=24)
    m2 = run_study_m2(n_roots=30)
    m3 = run_study_m3(n_roots=30)
    m4 = run_study_m4(n_roots=10)
    total_sec = time.perf_counter() - t_start
    measured_grad_steps = get_executed_gradient_steps()

    verdicts = {
        "H-M1-1_open_ended_novel_law_growth": "SUPPORTED" if (m1["H_M1_1_growth_slope_per_era"]["ci_hi"] < 0 and m1["H_M1_1_late_logratio_vs_fresh"]["ci_hi"] < 0 and m1["H_M1_1_late_logratio_vs_flat_phi"]["ci_hi"] < 0) else "NOT_SUPPORTED",
        "H-M1-2_zero_forced_growth_miscal_and_high_snr": "SUPPORTED" if (m1["H_M1_2_false_live_rate_opera"] <= 0.05 and m1["H_M1_2_false_rank_rate_uncal_eb"] >= 0.5) else "PARTIAL",
        "H-M1-3_safe_nontransfer_orthogonal_law": "SUPPORTED" if m1["H_M1_3_orthogonal_law_ratio_opera_over_fresh"]["ci_hi"] <= 1.15 else "NOT_SUPPORTED",
        "H-M1-4_compositional_promotion_zero_false_spawn": "SUPPORTED" if (m1["H_M1_4_comp_true_promoted"] == "20/20" and m1["H_M1_4_comp_ctrl_false_promoted"] == "0/20" and m1["H_M1_4_comp_spurious_eprocess_false_promoted"] in ("0/20", "1/20")) else "PARTIAL",
        "H-M2-1_explosive_poison_zero_healthy_eviction": "SUPPORTED" if (m2["H_M2_1_explosive_opera_poison_caught"] == "30/30" and m2["H_M2_1_explosive_opera_healthy_evicted"] == "0/90") else "NOT_SUPPORTED",
        "H-M2-2_compensating_pair_joint_detection": "SUPPORTED" if (m2["H_M2_2_compensating_opera_both_caught"] == "30/30" and int(m2["H_M2_2_compensating_opera_healthy_evicted"].split("/")[0]) <= 1 and int(m2["H_M2_2_compensating_greedy_both_caught"].split("/")[0]) <= 3) else "PARTIAL",
        "H-M2-3_time_uniform_lil_noisy_and_covshift_immunity": "SUPPORTED" if (m2["H_M2_3_default_call_noisy_ref_sd010_eps008_fa_opera"] in ("0/30", "1/30") and m2["H_M2_3_lil_200_matched_null_false_alarm_opera"] in ("0/30", "1/30") and m2["H_M2_3_out_of_support_eps008_deferred_opera"] == "30/30") else "PARTIAL",
        "H-M3-1_gl_coordinate_invariance": "SUPPORTED" if m3["H_M3_1_max_gl_signature_error"] < 1e-10 else "NOT_SUPPORTED",
        "H-M3-2_fom_site_and_k5_split_ci_coverage": "SUPPORTED" if (m3["H_M3_2_poisson_abs_err_fom_site"] < m3["H_M3_2_poisson_abs_err_prior_sub"] and int(m3["H_M3_2_k5_split_ci_95_coverage"].split("/")[0]) >= 27) else "NOT_SUPPORTED",
        "H-M3-3_signflip_safe_child_prior": "SUPPORTED" if m3["H_M3_3_signflip_logratio_si_over_add"]["ci_hi"] < -1.0 else "NOT_SUPPORTED",
        "H-M3-4_identifiability_certified_inquiry": "SUPPORTED" if (m3["H_M3_4_unident_defer_imprecise"] == "30/30" and m3["H_M3_4_ident_selects_discriminating_do"] == "30/30") else "NOT_SUPPORTED",
        "H-M4-1_closed_loop_integration_and_controls": "SUPPORTED" if (m4["closed_loop_all_checks_pass"] == "10/10" and m4["passive_null_false_certifications"] == "0/10") else "PARTIAL",
    }

    payload = {
        "study": "NOUS-JEPA-MIXDOG-UNIFIED-001",
        "mode": "NON_GRADIENT_DEV_VERIFICATION",
        "gradient_steps_executed": measured_grad_steps,
        "total_wall_sec": round(total_sec, 3),
        "total_cpu_h_est": round(total_sec / 3600.0, 6),
        "verdicts": verdicts,
        "study_m1": m1,
        "study_m2": m2,
        "study_m3": m3,
        "study_m4": m4,
    }
    out_path = ROOT / "records" / "HYPOTHESES_AND_VERDICTS.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    append_ledger({
        "event": "END",
        "study": "MIXDOG_UNIFIED_001_NONGRAD_SUITE",
        "utc": datetime.now(timezone.utc).isoformat(),
        "wall_sec": round(total_sec, 3),
        "cpu_h": round(total_sec / 3600.0, 6),
        "gradient_steps": measured_grad_steps,
        "status": "OK",
    })
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
