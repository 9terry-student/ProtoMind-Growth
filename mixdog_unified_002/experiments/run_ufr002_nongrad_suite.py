from __future__ import annotations

"""Complete 5-Study, 12-Hypothesis Non-Gradient Verification Suite for UFR-002 (NOUS-ESLS).

Executes ZERO neural gradient steps (0/0). Evaluates all 12 preregistered hypotheses U2-H1..U2-H12
over 24 independent DEV worlds per study using strictly registered seeds (997001-997500), records
paired bootstrap 95% CIs, CPU/wall timing, and writes raw JSON to records/UFR002_NONGRAD_RESULTS.json.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Tuple
import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mixdog_unified_002.core import (
    CellKind,
    CellStatus,
    ConceptCell,
    ConceptCellLibrary,
    ContinuousSpectralMetricLearner,
    DeficitAction,
    HeterogeneousFFL,
    NOUSESLSCore,
    UniformIsotropicMLLearner,
    build_causal_attribution_hypotheses,
    diagnose_and_revise_dag,
    diagnose_structural_deficit,
    estimate_canonical_innovation_spectrum,
    extract_era_concept_cell,
    select_active_inquiry_actions,
    synthesize_composed_learner,
)
from mixdog_unified_002.eval import (
    ActionCoupledInquiryEnv,
    FixedMenuSelector,
    RBFKernelRidge,
    RawQuadraticRidge,
    build_random_concept_library,
    generate_compositional_multiera_world,
    generate_deficit_world,
    generate_spectral_world,
    linear_source_r2,
    lossy_opera_v1_projection,
    naive_residual_threshold_spawns,
    random_knowledge_spectral_learner,
    uncalibrated_all_pairs_spawns,
)


def bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 20261202) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(len(arr)),
    }


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    if diff.ndim == 1:
        return float(np.mean(diff ** 2))
    return float(np.mean(np.sum(diff ** 2, axis=1)))


def _rel_diff(a: float, b: float) -> float:
    return (a - b) / max(b, 1e-12)


# =============================================================================
# Study U2-1: Spectral Transport, GL(d) Invariance, Lossless Sufficiency (U2-H1..H3)
# =============================================================================

def run_study_u2_1(n_worlds: int = 24) -> Dict[str, object]:
    seeds = list(range(997001, 997001 + n_worlds))
    gl_errs: List[float] = []
    orth_iso_errs: List[float] = []
    esls_min_r2: List[float] = []
    esls_s1_r2: List[float] = []
    opera_s1_r2: List[float] = []
    s1_gain_vs_opera: List[float] = []
    y2_rel_vs_unif: List[float] = []
    y2_rel_vs_rand: List[float] = []
    ybg_rel_vs_unif: List[float] = []
    y2_wins_unif = 0
    y2_wins_rand = 0

    for sd in seeds:
        w = generate_spectral_world(sd)
        # Fit Era 1 linear prior operator on strictly observable (O_u, A_u) -> O_next_era1
        X_u = np.hstack([w.O_unsup, w.A_unsup])
        mu_x = X_u.mean(axis=0)
        mu_y = w.O_next_era1.mean(axis=0)
        Xc = X_u - mu_x
        W_e1 = linalg.solve(Xc.T @ Xc + 1e-2 * np.eye(X_u.shape[1]), Xc.T @ (w.O_next_era1 - mu_y), assume_a="pos")
        b_e1 = mu_y - mu_x @ W_e1
        resid_era2 = w.O_next_era2 - (X_u @ W_e1 + b_e1[None, :])

        # Core builds coordinate-free canonical innovation spectrum (ZERO block indices!)
        basis = estimate_canonical_innovation_spectrum(w.O_unsup, resid_era2)
        learner_y2 = ContinuousSpectralMetricLearner(basis).fit(w.O_few, w.y2_few)
        learner_ybg = ContinuousSpectralMetricLearner(basis).fit(w.O_few, w.ybg_few)

        # GL(16) invariance test: transform ALL observations by invertible G in GL(16)
        O_u_gl = w.O_unsup @ w.G_gl.T
        O_f_gl = w.O_few @ w.G_gl.T
        O_t_gl = w.O_test @ w.G_gl.T
        basis_gl = estimate_canonical_innovation_spectrum(O_u_gl, resid_era2)
        learner_y2_gl = ContinuousSpectralMetricLearner(basis_gl).fit(O_f_gl, w.y2_few)
        pred_y2 = learner_y2.predict(w.O_test)
        pred_y2_gl = learner_y2_gl.predict(O_t_gl)
        gl_errs.append(float(np.max(np.abs(pred_y2 - pred_y2_gl))))

        # O(16) orthogonal rotation invariance of UniformIsotropicMLLearner (Counterexample U2-C1 / U2-H3)
        unif_y2 = UniformIsotropicMLLearner(cov_x=None).fit(w.O_few, w.y2_few)
        unif_y2_rot = UniformIsotropicMLLearner(cov_x=None).fit(w.O_few @ w.Q_orth.T, w.y2_few)
        pred_unif_y2 = unif_y2.predict(w.O_test)
        pred_unif_y2_rot = unif_y2_rot.predict(w.O_test @ w.Q_orth.T)
        orth_iso_errs.append(float(np.max(np.abs(pred_unif_y2 - pred_unif_y2_rot))))

        # Random-knowledge control (same learner, wrong prior operator!)
        rand_y2 = random_knowledge_spectral_learner(w.O_unsup, w.A_unsup, w.O_next_era2, seed=sd + 50000).fit(
            w.O_few, w.y2_few
        )
        pred_rand_y2 = rand_y2.predict(w.O_test)

        # Background target y_bg comparison
        unif_ybg = UniformIsotropicMLLearner(cov_x=None).fit(w.O_few, w.ybg_few)
        pred_ybg = learner_ybg.predict(w.O_test)
        pred_unif_ybg = unif_ybg.predict(w.O_test)

        m_esls_y2 = _mse(w.y2_test, pred_y2)
        m_unif_y2 = _mse(w.y2_test, pred_unif_y2)
        m_rand_y2 = _mse(w.y2_test, pred_rand_y2)
        m_esls_ybg = _mse(w.ybg_test, pred_ybg)
        m_unif_ybg = _mse(w.ybg_test, pred_unif_ybg)

        y2_rel_vs_unif.append(_rel_diff(m_esls_y2, m_unif_y2))
        y2_rel_vs_rand.append(_rel_diff(m_esls_y2, m_rand_y2))
        ybg_rel_vs_unif.append(_rel_diff(m_esls_ybg, m_unif_ybg))
        if m_esls_y2 < m_unif_y2:
            y2_wins_unif += 1
        if m_esls_y2 < m_rand_y2:
            y2_wins_rand += 1

        # Lossless source recoverability: full-rank canonical coords U = (O - mu) V vs lossy OPERA-v1 14D
        Z_esls_tr = (w.O_unsup - basis.mean_x) @ basis.eigvecs
        Z_esls_te = (w.O_test - basis.mean_x) @ basis.eigvecs
        Z_op_tr = lossy_opera_v1_projection(w.O_unsup, resid_era2, w.O_unsup)
        Z_op_te = lossy_opera_v1_projection(w.O_unsup, resid_era2, w.O_test)

        r2_esls_all = [linear_source_r2(Z_esls_tr, w.sources_unsup[k], Z_esls_te, w.sources_test[k]) for k in ("s0", "s1", "s2", "s3")]
        r2_op_s1 = linear_source_r2(Z_op_tr, w.sources_unsup["s1"], Z_op_te, w.sources_test["s1"])
        esls_min_r2.append(min(r2_esls_all))
        esls_s1_r2.append(r2_esls_all[1])
        opera_s1_r2.append(r2_op_s1)
        s1_gain_vs_opera.append(r2_esls_all[1] - r2_op_s1)

    ci_s1_gain = bootstrap_ci(s1_gain_vs_opera)
    ci_y2_unif = bootstrap_ci(y2_rel_vs_unif)
    ci_y2_rand = bootstrap_ci(y2_rel_vs_rand)
    ci_ybg_unif = bootstrap_ci(ybg_rel_vs_unif)

    h1_pass = (max(gl_errs) < 1e-10) and (float(np.mean(esls_min_r2)) >= 0.90) and (ci_s1_gain["ci_lo"] > 0.10)
    h2_pass = (ci_y2_unif["ci_hi"] < -0.10) and (ci_y2_rand["ci_hi"] < -0.10) and (ci_ybg_unif["ci_hi"] <= 0.02)
    h3_pass = max(orth_iso_errs) < 1e-12

    return {
        "seeds": seeds,
        "max_gl_invariance_error": max(gl_errs),
        "max_orth_isotropic_error": max(orth_iso_errs),
        "esls_min_source_r2": bootstrap_ci(esls_min_r2),
        "esls_s1_r2": bootstrap_ci(esls_s1_r2),
        "opera_v1_s1_r2": bootstrap_ci(opera_s1_r2),
        "s1_r2_gain_vs_opera_v1": ci_s1_gain,
        "y2_rel_mse_vs_uniform": ci_y2_unif,
        "y2_rel_mse_vs_random_knowledge": ci_y2_rand,
        "ybg_rel_mse_vs_uniform": ci_ybg_unif,
        "y2_wins_vs_uniform": f"{y2_wins_unif}/{n_worlds}",
        "y2_wins_vs_random_knowledge": f"{y2_wins_rand}/{n_worlds}",
        "verdicts": {
            "U2-H1_gl_invariance_and_zero_source_loss": "SUPPORTED" if h1_pass else "NOT_SUPPORTED",
            "U2-H2_endogenous_spectral_beats_uniform_and_random_knowledge": "SUPPORTED" if h2_pass else "NOT_SUPPORTED",
            "U2-H3_orthogonal_rotation_alone_is_insufficient": "SUPPORTED" if h3_pass else "NOT_SUPPORTED",
        },
    }


# =============================================================================
# Study U2-2: Optimization Failure vs Structural Novelty (U2-H4, U2-H5)
# =============================================================================

def run_study_u2_2(n_worlds: int = 24) -> Dict[str, object]:
    seeds_opt = list(range(997101, 997101 + n_worlds))
    seeds_nl = list(range(997125, 997125 + n_worlds))

    opt_false_spawns = 0
    opt_refine_hits = 0
    naive_false_spawns = 0
    opt_e_vals: List[float] = []

    for sd in seeds_opt:
        w = generate_deficit_world(sd, structural_novelty=False)
        e_cal = w.Y_cal - w.X_cal @ w.W_underopt
        e_val = w.Y_val - w.X_val @ w.W_underopt
        diag = diagnose_structural_deficit(w.X_cal, e_cal, w.X_val, e_val, alpha=0.01)
        opt_e_vals.append(diag.orthogonal_e_value)
        if diag.action == DeficitAction.SYNTHESIZE_NEW:
            opt_false_spawns += 1
        elif diag.action == DeficitAction.REFINE_EXISTING:
            opt_refine_hits += 1
        if naive_residual_threshold_spawns(e_val, threshold=0.85):
            naive_false_spawns += 1

    nl_true_spawns = 0
    nl_e_vals: List[float] = []
    for sd in seeds_nl:
        w = generate_deficit_world(sd, structural_novelty=True)
        e_cal = w.Y_cal - w.X_cal @ w.W_underopt
        e_val = w.Y_val - w.X_val @ w.W_underopt
        diag = diagnose_structural_deficit(w.X_cal, e_cal, w.X_val, e_val, alpha=0.01)
        nl_e_vals.append(diag.orthogonal_e_value)
        if diag.action == DeficitAction.SYNTHESIZE_NEW:
            nl_true_spawns += 1

    false_spawn_rate = opt_false_spawns / n_worlds
    refine_rate = opt_refine_hits / n_worlds
    naive_rate = naive_false_spawns / n_worlds
    true_novelty_rate = nl_true_spawns / n_worlds

    h4_pass = (false_spawn_rate <= 0.05) and (refine_rate >= 0.90) and (naive_rate >= 0.80)
    h5_pass = true_novelty_rate >= 0.90

    return {
        "seeds_opt_failure": seeds_opt,
        "seeds_structural_novelty": seeds_nl,
        "opt_failure_false_spawn_rate": false_spawn_rate,
        "opt_failure_refine_rate": refine_rate,
        "naive_threshold_false_spawn_rate": naive_rate,
        "true_structural_novelty_spawn_rate": true_novelty_rate,
        "opt_failure_orth_e_median": float(np.median(opt_e_vals)),
        "novelty_orth_e_median": float(np.median(nl_e_vals)),
        "verdicts": {
            "U2-H4_zero_false_spawn_under_optimization_failure": "SUPPORTED" if h4_pass else "NOT_SUPPORTED",
            "U2-H5_true_structural_novelty_detection": "SUPPORTED" if h5_pass else "NOT_SUPPORTED",
        },
    }


# =============================================================================
# Study U2-3: Autonomous Concept-Cell Synthesis, Null Control & Depth-2 Chaining (U2-H6..H8)
# =============================================================================

def run_study_u2_3(n_worlds: int = 24) -> Dict[str, object]:
    seeds = list(range(997201, 997201 + n_worlds))
    rel_vs_menu: List[float] = []
    rel_vs_quad: List[float] = []
    rel_vs_rbf: List[float] = []
    rel_vs_rand_concept: List[float] = []
    rel_depth2_vs_nochaining: List[float] = []

    era4_promoted_cnt = 0
    null_false_synth_esls = 0
    null_false_synth_uncal = 0
    era5_depth2_promoted_cnt = 0

    for sd in seeds:
        w = generate_compositional_multiera_world(sd, diverse_eras=True)
        core = NOUSESLSCore(d_in=w.d_in, d_out=w.d_out, seed=sd)
        core.fit_base_linear(w.base_batch.X_cal, w.base_batch.Y_cal, ridge=1e-2)

        # Absorb Eras 1..3 strictly from observable residuals (ZERO evaluator labels!)
        for e_idx, eb in enumerate(w.prior_eras, start=1):
            core.absorb_prior_era(eb.X_cal, eb.Y_cal, eb.X_val, eb.Y_val, era_id=e_idx, alpha=0.01)

        # Clone a non-chaining library snapshot (only Era 1..3 linear cells) for U2-H8 control
        non_chain_lib = ConceptCellLibrary()
        for c in core.library.active_cells():
            non_chain_lib.add_cell(c)

        # Era 4 Composed Law: test NOUS-ESLS synthesis
        e4 = w.era4_composed
        E4_cal = e4.Y_cal - core.predict_base(e4.X_cal)
        E4_val = e4.Y_val - core.predict_base(e4.X_val)
        syn4 = synthesize_composed_learner(
            core.library, e4.X_cal, E4_cal, e4.X_val, E4_val, era_id=4, alpha=0.01, rng=np.random.default_rng(sd + 10)
        )
        if syn4.promoted and syn4.cell is not None:
            era4_promoted_cnt += 1
            pred_esls_4 = core.predict_base(e4.X_test) + core.library.predict_cell(syn4.cell, e4.X_test)
        else:
            pred_esls_4 = core.predict_base(e4.X_test)
        mse_esls_4 = _mse(e4.Y_test, pred_esls_4)

        # Strong baselines trained on the EXACT same Era-4 residual (or full Y) cal+val data
        menu = FixedMenuSelector(seed=sd).fit(e4.X_cal, E4_cal, e4.X_val, E4_val)
        mse_menu_4 = _mse(e4.Y_test, core.predict_base(e4.X_test) + menu.predict(e4.X_test))

        quad = RawQuadraticRidge().fit(e4.X_cal, E4_cal, e4.X_val, E4_val)
        mse_quad_4 = _mse(e4.Y_test, core.predict_base(e4.X_test) + quad.predict(e4.X_test))

        rbf = RBFKernelRidge().fit(e4.X_cal, E4_cal, e4.X_val, E4_val)
        mse_rbf_4 = _mse(e4.Y_test, core.predict_base(e4.X_test) + rbf.predict(e4.X_test))

        # Knowledge-content ablation: RandomConcept-ESLS (same synthesis algorithm, random concepts!)
        rand_lib = build_random_concept_library(w.d_in, w.d_out, n_cells=len(core.library.active_cells()), seed=sd + 999)
        syn_rand = synthesize_composed_learner(
            rand_lib, e4.X_cal, E4_cal, e4.X_val, E4_val, era_id=4, alpha=0.01, rng=np.random.default_rng(sd + 20)
        )
        if syn_rand.promoted and syn_rand.cell is not None:
            pred_rand_4 = core.predict_base(e4.X_test) + rand_lib.predict_cell(syn_rand.cell, e4.X_test)
        else:
            pred_rand_4 = core.predict_base(e4.X_test)
        mse_rand_4 = _mse(e4.Y_test, pred_rand_4)

        rel_vs_menu.append(_rel_diff(mse_esls_4, mse_menu_4))
        rel_vs_quad.append(_rel_diff(mse_esls_4, mse_quad_4))
        rel_vs_rbf.append(_rel_diff(mse_esls_4, mse_rbf_4))
        rel_vs_rand_concept.append(_rel_diff(mse_esls_4, mse_rand_4))

        # Era 4 Null Era (U2-H7): test false-synthesis rate vs uncalibrated all-pairs selector
        e4n = w.era4_null
        E4n_cal = e4n.Y_cal - core.predict_base(e4n.X_cal)
        E4n_val = e4n.Y_val - core.predict_base(e4n.X_val)
        # Use non_chain_lib (Era 1..3 cells) for fair null test without mutating core library
        null_lib = ConceptCellLibrary()
        for c in non_chain_lib.active_cells():
            null_lib.add_cell(c)
        syn_null = synthesize_composed_learner(
            null_lib, e4n.X_cal, E4n_cal, e4n.X_val, E4n_val, era_id=40, alpha=0.01, rng=np.random.default_rng(sd + 30)
        )
        if syn_null.promoted:
            null_false_synth_esls += 1
        if uncalibrated_all_pairs_spawns(null_lib, e4n.X_cal, E4n_cal, e4n.X_val, E4n_val, seed=sd + 31):
            null_false_synth_uncal += 1

        # Era 5 Depth-2 Recursive Chaining (U2-H8): core.library (includes Era-4 cell!) vs non_chain_lib
        e5 = w.era5_depth2
        E5_cal = e5.Y_cal - core.predict_base(e5.X_cal)
        E5_val = e5.Y_val - core.predict_base(e5.X_val)
        syn5_chain = synthesize_composed_learner(
            core.library, e5.X_cal, E5_cal, e5.X_val, E5_val, era_id=5, alpha=0.01, rng=np.random.default_rng(sd + 40)
        )
        if syn5_chain.promoted and syn5_chain.cell is not None:
            era5_depth2_promoted_cnt += 1
            pred_chain_5 = core.predict_base(e5.X_test) + core.library.predict_cell(syn5_chain.cell, e5.X_test)
        else:
            pred_chain_5 = core.predict_base(e5.X_test)

        syn5_nochain = synthesize_composed_learner(
            non_chain_lib, e5.X_cal, E5_cal, e5.X_val, E5_val, era_id=5, alpha=0.01, rng=np.random.default_rng(sd + 41)
        )
        if syn5_nochain.promoted and syn5_nochain.cell is not None:
            pred_nochain_5 = core.predict_base(e5.X_test) + non_chain_lib.predict_cell(syn5_nochain.cell, e5.X_test)
        else:
            pred_nochain_5 = core.predict_base(e5.X_test)

        rel_depth2_vs_nochaining.append(_rel_diff(_mse(e5.Y_test, pred_chain_5), _mse(e5.Y_test, pred_nochain_5)))

    ci_menu = bootstrap_ci(rel_vs_menu)
    ci_quad = bootstrap_ci(rel_vs_quad)
    ci_rbf = bootstrap_ci(rel_vs_rbf)
    ci_rand = bootstrap_ci(rel_vs_rand_concept)
    ci_chain = bootstrap_ci(rel_depth2_vs_nochaining)

    null_rate_esls = null_false_synth_esls / n_worlds
    null_rate_uncal = null_false_synth_uncal / n_worlds

    h6_pass = (
        ci_menu["ci_hi"] < -0.15
        and ci_quad["ci_hi"] < -0.15
        and ci_rbf["ci_hi"] < -0.10
        and ci_rand["ci_hi"] < -0.15
    )
    h7_pass = (null_rate_esls <= 0.10) and (null_rate_uncal >= 0.50)
    h8_pass = ci_chain["ci_hi"] < -0.10

    return {
        "seeds": seeds,
        "era4_promotion_rate": era4_promoted_cnt / n_worlds,
        "era5_depth2_promotion_rate": era5_depth2_promoted_cnt / n_worlds,
        "rel_mse_vs_fixed_menu": ci_menu,
        "rel_mse_vs_raw_quad_ridge": ci_quad,
        "rel_mse_vs_rbf_kernel_ridge": ci_rbf,
        "rel_mse_vs_random_concept_esls": ci_rand,
        "null_false_synthesis_rate_esls": null_rate_esls,
        "null_false_synthesis_rate_uncalibrated": null_rate_uncal,
        "era5_depth2_rel_mse_vs_non_chaining": ci_chain,
        "verdicts": {
            "U2-H6_autonomous_synthesis_beats_fixed_menu_and_raw_baselines": "SUPPORTED" if h6_pass else "NOT_SUPPORTED",
            "U2-H7_zero_false_synthesis_on_orthogonal_null_era": "SUPPORTED" if h7_pass else "NOT_SUPPORTED",
            "U2-H8_chaining_depth2_recursive_reuse": "SUPPORTED" if h8_pass else "NOT_SUPPORTED",
        },
    }


# =============================================================================
# Study U2-4: Multi-Era Structural Diversity vs Sample-Matched Single-Era Control (U2-H9)
# =============================================================================

def _fit_multiera_vs_single_era(seed: int, diverse: bool) -> float:
    w = generate_compositional_multiera_world(seed, diverse_eras=diverse)
    # Multi-Era ESLS: 3 eras x N samples
    core_multi = NOUSESLSCore(d_in=w.d_in, d_out=w.d_out, seed=seed)
    core_multi.fit_base_linear(w.base_batch.X_cal, w.base_batch.Y_cal, ridge=1e-2)
    for e_idx, eb in enumerate(w.prior_eras, start=1):
        core_multi.absorb_prior_era(eb.X_cal, eb.Y_cal, eb.X_val, eb.Y_val, era_id=e_idx, alpha=0.01)

    # SingleEra-Matched-N: 1 era x 3N samples (matched total samples AND allowed up to 3 extracted cells for capacity parity!)
    core_single = NOUSESLSCore(d_in=w.d_in, d_out=w.d_out, seed=seed + 100)
    core_single.fit_base_linear(w.base_batch.X_cal, w.base_batch.Y_cal, ridge=1e-2)
    s_b = w.single_era_matched
    # Split 3N into 3 equal slices matching Multi-Era's 3-era capacity
    n_c3 = len(s_b.X_cal) // 3
    n_v3 = len(s_b.X_val) // 3
    for k in range(3):
        core_single.absorb_prior_era(
            s_b.X_cal[k * n_c3 : (k + 1) * n_c3],
            s_b.Y_cal[k * n_c3 : (k + 1) * n_c3],
            s_b.X_val[k * n_v3 : (k + 1) * n_v3],
            s_b.Y_val[k * n_v3 : (k + 1) * n_v3],
            era_id=k + 1,
            alpha=0.01,
        )

    # Evaluate both identically on Era 4 target (including linear refinement + autonomous synthesis)
    e4 = w.era4_composed
    mses = []
    for core, r_off in ((core_multi, 1), (core_single, 2)):
        E4_cal = e4.Y_cal - core.predict_base(e4.X_cal)
        E4_val = e4.Y_val - core.predict_base(e4.X_val)
        syn = synthesize_composed_learner(
            core.library, e4.X_cal, E4_cal, e4.X_val, E4_val, era_id=4, alpha=0.01, rng=np.random.default_rng(seed + r_off)
        )
        if syn.promoted and syn.cell is not None:
            pred = core.predict_base(e4.X_test) + core.library.predict_cell(syn.cell, e4.X_test)
        else:
            # Fallback to best linear cell in library on Era 4 (important for non-diverse control!)
            c_lin = extract_era_concept_cell(core.library, e4.X_cal, E4_cal, e4.X_val, E4_val, era_id=4, alpha=0.01)
            pred = core.predict_base(e4.X_test) + (core.library.predict_cell(c_lin, e4.X_test) if c_lin is not None else 0.0)
        mses.append(_mse(e4.Y_test, pred))
    return _rel_diff(mses[0], mses[1])


def run_study_u2_4(n_worlds: int = 24) -> Dict[str, object]:
    seeds_div = list(range(997301, 997301 + n_worlds))
    seeds_ctrl = list(range(997325, 997325 + n_worlds))

    rel_div = [_fit_multiera_vs_single_era(sd, diverse=True) for sd in seeds_div]
    rel_ctrl = [_fit_multiera_vs_single_era(sd, diverse=False) for sd in seeds_ctrl]

    ci_div = bootstrap_ci(rel_div)
    ci_ctrl = bootstrap_ci(rel_ctrl)

    ctrl_vanishes = (ci_ctrl["ci_lo"] <= 0.0 <= ci_ctrl["ci_hi"]) or (abs(ci_ctrl["mean"]) < 0.03)
    h9_pass = (ci_div["ci_hi"] < -0.15) and ctrl_vanishes

    return {
        "seeds_diverse": seeds_div,
        "seeds_non_diverse_control": seeds_ctrl,
        "diverse_rel_mse_vs_single_era_matched_N": ci_div,
        "non_diverse_control_rel_mse_vs_single_era_matched_N": ci_ctrl,
        "verdicts": {
            "U2-H9_multiera_diversity_beats_single_era_matched_N": "SUPPORTED" if h9_pass else "NOT_SUPPORTED",
        },
    }


# =============================================================================
# Study U2-5: Active EIG Inquiry, Correlated-Parent DAG Attribution, & Heterogeneous FFL (U2-H10..H12)
# =============================================================================

def _fit_candidate_predictors(
    lib: ConceptCellLibrary,
    X_init: np.ndarray,
    E_init: np.ndarray,
) -> List[Callable[[np.ndarray], np.ndarray]]:
    """Fit top competing pairwise concept hypotheses on initial batch for EIG action selection."""
    active = lib.active_cells()
    hyps: List[Callable[[np.ndarray], np.ndarray]] = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            ci, cj = active[i], active[j]
            s1 = lib.eval_concept_scalar(ci, X_init)
            s2 = lib.eval_concept_scalar(cj, X_init)
            F = np.column_stack([s1 * s2, s1, s2, np.ones_like(s1)])
            reg = 0.2 * np.eye(F.shape[1])
            reg[-1, -1] = 1e-6
            W = linalg.solve(F.T @ F + reg, F.T @ E_init, assume_a="pos")

            def _make(c_a: ConceptCell, c_b: ConceptCell, W_m: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
                def _fn(Xq: np.ndarray) -> np.ndarray:
                    sa = lib.eval_concept_scalar(c_a, Xq)
                    sb = lib.eval_concept_scalar(c_b, Xq)
                    Fq = np.column_stack([sa * sb, sa, sb, np.ones_like(sa)])
                    return Fq @ W_m
                return _fn

            hyps.append(_make(ci, cj, W))
    return hyps


def run_study_u2_5(n_worlds: int = 24) -> Dict[str, object]:
    seeds = list(range(997401, 997401 + n_worlds))

    rel_active_vs_passive: List[float] = []
    rel_active_vs_static: List[float] = []

    act_quarantine_hit = 0
    act_preserve_hit = 0
    pas_quarantine_hit = 0
    pas_preserve_hit = 0

    rel_ffl_vs_best_homog: List[float] = []
    ffl_poison_mse_ratios: List[float] = []
    ffl_poison_caught = 0

    for sd in seeds:
        env = ActionCoupledInquiryEnv(seed=sd)
        core = NOUSESLSCore(d_in=env.d_in, d_out=env.d_out, seed=sd)

        # Base fit
        Ob = env.sample_obs(220)
        Ab = env.sample_active_eval_actions(220)
        Xb = np.hstack([Ob, Ab])
        Yb = env.step_base(Ob, Ab)
        core.fit_base_linear(Xb, Yb, ridge=1e-2)

        # Learn 4 prior concept cells c1..c4 from Eras 1..4 (strictly observable)
        for idx in range(4):
            Oc = env.sample_obs(100)
            Ac = env.sample_active_eval_actions(100)
            Ov = env.sample_obs(60)
            Av = env.sample_active_eval_actions(60)
            core.absorb_prior_era(
                np.hstack([Oc, Ac]), env.step_era_concept(Oc, Ac, idx),
                np.hstack([Ov, Av]), env.step_era_concept(Ov, Av, idx),
                era_id=idx + 1,
                alpha=0.01,
            )

        # Test set on balanced full action support
        Ot = env.sample_obs(240)
        At = env.sample_active_eval_actions(240)
        Xt = np.hstack([Ot, At])
        Yt_comp = env.step_composite_12(Ot, At, include_linear=False)

        # ---------------------------------------------------------------------
        # U2-H10: Active-EIG Inquiry vs Passive-Random-Action ESLS vs Static-Library
        # Equal transition budget: 24 passive init + 48 round-2 = 72 transitions total
        # ---------------------------------------------------------------------
        O_init = env.sample_obs(24)
        A_init = env.sample_passive_actions(24, rho=0.88)
        X_init = np.hstack([O_init, A_init])
        Y_init = env.step_composite_12(O_init, A_init, include_linear=False)
        E_init = Y_init - core.predict_base(X_init)

        # Round 2 Active EIG (48 transitions)
        hyps = _fit_candidate_predictors(core.library, X_init, E_init)
        O_r2 = env.sample_obs(48)
        A_act, _ = select_active_inquiry_actions(O_r2, env.candidate_actions, hyps)
        X_act = np.vstack([X_init, np.hstack([O_r2, A_act])])
        Y_act = np.vstack([Y_init, env.step_composite_12(O_r2, A_act, include_linear=False)])
        E_act = Y_act - core.predict_base(X_act)

        # Round 2 Passive (same 48 observations, passive correlated policy)
        A_pas = env.sample_passive_actions(48, rho=0.88)
        X_pas = np.vstack([X_init, np.hstack([O_r2, A_pas])])
        Y_pas = np.vstack([Y_init, env.step_composite_12(O_r2, A_pas, include_linear=False)])
        E_pas = Y_pas - core.predict_base(X_pas)

        # Split 72 -> 40 cal / 32 val identically for Active and Passive
        lib_act = ConceptCellLibrary()
        lib_pas = ConceptCellLibrary()
        for c in core.library.active_cells():
            lib_act.add_cell(c)
            lib_pas.add_cell(c)

        syn_act = synthesize_composed_learner(
            lib_act, X_act[:40], E_act[:40], X_act[40:], E_act[40:], era_id=10, alpha=0.01, rng=np.random.default_rng(sd + 1)
        )
        syn_pas = synthesize_composed_learner(
            lib_pas, X_pas[:40], E_pas[:40], X_pas[40:], E_pas[40:], era_id=10, alpha=0.01, rng=np.random.default_rng(sd + 1)
        )
        pred_act = core.predict_base(Xt) + (lib_act.predict_cell(syn_act.cell, Xt) if (syn_act.promoted and syn_act.cell) else 0.0)
        pred_pas = core.predict_base(Xt) + (lib_pas.predict_cell(syn_pas.cell, Xt) if (syn_pas.promoted and syn_pas.cell) else 0.0)
        pred_stat = core.predict_base(Xt)

        m_act = _mse(Yt_comp, pred_act)
        m_pas = _mse(Yt_comp, pred_pas)
        m_stat = _mse(Yt_comp, pred_stat)
        rel_active_vs_passive.append(_rel_diff(m_act, m_pas))
        rel_active_vs_static.append(_rel_diff(m_act, m_stat))

        # ---------------------------------------------------------------------
        # U2-H11: Correlated-Parent Poison DAG Attribution (Active EIG vs Passive, ZERO oracle!)
        # ---------------------------------------------------------------------
        # Build clean composite cell g12 from c1 (era 1) and c2 (era 2)
        O_clean = env.sample_obs(160)
        A_clean = env.sample_active_eval_actions(160)
        X_clean = np.hstack([O_clean, A_clean])
        E_clean = env.step_composite_12(O_clean, A_clean, include_linear=True) - core.predict_base(X_clean)

        # Make two identical library copies (Active vs Passive) with c1, c2 and composite g12
        c_list = core.library.active_cells()
        c1_orig, c2_orig = c_list[0], c_list[1]

        def _make_poisoned_dag(seed_p: int) -> Tuple[ConceptCellLibrary, str, str, str]:
            rng_p = np.random.default_rng(seed_p)
            lib = ConceptCellLibrary()
            # Copy c1 and c2
            c1 = ConceptCell(
                cell_id="p1", kind=CellKind.LINEAR_CONCEPT, era_born=1,
                proj_vec=c1_orig.proj_vec.copy(), proj_bias=c1_orig.proj_bias,
                out_weights=c1_orig.out_weights.copy(), out_bias=c1_orig.out_bias.copy(),
                val_mse=c1_orig.val_mse,
            )
            c2 = ConceptCell(
                cell_id="p2", kind=CellKind.LINEAR_CONCEPT, era_born=2,
                proj_vec=c2_orig.proj_vec.copy(), proj_bias=c2_orig.proj_bias,
                out_weights=c2_orig.out_weights.copy(), out_bias=c2_orig.out_bias.copy(),
                val_mse=c2_orig.val_mse,
            )
            lib.add_cell(c1)
            lib.add_cell(c2)
            # Synthesize healthy composite g12
            syn_g = synthesize_composed_learner(
                lib, X_clean[:100], E_clean[:100], X_clean[100:], E_clean[100:], era_id=5, alpha=0.01, rng=rng_p
            )
            assert syn_g.promoted and syn_g.cell is not None
            gid = syn_g.cell.cell_id
            # Poison parent p1: rotate its proj_vec away from true u1 toward an orthogonal drift while keeping partial
            # passive correlation (so passive rho=0.85 obscures which parent failed!)
            drift = rng_p.standard_normal(env.d_in)
            drift -= (drift @ c1.proj_vec) * c1.proj_vec
            drift -= (drift @ c2.proj_vec) * c2.proj_vec
            drift /= max(linalg.norm(drift), 1e-8)
            # Poisoned p1 is mostly orthogonal drift + minor component along c2 (wrong parent!)
            p1_poison = 0.35 * c2.proj_vec + 0.94 * drift
            p1_poison = p1_poison / max(linalg.norm(p1_poison), 1e-8) * linalg.norm(c1.proj_vec)
            c1.proj_vec = p1_poison
            return lib, "p1", "p2", gid

        lib_dag_act, p1_id, p2_id, g_id_a = _make_poisoned_dag(sd + 700)
        lib_dag_pas, _, _, g_id_p = _make_poisoned_dag(sd + 700)

        # Passive historical buffer (correlated actions rho=0.88) where composite failure is detected
        O_hist = env.sample_obs(32)
        A_hist = env.sample_passive_actions(32, rho=0.88)
        X_hist = np.hstack([O_hist, A_hist])
        E_hist = env.step_composite_12(O_hist, A_hist, include_linear=True) - core.predict_base(X_hist)

        # Active EIG selects 48 decorrelating probes using strictly observable causal hypotheses!
        hyps_dag = build_causal_attribution_hypotheses(lib_dag_act, g_id_a, X_hist, E_hist)
        O_pr = env.sample_obs(48)
        A_pr_act, _ = select_active_inquiry_actions(O_pr, env.candidate_actions, hyps_dag)
        X_pr_act = np.hstack([O_pr, A_pr_act])
        E_pr_act = env.step_composite_12(O_pr, A_pr_act, include_linear=True) - core.predict_base(X_pr_act)
        rev_act = diagnose_and_revise_dag(lib_dag_act, g_id_a, X_pr_act, E_pr_act, poison_mse_ratio=1.30)

        # Passive collects 48 probes under correlated passive policy (rho=0.88)
        A_pr_pas = env.sample_passive_actions(48, rho=0.88)
        X_pr_pas = np.hstack([O_pr, A_pr_pas])
        E_pr_pas = env.step_composite_12(O_pr, A_pr_pas, include_linear=True) - core.predict_base(X_pr_pas)
        rev_pas = diagnose_and_revise_dag(lib_dag_pas, g_id_p, X_pr_pas, E_pr_pas, poison_mse_ratio=1.30)

        if p1_id in rev_act.quarantined_ids:
            act_quarantine_hit += 1
        if p2_id in rev_act.preserved_ids:
            act_preserve_hit += 1
        if p1_id in rev_pas.quarantined_ids:
            pas_quarantine_hit += 1
        if p2_id in rev_pas.preserved_ids:
            pas_preserve_hit += 1

        # ---------------------------------------------------------------------
        # U2-H12: Heterogeneous FFL Cooperation & Poison Quarantine Stability
        # ---------------------------------------------------------------------
        O_hc, A_hc = env.sample_obs(120), env.sample_active_eval_actions(120)
        O_hv, A_hv = env.sample_obs(60), env.sample_active_eval_actions(60)
        O_ht, A_ht = env.sample_obs(200), env.sample_active_eval_actions(200)
        X_hc, E_hc = np.hstack([O_hc, A_hc]), env.step_heterogeneous_law(O_hc, A_hc) - core.predict_base(np.hstack([O_hc, A_hc]))
        X_hv, E_hv = np.hstack([O_hv, A_hv]), env.step_heterogeneous_law(O_hv, A_hv) - core.predict_base(np.hstack([O_hv, A_hv]))
        X_ht, E_ht = np.hstack([O_ht, A_ht]), env.step_heterogeneous_law(O_ht, A_ht) - core.predict_base(np.hstack([O_ht, A_ht]))

        # Train 3 genuinely heterogeneous cell families (Linear, Bilinear, Gated) on the same observable residual
        c1_c, c2_c, c3_c = c_list[0], c_list[1], c_list[2]
        def _fit_family(feat_fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
            Fc = feat_fn(X_hc)
            W = linalg.solve(Fc.T @ Fc + 0.1 * np.eye(Fc.shape[1]), Fc.T @ E_hc, assume_a="pos")
            return lambda Xq: feat_fn(Xq) @ W

        fn_lin = _fit_family(lambda Xq: np.column_stack([core.library.eval_concept_scalar(c1_c, Xq), np.ones(len(Xq))]))
        fn_bilin = _fit_family(
            lambda Xq: np.column_stack([
                core.library.eval_concept_scalar(c1_c, Xq) * core.library.eval_concept_scalar(c2_c, Xq),
                np.ones(len(Xq)),
            ])
        )
        fn_gated = _fit_family(
            lambda Xq: np.column_stack([
                np.tanh(core.library.eval_concept_scalar(c2_c, Xq)) * core.library.eval_concept_scalar(c3_c, Xq),
                np.ones(len(Xq)),
            ])
        )
        fn_poison = lambda Xq: -3.5 * fn_bilin(Xq) + 2.0

        clean_preds = [("linear_cell", fn_lin), ("bilinear_cell", fn_bilin), ("gated_cell", fn_gated)]
        poison_preds = clean_preds + [("poisoned_cell", fn_poison)]

        ffl = HeterogeneousFFL(temp=2.0, quarantine_ratio=2.2)
        w_clean, _ = ffl.calibrate_and_quarantine(clean_preds, X_hv, E_hv)
        w_pois, q_pois = ffl.calibrate_and_quarantine(poison_preds, X_hv, E_hv)

        m_ffl_clean = _mse(E_ht, ffl.predict(clean_preds, w_clean, X_ht))
        m_ffl_pois = _mse(E_ht, ffl.predict(poison_preds, w_pois, X_ht))
        m_best_homog = min(_mse(E_ht, fn_lin(X_ht)), _mse(E_ht, fn_bilin(X_ht)), _mse(E_ht, fn_gated(X_ht)))

        rel_ffl_vs_best_homog.append(_rel_diff(m_ffl_clean, m_best_homog))
        ffl_poison_mse_ratios.append(m_ffl_pois / max(m_ffl_clean, 1e-12))
        if "poisoned_cell" in q_pois:
            ffl_poison_caught += 1

    ci_act_pas = bootstrap_ci(rel_active_vs_passive)
    ci_act_stat = bootstrap_ci(rel_active_vs_static)
    ci_ffl_homog = bootstrap_ci(rel_ffl_vs_best_homog)
    ci_ffl_ratio = bootstrap_ci(ffl_poison_mse_ratios)

    act_q_rate = act_quarantine_hit / n_worlds
    act_p_rate = act_preserve_hit / n_worlds
    pas_q_rate = pas_quarantine_hit / n_worlds
    pas_p_rate = pas_preserve_hit / n_worlds
    act_both = min(act_q_rate, act_p_rate)
    pas_both = min(pas_q_rate, pas_p_rate)

    h10_pass = (ci_act_pas["ci_hi"] < -0.05) and (ci_act_stat["ci_hi"] < -0.15)
    h11_pass = (act_q_rate >= 0.90) and (act_p_rate >= 0.90) and (act_both > pas_both)
    h12_pass = (ci_ffl_homog["ci_hi"] < -0.05) and (ci_ffl_ratio["max"] <= 1.05)

    return {
        "seeds": seeds,
        "u2_h10_active_vs_passive_rel_mse": ci_act_pas,
        "u2_h10_active_vs_static_rel_mse": ci_act_stat,
        "u2_h11_active_quarantine_rate": act_q_rate,
        "u2_h11_active_preserve_rate": act_p_rate,
        "u2_h11_passive_quarantine_rate": pas_q_rate,
        "u2_h11_passive_preserve_rate": pas_p_rate,
        "u2_h12_ffl_vs_best_homogeneous_rel_mse": ci_ffl_homog,
        "u2_h12_poison_mse_ratio": ci_ffl_ratio,
        "u2_h12_poison_quarantine_rate": ffl_poison_caught / n_worlds,
        "verdicts": {
            "U2-H10_active_inquiry_accelerates_learner_discovery": "SUPPORTED" if h10_pass else "NOT_SUPPORTED",
            "U2-H11_dag_causal_attribution_under_correlated_poison": "SUPPORTED" if h11_pass else "NOT_SUPPORTED",
            "U2-H12_heterogeneous_ffl_cooperation_preserves_stability": "SUPPORTED" if h12_pass else "NOT_SUPPORTED",
        },
    }


def main() -> None:
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    s1 = run_study_u2_1(24)
    s2 = run_study_u2_2(24)
    s3 = run_study_u2_3(24)
    s4 = run_study_u2_4(24)
    s5 = run_study_u2_5(24)

    wall_sec = time.perf_counter() - t_wall0
    cpu_sec = time.process_time() - t_cpu0

    all_verdicts: Dict[str, str] = {}
    for st in (s1, s2, s3, s4, s5):
        all_verdicts.update(st["verdicts"])

    supported = sum(1 for v in all_verdicts.values() if v == "SUPPORTED")
    total = len(all_verdicts)

    report = {
        "study": "NOUS-JEPA-MIXDOG-UNIFIED-002",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "executed_gradient_steps": 0,
        "timing": {
            "wall_sec": round(wall_sec, 4),
            "cpu_sec": round(cpu_sec, 4),
            "cpu_hours": round(cpu_sec / 3600.0, 6),
        },
        "summary": {
            "supported_count": supported,
            "total_hypotheses": total,
            "verdicts": all_verdicts,
        },
        "study_u2_1_spectral_transport": s1,
        "study_u2_2_deficit_discrimination": s2,
        "study_u2_3_autonomous_synthesis": s3,
        "study_u2_4_multiera_diversity": s4,
        "study_u2_5_closed_loop_dag_inquiry": s5,
    }

    out_path = Path(__file__).resolve().parents[1] / "records" / "UFR002_NONGRAD_RESULTS.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"UFR-002 Non-Gradient Suite Complete (0 gradient steps, wall={wall_sec:.2f}s, cpu={cpu_sec:.2f}s)")
    print(f"Supported: {supported}/{total}")
    for k, v in all_verdicts.items():
        print(f"  {k}: {v}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
