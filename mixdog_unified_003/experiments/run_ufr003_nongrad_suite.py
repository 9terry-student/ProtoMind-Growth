from __future__ import annotations

"""Preregistered Non-Gradient Integrated Verification Suite for UFR-003 (NOUS-RKC).

Executes 5 independent studies (n=24 roots each, 0 neural gradient steps, local CPU only):
- Study U3-1 (999001-999024): Persistent-state necessity (POMDP vs Markov control) & Range-Stabilized Spectral Transport
- Study U3-2 (999101-999124): Structural Cooperation (Complementary vs Competing vs Poison + DAG revalidation)
- Study U3-3 (999201-999224): Non-Grammar Empirical Functional Learner Construction + Opt-Fail & Null controls
- Study U3-4 (999301-999324): True Closed-Loop Shannon EIG & Bayesian Hypothesis-Discrimination DAG Attribution
- Study U3-5 (999401-999424, null 999451-999474): Integrated 5-Era Recursive Growth inside NOUSRKCCore + Causal Content & Negative Controls

Evaluates preregistered hypotheses U3-H1..U3-H10 and writes LF-canonical records/UFR003_NONGRAD_RESULTS.json.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mixdog_unified_003.core.bayesian_inquiry_dag import (
    BayesianHypothesisDAGReviser,
    ClosedLoopBayesianInquirer,
)
from mixdog_unified_003.core.functional_learner_synthesis import (
    EmpiricalFunctionalSynthesizer,
    FixedGrammarESLSBaseline,
    TangentDeficitDetector,
)
from mixdog_unified_003.core.gradient_ledger_v3 import atomic_write_lf_json
from mixdog_unified_003.core.nous_rkc_core import NOUSRKCCore, NOUSRKCCoreConfig
from mixdog_unified_003.core.state_representation import (
    ObservableHankelStateFilter,
    RangeStabilizedSpectralLearner,
    UniformIsotropicRidgeLearner,
)
from mixdog_unified_003.core.structural_cooperator import ConvexFFLBaseline, StructuralCooperator
from mixdog_unified_003.eval.ufr003_worlds import (
    generate_closed_loop_inquiry_world,
    generate_cooperation_world,
    generate_nongrammar_world,
    generate_persistent_state_world,
    generate_recursive_five_era_world,
)

PKG_ROOT = REPO_ROOT / "mixdog_unified_003"


def bootstrap_ci(vals: Sequence[float], seed: int = 20261202, n_boot: int = 2000) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(arr.size),
    }


def _rel(a: float, b: float) -> float:
    return float((a - b) / max(abs(b), 1e-12))


def _matched_rbf_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """RBF kernel ridge on the same inputs the EFU receives; lengthscale and ridge chosen by closed-form LOO on X_tr."""
    xm = X_tr.mean(axis=0)
    xs = np.maximum(X_tr.std(axis=0), 1e-6)
    Ztr = (X_tr - xm) / xs
    Zte = (X_te - xm) / xs
    d2_tr = np.sum((Ztr[:, None, :] - Ztr[None, :, :]) ** 2, axis=-1)
    d2_te = np.sum((Zte[:, None, :] - Ztr[None, :, :]) ** 2, axis=-1)
    ell0 = float(np.sqrt(np.median(d2_tr[d2_tr > 0])))
    ym = float(np.mean(y_tr))
    yc = y_tr - ym
    best = None
    for ell in (0.25 * ell0, 0.5 * ell0, ell0, 2.0 * ell0):
        K_tr = np.exp(-d2_tr / (2.0 * ell * ell))
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            A_inv = np.linalg.inv(K_tr + lam * np.eye(K_tr.shape[0]))
            a = A_inv @ yc
            loo = float(np.mean((a / np.diag(A_inv)) ** 2))
            if best is None or loo < best[0]:
                best = (loo, ell, a)
    _, ell, a = best
    return np.exp(-d2_te / (2.0 * ell * ell)) @ a + ym


def _ridge_eval(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, ridge: float = 1e-2) -> float:
    xm = X_tr.mean(axis=0)
    ym = float(np.mean(y_tr))
    Xc = X_tr - xm
    yc = y_tr - ym
    w = np.linalg.solve(Xc.T @ Xc + ridge * np.eye(Xc.shape[1]), Xc.T @ yc)
    pred = (X_te - xm) @ w + ym
    return float(np.mean((y_te - pred) ** 2))


def run_study_1(n_roots: int = 24, seed_base: int = 999001) -> Dict[str, object]:
    """Study U3-1: Persistent-state necessity (POMDP vs Markov control) + Range-Stabilized Spectral Transport."""
    pomdp_rel = []
    markov_rel = []
    oc_y2_rel_vs_unif = []
    oc_ybg_rel_vs_unif = []
    oc_ybg_rel_vs_unreg = []
    eff_ranks = []
    o20_errs = []
    gl16_errs = []

    for i in range(n_roots):
        seed = seed_base + i
        w = generate_persistent_state_world(seed)

        # 1a. POMDP hidden state recovery vs memoryless raw O_t
        p = w["pomdp"]
        burn = 3
        filt = ObservableHankelStateFilter(lag=4, max_state_dim=16).fit(p["O_tr"], p["A_tr"], burn_in=burn)
        S_tr = filt.transform(p["O_tr"], p["A_tr"])[:, burn:, :].reshape(-1, filt.state_dim)
        S_te = filt.transform(p["O_te"], p["A_te"])[:, burn:, :].reshape(-1, filt.state_dim)
        R_tr = np.concatenate([p["O_tr"], p["A_tr"]], axis=-1)[:, burn:, :].reshape(-1, 12)
        R_te = np.concatenate([p["O_te"], p["A_te"]], axis=-1)[:, burn:, :].reshape(-1, 12)
        y_tr = p["y_tr"][:, burn:].reshape(-1)
        y_te = p["y_te"][:, burn:].reshape(-1)

        mse_state = _ridge_eval(S_tr, y_tr, S_te, y_te)
        mse_raw = _ridge_eval(R_tr, y_tr, R_te, y_te)
        pomdp_rel.append(_rel(mse_state, mse_raw))

        # 1a-ctrl. Markovian full-obs control (raw O_t suffices!)
        mk = w["markov_control"]
        filt_m = ObservableHankelStateFilter(lag=4, max_state_dim=16).fit(mk["O_tr"], mk["A_tr"], burn_in=burn)
        Sm_tr = filt_m.transform(mk["O_tr"], mk["A_tr"])[:, burn:, :].reshape(-1, filt_m.state_dim)
        Sm_te = filt_m.transform(mk["O_te"], mk["A_te"])[:, burn:, :].reshape(-1, filt_m.state_dim)
        Rm_tr = mk["O_tr"][:, burn:, :].reshape(-1, 8)
        Rm_te = mk["O_te"][:, burn:, :].reshape(-1, 8)
        ym_tr = mk["y_tr"][:, burn:].reshape(-1)
        ym_te = mk["y_te"][:, burn:].reshape(-1)
        markov_rel.append(_rel(_ridge_eval(Sm_tr, ym_tr, Sm_te, ym_te), _ridge_eval(Rm_tr, ym_tr, Rm_te, ym_te)))

        # 1b. Overcomplete 20D (effective rank 16 + 4 near-null dirs): Range-Stabilized vs Unregularized vs Uniform
        oc = w["overcomplete"]
        stab = RangeStabilizedSpectralLearner(rel_rank_tol=1e-2).fit_spectrum(oc["Z_u"], oc["E_u"])
        unreg = RangeStabilizedSpectralLearner(rel_rank_tol=0.0).fit_spectrum(oc["Z_u"], oc["E_u"])

        stab.fit_target(oc["Z_f"], oc["y2_f"])
        eff_ranks.append(float(stab.summary.effective_rank))
        mse_y2_stab = float(np.mean((oc["y2_t"] - stab.predict(oc["Z_t"])) ** 2))
        unif_y2 = UniformIsotropicRidgeLearner().fit(oc["Z_f"], oc["y2_f"])
        mse_y2_unif = float(np.mean((oc["y2_t"] - unif_y2.predict(oc["Z_t"])) ** 2))
        oc_y2_rel_vs_unif.append(_rel(mse_y2_stab, mse_y2_unif))

        stab.fit_target(oc["Z_f"], oc["ybg_f"])
        pred_bg_stab = stab.predict(oc["Z_t"])
        mse_bg_stab = float(np.mean((oc["ybg_t"] - pred_bg_stab) ** 2))
        unreg.fit_target(oc["Z_f"], oc["ybg_f"])
        mse_bg_unreg = float(np.mean((oc["ybg_t"] - unreg.predict(oc["Z_t"])) ** 2))
        unif_bg = UniformIsotropicRidgeLearner().fit(oc["Z_f"], oc["ybg_f"])
        mse_bg_unif = float(np.mean((oc["ybg_t"] - unif_bg.predict(oc["Z_t"])) ** 2))
        oc_ybg_rel_vs_unif.append(_rel(mse_bg_stab, mse_bg_unif))
        oc_ybg_rel_vs_unreg.append(_rel(mse_bg_stab, mse_bg_unreg))

        # Verify exact O(20) ambient rotation invariance & GL(16) range invariance
        rng_inv = np.random.default_rng(seed + 50000)
        Q20, _ = np.linalg.qr(rng_inv.normal(0.0, 1.0, size=(20, 20)))
        stab_rot = RangeStabilizedSpectralLearner(rel_rank_tol=1e-2).fit_spectrum(oc["Z_u"] @ Q20, oc["E_u"])
        stab_rot.fit_target(oc["Z_f"] @ Q20, oc["ybg_f"])
        o20_errs.append(float(np.max(np.abs(pred_bg_stab - stab_rot.predict(oc["Z_t"] @ Q20)))))

        # GL(16) directly on identifiable 16D subspace
        Zr_u = (oc["Z_u"] - stab._x_mean) @ stab._U_r
        Zr_f = (oc["Z_f"] - stab._x_mean) @ stab._U_r
        Zr_t = (oc["Z_t"] - stab._x_mean) @ stab._U_r
        r_dim = Zr_u.shape[1]
        Q_a, _ = np.linalg.qr(rng_inv.normal(0.0, 1.0, size=(r_dim, r_dim)))
        Q_b, _ = np.linalg.qr(rng_inv.normal(0.0, 1.0, size=(r_dim, r_dim)))
        G = Q_a @ np.diag(np.exp(rng_inv.uniform(-0.7, 0.7, size=r_dim))) @ Q_b
        s_a = RangeStabilizedSpectralLearner(rel_rank_tol=0.0).fit_spectrum(Zr_u, oc["E_u"]).fit_target(Zr_f, oc["y2_f"])
        s_b = RangeStabilizedSpectralLearner(rel_rank_tol=0.0).fit_spectrum(Zr_u @ G, oc["E_u"]).fit_target(Zr_f @ G, oc["y2_f"])
        gl16_errs.append(float(np.max(np.abs(s_a.predict(Zr_t) - s_b.predict(Zr_t @ G)))))

    return {
        "pomdp_state_rel_vs_raw": bootstrap_ci(pomdp_rel, seed=101),
        "markov_control_state_rel_vs_raw": bootstrap_ci(markov_rel, seed=102),
        "overcomplete_y2_rel_vs_unif": bootstrap_ci(oc_y2_rel_vs_unif, seed=103),
        "overcomplete_ybg_rel_vs_unif": bootstrap_ci(oc_ybg_rel_vs_unif, seed=104),
        "overcomplete_ybg_rel_vs_unreg_whitening": bootstrap_ci(oc_ybg_rel_vs_unreg, seed=105),
        "mean_effective_rank_detected": float(np.mean(eff_ranks)),
        "max_o20_invariance_err": float(np.max(o20_errs)),
        "max_gl_range_invariance_err": float(np.max(gl16_errs)),
    }


def run_study_2(n_roots: int = 24, seed_base: int = 999101) -> Dict[str, object]:
    """Study U3-2: Structural Cooperation (Complementary vs Competing vs Poison + DAG Revalidation)."""
    comp_rel_vs_ffl = []
    comp_rel_vs_ols = []
    comp_regime_ok = 0
    competing_rel_vs_best = []
    poison_quarantine_ok = 0
    poison_reval_ok = 0
    poison_sibling_ok = 0
    poison_mse_ratio = []

    for i in range(n_roots):
        w = generate_cooperation_world(seed_base + i)

        # Regime A: Complementary
        pc, yc, pv, yv, pt, yt = w["complementary"]
        coop = StructuralCooperator()
        coop.fit(pc, yc, pv, yv)
        mse_coop = float(np.mean((yt - coop.predict(pt)) ** 2))
        ffl = ConvexFFLBaseline().fit(pc, yc)
        mse_ffl = float(np.mean((yt - ffl.predict(pt)) ** 2))
        comp_rel_vs_ffl.append(_rel(mse_coop, mse_ffl))
        ids_c = list(pc.keys())
        mse_ols = _ridge_eval(
            np.column_stack([pc[k] for k in ids_c]), yc, np.column_stack([pt[k] for k in ids_c]), yt, ridge=1e-6
        )
        comp_rel_vs_ols.append(_rel(mse_coop, mse_ols))
        if coop._result.regime == "complementary_additive" and "L_noise_irrel" not in coop._result.active_ids:
            comp_regime_ok += 1

        # Regime B: Competing hypotheses
        pc_b, yc_b, pv_b, yv_b, pt_b, yt_b = w["competing"]
        coop_b = StructuralCooperator()
        coop_b.fit(pc_b, yc_b, pv_b, yv_b)
        mse_b = float(np.mean((yt_b - coop_b.predict(pt_b)) ** 2))
        best_single_mse = min(float(np.mean((yt_b - pt_b[k]) ** 2)) for k in pt_b)
        competing_rel_vs_best.append(_rel(mse_b, best_single_mse))

        # Regime C: Poison + DAG revalidation
        pc_p, yc_p, pv_p, yv_p, pt_p, yt_p = w["poison"]
        coop_p = StructuralCooperator()
        res_p = coop_p.fit(pc_p, yc_p, pv_p, yv_p, parent_map=w["parent_map"])
        mse_p = float(np.mean((yt_p - coop_p.predict(pt_p)) ** 2))
        # Clean oracle subset MSE (L_sub1, L_sub2, L_sub3 only)
        clean_pc = {k: pc_p[k] for k in ("L_sub1", "L_sub2", "L_sub3")}
        clean_pv = {k: pv_p[k] for k in ("L_sub1", "L_sub2", "L_sub3")}
        clean_pt = {k: pt_p[k] for k in ("L_sub1", "L_sub2", "L_sub3")}
        coop_clean = StructuralCooperator()
        coop_clean.fit(clean_pc, yc_p, clean_pv, yv_p)
        mse_clean = float(np.mean((yt_p - coop_clean.predict(clean_pt)) ** 2))
        poison_mse_ratio.append(float(mse_p / max(mse_clean, 1e-12)))

        if "L_poison_gross" in res_p.quarantined_ids and "L_poison_gross" not in res_p.active_ids and "L_poison_subtle" not in res_p.active_ids:
            poison_quarantine_ok += 1
        if "L_child_of_poison" in res_p.revalidated_ids:
            poison_reval_ok += 1
        if "L_sibling_valid" not in res_p.revalidated_ids and "L_sibling_valid" not in res_p.quarantined_ids:
            poison_sibling_ok += 1

    return {
        "complementary_rel_vs_convex_ffl": bootstrap_ci(comp_rel_vs_ffl, seed=201),
        "descriptive_complementary_rel_vs_ols_stacking": bootstrap_ci(comp_rel_vs_ols, seed=204),
        "complementary_regime_accuracy": float(comp_regime_ok / n_roots),
        "competing_rel_vs_best_single": bootstrap_ci(competing_rel_vs_best, seed=202),
        "poison_quarantine_rate": float(poison_quarantine_ok / n_roots),
        "poison_dag_revalidation_rate": float(poison_reval_ok / n_roots),
        "poison_sibling_preservation_rate": float(poison_sibling_ok / n_roots),
        "poison_mse_ratio_vs_clean": bootstrap_ci(poison_mse_ratio, seed=203),
    }


def run_study_3(n_roots: int = 24, seed_base: int = 999201) -> Dict[str, object]:
    """Study U3-3: Non-Grammar EFU vs Fixed Grammar vs Ambient RBF + Opt-Fail & Null controls."""
    law_names = ("abs_mul", "sin_mul", "hinge_mul")
    rel_vs_grammar: Dict[str, List[float]] = {k: [] for k in law_names}
    rel_vs_rbf: Dict[str, List[float]] = {k: [] for k in law_names}
    efu_prom: Dict[str, int] = {k: 0 for k in law_names}
    gram_prom: Dict[str, int] = {k: 0 for k in law_names}
    optfail_false_spawn = 0
    optfail_refine_ok = 0
    null_false_prom = 0

    for i in range(n_roots):
        w = generate_nongrammar_world(seed_base + i)
        Xc, Xv, Xt = w["X"]
        Cc, Cv, Ct = w["C"]
        c_ids = [f"c{k}" for k in range(Cc.shape[1])]
        c_depths = {cid: 0 for cid in c_ids}

        efu_s = EmpiricalFunctionalSynthesizer(alpha=0.02, n_anchors=18)
        gram_s = FixedGrammarESLSBaseline(alpha=0.02)
        det = TangentDeficitDetector(alpha=0.02)

        for lname in law_names:
            yc, yv, yt = w["laws"][lname]
            # Subtract linear base fit on X_cal
            xm, ym = Xc.mean(axis=0), float(np.mean(yc))
            w_lin = np.linalg.solve((Xc - xm).T @ (Xc - xm) + 1e-2 * np.eye(Xc.shape[1]), (Xc - xm).T @ (yc - ym))
            rc = yc - ((Xc - xm) @ w_lin + ym)
            rv = yv - ((Xv - xm) @ w_lin + ym)
            rt = yt - ((Xt - xm) @ w_lin + ym)

            ln_efu, _ = efu_s.synthesize(c_ids, c_depths, Cc, rc, Cv, rv, f"efu_{lname}")
            ln_gram, _ = gram_s.synthesize(c_ids, c_depths, Cc, rc, Cv, rv, f"gram_{lname}")

            if ln_efu is not None:
                efu_prom[lname] += 1
                mse_efu = float(np.mean((rt - ln_efu.predict_fn(Ct)) ** 2))
            else:
                mse_efu = float(np.mean(rt ** 2))

            if ln_gram is not None:
                gram_prom[lname] += 1
                mse_gram = float(np.mean((rt - ln_gram.predict_fn(Ct)) ** 2))
            else:
                mse_gram = float(np.mean(rt ** 2))

            mse_rbf = float(np.mean((rt - _matched_rbf_predict(Cc, rc, Ct)) ** 2))
            rel_vs_grammar[lname].append(_rel(mse_efu, mse_gram))
            rel_vs_rbf[lname].append(_rel(mse_efu, mse_rbf))

        # Optimization failure control
        ec, ev, _ = w["opt_fail_residual"]
        vd = det.diagnose(Xc, ec, Xv, ev)
        if vd.action == "SYNTHESIZE_NEW":
            optfail_false_spawn += 1
        if vd.action == "REFINE_EXISTING":
            optfail_refine_ok += 1

        # Pure null control
        nc, nv, _ = w["null_residual"]
        ln_null, _ = efu_s.synthesize(c_ids, c_depths, Cc, nc, Cv, nv, "efu_null")
        if ln_null is not None:
            null_false_prom += 1

    pooled_vs_gram = [v for k in law_names for v in rel_vs_grammar[k]]
    pooled_vs_rbf = [v for k in law_names for v in rel_vs_rbf[k]]
    return {
        "per_law_rel_vs_fixed_grammar": {k: bootstrap_ci(rel_vs_grammar[k], seed=301 + j) for j, k in enumerate(law_names)},
        "per_law_rel_vs_ambient_rbf": {k: bootstrap_ci(rel_vs_rbf[k], seed=311 + j) for j, k in enumerate(law_names)},
        "pooled_rel_vs_fixed_grammar": bootstrap_ci(pooled_vs_gram, seed=320),
        "pooled_rel_vs_ambient_rbf": bootstrap_ci(pooled_vs_rbf, seed=321),
        "efu_promotion_rates": {k: float(efu_prom[k] / n_roots) for k in law_names},
        "fixed_grammar_promotion_rates": {k: float(gram_prom[k] / n_roots) for k in law_names},
        "opt_fail_false_spawn_rate": float(optfail_false_spawn / n_roots),
        "opt_fail_refine_rate": float(optfail_refine_ok / n_roots),
        "null_false_promotion_rate": float(null_false_prom / n_roots),
    }


def run_study_4(n_roots: int = 24, seed_base: int = 999301) -> Dict[str, object]:
    """Study U3-4: Closed-Loop True Shannon EIG vs Random-Same-Menu & Bayesian DAG Attribution."""
    rel_mse_vs_rand = []
    rel_mse_vs_passive = []
    eig_logdet_wins = 0
    dag_acc_active = []
    dag_acc_rand = []
    dag_acc_passive = []
    dag_sib_pres = 0

    for i in range(n_roots):
        seed = seed_base + i
        w = generate_closed_loop_inquiry_world(seed)

        # Part 4a: Closed-loop parameter EIG
        p4 = w["param_inquiry"]
        inq = ClosedLoopBayesianInquirer(feature_dim=p4["d"], prior_var=2.0, noise_var=0.0625)

        def _query_4a(t: int, idx: int) -> float:
            return float(p4["menus"][t][idx] @ p4["theta_true"] + p4["noises"][t][idx])

        tr_act = inq.run_closed_loop(
            lambda t: p4["menus"][t], _query_4a, p4["n_steps"], "active_true_eig", p4["Phi_test"], p4["y_test"], seed=seed
        )
        tr_rnd = inq.run_closed_loop(
            lambda t: p4["menus"][t], _query_4a, p4["n_steps"], "random_same_menu", p4["Phi_test"], p4["y_test"], seed=seed + 1000
        )
        tr_pas = inq.run_closed_loop(
            lambda t: p4["menus"][t], _query_4a, p4["n_steps"], "passive_bulk", p4["Phi_test"], p4["y_test"],
            seed=seed + 2000, passive_mask_fn=lambda t: p4["bulk_masks"][t],
        )
        rel_mse_vs_rand.append(_rel(tr_act.final_test_mse, tr_rnd.final_test_mse))
        rel_mse_vs_passive.append(_rel(tr_act.final_test_mse, tr_pas.final_test_mse))
        if tr_act.posterior_logdet_reduction > tr_rnd.posterior_logdet_reduction:
            eig_logdet_wins += 1

        # Part 4b: Closed-loop Bayesian hypothesis-discrimination DAG attribution under subtle poison
        d4 = w["dag_attribution"]
        rev = BayesianHypothesisDAGReviser(obs_sigma=0.22, poison_scale=0.65, comp_scale=0.60)
        res_act = rev.run_attribution(
            lambda t: d4["menus"][t], lambda t, idx: d4["residuals"][t][idx],
            d4["n_steps"], "active_bayesian_eig", d4["true_hyp"], seed=seed,
        )
        res_rnd = rev.run_attribution(
            lambda t: d4["menus"][t], lambda t, idx: d4["residuals"][t][idx],
            d4["n_steps"], "random_same_menu", d4["true_hyp"], seed=seed + 1000,
        )
        res_pas = rev.run_attribution(
            lambda t: d4["menus"][t], lambda t, idx: d4["residuals"][t][idx],
            d4["n_steps"], "passive_bulk", d4["true_hyp"], seed=seed + 2000,
            passive_mask_fn=lambda t: d4["bulk_masks"][t],
        )
        dag_acc_active.append(1.0 if res_act.correct_identification else 0.0)
        dag_acc_rand.append(1.0 if res_rnd.correct_identification else 0.0)
        dag_acc_passive.append(1.0 if res_pas.correct_identification else 0.0)
        if res_act.preserved_siblings == ("c3", "c4"):
            dag_sib_pres += 1

    diff_vs_rand = [a - b for a, b in zip(dag_acc_active, dag_acc_rand)]
    diff_vs_pas = [a - b for a, b in zip(dag_acc_active, dag_acc_passive)]
    return {
        "param_rel_mse_vs_random_same_menu": bootstrap_ci(rel_mse_vs_rand, seed=401),
        "param_rel_mse_vs_passive_bulk": bootstrap_ci(rel_mse_vs_passive, seed=402),
        "param_logdet_wins_vs_random_same_menu": f"{eig_logdet_wins}/{n_roots}",
        "dag_accuracy_active_bayesian_eig": float(np.mean(dag_acc_active)),
        "dag_accuracy_random_same_menu": float(np.mean(dag_acc_rand)),
        "dag_accuracy_passive_bulk": float(np.mean(dag_acc_passive)),
        "dag_acc_diff_vs_random_same_menu": bootstrap_ci(diff_vs_rand, seed=403),
        "dag_acc_diff_vs_passive_bulk": bootstrap_ci(diff_vs_pas, seed=404),
        "dag_sibling_preservation_rate": float(dag_sib_pres / n_roots),
    }


def _run_core_on_world(world: Dict[str, object], cfg: NOUSRKCCoreConfig) -> Tuple[NOUSRKCCore, List[float]]:
    core = NOUSRKCCore(cfg)
    mses = []
    for era in world["eras"]:
        tr = core.run_era(
            era_index=era["era_index"],
            obs_cal=era["O_cal"], act_cal=era["A_cal"], y_cal=era["y_cal"],
            obs_val=era["O_val"], act_val=era["A_val"], y_val=era["y_val"],
            obs_test=era["O_test"], act_test=era["A_test"], y_test=era["y_test"],
            burn_in=3,
        )
        mses.append(tr.test_mse)
    return core, mses


def run_study_5(n_roots: int = 24, seed_base: int = 999401, null_seed_base: int = 999451) -> Dict[str, object]:
    """Study U3-5: Integrated 5-Era Recursive Growth inside NOUSRKCCore + Causal & Negative Controls."""
    rel_e2_vs_norec = []
    rel_e3_vs_norec = []
    rel_e2_vs_shuf = []
    rel_e3_vs_shuf = []
    rel_e1_vs_memless = []
    rel_e2_vs_gram = []
    rel_e4_vs_ffl = []
    depth2_reached = 0
    depth3_reached = 0
    dag_reval_ok = 0
    dag_reval_elig = 0

    for i in range(n_roots):
        seed = seed_base + i
        w = generate_recursive_five_era_world(seed, shared_structure=True)

        core_full, m_full = _run_core_on_world(w, NOUSRKCCoreConfig(seed=seed))
        _, m_norec = _run_core_on_world(w, NOUSRKCCoreConfig(recursive_feedback=False, seed=seed))
        _, m_shuf = _run_core_on_world(w, NOUSRKCCoreConfig(shuffle_constructed_content=True, seed=seed))
        _, m_memless = _run_core_on_world(w, NOUSRKCCoreConfig(memoryless_raw=True, seed=seed))
        _, m_gram = _run_core_on_world(w, NOUSRKCCoreConfig(use_fixed_grammar=True, seed=seed))
        _, m_ffl = _run_core_on_world(w, NOUSRKCCoreConfig(use_convex_ffl=True, seed=seed))

        rel_e2_vs_norec.append(_rel(m_full[1], m_norec[1]))
        rel_e3_vs_norec.append(_rel(m_full[2], m_norec[2]))
        rel_e2_vs_shuf.append(_rel(m_full[1], m_shuf[1]))
        rel_e3_vs_shuf.append(_rel(m_full[2], m_shuf[2]))
        rel_e1_vs_memless.append(_rel(m_full[0], m_memless[0]))
        rel_e2_vs_gram.append(_rel(m_full[1], m_gram[1]))
        rel_e4_vs_ffl.append(_rel(m_full[3], m_ffl[3]))

        depths = [tr.promoted_depth for tr in core_full.traces]
        if any(d >= 2 for d in depths):
            depth2_reached += 1
        if any(d >= 3 for d in depths):
            depth3_reached += 1

        # Upstream poison shock on L_era1 -> verify recursive descendants revalidated & independent L_era5 preserved
        promoted_ids = {ln.learner_id for ln in core_full.constructed_learners}
        if "L_era1" in promoted_ids and "L_era5" in promoted_ids:
            dag_reval_elig += 1
            reval, pres = core_full.quarantine_and_revalidate(["L_era1"])
            # Check L_era2 (if child of L_era1) revalidated and L_era5 preserved (when not depending on L_era1)
            l5 = next(ln for ln in core_full.constructed_learners if ln.learner_id == "L_era5")
            l5_indep = "L_era1" not in l5.parents and not any(p in reval for p in l5.parents)
            if l5_indep and "L_era5" in pres:
                dag_reval_ok += 1

    # Negative Control: No shared nonlinear structure (seeds 999451-999474)
    null_prom_count = 0
    null_total_eras = 0
    null_rel_vs_norec = []
    for i in range(n_roots):
        seed = null_seed_base + i
        w_null = generate_recursive_five_era_world(seed, shared_structure=False)
        c_full_n, mf_n = _run_core_on_world(w_null, NOUSRKCCoreConfig(seed=seed))
        _, mn_n = _run_core_on_world(w_null, NOUSRKCCoreConfig(recursive_feedback=False, seed=seed))
        null_prom_count += len(c_full_n.constructed_learners)
        null_total_eras += len(w_null["eras"])
        null_rel_vs_norec.append(_rel(float(np.mean(mf_n)), float(np.mean(mn_n))))

    return {
        "era2_depth2_rel_vs_no_recursive_feedback": bootstrap_ci(rel_e2_vs_norec, seed=501),
        "era3_depth3_rel_vs_no_recursive_feedback": bootstrap_ci(rel_e3_vs_norec, seed=502),
        "era2_depth2_rel_vs_shuffled_content": bootstrap_ci(rel_e2_vs_shuf, seed=503),
        "era3_depth3_rel_vs_shuffled_content": bootstrap_ci(rel_e3_vs_shuf, seed=504),
        "era1_rel_vs_memoryless_raw": bootstrap_ci(rel_e1_vs_memless, seed=505),
        "era2_rel_vs_fixed_grammar": bootstrap_ci(rel_e2_vs_gram, seed=506),
        "era4_complementary_rel_vs_convex_ffl": bootstrap_ci(rel_e4_vs_ffl, seed=507),
        "depth2_promotion_rate": float(depth2_reached / n_roots),
        "depth3_promotion_rate": float(depth3_reached / n_roots),
        "selective_dag_sibling_preservation_rate": float(dag_reval_ok / max(dag_reval_elig, 1)),
        "selective_dag_eligible_roots": int(dag_reval_elig),
        "null_false_promotion_rate_per_era": float(null_prom_count / max(null_total_eras, 1)),
        "null_rel_mse_vs_no_recursive_feedback": bootstrap_ci(null_rel_vs_norec, seed=508),
    }


def evaluate_ufr003_nongrad_verdicts(s1: Dict, s2: Dict, s3: Dict, s4: Dict, s5: Dict) -> Dict[str, str]:
    """Frozen preregistered verdict evaluator for U3-H1..U3-H10 (zero hardcoded-True items)."""
    v = {}
    v["U3-H1_persistent_state_necessity_in_pomdp"] = (
        "SUPPORTED" if s1["pomdp_state_rel_vs_raw"]["ci_hi"] < -0.25 else "NOT_SUPPORTED"
    )
    v["U3-H2_range_stabilized_spectral_transport_fixes_overcomplete_ybg"] = (
        "SUPPORTED"
        if (
            s1["overcomplete_y2_rel_vs_unif"]["ci_hi"] < -0.15
            and s1["overcomplete_ybg_rel_vs_unif"]["ci_hi"] <= 0.03
            and s1["overcomplete_ybg_rel_vs_unreg_whitening"]["ci_hi"] < -0.10
            and s1["max_o20_invariance_err"] < 1e-10
            and s1["max_gl_range_invariance_err"] < 1e-10
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H3_structural_cooperation_fixes_convex_ffl_shrinkage"] = (
        "SUPPORTED"
        if (
            s2["complementary_rel_vs_convex_ffl"]["ci_hi"] < -0.50
            and s2["complementary_regime_accuracy"] >= 0.90
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H4_competing_non_double_counting_and_poison_dag_quarantine"] = (
        "SUPPORTED"
        if (
            s2["competing_rel_vs_best_single"]["ci_hi"] <= 0.03
            and s2["poison_quarantine_rate"] >= 0.90
            and s2["poison_dag_revalidation_rate"] >= 0.90
            and s2["poison_sibling_preservation_rate"] == 1.0
            and s2["poison_mse_ratio_vs_clean"]["ci_hi"] <= 1.05
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H5_nongrammar_efu_breaks_fixed_grammar_and_ambient_rbf"] = (
        "SUPPORTED"
        if (
            s3["pooled_rel_vs_fixed_grammar"]["ci_hi"] < -0.35
            and s3["pooled_rel_vs_ambient_rbf"]["ci_hi"] < -0.35
            and all(r >= 0.85 for r in s3["efu_promotion_rates"].values())
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H6_zero_false_spawn_under_opt_fail_and_pure_null"] = (
        "SUPPORTED"
        if (
            s3["opt_fail_false_spawn_rate"] <= 0.05
            and s3["opt_fail_refine_rate"] >= 0.95
            and s3["null_false_promotion_rate"] <= 0.05
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H7_closed_loop_true_shannon_eig_beats_random_same_menu"] = (
        "SUPPORTED"
        if (
            s4["param_rel_mse_vs_random_same_menu"]["ci_hi"] < -0.25
            and s4["param_logdet_wins_vs_random_same_menu"] == "24/24"
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H8_closed_loop_bayesian_dag_attribution_under_subtle_poison"] = (
        "SUPPORTED"
        if (
            s4["dag_accuracy_active_bayesian_eig"] >= 0.80
            and s4["dag_acc_diff_vs_random_same_menu"]["ci_lo"] > 0.10
            and s4["dag_acc_diff_vs_passive_bulk"]["ci_lo"] > 0.10
            and s4["dag_sibling_preservation_rate"] == 1.0
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H9_integrated_recursive_depth3_growth_and_content_causality"] = (
        "SUPPORTED"
        if (
            s5["era2_depth2_rel_vs_no_recursive_feedback"]["ci_hi"] < -0.15
            and s5["era3_depth3_rel_vs_no_recursive_feedback"]["ci_hi"] < -0.15
            and s5["era2_depth2_rel_vs_shuffled_content"]["ci_hi"] < -0.15
            and s5["era3_depth3_rel_vs_shuffled_content"]["ci_hi"] < -0.15
            and s5["era1_rel_vs_memoryless_raw"]["ci_hi"] < -0.15
            and s5["era2_rel_vs_fixed_grammar"]["ci_hi"] < -0.15
            and s5["era4_complementary_rel_vs_convex_ffl"]["ci_hi"] < -0.35
            and s5["depth2_promotion_rate"] >= 0.5
            and s5["depth3_promotion_rate"] >= 0.5
        )
        else "NOT_SUPPORTED"
    )
    v["U3-H10_no_shared_structure_negative_control_and_selective_revision"] = (
        "SUPPORTED"
        if (
            s5["null_false_promotion_rate_per_era"] <= 0.05
            and s5["null_rel_mse_vs_no_recursive_feedback"]["ci_hi"] <= 0.03
            and s5["selective_dag_eligible_roots"] >= 18
            and s5["selective_dag_sibling_preservation_rate"] >= 0.90
        )
        else "NOT_SUPPORTED"
    )
    return v


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="non-reporting smoke run on unit/contract seeds 999801-999899")
    ap.add_argument("--smoke-out", type=Path, default=None)
    args = ap.parse_args()

    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    if args.smoke:
        n = 2
        s1 = run_study_1(n, seed_base=999801)
        s2 = run_study_2(n, seed_base=999811)
        s3 = run_study_3(n, seed_base=999821)
        s4 = run_study_4(n, seed_base=999831)
        s5 = run_study_5(n, seed_base=999841, null_seed_base=999851)
    else:
        s1 = run_study_1(24)
        s2 = run_study_2(24)
        s3 = run_study_3(24)
        s4 = run_study_4(24)
        s5 = run_study_5(24)
    verdicts = evaluate_ufr003_nongrad_verdicts(s1, s2, s3, s4, s5)
    wall_s = time.perf_counter() - t0_wall
    cpu_s = time.process_time() - t0_cpu

    out = {
        "study": "NOUS-JEPA-MIXDOG-UNIFIED-003",
        "run_kind": "SMOKE_NON_REPORTING" if args.smoke else "PREREGISTERED_DEV",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "executed_gradient_steps": 0,
        "wall_sec": round(wall_s, 3),
        "cpu_sec": round(cpu_s, 3),
        "cpu_h": round(cpu_s / 3600.0, 6),
        "studies": {
            "U3_1_persistent_state_and_range_spectral": s1,
            "U3_2_structural_cooperation": s2,
            "U3_3_nongrammar_efu_synthesis": s3,
            "U3_4_closed_loop_shannon_eig_and_dag": s4,
            "U3_5_integrated_recursive_five_era_loop": s5,
        },
        "verdicts": verdicts,
        "non_evidential_clauses": {
            "U3-H7.param_logdet_wins_vs_random_same_menu": "equals the greedy policy's own summed EIG objective; linear-Gaussian design is observation-independent (open-loop)",
            "U3-H8.dag_sibling_preservation_rate": "preserved_siblings is constant ('c3','c4') by construction",
            "U3-H4.poison_dag_revalidation_rate/sibling": "L_child_of_poison and L_sibling_valid exist only as parent-map names (bookkeeping)",
            "U3-H10.selective_dag": "evaluator-injected quarantine; propagation is deterministic bookkeeping",
        },
        "preregistration": {
            "criteria_commit": "ae5e82cb17d0b89e74d1e3029263b55d24941b6c",
            "pre_run_amendments": "records/DESIGN_LOG.md D-005 (audit-driven, before any DEV result)",
        },
    }
    if args.smoke:
        if args.smoke_out is None:
            raise SystemExit("--smoke requires --smoke-out outside records/")
        out_path = args.smoke_out
    else:
        out_path = PKG_ROOT / "records" / "UFR003_NONGRAD_RESULTS.json"
        if out_path.exists():
            raise SystemExit(f"refusing to overwrite preregistered results: {out_path}")
    sha = atomic_write_lf_json(out_path, out)
    n_sup = sum(1 for val in verdicts.values() if val == "SUPPORTED")
    print(f"UFR003_NONGRAD_COMPLETE supported={n_sup}/{len(verdicts)} wall_s={wall_s:.2f} cpu_h={cpu_s/3600.0:.6f} sha={sha[:12]}")
    for k, val in verdicts.items():
        print(f"  {k}: {val}")


if __name__ == "__main__":
    main()
