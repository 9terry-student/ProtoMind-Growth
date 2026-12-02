from __future__ import annotations

"""Preregistered Non-Gradient Verification Suite for UFR-003 Phase B (NOUS-RKC Phase B mechanisms).

RUN-A (U3-H1..H10, seeds 999001-999474) was executed at commit 1ece850 and is reproducible only from that
commit; its results are records/UFR003_NONGRAD_RESULTS.json. This suite evaluates U3B-H1..H13 on fresh seeds
(n=24 roots each, 0 neural gradient steps, local CPU only):
- U3B-1 (999601-999624): predictive-state necessity (POMDP) and non-inferiority when raw observation suffices
- U3B-2 (999631-999654): structural cooperation vs OLS stacking, competing, claim quarantine
- U3B-3 (999661-999684): EFU on rotated X vs oracle-concept grammar, matched RBF and full RFM kernel; gate controls
- U3B-4 (999691-999714): replication of the EIG design and Bayesian DAG attribution study (modules unchanged)
- U3B-5 (999721-999744, null 999751-999774): integrated 5-era loop, n=512 transitions per split

Writes LF-canonical records/UFR003_PHASE_B_RESULTS.json.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple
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
    _kernel_agop,
    _sqdist,
)
from mixdog_unified_003.core.gradient_ledger_v3 import atomic_write_lf_json
from mixdog_unified_003.core.nous_rkc_core import NOUSRKCCore, NOUSRKCCoreConfig
from mixdog_unified_003.core.state_representation import PredictiveStateFilter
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


def run_study_1(n_roots: int = 24, seed_base: int = 999601) -> Dict[str, object]:
    """U3B-1: predictive-state necessity in a POMDP and its cost when the raw observation already suffices."""
    pomdp_rel = []
    pomdp_lag_rel = []
    markov_rel = []
    markov_lag_rel = []
    state_dims = []
    burn = 3

    def _state_vs_raw_and_lag(d: Dict[str, np.ndarray], raw_cols: int) -> Tuple[float, float, int]:
        """State MSE relative to memoryless [O_t, A_t] and to the full lag window the state compresses."""
        filt = PredictiveStateFilter(lag=4).fit(d["O_tr"], d["A_tr"], burn_in=burn)
        S_tr = filt.transform(d["O_tr"], d["A_tr"])[:, burn:, :].reshape(-1, filt.state_dim)
        S_te = filt.transform(d["O_te"], d["A_te"])[:, burn:, :].reshape(-1, filt.state_dim)
        W_tr = filt.build_lag_matrix(d["O_tr"], d["A_tr"])[:, burn:, :]
        W_te = filt.build_lag_matrix(d["O_te"], d["A_te"])[:, burn:, :]
        W_tr, W_te = W_tr.reshape(-1, W_tr.shape[-1]), W_te.reshape(-1, W_te.shape[-1])
        R_tr = np.concatenate([d["O_tr"], d["A_tr"]], axis=-1)[:, burn:, :raw_cols].reshape(-1, raw_cols)
        R_te = np.concatenate([d["O_te"], d["A_te"]], axis=-1)[:, burn:, :raw_cols].reshape(-1, raw_cols)
        y_tr = d["y_tr"][:, burn:].reshape(-1)
        y_te = d["y_te"][:, burn:].reshape(-1)
        mse_s = _ridge_eval(S_tr, y_tr, S_te, y_te)
        return _rel(mse_s, _ridge_eval(R_tr, y_tr, R_te, y_te)), _rel(mse_s, _ridge_eval(W_tr, y_tr, W_te, y_te)), filt.state_dim

    for i in range(n_roots):
        w = generate_persistent_state_world(seed_base + i)
        rel_p, lag_p, dim_p = _state_vs_raw_and_lag(w["pomdp"], raw_cols=12)
        rel_m, lag_m, _ = _state_vs_raw_and_lag(w["markov_control"], raw_cols=8)
        pomdp_rel.append(rel_p)
        pomdp_lag_rel.append(lag_p)
        markov_rel.append(rel_m)
        markov_lag_rel.append(lag_m)
        state_dims.append(dim_p)

    return {
        "pomdp_state_rel_vs_raw": bootstrap_ci(pomdp_rel, seed=101),
        "pomdp_state_rel_vs_lag_window": bootstrap_ci(pomdp_lag_rel, seed=103),
        "markov_control_state_rel_vs_raw": bootstrap_ci(markov_rel, seed=102),
        "descriptive_markov_control_state_rel_vs_lag_window": bootstrap_ci(markov_lag_rel, seed=104),
        "descriptive_mean_cv_state_dim_pomdp": float(np.mean(state_dims)),
    }


def run_study_2(n_roots: int = 24, seed_base: int = 999631) -> Dict[str, object]:
    """U3B-2: cooperation vs OLS stacking, competing hypotheses, and claim quarantine without valid casualties."""
    comp_rel_vs_ffl = []
    comp_rel_vs_ols = []
    comp_regime_ok = 0
    competing_rel_vs_best = []
    poison_quarantine_ok = 0
    valid_false_q = 0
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
        if any(k in res_p.quarantined_ids for k in ("L_sub1", "L_sub2", "L_sub3")) or any(
            k in coop._result.quarantined_ids for k in ("L_sub1", "L_sub2", "L_sub3")
        ):
            valid_false_q += 1
        if "L_child_of_poison" in res_p.revalidated_ids:
            poison_reval_ok += 1
        if "L_sibling_valid" not in res_p.revalidated_ids and "L_sibling_valid" not in res_p.quarantined_ids:
            poison_sibling_ok += 1

    return {
        "complementary_rel_vs_ols_stacking": bootstrap_ci(comp_rel_vs_ols, seed=204),
        "descriptive_complementary_rel_vs_convex_ffl": bootstrap_ci(comp_rel_vs_ffl, seed=201),
        "complementary_regime_accuracy": float(comp_regime_ok / n_roots),
        "competing_rel_vs_best_single": bootstrap_ci(competing_rel_vs_best, seed=202),
        "poison_quarantine_rate": float(poison_quarantine_ok / n_roots),
        "valid_sublearner_false_quarantine_rate": float(valid_false_q / n_roots),
        "descriptive_bookkeeping_dag_revalidation_rate": float(poison_reval_ok / n_roots),
        "descriptive_bookkeeping_sibling_preservation_rate": float(poison_sibling_ok / n_roots),
        "poison_mse_ratio_vs_clean": bootstrap_ci(poison_mse_ratio, seed=203),
    }


def _rfm_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, iters: int = 3) -> np.ndarray:
    """Full RFM kernel machine: the EFU's AGOP metric (same iterations) used for kernel ridge on all inputs."""
    xm = X_tr.mean(axis=0)
    xs = np.maximum(X_tr.std(axis=0), 1e-6)
    Ztr, Zte = (X_tr - xm) / xs, (X_te - xm) / xs
    ridge_grid = (1e-3, 1e-2, 1e-1, 1.0)
    M = np.eye(Ztr.shape[1])
    for _ in range(iters + 1):
        M = _kernel_agop(Ztr, y_tr, M, ridge_grid)
    Lc = np.linalg.cholesky(M + 1e-9 * np.eye(M.shape[0]))
    Atr, Ate = Ztr @ Lc, Zte @ Lc
    D2 = _sqdist(Atr, Atr)
    ell2 = float(np.median(D2[D2 > 0]))
    K = np.exp(-D2 / (2.0 * ell2))
    ym = float(np.mean(y_tr))
    yc = y_tr - ym
    best = None
    for lam in ridge_grid:
        A_inv = np.linalg.inv(K + lam * np.eye(K.shape[0]))
        a = A_inv @ yc
        loo = float(np.mean((a / np.diag(A_inv)) ** 2))
        if best is None or loo < best[0]:
            best = (loo, a)
    return np.exp(-_sqdist(Ate, Atr) / (2.0 * ell2)) @ best[1] + ym


def run_study_3(n_roots: int = 24, seed_base: int = 999661) -> Dict[str, object]:
    """U3B-3: EFU on the rotated 16D input vs grammar on oracle concepts and kernels on the same input; gate controls.

    The EFU must find its directions in X (no oracle coordinates, no atoms). The grammar receives the oracle
    concept coordinates C (favourable to the grammar). Both kernel baselines are fitted on D_cal + D_val of X.
    Gate controls certify relative to the existing linear knowledge X (partially linear certification).
    """
    law_names = ("abs_mul", "sin_mul", "hinge_mul")
    rel_vs_grammar: Dict[str, List[float]] = {k: [] for k in law_names}
    rel_vs_rbf: Dict[str, List[float]] = {k: [] for k in law_names}
    rel_vs_rfm: Dict[str, List[float]] = {k: [] for k in law_names}
    efu_prom: Dict[str, int] = {k: 0 for k in law_names}
    gram_prom: Dict[str, int] = {k: 0 for k in law_names}
    optfail_false_spawn = 0
    optfail_refine_ok = 0
    null_false_prom = 0
    mixed_ok = 0

    def _apply(ln, C: np.ndarray, ids: List[str]) -> np.ndarray:
        return ln.predict_fn(C[:, [ids.index(i) for i in ln.input_ids]])

    for i in range(n_roots):
        w = generate_nongrammar_world(seed_base + i)
        Xc, Xv, Xt = w["X"]
        Cc, Cv, Ct = w["C"]
        c_ids = [f"c{k}" for k in range(Cc.shape[1])]
        c_depths = {cid: 0 for cid in c_ids}
        x_ids = [f"x{k}" for k in range(Xc.shape[1])]
        X_cv = np.vstack([Xc, Xv])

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

            ln_efu, _ = efu_s.synthesize(x_ids, {}, Xc, rc, Xv, rv, f"efu_{lname}", atom_ids=[])
            ln_gram, _ = gram_s.synthesize(c_ids, c_depths, Cc, rc, Cv, rv, f"gram_{lname}")

            if ln_efu is not None:
                efu_prom[lname] += 1
                mse_efu = float(np.mean((rt - _apply(ln_efu, Xt, x_ids)) ** 2))
            else:
                mse_efu = float(np.mean(rt ** 2))

            if ln_gram is not None:
                gram_prom[lname] += 1
                mse_gram = float(np.mean((rt - _apply(ln_gram, Ct, c_ids)) ** 2))
            else:
                mse_gram = float(np.mean(rt ** 2))

            r_cv = np.concatenate([rc, rv])
            mse_rbf = float(np.mean((rt - _matched_rbf_predict(X_cv, r_cv, Xt)) ** 2))
            mse_rfm = float(np.mean((rt - _rfm_predict(X_cv, r_cv, Xt)) ** 2))
            rel_vs_grammar[lname].append(_rel(mse_efu, mse_gram))
            rel_vs_rbf[lname].append(_rel(mse_efu, mse_rbf))
            rel_vs_rfm[lname].append(_rel(mse_efu, mse_rfm))

        def _gate(e_cal: np.ndarray, e_val: np.ndarray, tag: str) -> Tuple[str, bool]:
            vd = det.diagnose(Xc, e_cal, Xv, e_val)
            ln, _ = efu_s.synthesize(
                x_ids, {}, Xc, e_cal, Xv, e_val, tag, atom_ids=[], nuisance_cal=Xc, nuisance_val=Xv
            )
            return vd.action, ln is not None

        ec, ev, _ = w["opt_fail_residual"]
        action, spawned = _gate(ec, ev, "efu_optfail")
        optfail_refine_ok += int(action == "REFINE_EXISTING")
        optfail_false_spawn += int(spawned)

        nc, nv, _ = w["null_residual"]
        _, spawned = _gate(nc, nv, "efu_null")
        null_false_prom += int(spawned)

        mc = ec + 1.3 * np.abs(Cc[:, 0]) * Cc[:, 1]
        mv = ev + 1.3 * np.abs(Cv[:, 0]) * Cv[:, 1]
        action, spawned = _gate(mc, mv, "efu_mixed")
        mixed_ok += int(action == "REFINE_EXISTING" and spawned)

    pooled_vs_gram = [v for k in law_names for v in rel_vs_grammar[k]]
    pooled_vs_rbf = [v for k in law_names for v in rel_vs_rbf[k]]
    pooled_vs_rfm = [v for k in law_names for v in rel_vs_rfm[k]]
    return {
        "per_law_rel_vs_oracle_grammar": {k: bootstrap_ci(rel_vs_grammar[k], seed=301 + j) for j, k in enumerate(law_names)},
        "per_law_rel_vs_matched_rbf": {k: bootstrap_ci(rel_vs_rbf[k], seed=311 + j) for j, k in enumerate(law_names)},
        "per_law_rel_vs_rfm_kernel": {k: bootstrap_ci(rel_vs_rfm[k], seed=331 + j) for j, k in enumerate(law_names)},
        "pooled_rel_vs_oracle_grammar": bootstrap_ci(pooled_vs_gram, seed=320),
        "pooled_rel_vs_matched_rbf": bootstrap_ci(pooled_vs_rbf, seed=321),
        "pooled_rel_vs_rfm_kernel": bootstrap_ci(pooled_vs_rfm, seed=322),
        "efu_promotion_rates": {k: float(efu_prom[k] / n_roots) for k in law_names},
        "fixed_grammar_promotion_rates": {k: float(gram_prom[k] / n_roots) for k in law_names},
        "opt_fail_false_spawn_rate": float(optfail_false_spawn / n_roots),
        "opt_fail_refine_rate": float(optfail_refine_ok / n_roots),
        "null_false_promotion_rate": float(null_false_prom / n_roots),
        "mixed_refine_and_construct_rate": float(mixed_ok / n_roots),
    }


def run_study_4(n_roots: int = 24, seed_base: int = 999691) -> Dict[str, object]:
    """U3B-4: replication of EIG-greedy design (open-loop-equivalent in this linear-Gaussian model) and DAG attribution."""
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


PHASE_B_N_EPS = (64, 64, 64)
PHASE_B_ARMS = {
    "full": {},
    "norec": {"recursive_feedback": False},
    "shuf": {"shuffle_constructed_content": True},
    "memless": {"memoryless_raw": True},
    "grammar": {"use_fixed_grammar": True},
    "ffl": {"use_convex_ffl": True},
}


def _descendants(learners: Sequence, root: str) -> set:
    desc: set = set()
    changed = True
    while changed:
        changed = False
        for ln in learners:
            if ln.learner_id not in desc and any(p == root or p in desc for p in ln.parents):
                desc.add(ln.learner_id)
                changed = True
    return desc


def run_study_5(n_roots: int = 24, seed_base: int = 999721, null_seed_base: int = 999751) -> Dict[str, object]:
    """U3B-5: integrated 5-era loop (512 transitions per split) with same-path causal ablations and a null world."""
    keys = (
        "e1_memless", "e1_base", "e2_norec", "e3_norec", "e2_shuf", "e3_shuf", "e4_norec", "e5_norec", "all_norec",
        "e2_grammar", "e4_ffl",
    )
    rel: Dict[str, List[float]] = {k: [] for k in keys}
    era1_prom = 0
    any_parent = 0
    chain2 = 0
    chain3 = 0
    depth3 = 0
    per_era_prom = np.zeros(5)
    state_dims = []
    dag_elig = 0
    dag_ok = 0

    for i in range(n_roots):
        seed = seed_base + i
        w = generate_recursive_five_era_world(seed, shared_structure=True, n_eps=PHASE_B_N_EPS)
        runs = {a: _run_core_on_world(w, NOUSRKCCoreConfig(seed=seed, **kw)) for a, kw in PHASE_B_ARMS.items()}
        m = {a: r[1] for a, r in runs.items()}
        rel["e1_memless"].append(_rel(m["full"][0], m["memless"][0]))
        rel["e2_norec"].append(_rel(m["full"][1], m["norec"][1]))
        rel["e3_norec"].append(_rel(m["full"][2], m["norec"][2]))
        rel["e2_shuf"].append(_rel(m["full"][1], m["shuf"][1]))
        rel["e3_shuf"].append(_rel(m["full"][2], m["shuf"][2]))
        rel["e4_norec"].append(_rel(m["full"][3], m["norec"][3]))
        rel["e5_norec"].append(_rel(m["full"][4], m["norec"][4]))
        rel["all_norec"].append(_rel(float(np.mean(m["full"])), float(np.mean(m["norec"]))))
        rel["e2_grammar"].append(_rel(m["full"][1], m["grammar"][1]))
        rel["e4_ffl"].append(_rel(m["full"][3], m["ffl"][3]))

        core = runs["full"][0]
        rel["e1_base"].append(_rel(m["full"][0], core.traces[0].extra["base_test_mse"]))
        admitted = [t.promoted_learner_id is not None and t.promoted_learner_id in t.active_learner_ids for t in core.traces]
        era1_prom += int(admitted[0])
        per_era_prom += np.array(admitted, dtype=np.float64)
        parents = {ln.learner_id: ln.parents for ln in core.constructed_learners}
        chain2 += int(admitted[1] and "L_era1" in parents.get("L_era2", ()))
        chain3 += int(admitted[2] and "L_era2" in parents.get("L_era3", ()))
        any_parent += int(any(ln.parents for ln in core.constructed_learners))
        depth3 += int(any(ln.depth >= 3 for ln in core.constructed_learners))
        state_dims.append(len(core.coord_ids))

        lib_ids = {ln.learner_id for ln in core.constructed_learners}
        if "L_era1" in lib_ids:
            dag_elig += 1
            truth = _descendants(core.constructed_learners, "L_era1")
            reval, pres = core.quarantine_and_revalidate(["L_era1"])
            dag_ok += int(set(reval) == truth and set(pres) == lib_ids - truth - {"L_era1"})

    null_prom = 0
    null_eras = 0
    null_rel = []
    for i in range(n_roots):
        seed = null_seed_base + i
        w0 = generate_recursive_five_era_world(seed, shared_structure=False, n_eps=PHASE_B_N_EPS)
        c_full, mf = _run_core_on_world(w0, NOUSRKCCoreConfig(seed=seed))
        _, mn = _run_core_on_world(w0, NOUSRKCCoreConfig(recursive_feedback=False, seed=seed))
        null_prom += len(c_full.constructed_learners)
        null_eras += len(w0["eras"])
        null_rel.append(_rel(float(np.mean(mf)), float(np.mean(mn))))

    return {
        "era1_rel_vs_memoryless_raw": bootstrap_ci(rel["e1_memless"], seed=505),
        "era1_rel_vs_same_state_linear_base": bootstrap_ci(rel["e1_base"], seed=511),
        "era2_rel_vs_no_recursive_feedback": bootstrap_ci(rel["e2_norec"], seed=501),
        "era3_rel_vs_no_recursive_feedback": bootstrap_ci(rel["e3_norec"], seed=502),
        "era2_rel_vs_shuffled_content": bootstrap_ci(rel["e2_shuf"], seed=503),
        "era3_rel_vs_shuffled_content": bootstrap_ci(rel["e3_shuf"], seed=504),
        "era4_rel_vs_no_recursive_feedback": bootstrap_ci(rel["e4_norec"], seed=509),
        "era5_rel_vs_no_recursive_feedback": bootstrap_ci(rel["e5_norec"], seed=512),
        "all_era_mean_rel_vs_no_recursive_feedback": bootstrap_ci(rel["all_norec"], seed=510),
        "era2_rel_vs_fixed_grammar_core": bootstrap_ci(rel["e2_grammar"], seed=506),
        "descriptive_era4_rel_vs_convex_ffl": bootstrap_ci(rel["e4_ffl"], seed=507),
        "era1_admitted_promotion_rate": float(era1_prom / n_roots),
        "chain_depth2_rate_L_era2_from_L_era1": float(chain2 / n_roots),
        "chain_depth3_rate_L_era3_from_L_era2": float(chain3 / n_roots),
        "descriptive_any_library_parent_rate": float(any_parent / n_roots),
        "descriptive_depth3_rate": float(depth3 / n_roots),
        "descriptive_per_era_admitted_promotion_rate": [float(x / n_roots) for x in per_era_prom],
        "descriptive_mean_coord_dim": float(np.mean(state_dims)),
        "descriptive_external_quarantine_bookkeeping_correct": f"{dag_ok}/{dag_elig}",
        "null_false_promotion_rate_per_era": float(null_prom / max(null_eras, 1)),
        "null_all_era_mean_rel_vs_no_recursive_feedback": bootstrap_ci(null_rel, seed=508),
    }


def evaluate_phase_b_verdicts(s1: Dict, s2: Dict, s3: Dict, s4: Dict, s5: Dict) -> Dict[str, str]:
    """Preregistered Phase B verdicts U3B-H1..H13; every clause is a measured quantity, none is constant."""
    ok = {
        "U3B-H1_memory_needed_and_predictive_state_noninferior_to_lag_window": (
            s1["pomdp_state_rel_vs_raw"]["ci_hi"] < -0.25 and s1["pomdp_state_rel_vs_lag_window"]["ci_hi"] <= 0.10
        ),
        "U3B-H2_predictive_state_noninferior_when_raw_suffices": s1["markov_control_state_rel_vs_raw"]["ci_hi"] <= 0.10,
        "U3B-H3_cooperation_noninferior_to_ols_with_claim_quarantine": (
            s2["complementary_rel_vs_ols_stacking"]["ci_hi"] <= 0.05
            and s2["complementary_regime_accuracy"] >= 0.90
            and s2["competing_rel_vs_best_single"]["ci_hi"] <= 0.03
            and s2["poison_quarantine_rate"] >= 0.90
            and s2["valid_sublearner_false_quarantine_rate"] <= 0.05
        ),
        "U3B-H4_ambient_direction_efu_beats_oracle_grammar_and_rbf_noninferior_to_rfm": (
            s3["pooled_rel_vs_oracle_grammar"]["ci_hi"] < -0.35
            and s3["pooled_rel_vs_matched_rbf"]["ci_hi"] < -0.35
            and s3["pooled_rel_vs_rfm_kernel"]["ci_hi"] <= 0.10
            and all(r >= 0.85 for r in s3["efu_promotion_rates"].values())
        ),
        "U3B-H5_construct_certify_gate_controls": (
            s3["opt_fail_false_spawn_rate"] <= 0.05
            and s3["opt_fail_refine_rate"] >= 0.95
            and s3["null_false_promotion_rate"] <= 0.05
            and s3["mixed_refine_and_construct_rate"] >= 0.80
        ),
        "U3B-H6_integrated_era1_admitted_construction_beyond_same_state_linear": (
            s5["era1_admitted_promotion_rate"] >= 0.80
            and s5["era1_rel_vs_memoryless_raw"]["ci_hi"] < -0.15
            and s5["era1_rel_vs_same_state_linear_base"]["ci_hi"] < -0.15
        ),
        "U3B-H7_designed_recursive_chain_construction": (
            s5["chain_depth2_rate_L_era2_from_L_era1"] >= 0.50 and s5["chain_depth3_rate_L_era3_from_L_era2"] >= 0.50
        ),
        "U3B-H8_constructed_knowledge_content_causally_improves_later_learning": (
            s5["era2_rel_vs_no_recursive_feedback"]["ci_hi"] < -0.15
            and s5["era3_rel_vs_no_recursive_feedback"]["ci_hi"] < -0.15
            and s5["era2_rel_vs_shuffled_content"]["ci_hi"] < -0.15
            and s5["era3_rel_vs_shuffled_content"]["ci_hi"] < -0.15
        ),
        "U3B-H9_constructed_knowledge_reuse_in_complementary_era": s5["era4_rel_vs_no_recursive_feedback"]["ci_hi"] < -0.15,
        "U3B-H10_no_negative_transfer_incl_fresh_era5_and_null_control": (
            s5["all_era_mean_rel_vs_no_recursive_feedback"]["ci_hi"] <= 0.03
            and s5["era5_rel_vs_no_recursive_feedback"]["ci_hi"] <= 0.05
            and s5["null_false_promotion_rate_per_era"] <= 0.05
            and s5["null_all_era_mean_rel_vs_no_recursive_feedback"]["ci_hi"] <= 0.03
        ),
        "U3B-H11_efu_core_beats_fixed_grammar_core_era2": s5["era2_rel_vs_fixed_grammar_core"]["ci_hi"] < -0.15,
        "U3B-H12_replication_eig_design_beats_random_same_menu": s4["param_rel_mse_vs_random_same_menu"]["ci_hi"] < -0.25,
        "U3B-H13_replication_bayesian_dag_attribution": (
            s4["dag_accuracy_active_bayesian_eig"] >= 0.80
            and s4["dag_acc_diff_vs_random_same_menu"]["ci_lo"] > 0.10
            and s4["dag_acc_diff_vs_passive_bulk"]["ci_lo"] > 0.10
        ),
    }
    return {k: ("SUPPORTED" if bool(val) else "NOT_SUPPORTED") for k, val in ok.items()}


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
        s1 = run_study_1(n, seed_base=999871)
        s2 = run_study_2(n, seed_base=999875)
        s3 = run_study_3(n, seed_base=999879)
        s4 = run_study_4(n, seed_base=999883)
        s5 = run_study_5(n, seed_base=999887, null_seed_base=999891)
    else:
        s1 = run_study_1(24)
        s2 = run_study_2(24)
        s3 = run_study_3(24)
        s4 = run_study_4(24)
        s5 = run_study_5(24)
    verdicts = evaluate_phase_b_verdicts(s1, s2, s3, s4, s5)
    wall_s = time.perf_counter() - t0_wall
    cpu_s = time.process_time() - t0_cpu

    out = {
        "study": "NOUS-JEPA-MIXDOG-UNIFIED-003 PHASE B",
        "run_kind": "SMOKE_NON_REPORTING" if args.smoke else "PREREGISTERED_DEV",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "executed_gradient_steps": 0,
        "wall_sec": round(wall_s, 3),
        "cpu_sec": round(cpu_s, 3),
        "cpu_h": round(cpu_s / 3600.0, 6),
        "studies": {
            "U3B_1_predictive_state": s1,
            "U3B_2_structural_cooperation": s2,
            "U3B_3_construct_certify_synthesis": s3,
            "U3B_4_eig_design_and_dag_replication": s4,
            "U3B_5_integrated_recursive_five_era_loop": s5,
        },
        "verdicts": verdicts,
        "non_evidential_metrics": {
            "U3B_4.param_logdet_wins_vs_random_same_menu": "equals the greedy policy's own summed EIG; linear-Gaussian design is observation-independent",
            "U3B_4.dag_sibling_preservation_rate": "constant ('c3','c4') by construction",
            "U3B_2.descriptive_bookkeeping_*": "parent-map names only",
            "U3B_5.descriptive_external_quarantine_bookkeeping_correct": "evaluator-injected quarantine of L_era1",
            "U3B_5.null_all_era_mean_rel_vs_no_recursive_feedback": "exactly 0 when the null world promotes nothing",
        },
        "preregistration": {
            "criteria": "evaluate_phase_b_verdicts in this file",
            "freeze_commit": "records/EXECUTION_STATE.json phase_b.freeze_commit",
            "design_log": "records/DESIGN_LOG.md D-006, D-007",
        },
    }
    if args.smoke:
        if args.smoke_out is None:
            raise SystemExit("--smoke requires --smoke-out outside records/")
        out_path = args.smoke_out
    else:
        out_path = PKG_ROOT / "records" / "UFR003_PHASE_B_RESULTS.json"
        if out_path.exists():
            raise SystemExit(f"refusing to overwrite preregistered results: {out_path}")
    sha = atomic_write_lf_json(out_path, out)
    n_sup = sum(1 for val in verdicts.values() if val == "SUPPORTED")
    print(f"UFR003_PHASE_B_COMPLETE supported={n_sup}/{len(verdicts)} wall_s={wall_s:.2f} cpu_h={cpu_s/3600.0:.6f} sha={sha[:12]}")
    for k, val in verdicts.items():
        print(f"  {k}: {val}")


if __name__ == "__main__":
    main()
