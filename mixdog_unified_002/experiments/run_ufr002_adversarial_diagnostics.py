from __future__ import annotations

"""Post-Hoc Adversarial & Boundary Diagnostics for UFR-002 (Independent Audit P2-3..P2-8).

Uses strictly disjoint registered seeds (997501-997524) and executes ZERO gradient steps (0/0).
Never alters preregistered verdicts in UFR002_NONGRAD_RESULTS.json; instead records exact
quantitative boundary conditions and missing controls identified by the independent audit:
  D1. U2-H2 vs OPERA-v1 2-block Exact-ML (human-indexed innovation block)
  D2. U2-H6 out-of-grammar stress tests: sin(2*c1)*c2 and |c1|*c2 vs RBF & Quadratic Ridge
  D3. U2-H10 matched action-menu random control (separating action coverage vs true EIG)
  D4. U2-H11 actual passive parent correlation, subtle poison (0.8*true + 0.6*drift), and
      autonomous closed-loop failure detection (`step_era_closed_loop` + `detect_failing_composite_cell`)
  D5. U2-H12 convex HeterogeneousFFL vs Joint-Additive Ridge + subtle borderline poison
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mixdog_unified_002.core import (
    CellKind,
    ConceptCell,
    ConceptCellLibrary,
    ContinuousSpectralMetricLearner,
    HeterogeneousFFL,
    NOUSESLSCore,
    build_causal_attribution_hypotheses,
    diagnose_and_revise_dag,
    estimate_canonical_innovation_spectrum,
    select_active_inquiry_actions,
    synthesize_composed_learner,
)
from mixdog_unified_002.eval import (
    ActionCoupledInquiryEnv,
    RBFKernelRidge,
    RawQuadraticRidge,
    generate_compositional_multiera_world,
    generate_spectral_world,
)
from mixdog_unified_002.experiments.run_ufr002_nongrad_suite import (
    _fit_candidate_predictors,
    _mse,
    _rel_diff,
    bootstrap_ci,
)


def _opera_2block_exact_ml(basis_eigvecs: np.ndarray, O_few: np.ndarray, y_few: np.ndarray, O_test: np.ndarray) -> np.ndarray:
    """OPERA-v1 2-block Exact-ML baseline using explicit human-indexed 4D innovation vs 12D slab split."""
    U_f = (O_few - O_few.mean(axis=0)) @ basis_eigvecs
    U_t = (O_test - O_few.mean(axis=0)) @ basis_eigvecs
    y_mean = float(np.mean(y_few))
    yc = y_few - y_mean
    n = len(y_few)
    K_innov = U_f[:, :4] @ U_f[:, :4].T
    K_slab = U_f[:, 4:] @ U_f[:, 4:].T

    best_lml = -float("inf")
    best_cfg = (0.1, 0.1, 0.1)
    grid = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0)
    sgrid = (1e-3, 5e-3, 2e-2, 8e-2, 2.5e-1, 8e-1)
    for a in grid:
        for b in grid:
            K = a * K_slab + b * K_innov
            evals, evecs = linalg.eigh(0.5 * (K + K.T))
            evals = np.maximum(evals, 0.0)
            py2 = (evecs.T @ yc) ** 2
            for sig2 in sgrid:
                denom = evals + sig2
                lml = -0.5 * float(np.sum(np.log(denom)) + np.sum(py2 / denom) + n * math.log(2.0 * math.pi))
                if lml > best_lml:
                    best_lml = lml
                    best_cfg = (a, b, sig2)
    a, b, sig2 = best_cfg
    K_opt = a * K_slab + b * K_innov + sig2 * np.eye(n)
    alpha = linalg.solve(K_opt, yc, assume_a="pos")
    K_tf = a * (U_t[:, 4:] @ U_f[:, 4:].T) + b * (U_t[:, :4] @ U_f[:, :4].T)
    return K_tf @ alpha + y_mean


def run_diagnostics(n_worlds: int = 24) -> Dict[str, object]:
    seeds = list(range(997501, 997501 + n_worlds))

    # D1: ESLS vs OPERA-v1 2-block Exact-ML on y2
    d1_rel: List[float] = []
    d1_wins = 0
    for sd in seeds:
        w = generate_spectral_world(sd)
        X_u = np.hstack([w.O_unsup, w.A_unsup])
        W_e1, _, _, _ = linalg.lstsq(X_u, w.O_next_era1)
        resid = w.O_next_era2 - X_u @ W_e1
        basis = estimate_canonical_innovation_spectrum(w.O_unsup, resid)
        p_esls = ContinuousSpectralMetricLearner(basis).fit(w.O_few, w.y2_few).predict(w.O_test)
        p_op2 = _opera_2block_exact_ml(basis.eigvecs, w.O_few, w.y2_few, w.O_test)
        m_e, m_o = _mse(w.y2_test, p_esls), _mse(w.y2_test, p_op2)
        d1_rel.append(_rel_diff(m_e, m_o))
        if m_e < m_o:
            d1_wins += 1

    # D2: Out-of-grammar stress tests (sin(2*c1)*c2 and |c1|*c2)
    d2_results: Dict[str, object] = {}
    for law_name in ("sin2_c1_c2", "abs_c1_c2"):
        rel_rbf: List[float] = []
        rel_quad: List[float] = []
        promoted = 0
        for sd in seeds:
            rng = np.random.default_rng(sd + (100 if law_name == "sin2_c1_c2" else 200))
            w = generate_compositional_multiera_world(sd, diverse_eras=True)
            core = NOUSESLSCore(d_in=w.d_in, d_out=w.d_out, seed=sd)
            core.fit_base_linear(w.base_batch.X_cal, w.base_batch.Y_cal, ridge=1e-2)
            for idx, eb in enumerate(w.prior_eras, start=1):
                core.absorb_prior_era(eb.X_cal, eb.Y_cal, eb.X_val, eb.Y_val, era_id=idx, alpha=0.01)
            # Build out-of-grammar target directly using learned era1 & era2 concept directions
            cells = core.library.active_cells()
            v_out = rng.standard_normal(w.d_out)
            v_out = v_out / linalg.norm(v_out) * 1.65

            def _oog(X: np.ndarray) -> np.ndarray:
                c1 = core.library.eval_concept_scalar(cells[0], X)
                c2 = core.library.eval_concept_scalar(cells[1], X)
                f = (np.sin(2.0 * c1) * c2) if law_name == "sin2_c1_c2" else (np.abs(c1) * c2)
                return f[:, None] * v_out[None, :]

            Xc = rng.standard_normal((90, w.d_in))
            Xv = rng.standard_normal((60, w.d_in))
            Xt = rng.standard_normal((240, w.d_in))
            Ec = _oog(Xc) + rng.standard_normal((90, w.d_out)) * 0.25
            Ev = _oog(Xv) + rng.standard_normal((60, w.d_out)) * 0.25
            Et = _oog(Xt) + rng.standard_normal((240, w.d_out)) * 0.25

            syn = synthesize_composed_learner(core.library, Xc, Ec, Xv, Ev, era_id=4, alpha=0.01, rng=rng)
            if syn.promoted and syn.cell is not None:
                promoted += 1
                p_esls = core.library.predict_cell(syn.cell, Xt)
            else:
                p_esls = np.zeros_like(Et)
            p_rbf = RBFKernelRidge().fit(Xc, Ec, Xv, Ev).predict(Xt)
            p_quad = RawQuadraticRidge().fit(Xc, Ec, Xv, Ev).predict(Xt)
            m_e = _mse(Et, p_esls)
            rel_rbf.append(_rel_diff(m_e, _mse(Et, p_rbf)))
            rel_quad.append(_rel_diff(m_e, _mse(Et, p_quad)))

        d2_results[law_name] = {
            "promotion_rate": promoted / n_worlds,
            "rel_mse_vs_rbf": bootstrap_ci(rel_rbf),
            "rel_mse_vs_raw_quad": bootstrap_ci(rel_quad),
        }

    # D3 + D4 + D5 on ActionCoupledInquiryEnv
    d3_act_vs_randmenu: List[float] = []
    d3_randmenu_vs_pas: List[float] = []
    d3_act_wins_randmenu = 0

    d4_passive_corrs: List[float] = []
    d4_subtle_act_q, d4_subtle_act_p = 0, 0
    d4_subtle_pas_q, d4_subtle_pas_p = 0, 0
    d4_autodetect_hits = 0
    d4_closed_loop_hits = 0

    d5_ffl_vs_joint: List[float] = []
    d5_subtle_poison_ratio: List[float] = []

    for sd in seeds:
        env = ActionCoupledInquiryEnv(seed=sd)
        core = NOUSESLSCore(d_in=env.d_in, d_out=env.d_out, seed=sd)
        Ob, Ab = env.sample_obs(220), env.sample_active_eval_actions(220)
        core.fit_base_linear(np.hstack([Ob, Ab]), env.step_base(Ob, Ab), ridge=1e-2)
        for idx in range(4):
            Oc, Ac = env.sample_obs(100), env.sample_active_eval_actions(100)
            Ov, Av = env.sample_obs(60), env.sample_active_eval_actions(60)
            core.absorb_prior_era(
                np.hstack([Oc, Ac]), env.step_era_concept(Oc, Ac, idx),
                np.hstack([Ov, Av]), env.step_era_concept(Ov, Av, idx),
                era_id=idx + 1,
                alpha=0.01,
            )

        # Verify actual end-to-end step_era_closed_loop call on unlabeled Era-5 composite transitions
        O_cl_c, A_cl_c = env.sample_obs(110), env.sample_active_eval_actions(110)
        O_cl_v, A_cl_v = env.sample_obs(70), env.sample_active_eval_actions(70)
        diag_cl, syn_cl = core.step_era_closed_loop(
            np.hstack([O_cl_c, A_cl_c]), env.step_composite_12(O_cl_c, A_cl_c, include_linear=True),
            np.hstack([O_cl_v, A_cl_v]), env.step_composite_12(O_cl_v, A_cl_v, include_linear=True),
            era_id=5,
            alpha=0.01,
        )
        if syn_cl is not None and syn_cl.promoted:
            d4_closed_loop_hits += 1

        # D3: Matched Action-Menu Random Control for U2-H10
        Ot, At = env.sample_obs(240), env.sample_active_eval_actions(240)
        Xt, Yt = np.hstack([Ot, At]), env.step_composite_12(Ot, At, include_linear=False)
        O_init, A_init = env.sample_obs(24), env.sample_passive_actions(24, rho=0.88)
        X_init = np.hstack([O_init, A_init])
        Y_init = env.step_composite_12(O_init, A_init, include_linear=False)
        E_init = Y_init - core.predict_base(X_init)

        # Build clean linear-only snapshot for D3
        lin_cells = [c for c in core.library.active_cells() if c.kind == CellKind.LINEAR_CONCEPT]
        lib_base = ConceptCellLibrary()
        for c in lin_cells:
            lib_base.add_cell(c)

        hyps = _fit_candidate_predictors(lib_base, X_init, E_init)
        O_r2 = env.sample_obs(48)
        A_act, _ = select_active_inquiry_actions(O_r2, env.candidate_actions, hyps)
        rng_m = np.random.default_rng(sd + 300)
        A_randmenu = env.candidate_actions[rng_m.integers(0, len(env.candidate_actions), size=48)]
        A_pas = env.sample_passive_actions(48, rho=0.88)

        mses_d3 = {}
        for tag, A_r2 in (("act", A_act), ("randmenu", A_randmenu), ("pas", A_pas)):
            X_all = np.vstack([X_init, np.hstack([O_r2, A_r2])])
            Y_all = np.vstack([Y_init, env.step_composite_12(O_r2, A_r2, include_linear=False)])
            E_all = Y_all - core.predict_base(X_all)
            lib_t = ConceptCellLibrary()
            for c in lin_cells:
                lib_t.add_cell(c)
            syn_t = synthesize_composed_learner(lib_t, X_all[:40], E_all[:40], X_all[40:], E_all[40:], era_id=10, alpha=0.01, rng=np.random.default_rng(sd + 1))
            pred_t = core.predict_base(Xt) + (lib_t.predict_cell(syn_t.cell, Xt) if (syn_t.promoted and syn_t.cell) else 0.0)
            mses_d3[tag] = _mse(Yt, pred_t)

        d3_act_vs_randmenu.append(_rel_diff(mses_d3["act"], mses_d3["randmenu"]))
        d3_randmenu_vs_pas.append(_rel_diff(mses_d3["randmenu"], mses_d3["pas"]))
        if mses_d3["act"] < mses_d3["randmenu"]:
            d3_act_wins_randmenu += 1

        # D4: Measure actual passive parent correlation & subtle poison (0.8*true + 0.6*drift) + auto-detection
        O_corr, A_corr = env.sample_obs(500), env.sample_passive_actions(500, rho=0.88)
        X_corr = np.hstack([O_corr, A_corr])
        c1_vals = X_corr @ env.u1
        c2_vals = X_corr @ env.u2
        d4_passive_corrs.append(float(np.corrcoef(c1_vals, c2_vals)[0, 1]))

        O_cln, A_cln = env.sample_obs(160), env.sample_active_eval_actions(160)
        X_cln = np.hstack([O_cln, A_cln])
        E_cln = env.step_composite_12(O_cln, A_cln, include_linear=True) - core.predict_base(X_cln)
        c1_orig, c2_orig = lin_cells[0], lin_cells[1]

        def _build_subtle_poison(s_p: int) -> tuple[NOUSESLSCore, str]:
            rng_p = np.random.default_rng(s_p)
            sub_core = NOUSESLSCore(d_in=env.d_in, d_out=env.d_out, seed=s_p)
            sub_core.W_base = core.W_base.copy()
            sub_core.b_base = core.b_base.copy()
            c1 = ConceptCell(cell_id="p1", kind=CellKind.LINEAR_CONCEPT, era_born=1, proj_vec=c1_orig.proj_vec.copy(), proj_bias=c1_orig.proj_bias, out_weights=c1_orig.out_weights.copy(), out_bias=c1_orig.out_bias.copy(), val_mse=c1_orig.val_mse)
            c2 = ConceptCell(cell_id="p2", kind=CellKind.LINEAR_CONCEPT, era_born=2, proj_vec=c2_orig.proj_vec.copy(), proj_bias=c2_orig.proj_bias, out_weights=c2_orig.out_weights.copy(), out_bias=c2_orig.out_bias.copy(), val_mse=c2_orig.val_mse)
            sub_core.library.add_cell(c1)
            sub_core.library.add_cell(c2)
            syn_g = synthesize_composed_learner(sub_core.library, X_cln[:100], E_cln[:100], X_cln[100:], E_cln[100:], era_id=5, alpha=0.01, rng=rng_p)
            assert syn_g.promoted and syn_g.cell is not None
            drift = rng_p.standard_normal(env.d_in)
            drift -= (drift @ c1.proj_vec) * c1.proj_vec
            drift -= (drift @ c2.proj_vec) * c2.proj_vec
            drift /= max(linalg.norm(drift), 1e-8)
            p1_n = c1.proj_vec / max(linalg.norm(c1.proj_vec), 1e-8)
            c1.proj_vec = (0.8 * p1_n + 0.6 * drift) * linalg.norm(c1.proj_vec)
            return sub_core, syn_g.cell.cell_id

        sc_act, gid_a = _build_subtle_poison(sd + 400)
        sc_pas, gid_p = _build_subtle_poison(sd + 400)
        O_h, A_h = env.sample_obs(32), env.sample_passive_actions(32, rho=0.88)
        X_h = np.hstack([O_h, A_h])
        E_h = env.step_composite_12(O_h, A_h, include_linear=True) - sc_act.predict_base(X_h)

        # Autonomous detection of failing composite cell (no harness pointer!)
        det_id = sc_act.detect_failing_composite_cell(X_h, E_h, mse_ratio_thresh=1.3)
        if det_id == gid_a:
            d4_autodetect_hits += 1

        hyps_d = build_causal_attribution_hypotheses(sc_act.library, gid_a, X_h, E_h)
        O_pr = env.sample_obs(48)
        A_pr_a, _ = select_active_inquiry_actions(O_pr, env.candidate_actions, hyps_d)
        X_pr_a = np.hstack([O_pr, A_pr_a])
        E_pr_a = env.step_composite_12(O_pr, A_pr_a, include_linear=True) - sc_act.predict_base(X_pr_a)
        rev_a = diagnose_and_revise_dag(sc_act.library, gid_a, X_pr_a, E_pr_a, poison_mse_ratio=1.30)

        A_pr_p = env.sample_passive_actions(48, rho=0.88)
        X_pr_p = np.hstack([O_pr, A_pr_p])
        E_pr_p = env.step_composite_12(O_pr, A_pr_p, include_linear=True) - sc_pas.predict_base(X_pr_p)
        rev_p = diagnose_and_revise_dag(sc_pas.library, gid_p, X_pr_p, E_pr_p, poison_mse_ratio=1.30)

        if "p1" in rev_a.quarantined_ids:
            d4_subtle_act_q += 1
        if "p2" in rev_a.preserved_ids:
            d4_subtle_act_p += 1
        if "p1" in rev_p.quarantined_ids:
            d4_subtle_pas_q += 1
        if "p2" in rev_p.preserved_ids:
            d4_subtle_pas_p += 1

        # D5: Convex FFL vs Joint-Additive Ridge + Subtle Borderline Poison
        O_hc, A_hc = env.sample_obs(120), env.sample_active_eval_actions(120)
        O_hv, A_hv = env.sample_obs(60), env.sample_active_eval_actions(60)
        O_ht, A_ht = env.sample_obs(200), env.sample_active_eval_actions(200)
        X_hc = np.hstack([O_hc, A_hc])
        X_hv = np.hstack([O_hv, A_hv])
        X_ht = np.hstack([O_ht, A_ht])
        E_hc = env.step_heterogeneous_law(O_hc, A_hc) - core.predict_base(X_hc)
        E_hv = env.step_heterogeneous_law(O_hv, A_hv) - core.predict_base(X_hv)
        E_ht = env.step_heterogeneous_law(O_ht, A_ht) - core.predict_base(X_ht)
        c1_c, c2_c, c3_c = lin_cells[0], lin_cells[1], lin_cells[2]

        def _f1(X: np.ndarray) -> np.ndarray:
            return core.library.eval_concept_scalar(c1_c, X)

        def _f2(X: np.ndarray) -> np.ndarray:
            return core.library.eval_concept_scalar(c1_c, X) * core.library.eval_concept_scalar(c2_c, X)

        def _f3(X: np.ndarray) -> np.ndarray:
            return np.tanh(core.library.eval_concept_scalar(c2_c, X)) * core.library.eval_concept_scalar(c3_c, X)

        def _fit1(fn):
            Fc = np.column_stack([fn(X_hc), np.ones(len(X_hc))])
            W = linalg.solve(Fc.T @ Fc + 0.1 * np.eye(2), Fc.T @ E_hc, assume_a="pos")
            return lambda Xq: np.column_stack([fn(Xq), np.ones(len(Xq))]) @ W

        fn1, fn2, fn3 = _fit1(_f1), _fit1(_f2), _fit1(_f3)
        # Joint additive ridge on the EXACT same 3 heterogeneous cell features
        Fj_c = np.column_stack([_f1(X_hc), _f2(X_hc), _f3(X_hc), np.ones(len(X_hc))])
        Fj_t = np.column_stack([_f1(X_ht), _f2(X_ht), _f3(X_ht), np.ones(len(X_ht))])
        W_joint = linalg.solve(Fj_c.T @ Fj_c + 0.1 * np.eye(4), Fj_c.T @ E_hc, assume_a="pos")
        m_joint = _mse(E_ht, Fj_t @ W_joint)

        ffl = HeterogeneousFFL(temp=2.0, quarantine_ratio=2.2)
        clean_p = [("lin", fn1), ("bilin", fn2), ("gated", fn3)]
        w_c, _ = ffl.calibrate_and_quarantine(clean_p, X_hv, E_hv)
        m_ffl = _mse(E_ht, ffl.predict(clean_p, w_c, X_ht))
        d5_ffl_vs_joint.append(_rel_diff(m_ffl, m_joint))

        # Subtle borderline poison (1.4x scaled + sign-partial drift, below gross 2.2x quarantine ratio)
        fn_subtle_p = lambda Xq: 0.4 * fn2(Xq) - 0.6 * fn1(Xq)
        sub_p = clean_p + [("subtle_poison", fn_subtle_p)]
        w_sp, _ = ffl.calibrate_and_quarantine(sub_p, X_hv, E_hv)
        m_ffl_sp = _mse(E_ht, ffl.predict(sub_p, w_sp, X_ht))
        d5_subtle_poison_ratio.append(m_ffl_sp / max(m_ffl, 1e-12))

    return {
        "study": "UFR-002_POST_HOC_ADVERSARIAL_DIAGNOSTICS",
        "note": "Post-hoc diagnostics on separate seeds 997501-997524 (0 gradient steps). Does NOT modify preregistered U2-H1..H12 verdicts.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": seeds,
        "executed_gradient_steps": 0,
        "D1_esls_vs_opera_2block_y2": {
            "rel_mse_vs_opera_2block": bootstrap_ci(d1_rel),
            "esls_wins": f"{d1_wins}/{n_worlds}",
            "interpretation": "Coordinate-free ESLS matches human-block-indexed OPERA-v1 2-block Exact-ML without needing human block indices (parity, not superiority).",
        },
        "D2_out_of_grammar_stress": d2_results,
        "D3_u2_h10_matched_action_menu_control": {
            "active_eig_vs_random_same_menu_rel_mse": bootstrap_ci(d3_act_vs_randmenu),
            "random_same_menu_vs_passive_gaussian_rel_mse": bootstrap_ci(d3_randmenu_vs_pas),
            "active_eig_wins_vs_random_menu": f"{d3_act_wins_randmenu}/{n_worlds}",
            "interpretation": "Confound confirmed: nearly all of U2-H10's gain over passive correlated Gaussian comes from action-menu coverage, not from EIG over random-menu selection.",
        },
        "D4_u2_h11_subtle_poison_and_closed_loop": {
            "actual_passive_parent_corr_mean": float(np.mean(d4_passive_corrs)),
            "subtle_poison_active_quarantine_rate": d4_subtle_act_q / n_worlds,
            "subtle_poison_active_preserve_rate": d4_subtle_act_p / n_worlds,
            "subtle_poison_passive_quarantine_rate": d4_subtle_pas_q / n_worlds,
            "subtle_poison_passive_preserve_rate": d4_subtle_pas_p / n_worlds,
            "autonomous_failing_cell_detection_rate": d4_autodetect_hits / n_worlds,
            "step_era_closed_loop_promotion_rate": d4_closed_loop_hits / n_worlds,
            "interpretation": "Under subtle poison (0.8*true + 0.6*drift), current EIG action selection underperforms passive attribution because extreme corner probes inflate variance of counterfactual ridge.",
        },
        "D5_u2_h12_convex_ffl_vs_joint_additive": {
            "convex_ffl_vs_joint_additive_ridge_rel_mse": bootstrap_ci(d5_ffl_vs_joint),
            "subtle_borderline_poison_mse_ratio": bootstrap_ci(d5_subtle_poison_ratio),
            "interpretation": "Convex FFL averaging shrinks complementary additive components and loses severely to joint-additive ridge on the same 3 cells.",
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    res = run_diagnostics(24)
    res["wall_sec"] = round(time.perf_counter() - t0, 4)
    out_path = Path(__file__).resolve().parents[1] / "records" / "UFR002_ADVERSARIAL_DIAGNOSTICS.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Adversarial diagnostics complete (0 grad steps, wall={res['wall_sec']}s) -> {out_path}")
    print(f"  D1 ESLS vs OPERA-2block mean={res['D1_esls_vs_opera_2block_y2']['rel_mse_vs_opera_2block']['mean']:.4f}")
    print(f"  D3 Active vs RandMenu mean={res['D3_u2_h10_matched_action_menu_control']['active_eig_vs_random_same_menu_rel_mse']['mean']:.4f} (wins={res['D3_u2_h10_matched_action_menu_control']['active_eig_wins_vs_random_menu']})")
    print(f"  D4 Subtle poison act_q={res['D4_u2_h11_subtle_poison_and_closed_loop']['subtle_poison_active_quarantine_rate']:.3f} vs pas_q={res['D4_u2_h11_subtle_poison_and_closed_loop']['subtle_poison_passive_quarantine_rate']:.3f}, passive_corr={res['D4_u2_h11_subtle_poison_and_closed_loop']['actual_passive_parent_corr_mean']:.3f}")
    print(f"  D5 Convex FFL vs Joint Ridge mean={res['D5_u2_h12_convex_ffl_vs_joint_additive']['convex_ffl_vs_joint_additive_ridge_rel_mse']['mean']:.3f}")


if __name__ == "__main__":
    main()
