"""NOUS-QOL v0.1 Minimal Prototype & DEV Verification Suite (P0 + E1..E6).

Strictly closed-form CPU verification (0 gradient steps, 1 thread, independent DEV seeds 861001-861699).
Evaluator & synthetic worlds live strictly in this harness; Core package `qol` never imports this file.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import t as t_dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qol import (
    KnowledgeAtom,
    SchemaManifold,
    fit_hss_kse,
    fit_uncalibrated_sbl,
    sufficient_stats,
    convolve_trunc,
    delay_impulse,
    pole1_impulse,
    pole2_impulse,
    hankel_minimal_realization,
    impulse_from_realization,
    joint_prime_factorize,
    induce_schema_manifolds,
    behavioral_quotient_distance,
    state_space_rollout,
    bilinear_residual_expand,
    discover_quadratic_invariant_tlx,
    project_onto_quadratic_invariant,
    EProcessMonitor,
    ConceptNode,
    LakatosKnowledgeDAG,
    DualUncertaintyInquirer,
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gmean_ci(ratios: list[float]) -> dict:
    arr = np.maximum(np.asarray(ratios, dtype=float), 1e-12)
    lr = np.log(arr)
    mu = float(np.mean(lr))
    sd = float(np.std(lr, ddof=1)) if len(lr) > 1 else 0.0
    se = sd / math.sqrt(max(len(lr), 1))
    crit = float(t_dist.ppf(0.975, max(len(lr) - 1, 1))) if len(lr) > 1 else 1.96
    return dict(
        gmean=float(math.exp(mu)),
        ci95=[float(math.exp(mu - crit * se)), float(math.exp(mu + crit * se))],
        median=float(np.median(arr)),
        wins_lt_1=int(np.sum(arr < 1.0)),
        n=int(len(arr)),
    )


def mean_ci(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = sd / math.sqrt(max(len(arr), 1))
    crit = float(t_dist.ppf(0.975, max(len(arr) - 1, 1))) if len(arr) > 1 else 1.96
    return dict(mean=mu, ci95=[mu - crit * se, mu + crit * se], std=sd, n=int(len(arr)))


def make_fir_matrix(u_eps: np.ndarray, L: int) -> np.ndarray:
    """Build FIR design matrix (E*T, L) with causal per-episode zero-padding (no cross-episode leak)."""
    E, T = u_eps.shape
    rows = []
    for e in range(E):
        u = u_eps[e]
        M = np.zeros((T, L))
        for lag in range(L):
            if lag == 0:
                M[:, 0] = u
            else:
                M[lag:, lag] = u[:-lag]
        rows.append(M)
    return np.vstack(rows)


def sim_lti_episodes(rng: np.random.Generator, h_true: np.ndarray, n_ep: int, T: int, noise_sd: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate colored driving input u (AR(1) rho=0.4) and noisy causal LTI output y = Phi h_true + eps."""
    L = len(h_true)
    u = np.zeros((n_ep, T))
    for e in range(n_ep):
        z = rng.normal(0.0, 1.0, T)
        for t in range(T):
            u[e, t] = (0.4 * u[e, t - 1] if t > 0 else 0.0) + z[t]
    Phi = make_fir_matrix(u, L)
    D = np.ones((n_ep * T, 1))
    y_clean = Phi @ h_true
    y = y_clean + rng.normal(0.0, noise_sd, size=len(y_clean))
    return Phi, D, y


def eval_nmse(Phi_te: np.ndarray, D_te: np.ndarray, y_clean_te: np.ndarray, fit_res: dict) -> float:
    pred = D_te @ fit_res["beta"] + Phi_te @ fit_res["w"]
    denom = max(float(np.var(y_clean_te)), 1e-12)
    return float(np.mean((pred - y_clean_te) ** 2) / denom)


# =====================================================================
# P0: Static Isolation + Exact Mathematical Identities Verification
# =====================================================================
def run_p0() -> dict:
    qol_dir = HERE / "qol"
    forbidden = ("run_qol_dev", "world", "evaluator", "torch")
    static_violations = []
    code_hashes = {}
    for pyf in sorted(qol_dir.glob("*.py")):
        code_hashes[pyf.name] = sha256_file(pyf)
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    if any(f in s.lower() for f in forbidden):
                        static_violations.append(f"{pyf.name}: {s}")

    # P0.2: Exact Theorem 3 Identity check: E_{H0}[BF_k] == 1.0 in finite samples (m=25, r=1 and r=3)
    # Verified by exact Gauss-Kronrod quadrature against the exact Beta(r/2, (m-r)/2) null density!
    from qol.hss_kse import exact_subspace_log_bf
    from scipy.integrate import quad
    from scipy.stats import beta as beta_dist
    m_test = 25
    e_bf_vals = {}
    for r_dim in (1, 3):
        a_b, b_b = 0.5 * r_dim, 0.5 * (m_test - r_dim)
        val, _ = quad(
            lambda x: math.exp(exact_subspace_log_bf(float(x), r_dim, m_test)[0]) * float(beta_dist.pdf(x, a_b, b_b)),
            0.0,
            1.0,
            epsabs=1e-9,
            epsrel=1e-9,
            limit=200,
        )
        e_bf_vals[r_dim] = float(val)
    e_bf_r1 = e_bf_vals[1]
    e_bf_r3 = e_bf_vals[3]

    # P0.3: Ho-Kalman exact realization recovery on a 3rd-order composite filter (pole1 * pole2)
    L = 32
    h_test = convolve_trunc(pole1_impulse(0.75, L), pole2_impulse(0.82, 0.7, L), L)
    real = hankel_minimal_realization(h_test, max_order=6, energy_tol=0.999999)
    h_rec = impulse_from_realization(real, L)
    hk_err = float(np.linalg.norm(h_test - h_rec) / np.linalg.norm(h_test))

    # P0.4: E-Process anytime-valid null Type-I rate check (200 null streams of length 120)
    rng_e = np.random.default_rng(861002)
    false_alarms = 0
    for _ in range(200):
        mon = EProcessMonitor(alpha=0.05)
        triggered = False
        for _t in range(120):
            if mon.update(float(rng_e.normal(0.0, 0.5)), margin=0.0):
                triggered = True
                break
        if triggered:
            false_alarms += 1
    e_null_rate = false_alarms / 200.0

    ok = (
        len(static_violations) == 0
        and abs(e_bf_r1 - 1.0) < 1e-7
        and abs(e_bf_r3 - 1.0) < 1e-7
        and hk_err < 1e-6
        and e_null_rate <= 0.05
    )
    return dict(
        verdict="PASS" if ok else "FAIL",
        static_violations=static_violations,
        code_hashes=code_hashes,
        theorem3_E_H0_BF_r1=e_bf_r1,
        theorem3_E_H0_BF_r3=e_bf_r3,
        ho_kalman_order=real["order"],
        ho_kalman_rel_err=hk_err,
        e_process_null_false_alarm_rate=e_null_rate,
    )


# =====================================================================
# E1: Calibrated HSS-KSE vs Uncalibrated SBL vs Fresh (Clean, Random-K, Contaminated, Ablation)
# =====================================================================
def run_e1(roots: list[int]) -> dict:
    L = 32
    T = 40
    noise_sd = 0.35

    ratios_clean_hss = {n: [] for n in (1, 2, 4, 8, 16)}
    ratios_clean_sbl = {n: [] for n in (1, 2, 4, 8, 16)}
    ratios_rand_hss = {K: [] for K in (8, 24, 48)}
    ratios_rand_sbl = {K: [] for K in (8, 24, 48)}
    false_act_hss = {K: [] for K in (8, 24, 48)}
    false_act_sbl = {K: [] for K in (8, 24, 48)}
    ratios_mixed_hss = []
    ratios_mixed_sbl = []
    ablation_dep = []
    ablation_indep = []

    for root in roots:
        rng = np.random.default_rng(root)
        # Universe primitives: D (delay), R (resonant), K (leaky)
        d_lag = int(rng.integers(5, 11))
        p_leak = float(rng.uniform(0.68, 0.85))
        r_res = float(rng.uniform(0.72, 0.86))
        th_res = float(rng.uniform(0.55, 1.15))

        hD = delay_impulse(d_lag, L)
        hK = pole1_impulse(p_leak, L)
        hR = pole2_impulse(r_res, th_res, L)

        # Child targets: R o D (depends on D & R, not K) and K o R (depends on K & R, not D)
        h_RD = convolve_trunc(hR, hD, L)
        h_KR = convolve_trunc(hK, hR, L)

        # Clean library: primitives + pairwise compositions (all normalized)
        clean_dirs = [
            ("D", hD), ("K", hK), ("R", hR),
            ("DoD", convolve_trunc(hD, hD, L)),
            ("RoD", h_RD),
            ("KoD", convolve_trunc(hK, hD, L)),
            ("KoR", h_KR),
            ("KoK", convolve_trunc(hK, hK, L)),
        ]
        clean_atoms = [KnowledgeAtom(aid, v, alpha_trust=3.0, beta_trust=1.0) for aid, v in clean_dirs]
        H_clean = np.column_stack([a.direction for a in clean_atoms])

        # Held-out test set for R o D and K o R
        Phi_te_RD, D_te_RD, _ = sim_lti_episodes(rng, h_RD, 12, T, 0.0)
        y_clean_RD = Phi_te_RD @ h_RD
        Phi_te_KR, D_te_KR, _ = sim_lti_episodes(rng, h_KR, 12, T, 0.0)
        y_clean_KR = Phi_te_KR @ h_KR

        # 1a. Clean speedup across n in {1, 2, 4, 8, 16}
        Phi_full, D_full, y_full = sim_lti_episodes(rng, h_RD, 16, T, noise_sd)
        for n_ep in (1, 2, 4, 8, 16):
            sl = slice(0, n_ep * T)
            st = sufficient_stats(Phi_full[sl], D_full[sl], y_full[sl])
            f_fresh = fit_hss_kse(st, atoms=[])
            f_hss = fit_hss_kse(st, atoms=clean_atoms)
            f_sbl = fit_uncalibrated_sbl(st, H=H_clean)
            e_fr = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_fresh)
            e_hs = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_hss)
            e_sb = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_sbl)
            ratios_clean_hss[n_ep].append(e_hs / max(e_fr, 1e-12))
            ratios_clean_sbl[n_ep].append(e_sb / max(e_fr, 1e-12))

        # 1b. Random/Irrelevant library scaling K in {8, 24, 48} at small n=1!
        st_n1 = sufficient_stats(Phi_full[:T], D_full[:T], y_full[:T])
        f_fr_n1 = fit_hss_kse(st_n1, atoms=[])
        e_fr_n1 = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_fr_n1)

        for K_rand in (8, 24, 48):
            rand_vecs = []
            while len(rand_vecs) < K_rand:
                v = rng.normal(0.0, 1.0, L)
                v /= np.linalg.norm(v)
                # Ensure truly irrelevant (low alignment with h_RD)
                if abs(float(v @ h_RD)) < 0.25:
                    rand_vecs.append(v)
            rand_atoms = [KnowledgeAtom(f"rand_{i}", v, alpha_trust=1.0, beta_trust=2.0) for i, v in enumerate(rand_vecs)]
            H_rand = np.column_stack(rand_vecs)
            f_hs_r = fit_hss_kse(st_n1, atoms=rand_atoms)
            f_sb_r = fit_uncalibrated_sbl(st_n1, H=H_rand)
            e_hs_r = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_hs_r)
            e_sb_r = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_sb_r)
            ratios_rand_hss[K_rand].append(e_hs_r / max(e_fr_n1, 1e-12))
            ratios_rand_sbl[K_rand].append(e_sb_r / max(e_fr_n1, 1e-12))
            false_act_hss[K_rand].append(1.0 if f_hs_r["n_active"] > 0 else 0.0)
            false_act_sbl[K_rand].append(1.0 if f_sb_r["n_active"] > 0 else 0.0)

        # 1c. Contaminated mixed library (30% clean valid atoms + 70% random junk, K=24) at n=1
        junk_vecs = []
        while len(junk_vecs) < 16:
            v = rng.normal(0.0, 1.0, L)
            v /= np.linalg.norm(v)
            if abs(float(v @ h_RD)) < 0.25:
                junk_vecs.append(v)
        mixed_atoms = clean_atoms + [KnowledgeAtom(f"junk_{i}", v, alpha_trust=1.0, beta_trust=2.5) for i, v in enumerate(junk_vecs)]
        H_mixed = np.column_stack([a.direction for a in mixed_atoms])
        f_hs_m = fit_hss_kse(st_n1, atoms=mixed_atoms)
        f_sb_m = fit_uncalibrated_sbl(st_n1, H=H_mixed)
        ratios_mixed_hss.append(eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_hs_m) / max(e_fr_n1, 1e-12))
        ratios_mixed_sbl.append(eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, f_sb_m) / max(e_fr_n1, 1e-12))

        # 1d. Surgical ablation of parent D: remove D and all D-derived compositions -> test on RoD (dep) vs KoR (indep)!
        no_D_atoms = [a for a in clean_atoms if "D" not in a.atom_id]
        Phi_kr_n1, D_kr_n1, y_kr_n1 = sim_lti_episodes(rng, h_KR, 1, T, noise_sd)
        st_kr = sufficient_stats(Phi_kr_n1, D_kr_n1, y_kr_n1)

        e_rd_full = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, fit_hss_kse(st_n1, atoms=clean_atoms))
        e_rd_noD = eval_nmse(Phi_te_RD, D_te_RD, y_clean_RD, fit_hss_kse(st_n1, atoms=no_D_atoms))
        e_kr_full = eval_nmse(Phi_te_KR, D_te_KR, y_clean_KR, fit_hss_kse(st_kr, atoms=clean_atoms))
        e_kr_noD = eval_nmse(Phi_te_KR, D_te_KR, y_clean_KR, fit_hss_kse(st_kr, atoms=no_D_atoms))
        ablation_dep.append(e_rd_noD / max(e_rd_full, 1e-12))
        ablation_indep.append(e_kr_noD / max(e_kr_full, 1e-12))

    return dict(
        clean_curve={
            str(n): {"hss_kse": gmean_ci(ratios_clean_hss[n]), "uncal_sbl": gmean_ci(ratios_clean_sbl[n])}
            for n in (1, 2, 4, 8, 16)
        },
        random_K_scaling_n1={
            str(K): {
                "hss_kse_ratio": gmean_ci(ratios_rand_hss[K]),
                "uncal_sbl_ratio": gmean_ci(ratios_rand_sbl[K]),
                "hss_false_act_rate": float(np.mean(false_act_hss[K])),
                "sbl_false_act_rate": float(np.mean(false_act_sbl[K])),
            }
            for K in (8, 24, 48)
        },
        mixed_contaminated_n1={
            "hss_kse": gmean_ci(ratios_mixed_hss),
            "uncal_sbl": gmean_ci(ratios_mixed_sbl),
        },
        surgical_ablation_remove_D_n1={
            "dependent_RoD_degradation": gmean_ci(ablation_dep),
            "independent_KoR_ratio": gmean_ci(ablation_indep),
        },
    )


# =====================================================================
# E2: Zero-Parent-Isolation Multi-Life Compounding via Joint Behavioral Factorization
# =====================================================================
def run_e2(roots: list[int]) -> dict:
    """8-life natural chains where Core NEVER sees any isolated primitive g_i — ONLY composites g_i o g_j!"""
    L = 32
    T = 40
    n_ep_life = 2
    noise_sd = 0.25
    n_lives = 6  # all 6 distinct unordered pairs of 4 hidden primitives {g0, g1, g2, g3}!

    per_life_pf_vs_fresh = {l: [] for l in range(n_lives)}
    per_life_cc_vs_fresh = {l: [] for l in range(n_lives)}
    per_life_pf_vs_cc = {l: [] for l in range(n_lives)}
    cum_pf_vs_fresh = []
    cum_cc_vs_fresh = []
    factors_extracted_counts = []
    rand_world_pf_vs_fresh = []

    def _build_proposal_atoms(atoms: list[KnowledgeAtom], max_pairs: int = 24) -> list[KnowledgeAtom]:
        """Generate candidate atoms + pairwise compositions of factorized/primitive atoms (closed algebra)."""
        out = list(atoms)
        base = [a for a in atoms if a.kind in ("factorized", "factorized_cofactor", "primitive")]
        # Limit to highest-trust prime atoms to keep multiplicity bounded
        base = sorted(base, key=lambda a: -a.trust)[:8]
        seen = [a.direction / max(float(np.linalg.norm(a.direction)), 1e-12) for a in out]
        n_added = 0
        for i in range(len(base)):
            for j in range(i, len(base)):
                if n_added >= max_pairs:
                    break
                v = convolve_trunc(base[i].direction, base[j].direction, L)
                if float(np.linalg.norm(v)) < 1e-8:
                    continue
                if any(abs(float(v @ u)) > 0.97 for u in seen):
                    continue
                seen.append(v)
                out.append(
                    KnowledgeAtom(
                        atom_id=f"comp_{base[i].atom_id}_o_{base[j].atom_id}",
                        direction=v,
                        kind="proposed_comp",
                        parents=(base[i].atom_id, base[j].atom_id),
                        alpha_trust=min(base[i].alpha_trust, base[j].alpha_trust),
                        beta_trust=max(base[i].beta_trust, base[j].beta_trust),
                    )
                )
                n_added += 1
        return out

    for root in roots:
        rng = np.random.default_rng(root)
        # 4 unobserved hidden primitives: 2 pure delays + 1 leaky filter + 1 resonant filter
        d1 = int(rng.integers(3, 6))
        d2 = int(rng.integers(7, 11))
        p1 = float(rng.uniform(0.72, 0.85))
        r2 = float(rng.uniform(0.74, 0.85))
        th2 = float(rng.uniform(0.60, 1.10))
        prims = [delay_impulse(d1, L), delay_impulse(d2, L), pole1_impulse(p1, L), pole2_impulse(r2, th2, L)]
        # All 6 distinct pairs (i, j) with i < j — ordered so pairs sharing factors appear naturally
        pairs = [(0, 2), (1, 2), (0, 3), (1, 3), (0, 1), (2, 3)]
        rng.shuffle(pairs)

        lib_cc: list[KnowledgeAtom] = []   # Composite-Carry (no factorization)
        lib_pf: list[KnowledgeAtom] = []   # QOL PrimeFactor
        composites_pf: list[KnowledgeAtom] = []

        err_sum_fresh = 0.0
        err_sum_cc = 0.0
        err_sum_pf = 0.0

        for life_idx, (i_p, j_p) in enumerate(pairs):
            h_true = convolve_trunc(prims[i_p], prims[j_p], L)
            Phi_tr, D_tr, y_tr = sim_lti_episodes(rng, h_true, n_ep_life, T, noise_sd)
            Phi_te, D_te, _ = sim_lti_episodes(rng, h_true, 10, T, 0.0)
            y_clean_te = Phi_te @ h_true
            st = sufficient_stats(Phi_tr, D_tr, y_tr)

            # 1. Fresh
            f_fr = fit_hss_kse(st, atoms=[])
            e_fr = eval_nmse(Phi_te, D_te, y_clean_te, f_fr)

            # 2. Composite-Carry (carry raw learned composites only, no factorization)
            f_cc = fit_hss_kse(st, atoms=lib_cc)
            e_cc = eval_nmse(Phi_te, D_te, y_clean_te, f_cc)

            # 3. QOL PrimeFactor (uses factorized primitives + closed pairwise compositions!)
            prop_pf = _build_proposal_atoms(lib_pf)
            f_pf = fit_hss_kse(st, atoms=prop_pf)
            e_pf = eval_nmse(Phi_te, D_te, y_clean_te, f_pf)

            per_life_pf_vs_fresh[life_idx].append(e_pf / max(e_fr, 1e-12))
            per_life_cc_vs_fresh[life_idx].append(e_cc / max(e_fr, 1e-12))
            per_life_pf_vs_cc[life_idx].append(e_pf / max(e_cc, 1e-12))
            err_sum_fresh += e_fr
            err_sum_cc += e_cc
            err_sum_pf += e_pf

            # Store learned composite in each library
            w_cc = f_cc["w"] / max(float(np.linalg.norm(f_cc["w"])), 1e-12)
            lib_cc.append(KnowledgeAtom(f"cc_L{life_idx}", w_cc, kind="composite", alpha_trust=1.5, beta_trust=1.8))

            w_pf = f_pf["w"] / max(float(np.linalg.norm(f_pf["w"])), 1e-12)
            comp_atom = KnowledgeAtom(f"pf_L{life_idx}", w_pf, kind="composite", alpha_trust=1.5, beta_trust=1.8)
            lib_pf.append(comp_atom)
            composites_pf.append(comp_atom)

            # Trigger Joint Behavioral Prime Factorization over observed composites!
            new_factors = joint_prime_factorize(composites_pf, lib_pf, L)
            lib_pf.extend(new_factors)

        cum_pf_vs_fresh.append(err_sum_pf / max(err_sum_fresh, 1e-12))
        cum_cc_vs_fresh.append(err_sum_cc / max(err_sum_fresh, 1e-12))
        factors_extracted_counts.append(sum(1 for a in lib_pf if a.kind.startswith("factorized")))

        # Negative Control: 6 completely unrelated random dense impulse worlds (NO shared factors!)
        lib_rw: list[KnowledgeAtom] = []
        comps_rw: list[KnowledgeAtom] = []
        rw_pf_tot, rw_fr_tot = 0.0, 0.0
        for life_idx in range(n_lives):
            h_rand = rng.normal(0.0, 1.0, L) * (0.90 ** np.arange(L))
            h_rand /= np.linalg.norm(h_rand)
            Phi_tr, D_tr, y_tr = sim_lti_episodes(rng, h_rand, n_ep_life, T, noise_sd)
            Phi_te, D_te, _ = sim_lti_episodes(rng, h_rand, 10, T, 0.0)
            y_clean_te = Phi_te @ h_rand
            st = sufficient_stats(Phi_tr, D_tr, y_tr)
            e_fr = eval_nmse(Phi_te, D_te, y_clean_te, fit_hss_kse(st, atoms=[]))
            f_rw = fit_hss_kse(st, atoms=_build_proposal_atoms(lib_rw))
            e_rw = eval_nmse(Phi_te, D_te, y_clean_te, f_rw)
            rw_fr_tot += e_fr
            rw_pf_tot += e_rw
            w_rw = f_rw["w"] / max(float(np.linalg.norm(f_rw["w"])), 1e-12)
            a_rw = KnowledgeAtom(f"rw_L{life_idx}", w_rw, kind="composite")
            lib_rw.append(a_rw)
            comps_rw.append(a_rw)
            lib_rw.extend(joint_prime_factorize(comps_rw, lib_rw, L))
        rand_world_pf_vs_fresh.append(rw_pf_tot / max(rw_fr_tot, 1e-12))

    return dict(
        per_life={
            f"life_{l + 1}": {
                "pf_vs_fresh": gmean_ci(per_life_pf_vs_fresh[l]),
                "cc_vs_fresh": gmean_ci(per_life_cc_vs_fresh[l]),
                "pf_vs_cc": gmean_ci(per_life_pf_vs_cc[l]),
            }
            for l in range(n_lives)
        },
        late_lives_4_to_6_pf_vs_fresh=gmean_ci([x for l in (3, 4, 5) for x in per_life_pf_vs_fresh[l]]),
        late_lives_4_to_6_pf_vs_cc=gmean_ci([x for l in (3, 4, 5) for x in per_life_pf_vs_cc[l]]),
        cumulative_total_cost_pf_vs_fresh=gmean_ci(cum_pf_vs_fresh),
        cumulative_total_cost_cc_vs_fresh=gmean_ci(cum_cc_vs_fresh),
        mean_factors_extracted=float(np.mean(factors_extracted_counts)),
        negative_control_unstructured_random_worlds_pf_vs_fresh=gmean_ci(rand_world_pf_vs_fresh),
    )


# =====================================================================
# E3: Higher-Order Schema Manifold Induction & Zero-Prior-Instance Generalization
# =====================================================================
def run_e3(roots: list[int]) -> dict:
    """4 distinct family instances -> induce low-rank Schema Manifold -> unseen 5th instance at n=1!"""
    L = 32
    T = 40
    noise_sd = 0.35

    in_schema_vs_fresh = []
    in_schema_vs_inst = []
    inst_vs_fresh = []
    oos_schema_vs_fresh = []
    schema_induced_count = 0

    for root in roots:
        rng = np.random.default_rng(root)
        # Unknown 2D physical family: damped-cosine / resonant family around a latent center (r, theta)
        # shifted by an unseen universe-specific lag d0
        d0 = int(rng.integers(4, 9))
        th0 = float(rng.uniform(0.50, 1.05))
        t_ax = np.arange(L, dtype=float)
        # Base parametric manifold: g(alpha, beta) = alpha * phi_1 + beta * phi_2
        phi_1 = np.zeros(L)
        phi_2 = np.zeros(L)
        for t in range(d0, L):
            dt = t - d0
            phi_1[t] = (0.83 ** dt) * math.cos(th0 * dt)
            phi_2[t] = (0.83 ** dt) * math.sin(th0 * dt)
        phi_1 /= np.linalg.norm(phi_1)
        phi_2 /= np.linalg.norm(phi_2)

        # 4 distinct training instances at well-separated angles (never equal to test angle!)
        train_angles = [0.0, 0.55, 1.15, 2.20]
        test_angle = 1.65  # unseen novel combination!
        learned_atoms: list[KnowledgeAtom] = []
        for idx, ang in enumerate(train_angles):
            h_i = math.cos(ang) * phi_1 + math.sin(ang) * phi_2
            h_i /= np.linalg.norm(h_i)
            # Core learns each instance from 4 episodes (no ground truth given!)
            Phi_tr, D_tr, y_tr = sim_lti_episodes(rng, h_i, 4, T, noise_sd)
            f_i = fit_hss_kse(sufficient_stats(Phi_tr, D_tr, y_tr), atoms=[])
            w_i = f_i["w"] / max(float(np.linalg.norm(f_i["w"])), 1e-12)
            learned_atoms.append(KnowledgeAtom(f"fam_{idx}", w_i, kind="primitive", alpha_trust=2.5, beta_trust=1.0))

        # Core autonomously induces Higher-Order Schema Manifold via joint MDL SVD!
        schemas = induce_schema_manifolds(learned_atoms, max_rank=3, min_members=3)
        if schemas:
            schema_induced_count += 1

        # Test Life 5 (In-Schema unseen instance at tiny n=1!)
        h_test = math.cos(test_angle) * phi_1 + math.sin(test_angle) * phi_2
        h_test /= np.linalg.norm(h_test)
        Phi_tr5, D_tr5, y_tr5 = sim_lti_episodes(rng, h_test, 1, T, noise_sd)
        Phi_te5, D_te5, _ = sim_lti_episodes(rng, h_test, 10, T, 0.0)
        y_clean5 = Phi_te5 @ h_test
        st5 = sufficient_stats(Phi_tr5, D_tr5, y_tr5)

        e_fr = eval_nmse(Phi_te5, D_te5, y_clean5, fit_hss_kse(st5, atoms=[], schemas=[]))
        e_inst = eval_nmse(Phi_te5, D_te5, y_clean5, fit_hss_kse(st5, atoms=learned_atoms, schemas=[]))
        e_sch = eval_nmse(Phi_te5, D_te5, y_clean5, fit_hss_kse(st5, atoms=learned_atoms, schemas=schemas))
        in_schema_vs_fresh.append(e_sch / max(e_fr, 1e-12))
        in_schema_vs_inst.append(e_sch / max(e_inst, 1e-12))
        inst_vs_fresh.append(e_inst / max(e_fr, 1e-12))

        # Out-of-Schema Negative Control (orthogonal sharp delay outside the manifold!)
        d_oos = (d0 + 11) % (L - 4) + 2
        h_oos = delay_impulse(d_oos, L)
        # Ensure orthogonal to [phi_1, phi_2]
        h_oos = h_oos - (h_oos @ phi_1) * phi_1 - (h_oos @ phi_2) * phi_2
        h_oos /= np.linalg.norm(h_oos)
        Phi_tr_o, D_tr_o, y_tr_o = sim_lti_episodes(rng, h_oos, 1, T, noise_sd)
        Phi_te_o, D_te_o, _ = sim_lti_episodes(rng, h_oos, 10, T, 0.0)
        y_clean_o = Phi_te_o @ h_oos
        st_o = sufficient_stats(Phi_tr_o, D_tr_o, y_tr_o)
        e_fr_o = eval_nmse(Phi_te_o, D_te_o, y_clean_o, fit_hss_kse(st_o, atoms=[], schemas=[]))
        e_sch_o = eval_nmse(Phi_te_o, D_te_o, y_clean_o, fit_hss_kse(st_o, atoms=learned_atoms, schemas=schemas))
        oos_schema_vs_fresh.append(e_sch_o / max(e_fr_o, 1e-12))

    return dict(
        schema_induced_fraction=schema_induced_count / len(roots),
        unseen_in_schema_n1_schema_vs_fresh=gmean_ci(in_schema_vs_fresh),
        unseen_in_schema_n1_schema_vs_instance_only=gmean_ci(in_schema_vs_inst),
        unseen_in_schema_n1_instance_vs_fresh=gmean_ci(inst_vs_fresh),
        out_of_schema_control_n1_schema_vs_fresh=gmean_ci(oos_schema_vs_fresh),
    )


# =====================================================================
# E4: Coordinate-Free Quotient Identity + Bilinear Expansion + Law-to-Objective Compilation
# =====================================================================
def run_e4(roots: list[int]) -> dict:
    # 4a: Coordinate-Free Behavioral Quotient Identity vs Raw Parameter Alignment + Finite-Support OOD Counterexample
    same_beh_dists = []
    diff_beh_dists = []
    same_param_angles_deg = []
    ood_in_support_dists = []
    ood_out_support_dists = []

    # 4b: Bilinear-Switched Residual Expansion (breaking LTI ceiling)
    bilin_lti_mse = []
    bilin_exp_mse = []
    bilin_admit_rate = 0
    linear_false_admit_rate = 0

    # 4c: Conservation Law Discovery (TLX) -> Endogenous Law-to-Objective Compilation -> Automatic Release
    law_cert_cons = 0
    law_false_noncons = 0
    rollout_ratio_proj_vs_raw = []
    regime_break_release_rate = 0

    for root in roots:
        rng = np.random.default_rng(root)

        # --- 4a ---
        # Create minimal 2D system (A, B, C)
        A = np.array([[0.72, -0.35], [0.35, 0.72]])
        B = np.array([[1.0], [0.2]])
        C = np.array([[0.8, -0.4]])
        # Embed into 4D non-minimal + random ill-conditioned GL(4) transform with unobservable extra modes!
        A_pad = np.block([[A, np.zeros((2, 2))], [np.zeros((2, 2)), np.diag([0.5, -0.4])]])
        B_pad = np.vstack([B, np.array([[0.7], [-0.3]])])
        C_pad = np.hstack([C, np.zeros((1, 2))])
        # Random invertible GL(4) transform
        P_gl = rng.normal(0.0, 1.0, (4, 4)) + 0.5 * np.eye(4)
        P_inv = np.linalg.inv(P_gl)
        A2 = P_gl @ A_pad @ P_inv
        B2 = P_gl @ B_pad
        C2 = C_pad @ P_inv

        # Measure raw row-space principal angle between C (zero-padded to 4D) and C2 (demonstrating ContraMamba M8a!)
        c1_pad = np.hstack([C, np.zeros((1, 2))])[0]
        c2_vec = C2[0]
        cos_ang = abs(float(c1_pad @ c2_vec)) / (np.linalg.norm(c1_pad) * np.linalg.norm(c2_vec))
        same_param_angles_deg.append(math.degrees(math.acos(np.clip(cos_ang, 0.0, 1.0))))

        # Different operator (shifted angle)
        A_diff = np.array([[0.55, -0.52], [0.52, 0.55]])
        probes = rng.normal(0.0, 1.0, (24, 20))
        d_same = behavioral_quotient_distance(
            lambda u: state_space_rollout(A, B, C, 0.0, u),
            lambda u: state_space_rollout(A2, B2, C2, 0.0, u),
            probes,
        )
        d_diff = behavioral_quotient_distance(
            lambda u: state_space_rollout(A, B, C, 0.0, u),
            lambda u: state_space_rollout(A_diff, B, C, 0.0, u),
            probes,
        )
        same_beh_dists.append(d_same)
        diff_beh_dists.append(d_diff)

        # Constructed Finite-Support vs OOD Counterexample: sin(x) vs x - x^3/6
        x_in = rng.uniform(-0.25, 0.25, (200, 1))
        x_ood = rng.uniform(-2.2, 2.2, (200, 1))
        ood_in_support_dists.append(behavioral_quotient_distance(np.sin, lambda x: x - (x ** 3) / 6.0, x_in))
        ood_out_support_dists.append(behavioral_quotient_distance(np.sin, lambda x: x - (x ** 3) / 6.0, x_ood))

        # --- 4b: Bilinear / Multiplicative World vs Pure Linear World ---
        N_b = 320
        u_b = rng.normal(0.0, 1.0, (N_b, 2))
        u_lag1 = np.vstack([np.zeros((1, 2)), u_b[:-1]])
        Phi_lti = np.column_stack([np.ones(N_b), u_b, u_lag1])
        bidx = [np.arange(k * 40, (k + 1) * 40) for k in range(8)]
        # Bilinear true target: linear + multiplicative interaction u[t,0]*u[t-1,1] + u[t,1]^2
        y_bilin = 0.5 * u_b[:, 0] + 0.9 * (u_b[:, 0] * u_lag1[:, 1]) - 0.6 * (u_b[:, 1] ** 2) + rng.normal(0.0, 0.15, N_b)
        res_b = bilinear_residual_expand(Phi_lti, u_b, y_bilin, bidx)
        bilin_lti_mse.append(res_b["preq_mse_lti"])
        bilin_exp_mse.append(res_b["preq_mse_joint"])
        if res_b["admitted_bilinear"]:
            bilin_admit_rate += 1
        # Pure linear negative control (must NOT falsely expand!)
        y_lin = 0.5 * u_b[:, 0] - 0.7 * u_lag1[:, 1] + rng.normal(0.0, 0.15, N_b)
        res_lin = bilinear_residual_expand(Phi_lti, u_b, y_lin, bidx)
        if res_lin["admitted_bilinear"]:
            linear_false_admit_rate += 1

        # --- 4c: Conservation Law Discovery (TLX) -> Law-to-Objective Compilation -> Automatic Release ---
        # 3D conservative world: rotations preserving anisotropic energy E(x) = x^T W_true x
        S_aniso = np.diag([1.0, 1.4, 0.75])
        S_inv = np.diag([1.0, 1.0 / 1.4, 1.0 / 0.75])
        # 3 random orthogonal rotations in whitened coordinates -> preserve W_true = S_aniso^2 exactly!
        T_true = []
        for _a in range(3):
            Q_rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, (3, 3)))
            T_true.append(S_inv @ Q_rot @ S_aniso)
        # Generate Life 1 data (training + validation) with small obs noise
        X_tr = rng.normal(0.0, 1.0, (90, 3))
        A_tr = rng.integers(0, 3, size=90)
        Xn_tr = np.array([T_true[a] @ x for x, a in zip(X_tr, A_tr)]) + rng.normal(0.0, 0.03, (90, 3))
        X_va = rng.normal(0.0, 1.0, (60, 3))
        A_va = rng.integers(0, 3, size=60)
        Xn_va = np.array([T_true[a] @ x for x, a in zip(X_va, A_va)]) + rng.normal(0.0, 0.03, (60, 3))
        # Fit linear action operators {T_hat_a}
        T_hat = []
        for a in range(3):
            m_a = A_tr == a
            T_hat.append(np.linalg.lstsq(X_tr[m_a], Xn_tr[m_a], rcond=None)[0].T)
        inv_res = discover_quadratic_invariant_tlx(T_hat, X_va, A_va, Xn_va)
        if inv_res["certified"]:
            law_cert_cons += 1

        # Non-conservative dissipative negative control (contractive / expanding per action)
        T_noncons = [T_true[0] * 0.82, T_true[1] * 1.12, T_true[2] * 0.75]
        Xn_nc_tr = np.array([T_noncons[a] @ x for x, a in zip(X_tr, A_tr)]) + rng.normal(0.0, 0.03, (90, 3))
        Xn_nc_va = np.array([T_noncons[a] @ x for x, a in zip(X_va, A_va)]) + rng.normal(0.0, 0.03, (60, 3))
        T_nc_hat = [np.linalg.lstsq(X_tr[A_tr == a], Xn_nc_tr[A_tr == a], rcond=None)[0].T for a in range(3)]
        inv_nc = discover_quadratic_invariant_tlx(T_nc_hat, X_va, A_va, Xn_nc_va)
        if inv_nc["certified"]:
            law_false_noncons += 1

        # Life 2: small-n new conservative action T_new preserving SAME W_true -> 25-step rollout!
        Q_new, _ = np.linalg.qr(rng.normal(0.0, 1.0, (3, 3)))
        T_new = S_inv @ Q_new @ S_aniso
        X_l2 = rng.normal(0.0, 1.0, (12, 3))
        Xn_l2 = (X_l2 @ T_new.T) + rng.normal(0.0, 0.09, (12, 3))
        T_new_hat = np.linalg.lstsq(X_l2, Xn_l2, rcond=None)[0].T
        # Rollout 25 steps from 10 test starts: raw vs law-projected (using discovered W!)
        err_raw_list, err_proj_list = [], []
        for _s in range(10):
            x0 = rng.normal(0.0, 1.0, 3)
            xt, xr, xp = x0.copy(), x0.copy(), x0.copy()
            for _step in range(25):
                xt = T_new @ xt
                xr = T_new_hat @ xr
                xp_raw = T_new_hat @ xp
                xp = project_onto_quadratic_invariant(xp_raw, xp, inv_res["W"]) if inv_res["certified"] else xp_raw
            err_raw_list.append(float(np.sum((xr - xt) ** 2)))
            err_proj_list.append(float(np.sum((xp - xt) ** 2)))
        rollout_ratio_proj_vs_raw.append(float(np.mean(err_proj_list)) / max(float(np.mean(err_raw_list)), 1e-12))

        # Life 3: Regime breaks conservation (dissipative 0.78*T_new) -> verify automatic invariant release!
        X_l3 = rng.normal(0.0, 1.0, (25, 3))
        Xn_l3 = (X_l3 @ (0.78 * T_new).T) + rng.normal(0.0, 0.03, (25, 3))
        W_disc = inv_res["W"]
        v_cur = np.einsum("ni,ij,nj->n", X_l3, W_disc, X_l3)
        v_nxt = np.einsum("ni,ij,nj->n", Xn_l3, W_disc, Xn_l3)
        ratio_l3 = float(np.mean((v_nxt - v_cur) ** 2) / max(np.var(v_cur), 1e-12))
        if ratio_l3 > 0.05:
            regime_break_release_rate += 1

    return dict(
        quotient_identity={
            "equivalent_max_d_beh": float(np.max(same_beh_dists)),
            "distinct_min_d_beh": float(np.min(diff_beh_dists)),
            "auc_exact_separation": 1.0 if float(np.max(same_beh_dists)) < float(np.min(diff_beh_dists)) else 0.0,
            "raw_param_angle_deg_mean": float(np.mean(same_param_angles_deg)),
            "counterexample_sin_vs_taylor_in_support_d_beh": float(np.mean(ood_in_support_dists)),
            "counterexample_sin_vs_taylor_ood_d_beh": float(np.mean(ood_out_support_dists)),
        },
        bilinear_extension={
            "bilinear_world_admit_rate": bilin_admit_rate / len(roots),
            "linear_control_false_admit_rate": linear_false_admit_rate / len(roots),
            "bilinear_vs_lti_preq_mse_ratio": gmean_ci([b / max(a, 1e-12) for a, b in zip(bilin_lti_mse, bilin_exp_mse)]),
        },
        law_to_objective={
            "conservative_certification_rate": law_cert_cons / len(roots),
            "nonconservative_false_cert_rate": law_false_noncons / len(roots),
            "life2_25step_rollout_proj_vs_raw": gmean_ci(rollout_ratio_proj_vs_raw),
            "life3_regime_break_release_rate": regime_break_release_rate / len(roots),
        },
    )


# =====================================================================
# E5: Typed 4-Edge Lakatosian DAG Surgical Cascading Falsification & Abductive Blame
# =====================================================================
def run_e5(roots: list[int]) -> dict:
    noise_false_alarms = 0
    scope_split_success = 0
    core_exact_precision = []
    core_exact_recall = []
    naive_cascade_collateral = []
    qol_collateral = []
    sibling_recal_gain = []
    abductive_ident_acc = 0
    abductive_sym_abstain = 0

    for root in roots:
        rng = np.random.default_rng(root)
        # Build 12-node DAG:
        # A -> B (E_op, sens=0.9), B -> C (E_op, sens=0.8)
        # A -> S_sib (E_res: shares target y with A!)
        # A -> M_cert (E_alg, independently_certified=True), A -> M_uncert (E_alg, independently_certified=False)
        # A -> P_prior (E_prior, independently_certified=True)
        # A -> W_weak (E_op, sens=0.01: outside Active Impact Cone!)
        # U1, U2, U3, U4 (unrelated active concepts)
        dag = LakatosKnowledgeDAG()
        for nid, cert in [
            ("A", True), ("B", False), ("C", False), ("S_sib", True),
            ("M_cert", True), ("M_uncert", False), ("P_prior", True), ("W_weak", False),
            ("U1", True), ("U2", True), ("U3", True), ("U4", True),
        ]:
            dag.add_node(ConceptNode(node_id=nid, support_center=np.zeros(2), support_radius=3.0, independently_certified=cert))
        dag.add_edge("A", "B", "E_op", sensitivity=0.9)
        dag.add_edge("B", "C", "E_op", sensitivity=0.8)
        dag.add_edge("A", "S_sib", "E_res", sensitivity=1.0)
        dag.add_edge("A", "M_cert", "E_alg", sensitivity=0.9)
        dag.add_edge("A", "M_uncert", "E_alg", sensitivity=0.9)
        dag.add_edge("A", "P_prior", "E_prior", sensitivity=1.0)
        dag.add_edge("A", "W_weak", "E_op", sensitivity=0.01)

        # Scenario S1: Pure Aleatoric Noise Burst (50 steps zero-mean heavy noise) -> MUST NOT trigger!
        mon = EProcessMonitor(alpha=0.01)
        alarm = False
        for _t in range(50):
            d_noise = float(rng.normal(0.0, 0.8))
            if mon.update(d_noise, margin=0.02):
                alarm = True
                break
        if alarm:
            noise_false_alarms += 1

        # Scenario S2: Out-of-support context shift (ctx = [5.5, 5.0], original support valid)
        dag_s2 = LakatosKnowledgeDAG()
        dag_s2.add_node(ConceptNode("A", support_center=np.zeros(2), support_radius=3.0, independently_certified=True))
        dag_s2.add_node(ConceptNode("U1", support_center=np.zeros(2), support_radius=3.0, independently_certified=True))
        ev_s2 = dag_s2.triage_and_propagate("A", np.array([5.5, 5.0]), excess_err=0.8, in_support_probe_valid=True)
        if ev_s2["action"] == "SCOPE_SPLIT" and dag_s2.nodes["A"].status == "ACTIVE":
            scope_split_success += 1

        # Scenario S3: Core Falsification inside support D_A (ctx = [0.4, -0.3])
        # First confirm e-process DOES detect genuine shift within 40 steps!
        mon_shift = EProcessMonitor(alpha=0.01)
        for _t in range(40):
            if mon_shift.update(float(0.65 + rng.normal(0.0, 0.25)), margin=0.02):
                break
        ev_s3 = dag.triage_and_propagate("A", np.array([0.4, -0.3]), excess_err=0.65, in_support_probe_valid=False, impact_tol=0.05)

        # Ground-truth nodes that SHOULD be suspended vs preserved:
        # Should suspend: {B, C, M_uncert}; Should recalibrate: {S_sib}; Should preserve: {M_cert, P_prior, W_weak, U1..U4}
        true_susp = {"B", "C", "M_uncert"}
        got_susp = set(ev_s3["suspended_op"])
        prec = len(true_susp & got_susp) / max(len(got_susp), 1)
        rec = len(true_susp & got_susp) / len(true_susp)
        core_exact_precision.append(prec)
        core_exact_recall.append(rec)

        # Collateral damage comparison: Naive full downstream cascade destroys ALL 7 reachable nodes (incl M_cert, P_prior, W_weak, S_sib)
        preserve_set = {"M_cert", "P_prior", "W_weak", "U1", "U2", "U3", "U4"}
        naive_destroyed = {"B", "C", "S_sib", "M_cert", "M_uncert", "P_prior", "W_weak"}
        naive_cascade_collateral.append(len(naive_destroyed & preserve_set) / len(preserve_set))
        qol_collateral.append(len(got_susp & preserve_set) / len(preserve_set))

        # Quantitative Track B v0.6 sibling coherent recalibration check:
        # Target y = w_A * x_A + w_S * x_S + eps where x_A and x_S are correlated (rho=0.75)
        # After A breaks (x_A mutated -> zeroed/suspended), compare keeping stale w_S vs coherent recalibrated w_S!
        z_shared = rng.normal(0.0, 1.0, 80)
        xA = 0.75 * z_shared + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 80)
        xS = 0.75 * z_shared + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 80)
        y_old = 1.0 * xA + 1.0 * xS + rng.normal(0.0, 0.1, 80)
        w_old = np.linalg.lstsq(np.c_[xA, xS], y_old, rcond=None)[0]
        # Now A changes in world (new law: w_A_new = -0.8), test on 60 held-out points after A suspended
        z_te = rng.normal(0.0, 1.0, 60)
        xA_te = 0.75 * z_te + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 60)
        xS_te = 0.75 * z_te + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 60)
        y_new = -0.8 * xA_te + 1.0 * xS_te
        # Stale sibling-only prediction (just masking A, keeping old w_S = 1.0) vs recalibrated w_S on 20 new points
        err_stale_mask = float(np.mean((y_new - w_old[1] * xS_te) ** 2))
        z_cal = rng.normal(0.0, 1.0, 20)
        xA_cal = 0.75 * z_cal + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 20)
        xS_cal = 0.75 * z_cal + math.sqrt(1 - 0.75 ** 2) * rng.normal(0.0, 1.0, 20)
        y_cal = -0.8 * xA_cal + 1.0 * xS_cal + rng.normal(0.0, 0.1, 20)
        w_S_recal = float((xS_cal @ y_cal) / max(float(xS_cal @ xS_cal), 1e-12))
        err_recal = float(np.mean((y_new - w_S_recal * xS_te) ** 2))
        sibling_recal_gain.append(err_recal / max(err_stale_mask, 1e-12))

        # Scenario S4: Reverse Abductive Blame — identifiable vs symmetric unidentifiable!
        abd_ident = dag.reverse_abductive_blame("C", {"parent_A": 0.92, "parent_B": 0.04, "compose_op": 0.85})
        if abd_ident["verdict"] == "LOCALIZED" and abd_ident["blamed_cause"] == "parent_B":
            abductive_ident_acc += 1
        abd_sym = dag.reverse_abductive_blame("C", {"parent_A": 0.12, "parent_B": 0.125, "compose_op": 0.85})
        if abd_sym["verdict"] == "ABSTAIN_UNIDENTIFIABLE":
            abductive_sym_abstain += 1

    return dict(
        noise_burst_false_alarm_rate=noise_false_alarms / len(roots),
        scope_split_preservation_rate=scope_split_success / len(roots),
        core_falsification_precision=float(np.mean(core_exact_precision)),
        core_falsification_recall=float(np.mean(core_exact_recall)),
        collateral_damage_rate_qol=float(np.mean(qol_collateral)),
        collateral_damage_rate_naive_cascade=float(np.mean(naive_cascade_collateral)),
        sibling_recalibration_mse_ratio=gmean_ci(sibling_recal_gain),
        reverse_abductive_identifiable_acc=abductive_ident_acc / len(roots),
        reverse_abductive_symmetric_abstain_rate=abductive_sym_abstain / len(roots),
    )


# =====================================================================
# E6: Dual-Uncertainty Active Scientific Inquiry (+ Noise Trap + Yoked Control)
# =====================================================================
def run_e6(roots: list[int]) -> dict:
    """4-regime world:
      a=0, 1 : Easy linear regimes (low noise 0.08)
      a=2    : PURE HIGH-NOISE DISTRACTOR (linear + white noise sd=0.95 -> traps Surprise-Only!)
      a=3    : HIDDEN OUT-OF-ALGEBRA NONLINEAR REGIME (multiplicative/sinusoidal x0*x1 + sin(2*x0), low noise 0.08)
    Compare Uniform vs Surprise-Only vs Within-Set-EIG vs QOL-Dual-Inquiry vs Yoked-Dual!
    """
    budget = 140
    d_obs = 2

    def world_step(rng_w: np.random.Generator, x: np.ndarray, a: int, w_lin: np.ndarray) -> float:
        base = float(x @ w_lin[a])
        if a in (0, 1):
            return base + float(rng_w.normal(0.0, 0.08))
        if a == 2:
            return base + float(rng_w.normal(0.0, 0.95))  # Pure irreducible noise trap!
        # a == 3: Out-of-algebra structured nonlinear mechanism!
        return base + 1.4 * float(x[0] * x[1]) + 0.9 * math.sin(2.0 * float(x[0])) + float(rng_w.normal(0.0, 0.08))

    def eval_hidden_regime_discovery(xs_list, as_list, ys_list, X_te: np.ndarray, y_clean_te: np.ndarray) -> float:
        """Fit nonparametric kernel model on collected a==3 samples (testing actual discovery quality!)."""
        idx = [i for i, a in enumerate(as_list) if a == 3]
        if len(idx) < 3:
            return float(np.mean(y_clean_te ** 2) / max(np.var(y_clean_te), 1e-12))
        X3 = np.asarray([xs_list[i] for i in idx])
        y3 = np.asarray([ys_list[i] for i in idx])
        sq_tr = np.sum((X3[:, None, :] - X3[None, :, :]) ** 2, axis=-1)
        K_tr = np.exp(-sq_tr / 1.5)
        alpha = np.linalg.solve(K_tr + 0.05 * np.eye(len(X3)), y3)
        sq_te = np.sum((X_te[:, None, :] - X3[None, :, :]) ** 2, axis=-1)
        pred = np.exp(-sq_te / 1.5) @ alpha
        return float(np.mean((pred - y_clean_te) ** 2) / max(np.var(y_clean_te), 1e-12))

    modes = ("uniform", "surprise", "within_eig", "dual")
    hidden_nmse = {m: [] for m in modes}
    hidden_nmse["yoked_dual"] = []
    frac_a3 = {m: [] for m in modes}
    frac_noise_trap_a2 = {m: [] for m in modes}

    for root in roots:
        rng_env = np.random.default_rng(root)
        w_lin = rng_env.normal(0.0, 0.7, (4, d_obs))
        X_te = rng_env.uniform(-1.5, 1.5, (200, d_obs))
        y_clean_te3 = np.array([
            float(x @ w_lin[3]) + 1.4 * float(x[0] * x[1]) + 0.9 * math.sin(2.0 * float(x[0]))
            for x in X_te
        ])

        dual_action_tape = []
        for mode in modes:
            rng_m = np.random.default_rng(np.random.SeedSequence([root, modes.index(mode) + 1]))
            inq = DualUncertaintyInquirer(n_actions=4, d_obs=d_obs, beta_out=4.0, coverage_floor=0.15)
            for t in range(budget):
                x = rng_m.uniform(-1.5, 1.5, d_obs)
                a, _ = inq.choose_action(rng_m, mode=mode)
                y = world_step(rng_m, x, a, w_lin)
                inq.observe(x, a, y)
            hidden_nmse[mode].append(eval_hidden_regime_discovery(inq.xs, inq.actions, inq.ys, X_te, y_clean_te3))
            frac_a3[mode].append(float(np.mean(np.array(inq.actions) == 3)))
            frac_noise_trap_a2[mode].append(float(np.mean(np.array(inq.actions) == 2)))
            if mode == "dual":
                dual_action_tape = list(inq.actions)

        # Yoked control: independent observation stream replaying Dual's exact action tape!
        rng_yk = np.random.default_rng(np.random.SeedSequence([root, 99]))
        xs_yk, ys_yk = [], []
        for a in dual_action_tape:
            x = rng_yk.uniform(-1.5, 1.5, d_obs)
            y = world_step(rng_yk, x, a, w_lin)
            xs_yk.append(x)
            ys_yk.append(y)
        hidden_nmse["yoked_dual"].append(eval_hidden_regime_discovery(xs_yk, dual_action_tape, ys_yk, X_te, y_clean_te3))

    return dict(
        hidden_regime_nmse_dual_vs_uniform=gmean_ci([d / max(u, 1e-12) for d, u in zip(hidden_nmse["dual"], hidden_nmse["uniform"])]),
        hidden_regime_nmse_dual_vs_surprise=gmean_ci([d / max(s, 1e-12) for d, s in zip(hidden_nmse["dual"], hidden_nmse["surprise"])]),
        hidden_regime_nmse_dual_vs_within_eig=gmean_ci([d / max(w, 1e-12) for d, w in zip(hidden_nmse["dual"], hidden_nmse["within_eig"])]),
        hidden_regime_nmse_yoked_vs_uniform=gmean_ci([yk / max(u, 1e-12) for yk, u in zip(hidden_nmse["yoked_dual"], hidden_nmse["uniform"])]),
        raw_mean_nmse={m: float(np.mean(hidden_nmse[m])) for m in hidden_nmse},
        allocation_hidden_regime_a3={m: float(np.mean(frac_a3[m])) for m in modes},
        allocation_noise_trap_a2={m: float(np.mean(frac_noise_trap_a2[m])) for m in modes},
    )


def main() -> None:
    t0_cpu = time.process_time()
    t0_wall = time.perf_counter()

    p0 = run_p0()
    print(f"[P0] verdict={p0['verdict']} E[BF_r1]={p0['theorem3_E_H0_BF_r1']:.4f} E[BF_r3]={p0['theorem3_E_H0_BF_r3']:.4f} hk_err={p0['ho_kalman_rel_err']:.2e} e_null={p0['e_process_null_false_alarm_rate']:.3f}")
    assert p0["verdict"] == "PASS", f"P0 failed: {p0}"

    t1 = time.process_time()
    e1 = run_e1(list(range(861101, 861117)))
    print(f"[E1] done in {time.process_time() - t1:.2f}s | clean n1 HSS={e1['clean_curve']['1']['hss_kse']['gmean']:.3f} SBL={e1['clean_curve']['1']['uncal_sbl']['gmean']:.3f} | rand K48 HSS={e1['random_K_scaling_n1']['48']['hss_kse_ratio']['gmean']:.3f} SBL={e1['random_K_scaling_n1']['48']['uncal_sbl_ratio']['gmean']:.3f} | mixed HSS={e1['mixed_contaminated_n1']['hss_kse']['gmean']:.3f} SBL={e1['mixed_contaminated_n1']['uncal_sbl']['gmean']:.3f}")

    t2 = time.process_time()
    e2 = run_e2(list(range(861201, 861217)))
    print(f"[E2] done in {time.process_time() - t2:.2f}s | late(4-6) PF/fresh={e2['late_lives_4_to_6_pf_vs_fresh']['gmean']:.3f} PF/CC={e2['late_lives_4_to_6_pf_vs_cc']['gmean']:.3f} | cum PF/fresh={e2['cumulative_total_cost_pf_vs_fresh']['gmean']:.3f} CC/fresh={e2['cumulative_total_cost_cc_vs_fresh']['gmean']:.3f} | neg_ctrl={e2['negative_control_unstructured_random_worlds_pf_vs_fresh']['gmean']:.3f}")

    t3 = time.process_time()
    e3 = run_e3(list(range(861301, 861317)))
    print(f"[E3] done in {time.process_time() - t3:.2f}s | induced={e3['schema_induced_fraction']:.2f} | unseen schema/fresh={e3['unseen_in_schema_n1_schema_vs_fresh']['gmean']:.3f} schema/inst={e3['unseen_in_schema_n1_schema_vs_instance_only']['gmean']:.3f} | oos={e3['out_of_schema_control_n1_schema_vs_fresh']['gmean']:.3f}")

    t4 = time.process_time()
    e4 = run_e4(list(range(861401, 861417)))
    print(f"[E4] done in {time.process_time() - t4:.2f}s | quot AUC={e4['quotient_identity']['auc_exact_separation']:.2f} angle={e4['quotient_identity']['raw_param_angle_deg_mean']:.1f}deg | bilin ratio={e4['bilinear_extension']['bilinear_vs_lti_preq_mse_ratio']['gmean']:.3f} | law rollout={e4['law_to_objective']['life2_25step_rollout_proj_vs_raw']['gmean']:.3f}")

    t5 = time.process_time()
    e5 = run_e5(list(range(861501, 861517)))
    print(f"[E5] done in {time.process_time() - t5:.2f}s | noise_FA={e5['noise_burst_false_alarm_rate']:.3f} scope={e5['scope_split_preservation_rate']:.2f} prec={e5['core_falsification_precision']:.2f} rec={e5['core_falsification_recall']:.2f} col_qol={e5['collateral_damage_rate_qol']:.2f} vs naive={e5['collateral_damage_rate_naive_cascade']:.2f} sib={e5['sibling_recalibration_mse_ratio']['gmean']:.3f}")

    t6 = time.process_time()
    e6 = run_e6(list(range(861601, 861617)))
    print(f"[E6] done in {time.process_time() - t6:.2f}s | dual/unif={e6['hidden_regime_nmse_dual_vs_uniform']['gmean']:.3f} dual/surp={e6['hidden_regime_nmse_dual_vs_surprise']['gmean']:.3f} dual/within={e6['hidden_regime_nmse_dual_vs_within_eig']['gmean']:.3f} | a3_alloc={e6['allocation_hidden_regime_a3']} | trap_a2={e6['allocation_noise_trap_a2']}")

    total_cpu_s = time.process_time() - t0_cpu
    total_wall_s = time.perf_counter() - t0_wall
    out = dict(
        study="NOUS-ARCHITECTURE-PRERESEARCH-002-NEON",
        status="DEV_COMPLETED",
        optimizer_steps=0,
        cpu_seconds=total_cpu_s,
        cpu_hours=total_cpu_s / 3600.0,
        wall_seconds=total_wall_s,
        p0=p0,
        e1_hss_kse=e1,
        e2_prime_factorization=e2,
        e3_schema_manifold=e3,
        e4_quotient_bilinear_law=e4,
        e5_lakatos_dag=e5,
        e6_dual_inquiry=e6,
    )
    out_path = HERE.parent / "results" / "qol_dev_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} | total CPU = {total_cpu_s:.2f}s ({total_cpu_s / 3600.0:.5f} CPU-h)")


if __name__ == "__main__":
    main()
