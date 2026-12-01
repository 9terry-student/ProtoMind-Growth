"""NOUS-HFC Revision 2 Minimal Prototype & Adversarial DEV Verification Suite (R2-P0 + R2-V1..V6).

Strictly non-gradient closed-form CPU verification (0 gradient steps, 1 thread, DEV seeds 865001-865699).
Preserves ALL Rev 0, Rev 1, and Opus R013 files completely untouched.
Core package `hfc` NEVER imports this harness, world generators, evaluator metrics, or torch.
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

from hfc import (
    hilbert_seminorm,
    unit_chordal_metric,
    fit_marginal_hss_subspace,
    BoundedAffineEProcess,
    CatoniEProcess,
    merge_e_values_provenance_aware,
    forward_prequential_code_nats,
    counterfactual_forward_credit,
    ConceptCell,
    fit_repr_linear_cell,
    fit_state_dyn_cell,
    fit_event_latch_cell,
    fit_bilinear_rel_cell,
    fit_shared_action_causal_jepa,
    encode_shared_jepa,
    FunctionalKnowledgePacket,
    federated_ingest_evidence_gated,
    naive_fedavg_linear,
    naive_fedproto_latent_avg,
    uncalibrated_feddf_distill,
    NOUSHFCore,
    compile_composite_specialist_from_peers,
    ComputeMatchedFixedMoE,
    DistributedFalsificationDAG,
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


def nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2) / max(float(np.var(y_true)), 1e-12))


def sim_unlabeled_mixed_world(
    rng: np.random.Generator,
    T: int,
    Q_mix: np.ndarray,
    A_mats: list[np.ndarray],
    B_vecs: list[np.ndarray],
    n_actions: int = 4,
    mode: str = "compositional",
    noise_sd: float = 0.25,
) -> dict:
    """Unlabeled 14D scrambled world: 3D controllable + 1D coupled passive + 5D slow distractors + 5D noise."""
    s = np.zeros((T + 1, 4))
    d = np.zeros((T + 1, 5))
    a_seq = rng.integers(0, n_actions, size=T)
    s[0] = rng.normal(0, 0.5, 4)
    d[0] = rng.normal(0, 1.3, 5)
    for t in range(T):
        act = a_seq[t]
        s_next = A_mats[act] @ s[t, :3] + B_vecs[act] + rng.normal(0, 0.12, 3)
        # Passive coupled latent s[t, 3] modulates s_next[1]
        s_next[1] += 0.45 * s[t, 3] * s[t, 0]
        s[t + 1, :3] = np.clip(s_next, -4.0, 4.0)
        s[t + 1, 3] = 0.72 * s[t, 3] + rng.normal(0, 0.55)
        # Slow persistent distractors (rho = 0.985, PR001 V6a trap!)
        d[t + 1] = 0.985 * d[t] + rng.normal(0, 0.22, 5)
    eta = rng.normal(0, 0.35, (T + 1, 5))
    raw = np.hstack([s, d, eta])
    obs = raw @ Q_mix.T

    # Target y_t (strictly from hidden causal states s[:T], never from distractors d!)
    s0, s1, s2, s3 = s[:T, 0], s[:T, 1], s[:T, 2], s[:T, 3]
    if mode == "homogeneous_linear":
        y_clean = 1.1 * s0 - 0.8 * s1 + 0.6 * s2
    elif mode == "compositional":
        # Smooth linear + multiplicative product + event-gated persistent state latch (R013-X y4 target!)
        latch = np.zeros(T)
        st = 0.0
        tau_true = float(np.quantile(s0, 0.72))
        for t in range(T):
            if s0[t] > tau_true:
                st = float(s1[t])
            else:
                st = 0.93 * st
            latch[t] = st
        y_clean = 0.7 * s0 - 0.5 * s2 + 0.95 * (s0 * s1) + 1.25 * latch
    else:
        raise ValueError(mode)

    y_obs = y_clean + rng.normal(0, noise_sd, T)
    return dict(obs=obs, actions=a_seq, s_true=s[:T], y_obs=y_obs, y_clean=y_clean)


def make_world_params(rng: np.random.Generator, D: int = 14, n_actions: int = 4):
    Q_mix, _ = np.linalg.qr(rng.normal(0, 1.0, (D, D)))
    A_mats = []
    B_vecs = []
    for k in range(n_actions):
        ang = 0.35 + 0.55 * k
        c, sn = math.cos(ang), math.sin(ang)
        A = np.array([
            [0.62 * c, -0.62 * sn, 0.0],
            [0.62 * sn, 0.62 * c, 0.12],
            [0.0, -0.10, 0.55 + 0.07 * k],
        ])
        A_mats.append(A)
        B_vecs.append(rng.normal(0, 0.95, 3))
    return Q_mix, A_mats, B_vecs


# =====================================================================
# R2-P0: Static Isolation + 3 Exact Mathematical Counterexamples
# =====================================================================
def run_r2_p0() -> dict:
    hdir = HERE / "hfc"
    forbidden = ("run_rev2", "world", "evaluator", "torch")
    violations = []
    hashes = {}
    for pyf in sorted(hdir.glob("*.py")):
        hashes[pyf.name] = sha256_file(pyf)
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    if any(f in s.lower() for f in forbidden):
                        violations.append(f"{pyf.name}: {s}")

    # Counterexample 1: FedAvg & FedProto collapse under opposite/orthogonal local coordinate frames R in O(d)!
    rng1 = np.random.default_rng(865001)
    X_tr = rng1.normal(0, 1.0, (200, 4))
    X_val = rng1.normal(0, 1.0, (80, 4))
    X_te = rng1.normal(0, 1.0, (120, 4))
    w_true = np.array([1.2, -0.9, 0.7, -0.4])
    y_tr = X_tr @ w_true + rng1.normal(0, 0.1, 200)
    y_val = X_val @ w_true + rng1.normal(0, 0.1, 80)
    y_te_clean = X_te @ w_true

    c1 = fit_repr_linear_cell("c1", X_tr, y_tr, latent_dim=4)
    c2 = fit_repr_linear_cell("c2", X_tr, y_tr, latent_dim=4)
    # Apply exact sign-flip coordinate symmetry R = -I to c2 (same exact functional behavior!)
    c2.encoder_W = -c2.encoder_W
    c2.readout_w = -c2.readout_w
    beh_diff_before = hilbert_seminorm(c1.predict_sequence(X_te), c2.predict_sequence(X_te))

    pred_fedavg = naive_fedavg_linear([c1, c2], X_te)
    pred_fedproto = naive_fedproto_latent_avg([c1, c2], X_tr, y_tr, X_te)
    nmse_fedavg = nmse(y_te_clean, pred_fedavg)
    nmse_fedproto = nmse(y_te_clean, pred_fedproto)
    # Coordinate-free FKP exchange: receiver with tiny local sample (n=8) ingests c2's behavioral packet!
    pkt_tr = [FunctionalKnowledgePacket.from_cell(c2, X_tr[:8])]
    pkt_val = [FunctionalKnowledgePacket.from_cell(c2, X_val[:20])]
    pkt_te = [FunctionalKnowledgePacket.from_cell(c2, X_te)]
    res_fkp = federated_ingest_evidence_gated(X_tr[:8], y_tr[:8], X_val[:20], y_val[:20], X_te, pkt_tr, pkt_val, pkt_te)
    nmse_fkp = nmse(y_te_clean, res_fkp["pred_te"])

    # Counterexample 2: Correlated Experience Double-Counting (M=6 learners on SAME null stream, alpha=0.05)
    # Naive Product E-Merging explodes FA >> 0.05; Vovk-Wang Arithmetic E-Merging stays strictly <= 0.05!
    rng2 = np.random.default_rng(865002)
    fa_prod = fa_vw = 0
    n_trials = 200
    M = 6
    for _ in range(n_trials):
        procs = [BoundedAffineEProcess(bound_B=3.0, alpha=0.05) for _ in range(M)]
        hit_p = hit_v = False
        for step in range(120):
            # Shared underlying null experience stream + small per-learner view noise (strongly correlated!)
            x_shared = float(rng2.normal(0.0, 0.8))
            eid = f"exp_{step}"
            for m_i in range(M):
                xm = float(np.clip(x_shared + rng2.normal(0.0, 0.15), -2.9, 2.9))
                procs[m_i].update(xm, margin=0.0, exp_id=eid, fixed_lam=0.25)
            # Naive product merging (ILLEGALLY treats 6 correlated views of same experience as independent!)
            e_prod = 1.0
            for pr in procs:
                e_prod *= pr.e_value
            if not hit_p and e_prod >= 20.0:
                hit_p = True
            # Provenance-aware Vovk-Wang arithmetic merging
            e_vw, _ = merge_e_values_provenance_aware([(pr.e_value, pr.exp_ids) for pr in procs])
            if not hit_v and e_vw >= 20.0:
                hit_v = True
        fa_prod += int(hit_p)
        fa_vw += int(hit_v)

    # Counterexample 3: R013-style 'Usage != Truth' Poisoning -> Counterfactual Forward Credit rejects 100%!
    rng3 = np.random.default_rng(865003)
    poison_evicted = true_retained = 0
    for _ in range(50):
        x = rng3.normal(0, 1.0, (120, 3))
        y_t = 1.5 * x[:, 0] - 0.8 * x[:, 1] + rng3.normal(0, 0.25, 120)
        x_tr3, y_tr3 = x[:70], y_t[:70]
        x_va3, y_va3 = x[70:], y_t[70:]
        # True concept vs Poisoned concept (random wrong weights)
        f_true_tr, f_true_va = 1.5 * x_tr3[:, 0], 1.5 * x_va3[:, 0]
        f_pois_tr, f_pois_va = -1.2 * x_tr3[:, 2] + 0.9 * rng3.normal(0, 0.5, 70), -1.2 * x_va3[:, 2] + 0.9 * rng3.normal(0, 0.5, 50)
        # Residual learner can compensate poisoned concept on training set so poisoned concept gets 'used'
        # Measure strict counterfactual forward credit against baseline without the concept!
        w_base = np.linalg.lstsq(x_tr3[:, 1:], y_tr3, rcond=None)[0]
        p_base_va = x_va3[:, 1:] @ w_base
        w_w_true = np.linalg.lstsq(np.column_stack([x_tr3[:, 1:], f_true_tr]), y_tr3, rcond=None)[0]
        p_w_true_va = np.column_stack([x_va3[:, 1:], f_true_va]) @ w_w_true
        w_w_pois = np.linalg.lstsq(np.column_stack([x_tr3[:, 1:], f_pois_tr]), y_tr3, rcond=None)[0]
        p_w_pois_va = np.column_stack([x_va3[:, 1:], f_pois_va]) @ w_w_pois
        cf_true = counterfactual_forward_credit(y_va3, p_w_true_va, p_base_va)
        cf_pois = counterfactual_forward_credit(y_va3, p_w_pois_va, p_base_va)
        if cf_pois <= 2.0:
            poison_evicted += 1
        if cf_true > 2.0:
            true_retained += 1

    ok = (
        len(violations) == 0
        and beh_diff_before < 1e-12
        and nmse_fedavg > 0.95
        and nmse_fedproto > 0.95
        and nmse_fkp < 0.05
        and fa_prod / n_trials > 0.25
        and fa_vw / n_trials <= 0.05
        and poison_evicted / 50 >= 0.94
        and true_retained / 50 >= 0.98
    )
    return dict(
        verdict="PASS" if ok else "FAIL",
        static_violations=violations,
        code_hashes=hashes,
        counterexample1_coordinate_rotation_collapse=dict(
            behavioral_diff_before_merge=beh_diff_before,
            naive_fedavg_nmse=nmse_fedavg,
            naive_fedproto_nmse=nmse_fedproto,
            nous_hfc_fkp_nmse=nmse_fkp,
        ),
        counterexample2_correlated_e_merging_FA_alpha005=dict(
            naive_product_double_count_FA=fa_prod / n_trials,
            vovk_wang_arithmetic_FA=fa_vw / n_trials,
        ),
        counterexample3_counterfactual_credit_anti_poison=dict(
            poison_eviction_rate=poison_evicted / 50.0,
            true_concept_retention_rate=true_retained / 50.0,
        ),
    )


# =====================================================================
# R2-V1: Fair 7-Arm Head-to-Head on Unlabeled Multi-Regime Compositional World
# =====================================================================
def run_r2_v1(roots: list[int]) -> dict:
    """Strictly identical total experience across all 7 Section-11 arms (no experience duplication!).
    Tracks NMSE, active FLOPs/step, parameter count, and communication bytes.
    """
    arms = ("single_jepa", "rev1_qjepa", "fixed_moe", "indep_spec", "naive_fl", "func_fed", "nous_hfc_grow")
    nmse_map = {a: [] for a in arms}
    flops_map = {a: [] for a in arms}
    params_map = {a: [] for a in arms}
    comm_map = {a: [] for a in arms}
    latch_spawn_count = 0
    bilin_spawn_count = 0

    for root in roots:
        rng = np.random.default_rng(root)
        Q_mix, A_mats, B_vecs = make_world_params(rng, D=14, n_actions=4)
        # Single shared experience trajectory split strictly forward: train=220, val=100, test=160
        sim = sim_unlabeled_mixed_world(rng, T=480, Q_mix=Q_mix, A_mats=A_mats, B_vecs=B_vecs, mode="compositional")
        obs, acts, y_obs, y_clean = sim["obs"], sim["actions"], sim["y_obs"], sim["y_clean"]
        t_tr, t_va = 220, 320

        # Shared Action-Causal JEPA backbone trained strictly on obs[:t_tr+1], acts[:t_tr]
        bb = fit_shared_action_causal_jepa(obs[: t_tr + 1], acts[:t_tr], d_ctrl=3, d_coup=1)
        Z_all = encode_shared_jepa(bb, obs[:480])
        Z_tr, Z_va, Z_te = Z_all[:t_tr], Z_all[t_tr:t_va], Z_all[t_va:]
        y_tr, y_va, y_te_c = y_obs[:t_tr], y_obs[t_tr:t_va], y_clean[t_va:]
        Z_trva = Z_all[:t_va]
        y_trva = y_obs[:t_va]

        # Arm 1: Single Reconstructed JEPA (monolithic linear predictor on Z_all)
        c_single = fit_repr_linear_cell("single", Z_trva, y_trva, latent_dim=4)
        p_single = c_single.predict_sequence(Z_te)
        nmse_map["single_jepa"].append(nmse(y_te_c, p_single))
        flops_map["single_jepa"].append(bb["active_flops_per_step"] + c_single.active_flops_per_step)
        params_map["single_jepa"].append(bb["param_count"] + c_single.param_count)
        comm_map["single_jepa"].append(0)

        # Arm 2: Rev 1 NOUS-QJEPA (2-fiber: linear z^K + bilinear pairwise residual z^free, NO stateful event-latch!)
        res_trva = y_trva - c_single.predict_sequence(Z_trva)
        b_cols_tr, b_cols_te = [], []
        for i in range(4):
            for j in range(i, 4):
                b_cols_tr.append(Z_trva[:, i] * Z_trva[:, j])
                b_cols_te.append(Z_te[:, i] * Z_te[:, j])
        Fb_tr = np.column_stack(b_cols_tr + [np.ones(len(y_trva))])
        Fb_te = np.column_stack(b_cols_te + [np.ones(len(y_te_c))])
        wb = np.linalg.solve(Fb_tr.T @ Fb_tr + 0.05 * np.eye(Fb_tr.shape[1]), Fb_tr.T @ res_trva)
        p_rev1 = p_single + Fb_te @ wb
        nmse_map["rev1_qjepa"].append(nmse(y_te_c, p_rev1))
        flops_map["rev1_qjepa"].append(bb["active_flops_per_step"] + c_single.active_flops_per_step + 35)
        params_map["rev1_qjepa"].append(bb["param_count"] + c_single.param_count + Fb_tr.shape[1])
        comm_map["rev1_qjepa"].append(0)

        # Arm 3: Compute-Matched Fixed MoE (4 fixed experts, top-2 global router)
        moe = ComputeMatchedFixedMoE(n_experts=4, top_k=2).fit(Z_trva, y_trva, rng)
        p_moe = moe.predict(Z_te)
        nmse_map["fixed_moe"].append(nmse(y_te_c, p_moe))
        flops_map["fixed_moe"].append(bb["active_flops_per_step"] + moe.active_flops_per_step)
        params_map["fixed_moe"].append(bb["param_count"] + moe.param_count)
        comm_map["fixed_moe"].append(0)

        # Arm 4: Independent Specialists (2 isolated local learners on disjoint halves of Z, NO exchange!)
        c_ind1 = fit_repr_linear_cell("ind1", Z_trva[:, :2], y_trva, latent_dim=2, rotation_rng=rng)
        c_ind2 = fit_repr_linear_cell("ind2", Z_trva[:, 2:], y_trva, latent_dim=2, rotation_rng=rng)
        p_ind = 0.5 * (c_ind1.predict_sequence(Z_te[:, :2]) + c_ind2.predict_sequence(Z_te[:, 2:]))
        nmse_map["indep_spec"].append(nmse(y_te_c, p_ind))
        flops_map["indep_spec"].append(bb["active_flops_per_step"] + c_ind1.active_flops_per_step + c_ind2.active_flops_per_step)
        params_map["indep_spec"].append(bb["param_count"] + c_ind1.param_count + c_ind2.param_count)
        comm_map["indep_spec"].append(0)

        # Arm 5: Naive FL (FedProto raw latent averaging across 3 randomly rotated local cells on Z_trva)
        rot_cells = [fit_repr_linear_cell(f"nfl_{k}", Z_trva, y_trva, latent_dim=3, rotation_rng=rng) for k in range(3)]
        p_nfl = naive_fedproto_latent_avg(rot_cells, Z_trva, y_trva, Z_te)
        nmse_map["naive_fl"].append(nmse(y_te_c, p_nfl))
        flops_map["naive_fl"].append(bb["active_flops_per_step"] + sum(c.active_flops_per_step for c in rot_cells))
        params_map["naive_fl"].append(bb["param_count"] + sum(c.param_count for c in rot_cells))
        comm_map["naive_fl"].append(int(8 * 3 * 3 * t_va))

        # Arm 6: Functional Federation (Fixed Topology: Evidence-Gated FKP exchange among heterogeneous cells, NO growth)
        p_lin = fit_repr_linear_cell("ff_lin", Z_tr, y_tr, latent_dim=4, rotation_rng=rng)
        p_st = fit_state_dyn_cell("ff_st", Z_tr, y_tr, latent_dim=2)
        pk_tr = [FunctionalKnowledgePacket.from_cell(p_lin, Z_tr), FunctionalKnowledgePacket.from_cell(p_st, Z_tr)]
        pk_va = [FunctionalKnowledgePacket.from_cell(p_lin, Z_va), FunctionalKnowledgePacket.from_cell(p_st, Z_va)]
        pk_te = [FunctionalKnowledgePacket.from_cell(p_lin, Z_te), FunctionalKnowledgePacket.from_cell(p_st, Z_te)]
        ff_res = federated_ingest_evidence_gated(Z_tr, y_tr, Z_va, y_va, Z_te, pk_tr, pk_va, pk_te)
        nmse_map["func_fed"].append(nmse(y_te_c, ff_res["pred_te"]))
        flops_map["func_fed"].append(bb["active_flops_per_step"] + p_lin.active_flops_per_step + p_st.active_flops_per_step)
        params_map["func_fed"].append(bb["param_count"] + p_lin.param_count + p_st.param_count)
        comm_map["func_fed"].append(ff_res["comm_bytes"])

        # Arm 7: NOUS-HFC-Grow (Full Self-Growing Concept-Cell Federation strictly gated by Amortized-MDL!)
        core = NOUSHFCore(kappa_flops=0.015, kappa_params=0.08, grow_threshold_nats=3.0)
        core.fit_and_grow_episode(Z_tr, y_tr, Z_va, y_va, allow_growth=True, allow_merge=True, allow_prune=True)
        p_hfc = core.predict(Z_te)
        nmse_map["nous_hfc_grow"].append(nmse(y_te_c, p_hfc))
        flops_map["nous_hfc_grow"].append(bb["active_flops_per_step"] + core.total_active_flops())
        params_map["nous_hfc_grow"].append(bb["param_count"] + core.total_active_params())
        comm_map["nous_hfc_grow"].append(0)
        kinds_live = {c.cell_kind for c in core.live_cells()}
        latch_spawn_count += int("event_latch" in kinds_live)
        bilin_spawn_count += int("bilinear_rel" in kinds_live)

    ratios_vs = {}
    for other in arms[:-1]:
        r = [nmse_map["nous_hfc_grow"][i] / max(nmse_map[other][i], 1e-12) for i in range(len(roots))]
        ratios_vs[f"nous_hfc_vs_{other}"] = gmean_ci(r)

    return dict(
        mean_nmse={a: float(np.mean(nmse_map[a])) for a in arms},
        mean_active_flops={a: float(np.mean(flops_map[a])) for a in arms},
        mean_active_params={a: float(np.mean(params_map[a])) for a in arms},
        mean_comm_bytes={a: float(np.mean(comm_map[a])) for a in arms},
        nous_hfc_ratios_vs_baselines=ratios_vs,
        autonomous_spawn_rates=dict(
            event_latch_spawned=latch_spawn_count / len(roots),
            bilinear_rel_spawned=bilin_spawn_count / len(roots),
        ),
    )


# =====================================================================
# R2-V2: Honest Negative Control — Simple Homogeneous Linear World!
# =====================================================================
def run_r2_v2(roots: list[int]) -> dict:
    """Tests Section 11 warning: specialists MUST NOT automatically beat single model on simple worlds,
    and Amortized-MDL MUST restrain NOUS-HFC from needless cell bloat!
    """
    r_hfc_vs_single = []
    r_moe_vs_single = []
    hfc_live_cells = []
    hfc_flops, single_flops, moe_flops = [], [], []
    for root in roots:
        rng = np.random.default_rng(root)
        Q_mix, A_mats, B_vecs = make_world_params(rng, D=14, n_actions=4)
        sim = sim_unlabeled_mixed_world(rng, T=420, Q_mix=Q_mix, A_mats=A_mats, B_vecs=B_vecs, mode="homogeneous_linear")
        obs, acts, y_obs, y_clean = sim["obs"], sim["actions"], sim["y_obs"], sim["y_clean"]
        t_tr, t_va = 180, 270

        bb = fit_shared_action_causal_jepa(obs[: t_tr + 1], acts[:t_tr], d_ctrl=3, d_coup=1)
        Z = encode_shared_jepa(bb, obs[:420])
        Z_tr, Z_va, Z_te = Z[:t_tr], Z[t_tr:t_va], Z[t_va:]
        y_tr, y_va, y_te_c = y_obs[:t_tr], y_obs[t_tr:t_va], y_clean[t_va:]

        c_single = fit_repr_linear_cell("single", Z[:t_va], y_obs[:t_va], latent_dim=4)
        e_single = nmse(y_te_c, c_single.predict_sequence(Z_te))

        moe = ComputeMatchedFixedMoE(n_experts=4, top_k=2).fit(Z[:t_va], y_obs[:t_va], rng)
        e_moe = nmse(y_te_c, moe.predict(Z_te))

        core = NOUSHFCore(kappa_flops=0.015, kappa_params=0.08, grow_threshold_nats=3.0)
        core.fit_and_grow_episode(Z_tr, y_tr, Z_va, y_va, allow_growth=True, allow_merge=True, allow_prune=True)
        e_hfc = nmse(y_te_c, core.predict(Z_te))

        r_hfc_vs_single.append(e_hfc / max(e_single, 1e-12))
        r_moe_vs_single.append(e_moe / max(e_single, 1e-12))
        hfc_live_cells.append(len(core.live_cells()))
        hfc_flops.append(bb["active_flops_per_step"] + core.total_active_flops())
        single_flops.append(bb["active_flops_per_step"] + c_single.active_flops_per_step)
        moe_flops.append(bb["active_flops_per_step"] + moe.active_flops_per_step)

    return dict(
        nous_hfc_vs_single_jepa=gmean_ci(r_hfc_vs_single),
        fixed_moe_vs_single_jepa=gmean_ci(r_moe_vs_single),
        nous_hfc_mean_live_cells=float(np.mean(hfc_live_cells)),
        mean_active_flops=dict(
            single_jepa=float(np.mean(single_flops)),
            nous_hfc_grow=float(np.mean(hfc_flops)),
            fixed_moe=float(np.mean(moe_flops)),
        ),
    )


# =====================================================================
# R2-V3: Heterogeneous Poisoned Peer Federation + Zero-Shared-Structure Stress (R013-R & R013-N!)
# =====================================================================
def run_r2_v3(roots: list[int]) -> dict:
    """4 heterogeneous peers with mismatched dims d_k in {3, 4, 5, 6} and random local O(d_k) rotations:
      Scenario A (True-Shared + 2 Poisoned + 1 OOD): tests selective positive transfer & poison eviction!
      Scenario B (Zero Common Structure - R013 Exp N): all 4 peers from unrelated worlds -> zero false integration!
    """
    r_hfc_A, r_feddf_A, r_proto_A = [], [], []
    true_admit_A = poison_admit_A = ood_admit_A = 0
    r_hfc_B, r_feddf_B = [], []
    false_admit_B = 0

    for root in roots:
        rng = np.random.default_rng(root)
        D = 8
        w_true = rng.normal(0, 1.0, D)
        w_true /= np.linalg.norm(w_true)

        # Receiver has SMALL experience (n_tr=14, n_val=20) so genuine peer helps strongly!
        X_rec_tr = rng.normal(0, 1.0, (14, D))
        X_rec_val = rng.normal(0, 1.0, (20, D))
        X_rec_te = rng.normal(0, 1.0, (120, D))
        y_rec_tr = 2.0 * (X_rec_tr @ w_true) + rng.normal(0, 0.35, 14)
        y_rec_val = 2.0 * (X_rec_val @ w_true) + rng.normal(0, 0.35, 20)
        y_rec_te_c = 2.0 * (X_rec_te @ w_true)

        # Local fresh marginalized baseline on receiver
        loc = fit_marginal_hss_subspace(
            np.vstack([X_rec_tr, X_rec_val]), np.concatenate([y_rec_tr, y_rec_val]), cand_features=[]
        )
        p_loc_te = np.hstack([np.ones((120, 1)), X_rec_te]) @ loc["beta_local"]
        e_loc = nmse(y_rec_te_c, p_loc_te)

        # Peer 0 (TRUE helpful peer, dim=6, random rotation, trained on 160 samples of same law)
        X_p0 = rng.normal(0, 1.0, (160, D))
        y_p0 = 2.0 * (X_p0 @ w_true) + rng.normal(0, 0.30, 160)
        cell_true = fit_repr_linear_cell("peer_true", X_p0, y_p0, latent_dim=6, rotation_rng=rng)

        # Peer 1 (OOD peer, dim=4, shifted support center +12)
        X_p1 = rng.normal(12.0, 1.0, (100, D))
        w_ood = rng.normal(0, 1.0, D)
        cell_ood = fit_repr_linear_cell("peer_ood", X_p1, X_p1 @ w_ood, latent_dim=4, rotation_rng=rng)

        # Peers 2 & 3 (POISONED corrupted peers, dims=3, 5, adversarial/wrong direction on same support!)
        w_pois1 = -2.2 * w_true + rng.normal(0, 0.8, D)
        w_pois2 = rng.normal(0, 1.8, D)
        X_pp = rng.normal(0, 1.0, (100, D))
        cell_p1 = fit_repr_linear_cell("peer_poison1", X_pp, X_pp @ w_pois1, latent_dim=3, rotation_rng=rng)
        cell_p2 = fit_repr_linear_cell("peer_poison2", X_pp, X_pp @ w_pois2, latent_dim=5, rotation_rng=rng)

        peers_A = [cell_true, cell_ood, cell_p1, cell_p2]
        pkA_tr = [FunctionalKnowledgePacket.from_cell(c, X_rec_tr) for c in peers_A]
        pkA_va = [FunctionalKnowledgePacket.from_cell(c, X_rec_val) for c in peers_A]
        pkA_te = [FunctionalKnowledgePacket.from_cell(c, X_rec_te) for c in peers_A]

        resA = federated_ingest_evidence_gated(X_rec_tr, y_rec_tr, X_rec_val, y_rec_val, X_rec_te, pkA_tr, pkA_va, pkA_te)
        p_feddf_A = uncalibrated_feddf_distill(
            np.vstack([X_rec_tr, X_rec_val]), np.concatenate([y_rec_tr, y_rec_val]), X_rec_te,
            [FunctionalKnowledgePacket.from_cell(c, np.vstack([X_rec_tr, X_rec_val])) for c in peers_A],
            pkA_te,
        )
        p_proto_A = naive_fedproto_latent_avg(
            peers_A, np.vstack([X_rec_tr, X_rec_val]), np.concatenate([y_rec_tr, y_rec_val]), X_rec_te
        )

        r_hfc_A.append(nmse(y_rec_te_c, resA["pred_te"]) / max(e_loc, 1e-12))
        r_feddf_A.append(nmse(y_rec_te_c, p_feddf_A) / max(e_loc, 1e-12))
        r_proto_A.append(nmse(y_rec_te_c, p_proto_A) / max(e_loc, 1e-12))
        true_admit_A += int("peer_true" in resA["admitted_peers"])
        ood_admit_A += int("peer_ood" in resA["admitted_peers"])
        poison_admit_A += int(("peer_poison1" in resA["admitted_peers"]) or ("peer_poison2" in resA["admitted_peers"]))

        # Scenario B (Zero Common Structure - R013 Exp N): all 4 peers from orthogonal/unrelated laws!
        peers_B = []
        for k, dk in enumerate((3, 4, 5, 6)):
            w_unr = rng.normal(0, 1.0, D)
            # Project out w_true to guarantee genuine zero shared structure!
            w_unr = w_unr - np.dot(w_unr, w_true) * w_true
            w_unr = w_unr / max(np.linalg.norm(w_unr), 1e-8) * 1.8
            Xu = rng.normal(0, 1.0, (100, D))
            peers_B.append(fit_repr_linear_cell(f"unrel_{k}", Xu, Xu @ w_unr, latent_dim=dk, rotation_rng=rng))

        pkB_tr = [FunctionalKnowledgePacket.from_cell(c, X_rec_tr) for c in peers_B]
        pkB_va = [FunctionalKnowledgePacket.from_cell(c, X_rec_val) for c in peers_B]
        pkB_te = [FunctionalKnowledgePacket.from_cell(c, X_rec_te) for c in peers_B]
        resB = federated_ingest_evidence_gated(X_rec_tr, y_rec_tr, X_rec_val, y_rec_val, X_rec_te, pkB_tr, pkB_va, pkB_te)
        p_feddf_B = uncalibrated_feddf_distill(
            np.vstack([X_rec_tr, X_rec_val]), np.concatenate([y_rec_tr, y_rec_val]), X_rec_te,
            [FunctionalKnowledgePacket.from_cell(c, np.vstack([X_rec_tr, X_rec_val])) for c in peers_B],
            pkB_te,
        )
        r_hfc_B.append(nmse(y_rec_te_c, resB["pred_te"]) / max(e_loc, 1e-12))
        r_feddf_B.append(nmse(y_rec_te_c, p_feddf_B) / max(e_loc, 1e-12))
        false_admit_B += int(len(resB["admitted_peers"]) > 0)

    n = len(roots)
    return dict(
        scenario_A_true_plus_poison_and_ood=dict(
            nous_hfc_vs_local=gmean_ci(r_hfc_A),
            uncalibrated_feddf_vs_local=gmean_ci(r_feddf_A),
            naive_fedproto_vs_local=gmean_ci(r_proto_A),
            true_peer_admission_rate=true_admit_A / n,
            poison_admission_rate=poison_admit_A / n,
            ood_admission_rate=ood_admit_A / n,
        ),
        scenario_B_zero_common_structure_R013N=dict(
            nous_hfc_vs_local=gmean_ci(r_hfc_B),
            uncalibrated_feddf_vs_local=gmean_ci(r_feddf_B),
            nous_hfc_false_integration_rate=false_admit_B / n,
        ),
    )


# =====================================================================
# R2-V4: Emergent Joint Knowledge + Autonomous Composite Learner Promotion + R013-FF Forward Eval
# =====================================================================
def run_r2_v4(roots: list[int]) -> dict:
    """Learner A observes View A (4D), Learner B observes View B (4D). Neither alone solves joint target
    y = 1.1 * (f_A * f_B) + 1.3 * latch(f_B, I[f_A > tau])!
    Core exchanges coordinate-free FKPs -> autonomously compiles & promotes NEW Composite Specialist U_AB
    -> evaluated on a BRAND-NEW downstream life via strictly Episode-Level Full Forward (FF) code (e=2..5)!
    """
    promoted_cnt = 0
    r_ff_uab_vs_fresh = []
    r_ff_uab_vs_additive = []
    r_ff_uab_vs_isolated_A = []
    ff_code_savings_nats = []
    creation_flops_list = []

    for root in roots:
        rng = np.random.default_rng(root)
        wA = rng.normal(0, 1.0, 4); wA /= np.linalg.norm(wA)
        wB = rng.normal(0, 1.0, 4); wB /= np.linalg.norm(wB)

        def sim_joint_ep(T: int, gain_prod: float = 1.1, gain_latch: float = 1.3):
            XA = rng.normal(0, 1.0, (T, 4))
            XB = rng.normal(0, 1.0, (T, 4))
            fA = XA @ wA
            fB = XB @ wB
            tau = 0.6
            lat = np.zeros(T)
            s = 0.0
            for t in range(T):
                s = float(fB[t]) if fA[t] > tau else 0.93 * s
                lat[t] = s
            y_c = 0.4 * fA - 0.3 * fB + gain_prod * (fA * fB) + gain_latch * lat
            return XA, XB, fA, fB, y_c, y_c + rng.normal(0, 0.25, T)

        # Life 1: Learner A learns C_A on View A; Learner B learns C_B on View B (different local rotations!)
        XA1, XB1, fA1, fB1, _, y1 = sim_joint_ep(240)
        cA = fit_repr_linear_cell("cell_A", XA1, fA1 + rng.normal(0, 0.12, 240), latent_dim=3, rotation_rng=rng)
        cB = fit_repr_linear_cell("cell_B", XB1, fB1 + rng.normal(0, 0.12, 240), latent_dim=2, rotation_rng=rng)

        # Exchange coordinate-free behavioral predictions on Life 1 split (tr=150, val=90) -> Compile U_AB!
        ua1, ub1 = cA.predict_sequence(XA1), cB.predict_sequence(XB1)
        u_ab, info = compile_composite_specialist_from_peers(
            "U_AB_specialist", ua1[:150], ub1[:150], y1[:150], ua1[150:], ub1[150:], y1[150:], parent_ids=("cell_A", "cell_B")
        )
        promoted = u_ab is not None and info.get("promoted", False)
        promoted_cnt += int(promoted)
        if promoted:
            creation_flops_list.append(u_ab.active_flops_per_step)

        # Life 2 (Brand-new downstream life with DIFFERENT mixture gains!): Episode-Level Full Forward (FF) e=2..5!
        gp2 = float(rng.uniform(0.7, 1.5))
        gl2 = float(rng.uniform(0.8, 1.6))
        eps = [sim_joint_ep(40, gain_prod=gp2, gain_latch=gl2) for _ in range(5)]

        nmse_uab_eps, nmse_fresh_eps, nmse_add_eps, nmse_isoA_eps = [], [], [], []
        code_uab = code_fresh = 0.0
        for e_idx in range(1, 5):  # Strictly forward: fit on episodes < e_idx, predict episode e_idx!
            XA_tr = np.vstack([eps[j][0] for j in range(e_idx)])
            XB_tr = np.vstack([eps[j][1] for j in range(e_idx)])
            y_tr_e = np.concatenate([eps[j][5] for j in range(e_idx)])
            XA_te, XB_te, _, _, y_te_c, y_te_o = eps[e_idx]

            ua_tr, ub_tr = cA.predict_sequence(XA_tr), cB.predict_sequence(XB_tr)
            ua_te, ub_te = cA.predict_sequence(XA_te), cB.predict_sequence(XB_te)

            # 1. Fresh from scratch on full 8D [XA, XB] (no promoted U_AB!)
            X8_tr = np.hstack([XA_tr, XB_tr])
            X8_te = np.hstack([XA_te, XB_te])
            c_fr = fit_repr_linear_cell("fr", X8_tr, y_tr_e, latent_dim=6)
            p_fr = c_fr.predict_sequence(X8_te)

            # 2. Isolated Learner A only
            c_iA = fit_repr_linear_cell("iA", XA_tr, y_tr_e, latent_dim=3)
            p_iA = c_iA.predict_sequence(XA_te)

            # 3. Additive-only federation (no nonlinear composite promotion)
            A_add_tr = np.column_stack([ua_tr, ub_tr, np.ones(len(y_tr_e))])
            A_add_te = np.column_stack([ua_te, ub_te, np.ones(len(y_te_c))])
            w_ad = np.linalg.solve(A_add_tr.T @ A_add_tr + 1e-2 * np.eye(3), A_add_tr.T @ y_tr_e)
            p_add = A_add_te @ w_ad

            # 4. Autonomously promoted Composite Specialist U_AB (fast 4-param readout adaptation using its compiled features!)
            if promoted:
                # Re-adapt U_AB's lightweight readout on episodes < e_idx using U_AB's compiled mode/latch!
                mode = u_ab.dyn_params["composite_mode"]
                def _uab_feats(ga, gb):
                    cols = [ga, gb]
                    if mode in ("bilinear", "both"):
                        cols.append(ga * gb)
                    if mode in ("event_latch", "both"):
                        tau_u, dec_u, pol_u = u_ab.dyn_params["tau"], u_ab.dyn_params["decay"], u_ab.dyn_params["polarity"]
                        st_arr = np.zeros(len(ga))
                        sv = 0.0
                        for t in range(len(ga)):
                            sv = float(gb[t]) if pol_u * ga[t] > tau_u else dec_u * sv
                            st_arr[t] = sv
                        cols.append(st_arr)
                    cols.append(np.ones(len(ga)))
                    return np.column_stack(cols)
                Fu_tr = _uab_feats(ua_tr, ub_tr)
                Fu_te = _uab_feats(ua_te, ub_te)
                wu = np.linalg.solve(Fu_tr.T @ Fu_tr + 1e-2 * np.eye(Fu_tr.shape[1]), Fu_tr.T @ y_tr_e)
                p_uab = Fu_te @ wu
            else:
                p_uab = p_add

            nmse_uab_eps.append(nmse(y_te_c, p_uab))
            nmse_fresh_eps.append(nmse(y_te_c, p_fr))
            nmse_add_eps.append(nmse(y_te_c, p_add))
            nmse_isoA_eps.append(nmse(y_te_c, p_iA))
            code_uab += forward_prequential_code_nats(y_te_o, p_uab)
            code_fresh += forward_prequential_code_nats(y_te_o, p_fr)

        # Geometric mean across episodes e=2..5 (one scalar per independent root!)
        gm_u = float(np.exp(np.mean(np.log(np.maximum(nmse_uab_eps, 1e-12)))))
        gm_f = float(np.exp(np.mean(np.log(np.maximum(nmse_fresh_eps, 1e-12)))))
        gm_a = float(np.exp(np.mean(np.log(np.maximum(nmse_add_eps, 1e-12)))))
        gm_i = float(np.exp(np.mean(np.log(np.maximum(nmse_isoA_eps, 1e-12)))))
        r_ff_uab_vs_fresh.append(gm_u / gm_f)
        r_ff_uab_vs_additive.append(gm_u / gm_a)
        r_ff_uab_vs_isolated_A.append(gm_u / gm_i)
        ff_code_savings_nats.append(code_fresh - code_uab)

    return dict(
        autonomous_promotion_rate=promoted_cnt / len(roots),
        mean_promoted_active_flops=float(np.mean(creation_flops_list)) if creation_flops_list else 0.0,
        ff_episodes_2_to_5_U_AB_vs_fresh=gmean_ci(r_ff_uab_vs_fresh),
        ff_episodes_2_to_5_U_AB_vs_additive_fed=gmean_ci(r_ff_uab_vs_additive),
        ff_episodes_2_to_5_U_AB_vs_isolated_learner=gmean_ci(r_ff_uab_vs_isolated_A),
        mean_ff_forward_code_saving_nats_per_root=float(np.mean(ff_code_savings_nats)),
    )


# =====================================================================
# R2-V5: 6-Edge Distributed Falsification, Shared Encoder Drift & Localization
# =====================================================================
def run_r2_v5(roots: list[int]) -> dict:
    """Verifies all 6 edges (E_op, E_repr, E_prior, E_state, E_deriv, E_comp) + Vovk-Wang dedup +
    ZERO non-local revision of unaffected cells (directly fixing R013 Exp R's 6/10 non-local flaw!).
    """
    reanchor_ok = 0
    max_reanchor_err = 0.0
    localized_zero_collateral = 0
    deriv_detach_ok = 0
    prior_preserved_ok = 0
    state_resync_ok = 0
    comp_wake_and_sib_ok = 0

    for root in roots:
        rng = np.random.default_rng(root)
        X = rng.normal(0, 1.0, (120, 4))
        yA = 1.4 * X[:, 0] + rng.normal(0, 0.1, 120)
        yB = -1.1 * X[:, 1] + rng.normal(0, 0.1, 120)
        ySafe1 = 0.9 * X[:, 2] + rng.normal(0, 0.1, 120)
        ySafe2 = -0.8 * X[:, 3] + rng.normal(0, 0.1, 120)

        cEnc = fit_repr_linear_cell("shared_enc", X, yA, latent_dim=4)
        cA = fit_repr_linear_cell("cell_A", X, yA, latent_dim=3)
        cOp = fit_repr_linear_cell("cell_Op", X, yA + yB, latent_dim=3)
        cDerivCert = fit_repr_linear_cell("cell_DerivCert", X, yA, latent_dim=2)
        cPriorChild = fit_repr_linear_cell("cell_PriorChild", X, yB, latent_dim=2)
        cStateDown = fit_state_dyn_cell("cell_StateDown", X, yA, latent_dim=2)
        cSib = fit_repr_linear_cell("cell_Sib", X, yB, latent_dim=2)
        cCompHold = fit_repr_linear_cell("cell_CompHold", X, -yA, latent_dim=2)
        cCompHold.status = "HOLD"
        cSafe1 = fit_repr_linear_cell("cell_Safe1", X, ySafe1, latent_dim=2)
        cSafe2 = fit_repr_linear_cell("cell_Safe2", X, ySafe2, latent_dim=2)

        dag = DistributedFalsificationDAG(impact_threshold=0.25)
        for c, cert in [
            (cEnc, True), (cA, True), (cOp, False), (cDerivCert, True),
            (cPriorChild, True), (cStateDown, False), (cSib, True),
            (cCompHold, False), (cSafe1, True), (cSafe2, True),
        ]:
            if c.cell_id != "cell_CompHold":
                c.status = "LIVE"
            dag.add_cell(c, independently_certified=cert)

        # Wire all 6 edge types
        for dst in ("cell_A", "cell_Safe1", "cell_Safe2"):
            dag.add_edge("shared_enc", dst, "E_repr", sensitivity=1.0)
        dag.add_edge("cell_A", "cell_Op", "E_op", sensitivity=0.9)
        dag.add_edge("cell_A", "cell_DerivCert", "E_deriv", sensitivity=0.9)
        dag.add_edge("cell_A", "cell_PriorChild", "E_prior", sensitivity=0.9)
        dag.add_edge("cell_A", "cell_StateDown", "E_state", sensitivity=0.9)
        dag.add_edge("cell_A", "cell_Sib", "E_comp", sensitivity=0.8)
        dag.add_edge("cell_A", "cell_CompHold", "E_comp", sensitivity=0.8)

        # Phase 1: Shared JEPA encoder undergoes arbitrary ~50deg orthogonal rotation drift!
        Q_drift, _ = np.linalg.qr(rng.normal(0, 1.0, (4, 4)))
        drifted_probes = {
            cid: dag.cells[cid].anchor_probes @ Q_drift.T
            for cid in ("cell_A", "cell_Safe1", "cell_Safe2")
        }
        drift_res = dag.handle_shared_encoder_drift("shared_enc", drifted_probes, reanchor_tol=1e-6)
        max_reanchor_err = max(max_reanchor_err, drift_res["max_reanchor_error"])
        if len(drift_res["reanchored"]) == 3 and len(drift_res["failed_reanchor"]) == 0:
            reanchor_ok += 1

        # Phase 2: Localized falsification on cell_A ONLY!
        prop = dag.propagate_falsification("cell_A", initial_impact=1.0)
        unaffected = set(prop["unaffected_live_preserved"])
        if {"cell_Safe1", "cell_Safe2", "cell_DerivCert", "cell_PriorChild"}.issubset(unaffected):
            localized_zero_collateral += 1
        if ("cell_A", "cell_DerivCert") in prop["detached_E_deriv_edges"]:
            deriv_detach_ok += 1
        if "cell_PriorChild" in prop["prior_audited_preserved"] and dag.cells["cell_PriorChild"].status == "LIVE":
            prior_preserved_ok += 1
        if "cell_StateDown" in prop["state_resync"] and "cell_StateDown" in prop["suspect_nodes"]:
            state_resync_ok += 1
        if "cell_Sib" in prop["sibling_recalibrate"] and "cell_CompHold" in prop["wake_competitors"]:
            comp_wake_and_sib_ok += 1

    n = len(roots)
    return dict(
        E_repr_shared_encoder_drift_reanchor_rate=reanchor_ok / n,
        E_repr_max_reanchor_error=float(max_reanchor_err),
        localized_zero_collateral_revision_rate=localized_zero_collateral / n,
        E_deriv_certified_detach_rate=deriv_detach_ok / n,
        E_prior_certified_preservation_rate=prior_preserved_ok / n,
        E_state_resync_trigger_rate=state_resync_ok / n,
        E_comp_sibling_and_competitor_wake_rate=comp_wake_and_sib_ok / n,
    )


# =====================================================================
# R2-V6: 8-Life Shifting Regime Lifecycle Scaling (Spawn + Merge + Prune + Reactivate!)
# =====================================================================
def run_r2_v6(roots: list[int]) -> dict:
    """8 non-stationary lives with RETURNING regimes: [A, B, C, A_ret, B_ret, D, A_ret2, C_ret].
    Measures reactivation rate (addressing R013-R's 2/10 reactivation failure!), bounded active cells/FLOPs,
    and forward NMSE vs Unpruned-Grow and Compute-Matched Fixed-MoE!
    """
    r_hfc_vs_moe = []
    r_hfc_vs_unpruned = []
    reactivation_events_total = 0
    returning_lives_total = 0
    final_live_hfc, final_live_unpruned = [], []
    final_flops_hfc, final_flops_unpruned, final_flops_moe = [], [], []

    for root in roots:
        rng = np.random.default_rng(root)
        # 4 distinct regimes (A=linear, B=bilinear, C=event_latch, D=inverted_bilinear)
        def sim_regime(reg_name: str, T: int):
            Z = rng.normal(0, 1.0, (T, 4))
            if reg_name == "A":
                yc = 1.3 * Z[:, 0] - 0.9 * Z[:, 1]
            elif reg_name == "B":
                yc = 0.4 * Z[:, 0] + 1.4 * (Z[:, 0] * Z[:, 1])
            elif reg_name == "C":
                lat = np.zeros(T); s = 0.0
                for t in range(T):
                    s = float(Z[t, 1]) if Z[t, 0] > 0.65 else 0.93 * s
                    lat[t] = s
                yc = 1.6 * lat
            else:  # D
                yc = -0.5 * Z[:, 2] - 1.3 * (Z[:, 2] * Z[:, 3])
            return Z, yc, yc + rng.normal(0, 0.25, T)

        schedule = ["A", "B", "C", "A", "B", "D", "A", "C"]
        core_full = NOUSHFCore(kappa_flops=0.015, kappa_params=0.08, grow_threshold_nats=3.0)
        core_unpr = NOUSHFCore(kappa_flops=0.015, kappa_params=0.08, grow_threshold_nats=3.0)

        e_hfc_list, e_unpr_list, e_moe_list = [], [], []
        for l_idx, reg_name in enumerate(schedule):
            Z, yc, yo = sim_regime(reg_name, T=240)
            Z_tr, Z_va, Z_te = Z[:100], Z[100:160], Z[160:]
            y_tr, y_va, y_te_c = yo[:100], yo[100:160], yc[160:]

            info_f = core_full.fit_and_grow_episode(Z_tr, y_tr, Z_va, y_va, allow_growth=True, allow_merge=True, allow_prune=True)
            core_unpr.fit_and_grow_episode(Z_tr, y_tr, Z_va, y_va, allow_growth=True, allow_merge=False, allow_prune=False)
            moe = ComputeMatchedFixedMoE(n_experts=4, top_k=2).fit(Z[:160], yo[:160], rng)

            if l_idx in (3, 4, 6, 7):
                returning_lives_total += 1
                if any(ev["op"] == "REACTIVATE" for ev in info_f["events"]):
                    reactivation_events_total += 1

            e_hfc_list.append(nmse(y_te_c, core_full.predict(Z_te)))
            e_unpr_list.append(nmse(y_te_c, core_unpr.predict(Z_te)))
            e_moe_list.append(nmse(y_te_c, moe.predict(Z_te)))

        gm_f = float(np.exp(np.mean(np.log(np.maximum(e_hfc_list, 1e-12)))))
        gm_u = float(np.exp(np.mean(np.log(np.maximum(e_unpr_list, 1e-12)))))
        gm_m = float(np.exp(np.mean(np.log(np.maximum(e_moe_list, 1e-12)))))
        r_hfc_vs_moe.append(gm_f / gm_m)
        r_hfc_vs_unpruned.append(gm_f / gm_u)
        final_live_hfc.append(len(core_full.live_cells()))
        final_live_unpruned.append(len(core_unpr.live_cells()))
        final_flops_hfc.append(core_full.total_active_flops())
        final_flops_unpruned.append(core_unpr.total_active_flops())
        final_flops_moe.append(moe.active_flops_per_step)

    return dict(
        hfc_full_vs_fixed_moe_8lives=gmean_ci(r_hfc_vs_moe),
        hfc_full_vs_unpruned_8lives=gmean_ci(r_hfc_vs_unpruned),
        returning_regime_reactivation_rate=reactivation_events_total / max(returning_lives_total, 1),
        mean_final_live_cells=dict(hfc_full=float(np.mean(final_live_hfc)), unpruned=float(np.mean(final_live_unpruned))),
        mean_final_active_flops=dict(
            hfc_full=float(np.mean(final_flops_hfc)),
            unpruned=float(np.mean(final_flops_unpruned)),
            fixed_moe=float(np.mean(final_flops_moe)),
        ),
    )


def main() -> None:
    t0_cpu = time.process_time()
    t0_wall = time.perf_counter()

    p0 = run_r2_p0()
    print(f"[R2-P0] verdict={p0['verdict']} rot={p0['counterexample1_coordinate_rotation_collapse']} corrFA={p0['counterexample2_correlated_e_merging_FA_alpha005']} cf={p0['counterexample3_counterfactual_credit_anti_poison']}")
    assert p0["verdict"] == "PASS", f"R2-P0 failed: {p0}"

    t1 = time.process_time()
    v1 = run_r2_v1(list(range(865101, 865117)))
    print(f"[R2-V1] {time.process_time()-t1:.2f}s | mean_nmse={ {k: round(v, 3) for k, v in v1['mean_nmse'].items()} } | spawn={v1['autonomous_spawn_rates']}")

    t2 = time.process_time()
    v2 = run_r2_v2(list(range(865201, 865217)))
    print(f"[R2-V2] {time.process_time()-t2:.2f}s | hom_neg: HFC/Single={v2['nous_hfc_vs_single_jepa']['gmean']:.3f} MoE/Single={v2['fixed_moe_vs_single_jepa']['gmean']:.3f} live_cells={v2['nous_hfc_mean_live_cells']:.2f}")

    t3 = time.process_time()
    v3 = run_r2_v3(list(range(865301, 865317)))
    sA, sB = v3["scenario_A_true_plus_poison_and_ood"], v3["scenario_B_zero_common_structure_R013N"]
    print(f"[R2-V3] {time.process_time()-t3:.2f}s | ScA: HFC={sA['nous_hfc_vs_local']['gmean']:.3f} FedDF={sA['uncalibrated_feddf_vs_local']['gmean']:.3f} Proto={sA['naive_fedproto_vs_local']['gmean']:.3f} true={sA['true_peer_admission_rate']:.2f} pois={sA['poison_admission_rate']:.2f} | ScB(R013N): HFC={sB['nous_hfc_vs_local']['gmean']:.3f} false={sB['nous_hfc_false_integration_rate']:.2f}")

    t4 = time.process_time()
    v4 = run_r2_v4(list(range(865401, 865417)))
    print(f"[R2-V4] {time.process_time()-t4:.2f}s | promo={v4['autonomous_promotion_rate']:.2f} FF U_AB/Fresh={v4['ff_episodes_2_to_5_U_AB_vs_fresh']['gmean']:.3f} U_AB/Add={v4['ff_episodes_2_to_5_U_AB_vs_additive_fed']['gmean']:.3f} code_save={v4['mean_ff_forward_code_saving_nats_per_root']:.1f} nats")

    t5 = time.process_time()
    v5 = run_r2_v5(list(range(865501, 865517)))
    print(f"[R2-V5] {time.process_time()-t5:.2f}s | reanchor={v5['E_repr_shared_encoder_drift_reanchor_rate']:.2f} (err={v5['E_repr_max_reanchor_error']:.1e}) local0col={v5['localized_zero_collateral_revision_rate']:.2f} deriv={v5['E_deriv_certified_detach_rate']:.2f} prior={v5['E_prior_certified_preservation_rate']:.2f} state={v5['E_state_resync_trigger_rate']:.2f} comp={v5['E_comp_sibling_and_competitor_wake_rate']:.2f}")

    t6 = time.process_time()
    v6 = run_r2_v6(list(range(865601, 865617)))
    print(f"[R2-V6] {time.process_time()-t6:.2f}s | 8lives HFC/MoE={v6['hfc_full_vs_fixed_moe_8lives']['gmean']:.3f} HFC/Unpr={v6['hfc_full_vs_unpruned_8lives']['gmean']:.3f} reactiv={v6['returning_regime_reactivation_rate']:.2f} live={v6['mean_final_live_cells']} flops={v6['mean_final_active_flops']}")

    tot_cpu = time.process_time() - t0_cpu
    tot_wall = time.perf_counter() - t0_wall
    out = dict(
        study="NOUS-ARCHITECTURE-PRERESEARCH-002-NEON-REV2",
        status="DEV_COMPLETED",
        optimizer_steps=0,
        cpu_seconds=tot_cpu,
        cpu_hours=tot_cpu / 3600.0,
        wall_seconds=tot_wall,
        r2_p0=p0,
        r2_v1_7arm_compositional=v1,
        r2_v2_homogeneous_negative_control=v2,
        r2_v3_poisoned_federation=v3,
        r2_v4_emergent_joint_composition_ff=v4,
        r2_v5_6edge_falsification_dedup=v5,
        r2_v6_8life_lifecycle_scaling=v6,
    )
    out_p = HERE.parent / "results" / "rev2_dev_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | total CPU = {tot_cpu:.2f}s ({tot_cpu / 3600.0:.5f} CPU-h)")


if __name__ == "__main__":
    main()
