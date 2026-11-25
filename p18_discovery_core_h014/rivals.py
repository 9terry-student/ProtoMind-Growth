"""Matched-capacity general rival learners for P18 H014 (Sections 6, 8, 10).

All rivals respect the exact same experience budget and disclosed capacity ceilings
(K=4 candidates, <=40 online Ridge weights or matched compact residual MLP) with zero leakage.
"""
import time
import numpy as np
import torch
from torch import nn

from .core import (
    BETA,
    Warm,
    Ridge,
    HypothesisCore,
    eval_term,
    eval_expr_design,
    load_net,
    export_net,
    tensor,
    xrows,
    digest,
)


def fit_generic_feature_search(warm: Warm, obs_rows: list, hold_rows: list, *, max_terms: int = 8, cutoff=None):
    """Standard forward-stepwise orthogonal feature selection over the EXACT same atomic/unary/prod pool."""
    t0 = time.process_time()
    A_obs, x_obs, y_base_obs, _, _, _ = warm.atoms(obs_rows)
    y_obs = np.asarray([r["y"] for r in obs_rows], dtype=float)
    resid = y_obs - y_base_obs
    n_atoms = A_obs.shape[1]

    pool = [{"kind": "unary", "a": i, "op": op} for i in range(n_atoms) for op in ("id", "tanh", "sq", "relu_pos")]
    # Add pairwise products of first 8 features (inputs + top hidden)
    for i in range(min(10, n_atoms)):
        for j in range(i, min(10, n_atoms)):
            pool.append({"kind": "prod", "a": i, "b": j, "op_a": "id", "op_b": "id"})

    selected = []
    cur = resid.copy()
    chosen_vecs = []
    for _ in range(max_terms):
        if cutoff is not None and time.process_time() >= cutoff:
            break
        best_s = 0.015
        best_t = None
        best_v = None
        for t in pool:
            v = eval_term(A_obs, t)
            v0 = v - v.mean()
            vn = float(np.linalg.norm(v0))
            if vn < 1e-6:
                continue
            if any(abs(float(np.dot(v0, c0))) / (vn * np.linalg.norm(c0) + 1e-8) > 0.92 for c0 in chosen_vecs):
                continue
            s = float(abs(np.dot(v0, cur[:, 0])) + 0.5 * abs(np.dot(v0, cur[:, 1]))) / (vn * len(A_obs))
            if s > best_s:
                best_s = s
                best_t = t
                best_v = v0
        if best_t is None:
            break
        selected.append(best_t)
        chosen_vecs.append(best_v)
        denom = float(np.dot(best_v, best_v)) + 1.5
        for j in range(2):
            cur[:, j] -= (float(np.dot(best_v, cur[:, j])) / denom) * best_v

    spec = {"name": "generic_omp", "terms": selected, "reg": 0.60}
    reg = Ridge(1 + len(selected), reg=0.60)
    Z_obs = eval_expr_design(A_obs, spec)
    for i in range(len(obs_rows)):
        if cutoff is not None and time.process_time() >= cutoff:
            break
        reg.observe(Z_obs[i], resid[i])

    A_h, _, y_base_h, _, _, _ = warm.atoms(hold_rows)
    Z_h = eval_expr_design(A_h, spec)
    corr_h, _ = reg.prior(Z_h)
    pred_h = y_base_h + corr_h
    cpu = time.process_time() - t0
    return pred_h, {
        "online_params": reg.width * 2,
        "candidates": 1,
        "updates": reg.updates,
        "cpu_s": cpu,
        "hit_cap": cutoff is not None and time.process_time() >= cutoff,
    }


def fit_adaptive_neural(warm: Warm, obs_rows: list, hold_rows: list, *, steps: int = 24, cutoff=None):
    """Matched adaptive neural residual learner (robust Huber loss + replay subsample)."""
    t0 = time.process_time()
    net = load_net(warm.seal["model"]["current"])
    replay = warm.rows[::6] + list(obs_rows) * 4
    x = tensor(xrows(replay))
    y = tensor([r["y"] for r in replay])
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.004)
    done = 0
    hit_cap = False
    for _ in range(steps):
        if cutoff is not None and time.process_time() >= cutoff:
            hit_cap = True
            break
        opt.zero_grad()
        pred, _ = net(x)
        nn.functional.smooth_l1_loss(pred, y, beta=BETA).backward()
        opt.step()
        done += 1
    with torch.no_grad():
        pred_h, _ = net(tensor(xrows(hold_rows)))
    cpu = time.process_time() - t0
    total_params = sum(p.numel() for p in net.parameters())
    return pred_h.numpy(), {
        "online_params": int(total_params),
        "candidates": 1,
        "updates": done,
        "cpu_s": cpu,
        "hit_cap": hit_cap,
        "weights_sha256": digest(export_net(net)),
    }


def build_generic_model_ensemble(warm: Warm, *, seed_offset: int = 11) -> HypothesisCore:
    """Matched K=4 general multi-regularization Ridge ensemble (<=40 online weights, no dynamic synthesis)."""
    specs = [
        {
            "name": "ens_linear_reg_hi",
            "family_kind": "generic_ensemble",
            "origin": "GENERIC_MODEL_ENSEMBLE",
            "terms": [{"kind": "unary", "a": i, "op": "id"} for i in (0, 1, 2, 4)],
            "reg": 0.35,
        },
        {
            "name": "ens_hidden_a",
            "family_kind": "generic_ensemble",
            "origin": "GENERIC_MODEL_ENSEMBLE",
            "terms": [{"kind": "unary", "a": i, "op": "id"} for i in (5, 6, 7, 8)],
            "reg": 0.65,
        },
        {
            "name": "ens_hidden_b",
            "family_kind": "generic_ensemble",
            "origin": "GENERIC_MODEL_ENSEMBLE",
            "terms": [{"kind": "unary", "a": i, "op": "id"} for i in (9, 10, 11, 12)],
            "reg": 0.65,
        },
        {
            "name": "ens_nonlinear_mix",
            "family_kind": "generic_ensemble",
            "origin": "GENERIC_MODEL_ENSEMBLE",
            "terms": [
                {"kind": "unary", "a": 17, "op": "id"},
                {"kind": "unary", "a": 18, "op": "id"},
                {"kind": "prod", "a": 0, "b": 4, "op_a": "id", "op_b": "id"},
                {"kind": "prod", "a": 1, "b": 2, "op_a": "id", "op_b": "id"},
            ],
            "reg": 0.55,
        },
    ]
    return HypothesisCore(warm, specs, use_archive=True, scope_aware_archive=False, seed_offset=seed_offset)


def fit_symbolic_regression_matched(warm: Warm, obs_rows: list, hold_rows: list, *, max_k: int = 4, generations: int = 5, pop_size: int = 16, cutoff=None):
    """Evolutionary symbolic regression baseline over the EXACT same primitive space & K=4 / 40-weight cap."""
    t0 = time.process_time()
    rng = np.random.default_rng(warm.seed + 7717)
    A_obs, x_obs, y_base_obs, _, _, _ = warm.atoms(obs_rows)
    y_obs = np.asarray([r["y"] for r in obs_rows], dtype=float)
    resid = y_obs - y_base_obs
    n_atoms = A_obs.shape[1]

    def rand_term():
        k = str(rng.choice(["unary", "prod", "local_gate"]))
        if k == "unary":
            return {"kind": "unary", "a": int(rng.integers(n_atoms)), "op": str(rng.choice(["id", "sq", "tanh", "relu_pos"]))}
        if k == "prod":
            return {"kind": "prod", "a": int(rng.integers(n_atoms)), "b": int(rng.integers(n_atoms)), "op_a": "id", "op_b": "id"}
        return {
            "kind": "local_gate",
            "v": int(rng.integers(n_atoms)),
            "dir": float(rng.choice([-1.0, 1.0])),
            "tau": float(rng.uniform(-0.6, 0.6)),
            "inner": {"kind": "unary", "a": int(rng.integers(n_atoms)), "op": "id"},
        }

    def score_terms(terms):
        Z = eval_expr_design(A_obs, {"terms": terms})
        # Fast leave-one-out / regularized ridge fit loss
        w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]) * 1.5, Z.T @ resid)
        pred = Z @ w
        return float(np.mean((resid - pred) ** 2)) + 0.002 * len(terms)

    pop = [[rand_term() for _ in range(int(rng.integers(2, 5)))] for _ in range(pop_size)]
    hit_cap = False
    for _ in range(generations):
        if cutoff is not None and time.process_time() >= cutoff:
            hit_cap = True
            break
        scored = sorted([(score_terms(ind), ind) for ind in pop], key=lambda p: p[0])
        elites = [ind for _, ind in scored[: max(4, pop_size // 4)]]
        nxt = list(elites)
        while len(nxt) < pop_size:
            parent = list(elites[int(rng.integers(len(elites)))])
            pos = int(rng.integers(len(parent)))
            parent[pos] = rand_term()
            nxt.append(parent)
        pop = nxt

    final_scored = sorted([(score_terms(ind), ind) for ind in pop], key=lambda p: p[0])
    top_specs = []
    for idx, (_, terms) in enumerate(final_scored[:max_k]):
        top_specs.append({
            "name": f"symreg_{idx}",
            "family_kind": "symbolic_regression",
            "origin": "SYMBOLIC_REGRESSION_MATCHED",
            "terms": terms,
            "reg": 0.60,
        })

    core = HypothesisCore(warm, top_specs, use_archive=True, scope_aware_archive=True, seed_offset=23)
    for r in obs_rows:
        if cutoff is not None and time.process_time() >= cutoff:
            hit_cap = True
            break
        core.update(r)
    fc = core.forecast(hold_rows)
    cpu = time.process_time() - t0
    return fc["mean"], {
        "online_params": core.online_param_count(),
        "candidates": len(top_specs),
        "updates": len(core.rows),
        "cpu_s": cpu,
        "hit_cap": hit_cap,
    }


def fit_local_ood_regression(warm: Warm, obs_rows: list, hold_rows: list):
    """Phase 4 rival: standard kNN OOD distance + local Nadaraya-Watson residual correction."""
    t0 = time.process_time()
    x_obs, y_base_obs, _, _, _ = warm.observe(obs_rows)
    y_obs = np.asarray([r["y"] for r in obs_rows], dtype=float)
    res_obs = y_obs - y_base_obs

    x_h, y_base_h, old_h, _, _ = warm.observe(hold_rows)
    # Local kernel residual regression on D observations
    scale = np.array([1.0, 1.0, 0.9, 0.9, 0.9])
    d2 = (((x_h * scale)[:, None, :] - (x_obs * scale)[None, :, :]) ** 2).sum(axis=2)
    kern = np.exp(-d2 / (2.0 * (0.48 ** 2)))
    ksum = kern.sum(axis=1)
    # Standard OOD distance check vs Stage-A rows
    xa = xrows(warm.stage_a_rows)
    d2_a = (((x_h * scale)[:, None, :] - (xa * scale)[None, :, :]) ** 2).sum(axis=2)
    dist_a = np.sqrt(np.partition(d2_a, 4, axis=1)[:, :5].mean(axis=1))
    in_a = (dist_a <= warm.archived_scope.radius_q90 * 1.15).astype(float)
    # Also check global error of old_h on D obs
    _, _, old_obs, _, _ = warm.observe(obs_rows)
    old_better = float(np.mean((y_obs - old_obs) ** 2) < np.mean((y_obs - y_base_obs) ** 2))
    base_blend = np.where((in_a * old_better)[:, None] > 0.5, old_h, y_base_h)
    corr = np.where(ksum[:, None] > 0.10, (kern @ res_obs) / np.maximum(1e-8, ksum[:, None]), 0.0)
    pred = base_blend + 0.70 * corr
    return pred, {"cpu_s": time.process_time() - t0, "online_params": len(obs_rows) * 2}
