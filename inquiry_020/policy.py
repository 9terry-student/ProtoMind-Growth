"""Worker core implementing Exp A (8 coherent inference controls), Exp B (8 cell-epistemic exploration policies), and Exp C (3 iterative bidirectional policies) for H-B-INQUIRY-020."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import dag_value, encode_dag, logprob
    from inquiry_014.policy import clamp, raw_poly_features
    from inquiry_015.policy import fit_logistic_laplace, laplace_probit_predict
    from inquiry_018.compress import build_lossless_table_program, json_bytes, program_dependencies
    from inquiry_019.invariant import counts_to_probs, discover_count_preserving_invariants, observed_effect_spread
    from inquiry_020.inference import (
        binary_entropy,
        build_normalized_bindings,
        cell_epistemic_ig,
        coherent_binding_prob,
        discover_coherent_invariants,
        evaluate_coherent_bindings,
        logsumexp_list,
        softmax_list,
        strict_prequential_scoped_revision,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    import prior015
    import compress as comp_mod
    import invariant019 as inv19
    import inference as inf_mod
    dag_value, encode_dag, logprob = prior.dag_value, prior.encode_dag, prior.logprob
    clamp, raw_poly_features = prior014.clamp, prior014.raw_poly_features
    fit_logistic_laplace, laplace_probit_predict = prior015.fit_logistic_laplace, prior015.laplace_probit_predict
    build_lossless_table_program, json_bytes, program_dependencies = (
        comp_mod.build_lossless_table_program, comp_mod.json_bytes, comp_mod.program_dependencies,
    )
    counts_to_probs, discover_count_preserving_invariants, observed_effect_spread = (
        inv19.counts_to_probs, inv19.discover_count_preserving_invariants, inv19.observed_effect_spread,
    )
    (
        binary_entropy,
        build_normalized_bindings,
        cell_epistemic_ig,
        coherent_binding_prob,
        discover_coherent_invariants,
        evaluate_coherent_bindings,
        logsumexp_list,
        softmax_list,
        strict_prequential_scoped_revision,
    ) = (
        inf_mod.binary_entropy,
        inf_mod.build_normalized_bindings,
        inf_mod.cell_epistemic_ig,
        inf_mod.coherent_binding_prob,
        inf_mod.discover_coherent_invariants,
        inf_mod.evaluate_coherent_bindings,
        inf_mod.logsumexp_list,
        inf_mod.softmax_list,
        inf_mod.strict_prequential_scoped_revision,
    )

MASKS_2 = [(a, b) for a in range(6) for b in range(a + 1, 6)]


def learn_discovery_relation_20(world_idx, obs, concept_dags):
    """Learn count-preserving executable relation program (k in {2,3,4}) calling parent concepts."""
    c_vecs = {cid: [dag_value(d, x) for x in range(64)] for cid, d in concept_dags.items()}
    cids = sorted(c_vecs.keys())
    candidates = []
    if len(cids) >= 2:
        base = [("c", cids[0]), ("c", cids[1])]
        candidates.append(base)
        for r in range(6):
            candidates.append(base + [("r", r)])
        for r1 in range(6):
            for r2 in range(r1 + 1, 6):
                candidates.append(base + [("r", r1), ("r", r2)])
    elif len(cids) == 1:
        for r in range(6):
            candidates.append([("c", cids[0]), ("r", r)])
    else:
        for r1 in range(6):
            for r2 in range(r1 + 1, 6):
                candidates.append([("r", r1), ("r", r2)])

    best = None
    for inp in candidates:
        vecs = [c_vecs[ref] if k == "c" else [(x >> ref) & 1 for x in range(64)] for k, ref in inp]
        k = len(inp)
        counts = [[0, 0] for _ in range(1 << k)]
        for x, y in obs:
            idx = 0
            for v in vecs:
                idx = (idx << 1) | int(v[x])
            counts[idx][0] += 1
            counts[idx][1] += int(y)
        mll = sum(
            math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
            for n, o in counts if n > 0
        ) - 1.2 * ((1 << k) / 4.0)
        if best is None or mll > best[0]:
            best = (mll, inp, counts)

    _, best_inp, best_counts = best
    lossless_prog = build_lossless_table_program(best_inp, obs, c_vecs)
    return {
        "rid": f"R_W{world_idx}",
        "world_idx": world_idx,
        "arity": len(best_inp),
        "inputs": [[a, b] for a, b in best_inp],
        "counts": best_counts,
        "probs": counts_to_probs(best_counts),
        "lossless_prog": lossless_prog,
        "parent_deps": program_dependencies(lossless_prog),
        "n_obs": len(obs),
        "effect_spread": round(observed_effect_spread(best_counts), 4),
    }


def eval_mask_posterior_with_counts(train_obs):
    """Exact Bayesian posterior over all 15 2-bit axis pairs PLUS per-cell (n, o) counts for cell-epistemic IG."""
    log_mlls = []
    grids = []
    vecs = []
    cell_counts_list = []
    for a, b in MASKS_2:
        counts = [[0, 0] for _ in range(4)]
        for x, y in train_obs:
            k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
            counts[k][0] += 1
            counts[k][1] += int(y)
        mll = sum(
            math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
            for n, o in counts if n > 0
        )
        grid = [
            clamp((counts[(((x >> a) & 1) << 1) | ((x >> b) & 1)][1] + 0.5) /
                  (counts[(((x >> a) & 1) << 1) | ((x >> b) & 1)][0] + 1.0))
            for x in range(64)
        ]
        log_mlls.append(mll)
        grids.append(grid)
        vecs.append([int(v >= 0.5) for v in grid])
        cell_counts_list.append(counts)
    ws = softmax_list(log_mlls)
    return ws, log_mlls, grids, vecs, cell_counts_list


class FreshVerifySourceTracker:
    """Strictly separates D_src_train (fitting & exploration) from single-use untouched D_src_verify!

    - Exploration queries ONLY ever read `train_obs`.
    - `verify_once(fresh_verify_obs)` evaluates the locked MAP candidate ONCE on untouched fresh probes.
    - If `train_obs` is later updated, previous verification is invalidated until a NEW fresh verify set is provided.
    """

    def __init__(self, src_a, train_obs, init_verify_obs, gates):
        self.src_a = src_a
        self.train_obs = [(int(x), int(y)) for x, y in train_obs]
        self.gates = gates
        self.status = "PROVISIONAL_CONCEPT"
        self.approved_vec = None
        self.approved_dag = None
        self.margin = 0.0
        self.effect = 0.0
        self.verify_batches_used = 0
        self.last_verify_n = 0
        self._fit_train()
        if init_verify_obs:
            self.verify_once(init_verify_obs)

    def _fit_train(self):
        self.ws, self.log_mlls, self.grids, self.vecs, self.cell_counts = eval_mask_posterior_with_counts(self.train_obs)
        self.map_idx = max(range(len(self.ws)), key=lambda i: self.ws[i])

    def add_train_obs(self, x, y):
        """Update training set ONLY (never touches verify). Invalidates old verify if not yet approved."""
        self.train_obs.append((int(x), int(y)))
        self._fit_train()

    def verify_once(self, fresh_verify_obs):
        """One-shot independent verification on untouched fresh observations (never added to train_obs!)."""
        obs_v = [(int(x), int(y)) for x, y in fresh_verify_obs]
        self.verify_batches_used += 1
        self.last_verify_n = len(obs_v)
        grid = self.grids[self.map_idx]
        ys = [y for _, y in obs_v]
        if not ys:
            return False
        mean_y = sum(ys) / len(ys)
        null_ll = 0.0 if mean_y in (0, 1) else sum(logprob(mean_y, y) for y in ys)
        self.margin = sum(logprob(clamp(grid[x]), y) for x, y in obs_v) - null_ll
        self.effect = max(grid) - min(grid)
        if (
            len(obs_v) >= int(self.gates.get("min_verify_n", 10))
            and self.margin >= self.gates["source_log_margin"]
            and self.effect >= self.gates["source_effect"]
        ):
            self.status = "APPROVED_CONCEPT"
            self.approved_vec = list(self.vecs[self.map_idx])
            dag = encode_dag(self.approved_vec)
            self.approved_dag = {"root": dag["root"], "nodes": [list(n) for n in dag["nodes"]]}
            return True
        self.status = "PROVISIONAL_CONCEPT"
        self.approved_vec = None
        self.approved_dag = None
        return False

    def top_provisional_candidates(self, k=3):
        order = sorted(range(len(self.ws)), key=lambda i: -self.ws[i])[:k]
        tot = sum(self.ws[i] for i in order) or 1.0
        return [(i, self.ws[i] / tot, self.vecs[i], self.grids[i]) for i in order]

    def max_epistemic_uncertainty(self, live_xs):
        """Maximum joint (model + cell) epistemic info gain remaining on live_xs."""
        best = 0.0
        for x in live_xs:
            ig = self.joint_model_cell_ig(x)
            if ig > best:
                best = ig
        return best

    def model_bald_ig(self, x):
        p_bar = sum(w * g[x] for w, g in zip(self.ws, self.grids))
        h_bar = sum(w * binary_entropy(g[x]) for w, g in zip(self.ws, self.grids))
        return max(0.0, binary_entropy(p_bar) - h_bar)

    def cell_epistemic_ig_at(self, x):
        total = 0.0
        for w, (a, b), counts in zip(self.ws, MASKS_2, self.cell_counts):
            if w < 1e-4:
                continue
            k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
            n, o = counts[k]
            total += w * cell_epistemic_ig(n, o)
        return total

    def joint_model_cell_ig(self, x):
        return self.model_bald_ig(x) + self.cell_epistemic_ig_at(x)

    def summary(self):
        return {
            "src_a": self.src_a,
            "status": self.status,
            "approved": self.status == "APPROVED_CONCEPT",
            "n_train": len(self.train_obs),
            "last_verify_n": self.last_verify_n,
            "verify_batches_used": self.verify_batches_used,
            "margin": round(self.margin, 4),
            "effect": round(self.effect, 4),
            "map_mask": list(MASKS_2[self.map_idx]),
            "map_vec": list(self.vecs[self.map_idx]),
        }


def build_concept_pools(t0, t1, allow_soft_bind=True):
    if t0.status == "APPROVED_CONCEPT" and t1.status == "APPROVED_CONCEPT":
        return [(1.0, {"W3_C0": t0.approved_vec, "W3_C1": t1.approved_vec}, False)]
    if not allow_soft_bind:
        d = {}
        if t0.status == "APPROVED_CONCEPT":
            d["W3_C0"] = t0.approved_vec
        if t1.status == "APPROVED_CONCEPT":
            d["W3_C1"] = t1.approved_vec
        return [(1.0, d, False)]
    c0_list = [(1.0, t0.approved_vec, False)] if t0.status == "APPROVED_CONCEPT" else [
        (w, vec, True) for _, w, vec, _ in t0.top_provisional_candidates(2)
    ]
    c1_list = [(1.0, t1.approved_vec, False)] if t1.status == "APPROVED_CONCEPT" else [
        (w, vec, True) for _, w, vec, _ in t1.top_provisional_candidates(3)
    ]
    pools = []
    for w0, v0, p0 in c0_list:
        for w1, v1, p1 in c1_list:
            pools.append((w0 * w1, {"W3_C0": v0, "W3_C1": v1}, p0 or p1))
    return pools


def predict_local_experts(obs, concept_pools, l2):
    """Independent S=0 (lambda=0) local expert pool: NULL, RAW_POLY, COMP_TABLE, COMP_FACTOR."""
    ll_null = 0.0
    rn, ro = 0, 0
    for _, y in obs:
        ll_null += logprob(clamp((ro + 0.5) / (rn + 1.0)), y)
        rn += 1
        ro += y
    grid_null = [clamp((ro + 0.5) / (rn + 1.0))] * 64

    X_raw = [raw_poly_features(x) for x, _ in obs]
    y_all = [y for _, y in obs]
    w_raw, sig_raw, _, lap_ev_raw = fit_logistic_laplace(X_raw, y_all, l2)
    grid_raw = [laplace_probit_predict(w_raw, sig_raw, raw_poly_features(x)) for x in range(64)]

    experts = {
        "NULL": (ll_null, grid_null),
        "RAW_POLY": (lap_ev_raw - 0.5, grid_raw),
    }

    best_cvecs = concept_pools[0][1] if concept_pools else {}
    if len(best_cvecs) >= 2:
        c0v, c1v = best_cvecs["W3_C0"], best_cvecs["W3_C1"]
        best_ct = None
        for r in range(6):
            rv = [(x >> r) & 1 for x in range(64)]
            stats = {}
            ll_ct = -math.log(6.0) - 0.5
            for x, y in obs:
                key = (c0v[x], c1v[x], rv[x])
                n, o = stats.get(key, (0, 0))
                ll_ct += logprob(clamp((o + 0.5) / (n + 1.0)), y)
                stats[key] = (n + 1, o + y)
            if best_ct is None or ll_ct > best_ct[0]:
                g = [
                    clamp((stats.get((c0v[x], c1v[x], rv[x]), (0, 0))[1] + 0.5) /
                          (stats.get((c0v[x], c1v[x], rv[x]), (0, 0))[0] + 1.0))
                    for x in range(64)
                ]
                best_ct = (ll_ct, g)
        if best_ct is not None:
            experts["COMP_TABLE"] = best_ct

        def _cf_feat(xx):
            s0 = 2.0 * c0v[xx] - 1.0
            s1 = 2.0 * c1v[xx] - 1.0
            return [1.0, s0, s1, s0 * s1] + [2.0 * ((xx >> j) & 1) - 1.0 for j in range(6)]
        X_cf = [_cf_feat(x) for x, _ in obs]
        w_cf, sig_cf, _, lap_ev_cf = fit_logistic_laplace(X_cf, y_all, l2)
        grid_cf = [laplace_probit_predict(w_cf, sig_cf, _cf_feat(x)) for x in range(64)]
        experts["COMP_FACTOR"] = (lap_ev_cf - 0.5, grid_cf)
    elif len(best_cvecs) == 1:
        # Handle single approved concept cleanly (crucial for `no_lower_concept`!)
        cid0 = next(iter(best_cvecs))
        c0v = best_cvecs[cid0]
        best_ct1 = None
        for r in range(6):
            rv = [(x >> r) & 1 for x in range(64)]
            stats = {}
            ll_ct1 = -math.log(6.0) - 0.5
            for x, y in obs:
                key = (c0v[x], rv[x])
                n, o = stats.get(key, (0, 0))
                ll_ct1 += logprob(clamp((o + 0.5) / (n + 1.0)), y)
                stats[key] = (n + 1, o + y)
            if best_ct1 is None or ll_ct1 > best_ct1[0]:
                g = [
                    clamp((stats.get((c0v[x], rv[x]), (0, 0))[1] + 0.5) /
                          (stats.get((c0v[x], rv[x]), (0, 0))[0] + 1.0))
                    for x in range(64)
                ]
                best_ct1 = (ll_ct1, g)
        if best_ct1 is not None:
            experts["COMP_TABLE_1C"] = best_ct1
    return experts


def run_inference_policy(
    policy_name,
    obs,
    concept_pools,
    inv_bundle,
    discovery_rels,
    config,
    ablation_mode=None,
):
    """Run any Exp A inference policy on identical (obs, concept_pools, inv_bundle)."""
    if not obs:
        return [0.5] * 64, {
            "map_hypothesis": "NULL",
            "struct_weight": 0.0,
            "verified_invariant_promoted": False,
            "verified_revision_promoted": False,
            "trunc_diag": {"total_candidates": 0, "kept_candidates": 0, "dropped_prior_mass": 0.0},
            "post_mean_lambda": 0.0,
        }

    # Local S=0 independent experts (always preserved!)
    local_experts = predict_local_experts(obs, concept_pools, config["logistic_l2"])

    if policy_name == "NO-INVARIANT" or ablation_mode == "remove_both_invariants":
        names = list(local_experts.keys())
        ws = softmax_list([local_experts[n][0] for n in names])
        grid = [clamp(sum(w * local_experts[n][1][x] for w, n in zip(ws, names))) for x in range(64)]
        null_w = ws[names.index("NULL")]
        return grid, {
            "map_hypothesis": names[max(range(len(names)), key=lambda i: ws[i])],
            "struct_weight": round(1.0 - null_w, 5),
            "verified_invariant_promoted": False,
            "verified_revision_promoted": False,
            "trunc_diag": {"total_candidates": 0, "kept_candidates": 0, "dropped_prior_mass": 0.0},
            "post_mean_lambda": 0.0,
        }

    # STRONG-HIERARCHICAL: direct learnable-alignment + continuous shrinkage over W1/W2 tables + local S=0
    if policy_name == "STRONG-HIERARCHICAL":
        all_single = []
        for idx, rel in enumerate(discovery_rels):
            if rel["arity"] in (2, 3, 4) and observed_effect_spread(rel["counts"]) >= 0.35:
                all_single.append({
                    "iid": f"H{idx}",
                    "origin_type": "SINGLE_SOURCE_PROVISIONAL",
                    "arity": rel["arity"],
                    "alignments": [{"weight": 1.0, "pooled_counts": rel["counts"]}],
                })
        bds, tdiag = build_normalized_bindings(
            all_single,
            concept_pools,
            shrinkage_grid=tuple(config["shrinkage_grid"]),
            max_bindings_cap=config["max_bindings_cap"],
            use_coherent_weights=True,
            preserve_equiv_mass=True,
        )
        experts = dict(local_experts)
        ev_sh = evaluate_coherent_bindings(bds, obs, top_k_pred=None) if bds else None
        post_lam = 0.0
        if ev_sh is not None:
            # Explicit S=0 vs S=1 50/50 split: local experts collectively get 0.5, shared hierarchical gets 0.5
            local_ev = logsumexp_list([v[0] for v in local_experts.values()]) - math.log(len(local_experts))
            experts["HIERARCHICAL_SHARED"] = (ev_sh["marg_log_ev"], ev_sh["grid"])
            post_lam = ev_sh["post_mean_lambda"]
            # Combine S=0 mixture and S=1 mixture with exact 0.5 / 0.5 prior!
            l_names = list(local_experts.keys())
            l_ws = softmax_list([local_experts[n][0] for n in l_names])
            l_grid = [sum(w * local_experts[n][1][x] for w, n in zip(l_ws, l_names)) for x in range(64)]
            s_ws = softmax_list([local_ev, ev_sh["marg_log_ev"]])
            grid = [clamp(s_ws[0] * l_grid[x] + s_ws[1] * ev_sh["grid"][x]) for x in range(64)]
            null_w = s_ws[0] * l_ws[l_names.index("NULL")]
            return grid, {
                "map_hypothesis": "HIERARCHICAL_SHARED" if s_ws[1] >= s_ws[0] else l_names[max(range(len(l_names)), key=lambda i: l_ws[i])],
                "struct_weight": round(1.0 - null_w, 5),
                "verified_invariant_promoted": False,
                "verified_revision_promoted": False,
                "trunc_diag": tdiag,
                "post_mean_lambda": post_lam,
            }
        names = list(local_experts.keys())
        ws = softmax_list([local_experts[n][0] for n in names])
        grid = [clamp(sum(w * local_experts[n][1][x] for w, n in zip(ws, names))) for x in range(64)]
        return grid, {
            "map_hypothesis": names[max(range(len(names)), key=lambda i: ws[i])],
            "struct_weight": round(1.0 - ws[names.index("NULL")], 5),
            "verified_invariant_promoted": False,
            "verified_revision_promoted": False,
            "trunc_diag": tdiag,
            "post_mean_lambda": 0.0,
        }

    # Select invariants & inference configuration per Exp A orthogonal ablation policy
    if policy_name == "BASE-019":
        invs = inv_bundle["exact_maxbf_019"]
        shrink_grid = (0.5,)
        coh_w, eq_mass, top_k = False, False, 24
        use_preq_rev = False
        s_split = False
    elif policy_name == "NORMALIZED-BINDING":
        invs = inv_bundle["exact_maxbf_019"]
        shrink_grid = (0.5,)
        coh_w, eq_mass, top_k = True, True, None
        use_preq_rev = False
        s_split = True
    elif policy_name == "ORBIT-MARGINALIZED":
        invs = inv_bundle["exact_marg_020"]
        shrink_grid = (0.5,)
        coh_w, eq_mass, top_k = True, True, None
        use_preq_rev = False
        s_split = True
    elif policy_name == "SHRINKAGE-ONLY":
        invs = inv_bundle["exact_maxbf_019"]
        shrink_grid = tuple(config["shrinkage_grid"])
        coh_w, eq_mass, top_k = True, True, None
        use_preq_rev = False
        s_split = True
    elif policy_name == "CROSS-ARITY-ONLY":
        invs = inv_bundle["cross_marg_020"] + inv_bundle["single_prov_020"]
        shrink_grid = (0.5,)
        coh_w, eq_mass, top_k = True, True, None
        use_preq_rev = False
        s_split = True
    else:
        # HIERARCHICAL-FULL (also backbone for Exp B and Exp C)
        invs = inv_bundle["cross_marg_020"] + inv_bundle["single_prov_020"]
        shrink_grid = tuple(config["shrinkage_grid"])
        coh_w, eq_mass, top_k = True, True, None
        use_preq_rev = True
        s_split = True

    bds, tdiag = build_normalized_bindings(
        invs,
        concept_pools,
        shrinkage_grid=shrink_grid,
        max_bindings_cap=config["max_bindings_cap"],
        use_coherent_weights=coh_w,
        preserve_equiv_mass=eq_mass,
    )
    ev_b = evaluate_coherent_bindings(bds, obs, top_k_pred=top_k) if bds else None

    l_names = list(local_experts.keys())
    l_ev = logsumexp_list([local_experts[n][0] for n in l_names]) - math.log(len(l_names))
    l_ws = softmax_list([local_experts[n][0] for n in l_names])
    l_grid = [sum(w * local_experts[n][1][x] for w, n in zip(l_ws, l_names)) for x in range(64)]

    if ev_b is None:
        null_w = l_ws[l_names.index("NULL")]
        return [clamp(v) for v in l_grid], {
            "map_hypothesis": l_names[max(range(len(l_names)), key=lambda i: l_ws[i])],
            "struct_weight": round(1.0 - null_w, 5),
            "verified_invariant_promoted": False,
            "verified_revision_promoted": False,
            "trunc_diag": tdiag,
            "post_mean_lambda": 0.0,
        }

    # Check strictly prequential scoped revision
    rev_res = None
    if use_preq_rev and ablation_mode != "remove_scoped_revision_only":
        rev_res = strict_prequential_scoped_revision(
            bds, ev_b, obs, config["scope_gate_min_valid_n"], config["scope_gate_min_valid_log_gain"],
        )

    # Promotion gates: ONLY MULTI_WORLD_INVARIANT (never SINGLE_SOURCE_PROVISIONAL!) and NOT provisional source
    best_b = ev_b["best_binding"]
    best_local_ev = max(v[0] for v in local_experts.values())
    inv_promoted = bool(
        len(obs) >= 16
        and best_b["origin_type"] == "MULTI_WORLD_INVARIANT"
        and not best_b["from_provisional"]
        and (ev_b["marg_log_ev"] - best_local_ev) >= config["invariant_verify_min_log_gain"]
    )
    rev_promoted = bool(
        rev_res is not None
        and len(obs) >= 16
        and best_b["origin_type"] == "MULTI_WORLD_INVARIANT"
        and not best_b["from_provisional"]
        and rev_res["scope_info"]["exc_log_gain"] >= config["scope_verify_min_exc_gain"]
        and (rev_res["log_ev"] - best_local_ev) >= 1.0
    )

    if s_split:
        # Coherent hierarchical prior: P(S=0)=0.5 (independent local), P(S=1)=0.5 (shared/revised invariant)
        shared_parts = []
        if ablation_mode != "remove_base_invariant_only":
            shared_parts.append(("SHARED_INVARIANT", ev_b["marg_log_ev"], ev_b["grid"]))
        if rev_res is not None:
            shared_parts.append(("INVARIANT_REVISED", rev_res["log_ev"], rev_res["grid"]))
        if not shared_parts:
            null_w = l_ws[l_names.index("NULL")]
            return [clamp(v) for v in l_grid], {
                "map_hypothesis": l_names[max(range(len(l_names)), key=lambda i: l_ws[i])],
                "struct_weight": round(1.0 - null_w, 5),
                "verified_invariant_promoted": False,
                "verified_revision_promoted": False,
                "trunc_diag": tdiag,
                "post_mean_lambda": 0.0,
            }
        sh_ev = logsumexp_list([p[1] for p in shared_parts]) - math.log(len(shared_parts))
        sh_ws = softmax_list([p[1] for p in shared_parts])
        sh_grid = [sum(w * p[2][x] for w, p in zip(sh_ws, shared_parts)) for x in range(64)]

        # Combine S=0 and S=1 with exact 0.5 / 0.5 prior!
        s_ws = softmax_list([l_ev, sh_ev])
        grid = [clamp(s_ws[0] * l_grid[x] + s_ws[1] * sh_grid[x]) for x in range(64)]
        null_w = s_ws[0] * l_ws[l_names.index("NULL")]
        if s_ws[1] >= s_ws[0]:
            map_h = shared_parts[max(range(len(shared_parts)), key=lambda i: sh_ws[i])][0]
        else:
            map_h = l_names[max(range(len(l_names)), key=lambda i: l_ws[i])]
        return grid, {
            "map_hypothesis": map_h,
            "struct_weight": round(1.0 - null_w, 5),
            "s1_posterior": round(s_ws[1], 5),
            "verified_invariant_promoted": inv_promoted,
            "verified_revision_promoted": rev_promoted,
            "trunc_diag": tdiag,
            "post_mean_lambda": ev_b["post_mean_lambda"],
            "post_multi_world_mass": ev_b["post_multi_world_mass"],
            "scope_info": rev_res["scope_info"] if rev_res else None,
        }

    # Flat un-split expert mixture (BASE-019 exact behavior)
    flat_exp = dict(local_experts)
    if ablation_mode != "remove_base_invariant_only":
        flat_exp["SHARED_INVARIANT"] = (ev_b["marg_log_ev"], ev_b["grid"])
    names = list(flat_exp.keys())
    ws = softmax_list([flat_exp[n][0] for n in names])
    grid = [clamp(sum(w * flat_exp[n][1][x] for w, n in zip(ws, names))) for x in range(64)]
    null_w = ws[names.index("NULL")]
    return grid, {
        "map_hypothesis": names[max(range(len(names)), key=lambda i: ws[i])],
        "struct_weight": round(1.0 - null_w, 5),
        "verified_invariant_promoted": inv_promoted,
        "verified_revision_promoted": rev_promoted,
        "trunc_diag": tdiag,
        "post_mean_lambda": ev_b["post_mean_lambda"],
    }


_TD_COMPAT_CACHE = {}


def _select_exp_b_source_probe(pname, tracker, other_tracker, w3_target_obs, inv_bundle, live_xs, shared_rand_x, config):
    """Select direct source probe x in live_xs using ONLY tracker.train_obs (NEVER verify_obs!)."""
    seen = {}
    for x, _ in tracker.train_obs:
        seen[x] = seen.get(x, 0) + 1

    if pname == "RANDOM":
        return shared_rand_x, {"mode": "random"}

    if pname == "BALANCED-COVERAGE":
        # Maximize minimum cell coverage across all 15 2-bit masks (pure stratified coverage baseline)
        best = None
        for x in live_xs:
            # Count how many 2-bit cells containing x are currently unobserved/under-observed
            inv_cov = 0.0
            for (a, b), counts in zip(MASKS_2, tracker.cell_counts):
                k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
                inv_cov += 1.0 / (1.0 + counts[k][0])
            score = inv_cov / (1.0 + 0.5 * seen.get(x, 0))
            if best is None or score > best[0]:
                best = (score, x)
        return best[1], {"mode": "balanced_coverage"}

    if pname == "MODEL-BALD":
        best = max(((tracker.model_bald_ig(x) / (1.0 + 0.35 * seen.get(x, 0)), x) for x in live_xs), key=lambda z: z[0])
        return best[1], {"mode": "model_bald"}

    if pname == "CELL-EPISTEMIC":
        best = max(((tracker.cell_epistemic_ig_at(x) / (1.0 + 0.35 * seen.get(x, 0)), x) for x in live_xs), key=lambda z: z[0])
        return best[1], {"mode": "cell_epistemic"}

    if pname == "JOINT-MODEL-CELL":
        best = max(((tracker.joint_model_cell_ig(x) / (1.0 + 0.35 * seen.get(x, 0)), x) for x in live_xs), key=lambda z: z[0])
        return best[1], {"mode": "joint_model_cell"}

    if pname == "STRONG-GENERAL-ACTIVE":
        # Strong bottom-up active: JOINT-MODEL-CELL + stratified cell coverage floor (ZERO upper invariant!)
        best = None
        for x in live_xs:
            j_ig = tracker.joint_model_cell_ig(x)
            # Mild coverage floor over the top-3 plausible masks' least-visited cells
            cov = 0.0
            for w, (a, b), counts in zip(tracker.ws, MASKS_2, tracker.cell_counts):
                if w >= 0.05:
                    k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
                    cov += w / (1.0 + counts[k][0])
            score = (j_ig + 0.12 * cov) / (1.0 + 0.4 * seen.get(x, 0))
            if best is None or score > best[0]:
                best = (score, x)
        return best[1], {"mode": "strong_general_active"}

    # TOPDOWN-ONLY or TOPDOWN-JOINT: use upper invariants on w3_target_obs to guide source query (NEVER for approval!)
    invs = inv_bundle["cross_marg_020"] + inv_bundle["single_prov_020"]
    if not invs or len(w3_target_obs) < 4:
        # Clean fallback when no upper invariant exists (e.g. IID Null!)
        fn = tracker.joint_model_cell_ig if pname == "TOPDOWN-JOINT" else tracker.model_bald_ig
        best = max(((fn(x) / (1.0 + 0.35 * seen.get(x, 0)), x) for x in live_xs), key=lambda z: z[0])
        return best[1], {"mode": f"{pname.lower()}_fallback_no_inv"}

    other_vec = other_tracker.approved_vec if other_tracker.approved_vec is not None else other_tracker.vecs[other_tracker.map_idx]
    top_m = sorted(range(len(tracker.ws)), key=lambda i: -tracker.ws[i])[:6]
    td_logs = []
    obs_key = tuple(w3_target_obs)
    other_key = tuple(other_vec)
    inv_key = tuple(inv["iid"] for inv in invs)
    for mi in top_m:
        cand_key = tuple(tracker.vecs[mi])
        ck = (inv_key, tracker.src_a, other_key, cand_key, obs_key)
        t_ev = _TD_COMPAT_CACHE.get(ck)
        if t_ev is None:
            cvecs = {"W3_C0": other_vec, "W3_C1": tracker.vecs[mi]} if tracker.src_a == 1 else {"W3_C0": tracker.vecs[mi], "W3_C1": other_vec}
            bds, _ = build_normalized_bindings(
                invs, [(1.0, cvecs, True)],
                shrinkage_grid=(0.5, 1.0), max_bindings_cap=300,
                use_coherent_weights=True, preserve_equiv_mass=True,
            )
            ev = evaluate_coherent_bindings(bds, w3_target_obs, top_k_pred=None) if bds else None
            t_ev = ev["marg_log_ev"] if ev is not None else 0.0
            _TD_COMPAT_CACHE[ck] = t_ev
        td_logs.append(math.log(max(tracker.ws[mi], 1e-9)) + 0.65 * t_ev)

    q_sub = softmax_list(td_logs)
    q_td = [0.0] * len(tracker.ws)
    for mi, qw in zip(top_m, q_sub):
        q_td[mi] = qw

    best = None
    for x in live_xs:
        p_td = sum(w * g[x] for w, g in zip(q_td, tracker.grids))
        h_td = sum(w * binary_entropy(g[x]) for w, g in zip(q_td, tracker.grids))
        bald_td = max(0.0, binary_entropy(p_td) - h_td)
        p_bu = sum(w * g[x] for w, g in zip(tracker.ws, tracker.grids))
        disagree = abs(p_td - p_bu)
        if pname == "TOPDOWN-JOINT":
            # Combine top-down model posterior with exact cell-epistemic IG inside q_td's masks!
            cell_td = 0.0
            for w, (a, b), counts in zip(q_td, MASKS_2, tracker.cell_counts):
                if w < 1e-4:
                    continue
                k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
                cell_td += w * cell_epistemic_ig(counts[k][0], counts[k][1])
            score = (bald_td + cell_td + 0.45 * disagree) / (1.0 + 0.4 * seen.get(x, 0))
        else:
            score = (bald_td + 0.45 * disagree) / (1.0 + 0.4 * seen.get(x, 0))
        if best is None or score > best[0]:
            best = (score, x)
    return best[1], {"mode": pname.lower()}


class Session20:
    """Worker RPC session running Exp A (identical experience), Exp B (CRN active), and Exp C (3-round iterative)."""

    def __init__(self):
        self.c = None
        self.world_concepts = {}
        self.discovery_rels = []
        self.inv_bundle = {}
        # Exp A state (shared W3 sources & target obs)
        self.exp_a_src = {}
        self.exp_a_obs = []
        # Exp B state (8 exploration policies on same HIERARCHICAL-FULL backbone)
        self.exp_b_src = {}
        self.exp_b_obs = []
        # Exp C state (3 iterative policies with independent source & target obs histories)
        self.exp_c_state = {}

    def init(self, config):
        self.c = config
        return {"ok": True}

    def learn_discovery_world(self, world_idx, source_data, target_obs):
        c_dags = {}
        src_events = []
        for src_a in (0, 1):
            tr, va = source_data[str(src_a)]
            tr_obj = FreshVerifySourceTracker(src_a, tr, va, self.c["source_gates"])
            ev = tr_obj.summary()
            if tr_obj.status == "APPROVED_CONCEPT":
                cid = f"W{world_idx}_C{src_a}"
                c_dags[cid] = tr_obj.approved_dag
                ev["cid"] = cid
            src_events.append(ev)
        self.world_concepts[world_idx] = c_dags
        rel = learn_discovery_relation_20(world_idx, target_obs, c_dags)
        self.discovery_rels.append(rel)
        return {
            "world_idx": world_idx,
            "n_concepts": len(c_dags),
            "sources": src_events,
            "relation": {
                "rid": rel["rid"],
                "arity": rel["arity"],
                "inputs": rel["inputs"],
                "counts": rel["counts"],
                "effect_spread": rel["effect_spread"],
            },
        }

    def discover_invariants(self):
        # Build all 3 discovery variants for clean Exp A orthogonal ablation
        raw_019 = discover_count_preserving_invariants(
            self.discovery_rels, min_pool_bf=1.2, min_effect=self.c["discovery_min_effect"], top_m=3,
        )
        for x in raw_019:
            x["origin_type"] = "MULTI_WORLD_INVARIANT"
        exact_marg, _ = discover_coherent_invariants(
            self.discovery_rels,
            min_marg_bf=self.c["discovery_min_marg_log_bf"],
            min_effect=self.c["discovery_min_effect"],
            allow_cross_arity=False,
            include_single_source=False,
        )
        cross_marg, single_prov = discover_coherent_invariants(
            self.discovery_rels,
            min_marg_bf=self.c["discovery_min_marg_log_bf"],
            min_effect=self.c["discovery_min_effect"],
            allow_cross_arity=True,
            include_single_source=True,
        )
        self.inv_bundle = {
            "exact_maxbf_019": raw_019,
            "exact_marg_020": exact_marg,
            "cross_marg_020": cross_marg,
            "single_prov_020": single_prov,
        }
        return {
            "n_exact_019": len(raw_019),
            "n_exact_marg_020": len(exact_marg),
            "n_cross_marg_020": len(cross_marg),
            "n_single_prov_020": len(single_prov),
            "cross_marg_invariants": [
                {
                    "iid": x["iid"],
                    "origin_type": x["origin_type"],
                    "discovery_mode": x["discovery_mode"],
                    "arity": x["arity"],
                    "marg_log_bf": x["marg_log_bf"],
                    "sharing_posterior": x["sharing_posterior"],
                    "alignment_dropped_mass": x["alignment_dropped_mass"],
                }
                for x in cross_marg
            ],
        }

    # ---------- EXPERIMENT A: Identical Experience Replay ----------
    def exp_a_init(self, source_data):
        for src_a in (0, 1):
            tr, va = source_data[str(src_a)]
            self.exp_a_src[src_a] = FreshVerifySourceTracker(src_a, tr, va, self.c["source_gates"])
        self.exp_a_obs = []
        return {"sources": [self.exp_a_src[0].summary(), self.exp_a_src[1].summary()]}

    def exp_a_observe_and_lock(self, batch_obs, sealed_xs, include_ablations=False):
        for x, y in batch_obs:
            self.exp_a_obs.append((int(x), int(y)))
        pools_soft = build_concept_pools(self.exp_a_src[0], self.exp_a_src[1], allow_soft_bind=True)
        out = {}
        for pname in self.c["exp_a_policies"]:
            grid, meta = run_inference_policy(
                pname, self.exp_a_obs, pools_soft, self.inv_bundle, self.discovery_rels, self.c,
            )
            entry = {"sealed_preds": [round(grid[x], 6) for x in sealed_xs], **meta}
            if include_ablations and pname == "HIERARCHICAL-FULL":
                abls = {}
                for amode in ("remove_base_invariant_only", "remove_scoped_revision_only", "remove_both_invariants"):
                    ag, _ = run_inference_policy(
                        pname, self.exp_a_obs, pools_soft, self.inv_bundle, self.discovery_rels, self.c, ablation_mode=amode,
                    )
                    abls[amode] = [round(ag[x], 6) for x in sealed_xs]
                entry["ablations"] = abls
            out[pname] = entry
        return {"policies": out}

    # ---------- EXPERIMENT B: Cell-Epistemic Exploration on Same HIERARCHICAL-FULL Backbone ----------
    def exp_b_init(self, source_data, init_target_obs):
        self.exp_b_obs = [(int(x), int(y)) for x, y in init_target_obs]
        self.exp_b_src = {}
        for pname in self.c["exp_b_policies"]:
            self.exp_b_src[pname] = {
                0: FreshVerifySourceTracker(0, source_data["0"][0], source_data["0"][1], self.c["source_gates"]),
                1: FreshVerifySourceTracker(1, source_data["1"][0], source_data["1"][1], self.c["source_gates"]),
            }
        ref = self.exp_b_src["TOPDOWN-JOINT"]
        return {"unapproved": [a for a in (0, 1) if not ref[a].status == "APPROVED_CONCEPT"]}

    def exp_b_propose_step(self, src_a, live_xs, shared_rand_x):
        props = {}
        for pname in self.c["exp_b_policies"]:
            tr = self.exp_b_src[pname][src_a]
            otr = self.exp_b_src[pname][1 - src_a]
            x, _ = _select_exp_b_source_probe(
                pname, tr, otr, self.exp_b_obs, self.inv_bundle, live_xs, shared_rand_x, self.c,
            )
            props[pname] = int(x)
        return {"proposals": props}

    def exp_b_deliver_train(self, src_a, outcomes):
        for pname, (x, y) in outcomes.items():
            self.exp_b_src[pname][src_a].add_train_obs(x, y)
        return {"ok": True}

    def exp_b_verify_and_finalize(self, src_a, fresh_verify_obs, remaining_target_obs, sealed_xs):
        for x, y in remaining_target_obs:
            self.exp_b_obs.append((int(x), int(y)))
        out = {}
        for pname in self.c["exp_b_policies"]:
            t0, t1 = self.exp_b_src[pname][0], self.exp_b_src[pname][1]
            if fresh_verify_obs:
                self.exp_b_src[pname][src_a].verify_once(fresh_verify_obs)
            pools = build_concept_pools(t0, t1, allow_soft_bind=True)
            grid, meta = run_inference_policy(
                "HIERARCHICAL-FULL", self.exp_b_obs, pools, self.inv_bundle, self.discovery_rels, self.c,
            )
            out[pname] = {
                "sealed_preds": [round(grid[x], 6) for x in sealed_xs],
                **meta,
                "final_src1": t1.summary(),
            }
        return {"policies": out}

    # ---------- EXPERIMENT C: 3-Round Iterative Bidirectional Knowledge Formation ----------
    def exp_c_init(self, source_data, init_target_obs):
        self.exp_c_state = {}
        for pname in self.c["exp_c_policies"]:
            self.exp_c_state[pname] = {
                "src": {
                    0: FreshVerifySourceTracker(0, source_data["0"][0], source_data["0"][1], self.c["source_gates"]),
                    1: FreshVerifySourceTracker(1, source_data["1"][0], source_data["1"][1], self.c["source_gates"]),
                },
                "tgt_obs": [(int(x), int(y)) for x, y in init_target_obs],
                "round_choices": [],
            }
        return {"ok": True}

    def exp_c_choose_round_modality(self, round_idx, live_xs):
        choices = {}
        for pname, st in self.exp_c_state.items():
            t0, t1 = st["src"][0], st["src"][1]
            if pname == "ITER-FIXED-SCHEDULE":
                mode = "PROBE_SOURCE" if (round_idx == 0 and t1.status != "APPROVED_CONCEPT") else "PROBE_TARGET"
                u_src, u_tgt = 0.0, 0.0
            else:
                # Autonomous comparison of lower-concept epistemic IG vs target predictive uncertainty
                u_src = t1.max_epistemic_uncertainty(live_xs) if t1.status != "APPROVED_CONCEPT" else 0.0
                pools = build_concept_pools(t0, t1, allow_soft_bind=True)
                g_cur, _ = run_inference_policy(
                    "HIERARCHICAL-FULL", st["tgt_obs"], pools, self.inv_bundle, self.discovery_rels, self.c,
                )
                # Epistemic target uncertainty proxy: average predictive entropy on unvisited live_xs scaled by 1/(1+n/16)
                seen_t = {x for x, _ in st["tgt_obs"]}
                unseen_live = [x for x in live_xs if x not in seen_t] or live_xs
                u_tgt = (sum(binary_entropy(g_cur[x]) for x in unseen_live) / len(unseen_live)) * (0.35 / (1.0 + len(st["tgt_obs"]) / 16.0))
                mode = "PROBE_SOURCE" if u_src >= u_tgt else "PROBE_TARGET"
            st["round_choices"].append({"round": round_idx, "mode": mode, "u_src": round(u_src, 4), "u_tgt": round(u_tgt, 4)})
            choices[pname] = mode
        return {"choices": choices}

    def exp_c_propose_probe(self, pname, mode, live_xs, shared_rand_x):
        st = self.exp_c_state[pname]
        t0, t1 = st["src"][0], st["src"][1]
        if mode == "PROBE_SOURCE":
            sub_pol = "TOPDOWN-JOINT" if pname != "ITER-NO-UPPER-GUIDANCE" else "STRONG-GENERAL-ACTIVE"
            x, _ = _select_exp_b_source_probe(
                sub_pol, t1, t0, st["tgt_obs"], self.inv_bundle, live_xs, shared_rand_x, self.c,
            )
            return {"x": int(x)}
        # PROBE_TARGET: pick live x with highest predictive entropy / unvisited coverage
        seen_t = {}
        for x, _ in st["tgt_obs"]:
            seen_t[x] = seen_t.get(x, 0) + 1
        pools = build_concept_pools(t0, t1, allow_soft_bind=True)
        inf_pol = "HIERARCHICAL-FULL" if pname != "ITER-NO-UPPER-GUIDANCE" else "NO-INVARIANT"
        g_cur, _ = run_inference_policy(inf_pol, st["tgt_obs"], pools, self.inv_bundle, self.discovery_rels, self.c)
        best = max(((binary_entropy(g_cur[x]) / (1.0 + 0.8 * seen_t.get(x, 0)), x) for x in live_xs), key=lambda z: z[0])
        return {"x": int(best[1])}

    def exp_c_deliver_probe(self, pname, mode, x, y):
        st = self.exp_c_state[pname]
        if mode == "PROBE_SOURCE":
            st["src"][1].add_train_obs(x, y)
        else:
            st["tgt_obs"].append((int(x), int(y)))
        return {"ok": True}

    def exp_c_verify_src1(self, pname, fresh_verify_obs):
        ok = self.exp_c_state[pname]["src"][1].verify_once(fresh_verify_obs)
        return {"approved": ok}

    def exp_c_finalize(self, sealed_xs):
        out = {}
        for pname, st in self.exp_c_state.items():
            t0, t1 = st["src"][0], st["src"][1]
            pools = build_concept_pools(t0, t1, allow_soft_bind=True)
            grid, meta = run_inference_policy(
                "HIERARCHICAL-FULL", st["tgt_obs"], pools, self.inv_bundle, self.discovery_rels, self.c,
            )
            out[pname] = {
                "sealed_preds": [round(grid[x], 6) for x in sealed_xs],
                **meta,
                "final_src1": t1.summary(),
                "round_choices": st["round_choices"],
                "n_tgt_obs": len(st["tgt_obs"]),
            }
        return {"policies": out}

    def finalize_summary(self):
        mem = {
            "concepts_bytes": json_bytes(self.world_concepts),
            "relations_bytes": json_bytes([r["lossless_prog"] for r in self.discovery_rels]),
            "counts_bytes": json_bytes([r["counts"] for r in self.discovery_rels]),
            "invariants_bytes": json_bytes(self.inv_bundle.get("cross_marg_020", [])),
        }
        mem["total_serialized_bytes"] = sum(mem.values())
        return {"memory_bytes": mem}


def serve():
    start = time.process_time()
    sess = Session20()
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        res = getattr(sess, op)(**args)
        print(json.dumps(res, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
