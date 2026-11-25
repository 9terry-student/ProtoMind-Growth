"""Bidirectional concept-invariant co-discovery, count-preserving invariants, and 10 causal controls for H-B-INQUIRY-019."""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys
import time

if __package__:
    from inquiry_010.core import dag_value, encode_dag, fitted, logprob, predict, raw_masks
    from inquiry_014.policy import clamp, raw_poly_features, softmax_weights
    from inquiry_015.policy import AdaptiveFamily, build_raw_masks_priors, concept_factor_features, fit_logistic_laplace, laplace_probit_predict, logsumexp
    from inquiry_016.policy import PREDS_1BIT, PREDS_2BIT
    from inquiry_018.compress import build_lossless_table_program, json_bytes, program_dependencies
    from inquiry_019.invariant import (
        binding_predictive_prob,
        build_outside_orbit_shuffled_invariant,
        counts_to_probs,
        discover_count_preserving_invariants,
        enumerate_count_bindings,
        get_symmetry_group,
        observed_effect_spread,
        transform_counts,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    import prior015
    import prior016
    import compress as comp_mod
    import invariant as inv_mod
    dag_value, encode_dag, fitted, logprob, predict, raw_masks = (
        prior.dag_value, prior.encode_dag, prior.fitted, prior.logprob, prior.predict, prior.raw_masks,
    )
    clamp, raw_poly_features, softmax_weights = prior014.clamp, prior014.raw_poly_features, prior014.softmax_weights
    AdaptiveFamily, build_raw_masks_priors, concept_factor_features, fit_logistic_laplace, laplace_probit_predict, logsumexp = (
        prior015.AdaptiveFamily, prior015.build_raw_masks_priors, prior015.concept_factor_features,
        prior015.fit_logistic_laplace, prior015.laplace_probit_predict, prior015.logsumexp,
    )
    PREDS_1BIT, PREDS_2BIT = prior016.PREDS_1BIT, prior016.PREDS_2BIT
    build_lossless_table_program, json_bytes, program_dependencies = (
        comp_mod.build_lossless_table_program, comp_mod.json_bytes, comp_mod.program_dependencies,
    )
    (
        binding_predictive_prob,
        build_outside_orbit_shuffled_invariant,
        counts_to_probs,
        discover_count_preserving_invariants,
        enumerate_count_bindings,
        get_symmetry_group,
        observed_effect_spread,
        transform_counts,
    ) = (
        inv_mod.binding_predictive_prob,
        inv_mod.build_outside_orbit_shuffled_invariant,
        inv_mod.counts_to_probs,
        inv_mod.discover_count_preserving_invariants,
        inv_mod.enumerate_count_bindings,
        inv_mod.get_symmetry_group,
        inv_mod.observed_effect_spread,
        inv_mod.transform_counts,
    )

MASKS_2 = [(a, b) for a in range(6) for b in range(a + 1, 6)]
ALL_PREDS = PREDS_1BIT + PREDS_2BIT


def softmax_list(xs):
    if not xs:
        return []
    m = max(xs)
    es = [math.exp(max(-50.0, min(50.0, v - m))) for v in xs]
    s = sum(es) or 1.0
    return [e / s for e in es]


def binary_entropy(p):
    p = clamp(p)
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def table_grid_vecs(obs, vecs):
    stats = {}
    for x, y in obs:
        key = tuple(v[x] for v in vecs)
        n, o = stats.get(key, (0, 0))
        stats[key] = (n + 1, o + y)
    return [
        clamp((stats.get(tuple(v[x] for v in vecs), (0, 0))[1] + 0.5) /
              (stats.get(tuple(v[x] for v in vecs), (0, 0))[0] + 1.0))
        for x in range(64)
    ]


def eval_mask_posterior(train_obs):
    """Exact Bayesian posterior over all 15 2-bit axis pairs from direct source observations only."""
    log_mlls = []
    grids = []
    vecs = []
    for a, b in MASKS_2:
        stats = {}
        for x, y in train_obs:
            k = (((x >> a) & 1) << 1) | ((x >> b) & 1)
            n, o = stats.get(k, (0, 0))
            stats[k] = (n + 1, o + y)
        mll = sum(
            math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
            for n, o in stats.values()
        )
        grid = [
            clamp((stats.get((((x >> a) & 1) << 1) | ((x >> b) & 1), (0, 0))[1] + 0.5) /
                  (stats.get((((x >> a) & 1) << 1) | ((x >> b) & 1), (0, 0))[0] + 1.0))
            for x in range(64)
        ]
        log_mlls.append(mll)
        grids.append(grid)
        vecs.append([int(v >= 0.5) for v in grid])
    ws = softmax_list(log_mlls)
    return ws, log_mlls, grids, vecs


class SourceConceptTracker:
    """Strictly separates direct source train/verify observations and PROVISIONAL vs APPROVED concepts."""

    def __init__(self, src_a, train_obs, verify_obs, source_gates):
        self.src_a = src_a
        self.train_obs = [tuple(p) for p in train_obs]
        self.verify_obs = [tuple(p) for p in verify_obs]
        self.gates = source_gates
        self.extra_count = 0
        self.status = "PROVISIONAL_CONCEPT"
        self.approved_vec = None
        self.approved_dag = None
        self.margin = 0.0
        self.effect = 0.0
        self.ws = []
        self.grids = []
        self.vecs = []
        self.map_idx = 0
        self.refresh()

    def add_extra_obs(self, x, y):
        """Strict alternating split: even extra probes -> train, odd extra probes -> independent verify."""
        if self.extra_count % 2 == 0:
            self.train_obs.append((int(x), int(y)))
        else:
            self.verify_obs.append((int(x), int(y)))
        self.extra_count += 1
        self.refresh()

    def refresh(self):
        self.ws, log_mlls, self.grids, self.vecs = eval_mask_posterior(self.train_obs)
        self.map_idx = max(range(len(self.ws)), key=lambda i: self.ws[i])
        grid = self.grids[self.map_idx]
        if not self.verify_obs:
            self.margin = 0.0
            self.effect = max(grid) - min(grid)
            self.status = "PROVISIONAL_CONCEPT"
            self.approved_vec = None
            self.approved_dag = None
            return
        ys = [y for _, y in self.verify_obs]
        mean_y = sum(ys) / len(ys)
        null_ll = 0.0 if mean_y in (0, 1) else sum(logprob(mean_y, y) for y in ys)
        self.margin = sum(logprob(clamp(grid[x]), y) for x, y in self.verify_obs) - null_ll
        self.effect = max(grid) - min(grid)
        min_vn = int(self.gates.get("min_verify_n", 10))
        if (
            len(self.verify_obs) >= min_vn
            and self.margin >= self.gates["source_log_margin"]
            and self.effect >= self.gates["source_effect"]
        ):
            self.status = "APPROVED_CONCEPT"
            self.approved_vec = list(self.vecs[self.map_idx])
            dag = encode_dag(self.approved_vec)
            self.approved_dag = {"root": dag["root"], "nodes": [list(n) for n in dag["nodes"]]}
        else:
            self.status = "PROVISIONAL_CONCEPT"
            self.approved_vec = None
            self.approved_dag = None

    def top_provisional_candidates(self, k=4):
        order = sorted(range(len(self.ws)), key=lambda i: -self.ws[i])[:k]
        tot = sum(self.ws[i] for i in order) or 1.0
        return [(i, self.ws[i] / tot, self.vecs[i], self.grids[i]) for i in order]

    def summary(self):
        return {
            "src_a": self.src_a,
            "status": self.status,
            "approved": self.status == "APPROVED_CONCEPT",
            "n_train": len(self.train_obs),
            "n_verify": len(self.verify_obs),
            "margin": round(self.margin, 4),
            "effect": round(self.effect, 4),
            "map_mask": MASKS_2[self.map_idx],
            "map_vec": list(self.vecs[self.map_idx]),
        }


def learn_discovery_relation_19(world_idx, obs, concept_dags):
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


def _score_bindings_on_obs(bindings, obs, use_counts=True):
    """Exact sequential (prequential) log-likelihood of each binding on W3 target obs."""
    log_liks = []
    stats_list = []
    for b in bindings:
        cell_stats = {}
        ll = math.log(max(b["align_weight"], 1e-9))
        for x, y in obs:
            p = binding_predictive_prob(b, x, cell_stats if use_counts else None)
            ll += logprob(p, y)
            c = b["idx64"][x]
            n, o = cell_stats.get(c, (0, 0))
            cell_stats[c] = (n + 1, o + y)
        log_liks.append(ll)
        stats_list.append(cell_stats)
    return log_liks, stats_list


def _select_best_scope_revision(binding, obs, use_counts, scope_gated, min_valid_n, min_valid_gain):
    """Select exception predicate strictly on past `obs` and enforce optional valid-region independent gate."""
    if len(obs) < (min_valid_n + 2 if scope_gated else 8):
        return None
    # Precompute binding predictions on obs (using prior-only counts to prevent circular self-fitting)
    base_ps = [binding_predictive_prob(binding, x, None) for x, _ in obs]
    best = None
    for pname, pmask in ALL_PREDS:
        valid_idx = [i for i, (x, _) in enumerate(obs) if pmask[x] == 0]
        exc_idx = [i for i, (x, _) in enumerate(obs) if pmask[x] == 1]
        if len(exc_idx) < 3 or len(valid_idx) < (min_valid_n if scope_gated else 4):
            continue
        # Valid-region independent gain of base invariant over empirical null on valid region alone
        v_ys = [obs[i][1] for i in valid_idx]
        v_mean = sum(v_ys) / len(v_ys)
        v_null = 0.0 if v_mean in (0, 1) else sum(logprob(v_mean, y) for y in v_ys)
        v_base = sum(logprob(base_ps[i], obs[i][1]) for i in valid_idx)
        v_gain = v_base - v_null
        if scope_gated and v_gain < min_valid_gain:
            continue

        # Exception region fit: either negated base invariant or empirical exception rate
        e_base = sum(logprob(base_ps[i], obs[i][1]) for i in exc_idx)
        e_neg = sum(logprob(clamp(1.0 - base_ps[i]), obs[i][1]) for i in exc_idx)
        e_ys = [obs[i][1] for i in exc_idx]
        e_rate = clamp((sum(e_ys) + 0.5) / (len(e_ys) + 1.0))
        e_const = sum(logprob(e_rate, y) for y in e_ys)
        if e_neg >= e_const:
            exc_mode = "neg_base"
            e_best = e_neg
        else:
            exc_mode = "const"
            e_best = e_const
        exc_gain = e_best - e_base
        if exc_gain < 0.8:
            continue
        score = (v_gain + exc_gain) if scope_gated else exc_gain
        if best is None or score > best[0]:
            best = (score, pname, pmask, exc_mode, e_rate, len(valid_idx), v_gain, exc_gain)
    if best is None:
        return None
    _, pname, pmask, exc_mode, e_rate, n_valid, v_gain, exc_gain = best
    return {
        "predicate": pname,
        "pmask": pmask,
        "exc_mode": exc_mode,
        "exc_rate": e_rate,
        "n_valid": n_valid,
        "valid_log_gain": round(v_gain, 4),
        "exc_log_gain": round(exc_gain, 4),
    }


def _eval_hierarchical_policy(discovery_rels, concept_vecs, obs):
    """STRONG-HIERARCHICAL: learnable symmetry alignment + continuous shrinkage lambda in {0, 0.25, 0.5, 0.75, 1.0}."""
    if not obs:
        return [0.5] * 64, {"best_lambda": 0.0, "n_candidates": 0}
    cids = sorted(concept_vecs.keys())
    raw_vecs = [[(x >> r) & 1 for x in range(64)] for r in range(6)]
    lambdas = (0.0, 0.25, 0.5, 0.75, 1.0)
    # Pool W1 and W2 source tables into candidate priors via learnable symmetry alignments
    cands = []  # (log_mll, grid64, meta)

    # Pure local unpooled models (lambda = 0)
    if len(cids) >= 2:
        base = [concept_vecs[cids[0]], concept_vecs[cids[1]]]
        for r in range(6):
            vecs = base + [raw_vecs[r]]
            stats = {}
            ll = -math.log(6.0)
            for x, y in obs:
                key = (vecs[0][x], vecs[1][x], vecs[2][x])
                n, o = stats.get(key, (0, 0))
                ll += logprob(clamp((o + 0.5) / (n + 1.0)), y)
                stats[key] = (n + 1, o + y)
            grid = [
                clamp((stats.get((vecs[0][x], vecs[1][x], vecs[2][x]), (0, 0))[1] + 0.5) /
                      (stats.get((vecs[0][x], vecs[1][x], vecs[2][x]), (0, 0))[0] + 1.0))
                for x in range(64)
            ]
            cands.append((ll, grid, 0.0))

    # Learnable-alignment hierarchical shrinkage from W1 & W2 relations directly
    if len(cids) >= 2 and discovery_rels:
        for rel in discovery_rels:
            k = rel["arity"]
            if k not in (3, 4):
                continue
            r_counts = rel["counts"]
            if observed_effect_spread(r_counts) < 0.35:
                continue
            # Deduplicate orbit of this source relation
            seen_tc = {}
            for perm, in_flips, out_flip in get_symmetry_group(k):
                tc = transform_counts(r_counts, k, perm, in_flips, out_flip)
                sig = tuple((n, o) for n, o in tc)
                if sig not in seen_tc:
                    seen_tc[sig] = tc
            tc_list = list(seen_tc.values())
            combos = (
                [[concept_vecs[cids[0]], concept_vecs[cids[1]], raw_vecs[r]] for r in range(6)]
                if k == 3
                else [
                    [concept_vecs[cids[0]], concept_vecs[cids[1]], raw_vecs[r1], raw_vecs[r2]]
                    for r1 in range(6) for r2 in range(r1 + 1, 6)
                ]
            )
            # Precompute idx64 per combo
            pen = -math.log(max(1, len(combos) * len(tc_list) * len(lambdas)))
            for vecs in combos:
                idx64 = []
                for x in range(64):
                    idx = 0
                    for v in vecs:
                        idx = (idx << 1) | int(v[x])
                    idx64.append(idx)
                for tc in tc_list:
                    for lam in lambdas[1:]:
                        stats = {}
                        ll = pen
                        for x, y in obs:
                            c = idx64[x]
                            n0, o0 = tc[c]
                            eff_n0 = min(lam * n0, 6.0) if n0 > 0 else 0.0
                            eff_o0 = eff_n0 * (o0 / n0) if n0 > 0 else 0.0
                            nw, ow = stats.get(c, (0, 0))
                            p = clamp((0.5 + eff_o0 + ow) / (1.0 + eff_n0 + nw))
                            ll += logprob(p, y)
                            stats[c] = (nw + 1, ow + y)
                        cands.append((ll, (idx64, tc, lam, stats), lam))

    # Add simple empirical null candidate
    n_obs = len(obs)
    o_obs = sum(y for _, y in obs)
    null_ll = 0.0
    rn, ro = 0, 0
    for _, y in obs:
        null_ll += logprob(clamp((ro + 0.5) / (rn + 1.0)), y)
        rn += 1
        ro += y
    null_grid = [clamp((o_obs + 0.5) / (n_obs + 1.0))] * 64
    cands.append((null_ll, null_grid, 0.0))

    # Keep top-32 candidates by marginal likelihood for fast exact BMA
    cands.sort(key=lambda z: -z[0])
    top = cands[:32]
    ws = softmax_list([z[0] for z in top])
    grid_out = [0.0] * 64
    for w, (_, payload, _) in zip(ws, top):
        if isinstance(payload, list):
            for x in range(64):
                grid_out[x] += w * payload[x]
        else:
            idx64, tc, lam, stats = payload
            for x in range(64):
                c = idx64[x]
                n0, o0 = tc[c]
                eff_n0 = min(lam * n0, 6.0) if n0 > 0 else 0.0
                eff_o0 = eff_n0 * (o0 / n0) if n0 > 0 else 0.0
                nw, ow = stats.get(c, (0, 0))
                grid_out[x] += w * clamp((0.5 + eff_o0 + ow) / (1.0 + eff_n0 + nw))
    return [clamp(v) for v in grid_out], {"best_lambda": top[0][2], "n_candidates": len(cands)}


class PolicyAgent19:
    """Single isolated causal control policy maintaining its own W3 concept trackers and W3 target model."""

    def __init__(self, name, config, invariants, outside_orbit_invariants, discovery_rels):
        self.name = name
        self.c = config
        self.discovery_rels = discovery_rels
        self.use_counts = name != "BASE-018"
        self.allow_soft_bind = name in (
            "TOPDOWN", "GENERAL-ACTIVE", "RANDOM-EXTRA", "SOFT-BIND",
            "SHUFFLED-OUTSIDE-ORBIT", "STRONG-HIERARCHICAL",
        )
        self.scope_gated = name in (
            "TOPDOWN", "GENERAL-ACTIVE", "RANDOM-EXTRA", "SCOPE-GATED",
            "NO-INVARIANT", "SHUFFLED-OUTSIDE-ORBIT",
        )
        self.use_invariant = name not in ("NO-INVARIANT", "STRONG-HIERARCHICAL")
        self.invariants = outside_orbit_invariants if name == "SHUFFLED-OUTSIDE-ORBIT" else (invariants if self.use_invariant else [])
        self.is_hierarchical = name == "STRONG-HIERARCHICAL"

        self.src_trackers = {}
        self.initial_src_status = {}
        self.probe_trace = []
        self.w3_obs = []
        self.verified_invariant_promoted = False
        self.verified_revision_promoted = False
        self.last_meta = {}

    def init_w3_sources(self, src_data):
        for src_a in (0, 1):
            tr, va = src_data[str(src_a)]
            tracker = SourceConceptTracker(src_a, tr, va, self.c["source_gates"])
            self.src_trackers[src_a] = tracker
            self.initial_src_status[src_a] = tracker.summary()

    def _active_concept_pools(self):
        """Return list of (pool_weight, concept_vecs_dict, used_provisional_bool) for W3 bindings."""
        t0, t1 = self.src_trackers[0], self.src_trackers[1]
        if t0.status == "APPROVED_CONCEPT" and t1.status == "APPROVED_CONCEPT":
            return [(1.0, {"W3_C0": t0.approved_vec, "W3_C1": t1.approved_vec}, False)]
        if not self.allow_soft_bind:
            # Hard approval only: return only approved concepts (< 2 -> 0 invariant bindings!)
            d = {}
            if t0.status == "APPROVED_CONCEPT":
                d["W3_C0"] = t0.approved_vec
            if t1.status == "APPROVED_CONCEPT":
                d["W3_C1"] = t1.approved_vec
            return [(1.0, d, False)]
        # Soft-bind allowed: mix top provisional concept candidates weighted by direct source posterior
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

    def select_next_source_probe(self, src_a, live_xs, shared_random_x):
        """Choose the next direct source probe x in live_xs under equal budget for all policies."""
        tracker = self.src_trackers[src_a]
        # Avoid repeating the exact same x if unvisited live_xs remain
        seen_counts = {}
        for x, _ in tracker.train_obs + tracker.verify_obs:
            seen_counts[x] = seen_counts.get(x, 0) + 1

        if self.name in ("BASE-018", "COUNT-ONLY", "SOFT-BIND", "SCOPE-GATED", "RANDOM-EXTRA", "NO-INVARIANT"):
            chosen = shared_random_x
            self.probe_trace.append({"src_a": src_a, "x": chosen, "mode": "random"})
            return chosen

        # Bottom-up posterior over raw_masks(2)
        ws_src, _, grids_src, vecs_src = eval_mask_posterior(tracker.train_obs + tracker.verify_obs)

        if self.name in ("GENERAL-ACTIVE", "STRONG-HIERARCHICAL") or (not self.invariants) or (len(self.w3_obs) < 4):
            # Pure bottom-up BALD mutual information over source hypotheses
            best = None
            for x in live_xs:
                p_bar = sum(w * g[x] for w, g in zip(ws_src, grids_src))
                h_bar = sum(w * binary_entropy(g[x]) for w, g in zip(ws_src, grids_src))
                bald = binary_entropy(p_bar) - h_bar
                # Slight tie-break toward less-visited contexts
                score = bald / (1.0 + 0.35 * seen_counts.get(x, 0))
                if best is None or score > best[0]:
                    best = (score, x)
            chosen = best[1]
            self.probe_trace.append({"src_a": src_a, "x": chosen, "mode": "general_bald"})
            return chosen

        # TOPDOWN (or SHUFFLED-OUTSIDE-ORBIT): combine direct source posterior with upper-invariant target compatibility!
        other_a = 1 - src_a
        other_tr = self.src_trackers[other_a]
        other_vec = other_tr.approved_vec if other_tr.status == "APPROVED_CONCEPT" else other_tr.vecs[other_tr.map_idx]

        # Score top-8 source masks by compatibility with upper invariant on W3 target obs (NEVER used for approval!)
        top_m_idxs = sorted(range(len(ws_src)), key=lambda i: -ws_src[i])[:8]
        td_log_scores = []
        for mi in top_m_idxs:
            cvecs = {"W3_C0": other_vec, "W3_C1": vecs_src[mi]} if src_a == 1 else {"W3_C0": vecs_src[mi], "W3_C1": other_vec}
            best_inv_ll = -1e9
            for inv in self.invariants:
                bds = enumerate_count_bindings(inv, cvecs, use_counts=self.use_counts, max_bindings=400)
                if not bds:
                    continue
                lls, _ = _score_bindings_on_obs(bds, self.w3_obs, use_counts=self.use_counts)
                ml = logsumexp(lls) - math.log(len(lls))
                if ml > best_inv_ll:
                    best_inv_ll = ml
            if best_inv_ll <= -1e8:
                best_inv_ll = 0.0
            # Tempered combination of direct source posterior and top-down compatibility
            td_log_scores.append(math.log(max(ws_src[mi], 1e-9)) + 0.75 * best_inv_ll)

        q_sub = softmax_list(td_log_scores)
        q_td = [0.0] * len(ws_src)
        for mi, qw in zip(top_m_idxs, q_sub):
            q_td[mi] = qw

        # Pick x maximizing top-down BALD + disagreement between q_td and bottom-up p_src!
        best = None
        for x in live_xs:
            p_td = sum(w * g[x] for w, g in zip(q_td, grids_src))
            h_td = sum(w * binary_entropy(g[x]) for w, g in zip(q_td, grids_src))
            bald_td = binary_entropy(p_td) - h_td
            p_bu = sum(w * g[x] for w, g in zip(ws_src, grids_src))
            disagree = abs(p_td - p_bu)
            score = (bald_td + 0.65 * disagree) / (1.0 + 0.35 * seen_counts.get(x, 0))
            if best is None or score > best[0]:
                best = (score, x)
        chosen = best[1]
        self.probe_trace.append({
            "src_a": src_a,
            "x": chosen,
            "mode": "topdown_guided",
            "top_td_mask": MASKS_2[top_m_idxs[max(range(len(q_sub)), key=lambda i: q_sub[i])]],
            "top_bu_mask": MASKS_2[max(range(len(ws_src)), key=lambda i: ws_src[i])],
        })
        return chosen

    def observe_source_probe(self, src_a, x, y):
        self.src_trackers[src_a].add_extra_obs(x, y)

    def observe_w3_target(self, batch_obs):
        for x, y in batch_obs:
            self.w3_obs.append((int(x), int(y)))

    def predict_w3_grid(self, ablation_mode=None):
        """Predict 64-context probability grid on W3 via prequential Bayesian model averaging."""
        if not self.w3_obs:
            return [0.5] * 64, {
                "map_hypothesis": "NULL",
                "struct_weight": 0.0,
                "verified_invariant_promoted": False,
                "verified_revision_promoted": False,
                "scope_info": None,
            }

        # Special path for STRONG-HIERARCHICAL
        if self.is_hierarchical:
            pools = self._active_concept_pools()
            grid_mix = [0.0] * 64
            best_lam = 0.0
            for pw, cvecs, _ in pools:
                g, hm = _eval_hierarchical_policy(self.discovery_rels, cvecs, self.w3_obs)
                for x in range(64):
                    grid_mix[x] += pw * g[x]
                if pw >= 0.5:
                    best_lam = hm["best_lambda"]
            return [clamp(v) for v in grid_mix], {
                "map_hypothesis": f"HIERARCHICAL_L{best_lam}",
                "struct_weight": 1.0 if best_lam > 0 else 0.0,
                "verified_invariant_promoted": False,
                "verified_revision_promoted": False,
                "scope_info": None,
            }

        # Standard expert pool: NULL, RAW_POLY, COMP_TABLE, COMP_FACTOR, SHARED_INVARIANT, INVARIANT_REVISED
        obs = self.w3_obs
        pools = self._active_concept_pools()
        if ablation_mode == "remove_recovered_concept_only":
            # Drop W3_C1 if it started unapproved (scarce) to isolate recovered concept's causal contribution
            if not self.initial_src_status[1]["approved"]:
                pools = [(1.0, {"W3_C0": self.src_trackers[0].approved_vec} if self.src_trackers[0].approved_vec else {}, False)]

        # 1. Empirical NULL (prequential)
        ll_null = 0.0
        rn, ro = 0, 0
        for _, y in obs:
            ll_null += logprob(clamp((ro + 0.5) / (rn + 1.0)), y)
            rn += 1
            ro += y
        grid_null = [clamp((ro + 0.5) / (rn + 1.0))] * 64

        # 2. RAW_POLY logistic Laplace
        X_raw = [raw_poly_features(x) for x, _ in obs]
        y_all = [y for _, y in obs]
        w_raw, sig_raw, d_eff_raw, lap_ev_raw = fit_logistic_laplace(X_raw, y_all, self.c["logistic_l2"])
        grid_raw = [laplace_probit_predict(w_raw, sig_raw, raw_poly_features(x)) for x in range(64)]
        ll_raw = lap_ev_raw

        experts = {
            "NULL": (ll_null, grid_null),
            "RAW_POLY": (ll_raw - 0.5, grid_raw),
        }

        # 3. Local concept experts (COMP_TABLE & COMP_FACTOR) using MAP/approved concepts
        best_cvecs = pools[0][1] if pools else {}
        if len(best_cvecs) >= 2:
            c0v, c1v = best_cvecs["W3_C0"], best_cvecs["W3_C1"]
            # COMP_TABLE over (c0, c1, r_j)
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

            # COMP_FACTOR logistic over signed (c0, c1, c0*c1, r0..r5)
            def _cf_feat(xx):
                s0 = 2.0 * c0v[xx] - 1.0
                s1 = 2.0 * c1v[xx] - 1.0
                return [1.0, s0, s1, s0 * s1] + [2.0 * ((xx >> j) & 1) - 1.0 for j in range(6)]
            X_cf = [_cf_feat(x) for x, _ in obs]
            w_cf, sig_cf, d_eff_cf, lap_ev_cf = fit_logistic_laplace(X_cf, y_all, self.c["logistic_l2"])
            grid_cf = [laplace_probit_predict(w_cf, sig_cf, _cf_feat(x)) for x in range(64)]
            ll_cf = lap_ev_cf - 0.5
            experts["COMP_FACTOR"] = (ll_cf, grid_cf)

        # 4. SHARED_INVARIANT & INVARIANT_REVISED experts
        inv_promoted = False
        rev_promoted = False
        scope_info = None
        if self.invariants and ablation_mode != "remove_both_invariants":
            all_bds = []
            for pw, cvecs, is_prov in pools:
                if len(cvecs) < 2:
                    continue
                for inv in self.invariants:
                    bds = enumerate_count_bindings(inv, cvecs, use_counts=self.use_counts, max_bindings=1200)
                    for b in bds:
                        b_copy = dict(b)
                        b_copy["align_weight"] = b["align_weight"] * pw
                        b_copy["from_provisional"] = is_prov
                        all_bds.append(b_copy)

            if all_bds:
                lls, stats_list = _score_bindings_on_obs(all_bds, obs, use_counts=self.use_counts)
                # Marginal log-evidence of SHARED_INVARIANT (uniform mixture over bindings)
                ll_inv = logsumexp(lls) - math.log(len(all_bds))
                best_bi = max(range(len(lls)), key=lambda i: lls[i])
                best_b = all_bds[best_bi]

                # Independent verification gate: strictly on W3 target sequential log-gain vs best local non-invariant
                best_local_ll = max(v[0] for v in experts.values())
                inv_gain = ll_inv - best_local_ll
                if (
                    len(obs) >= 16
                    and inv_gain >= self.c["invariant_verify_min_log_gain"]
                    and not best_b["from_provisional"]
                ):
                    inv_promoted = True

                # Mixture predictive grid for SHARED_INVARIANT
                top_idxs = sorted(range(len(lls)), key=lambda i: -lls[i])[:24]
                ws_b = softmax_list([lls[i] for i in top_idxs])
                grid_inv = [0.0] * 64
                for w, bi in zip(ws_b, top_idxs):
                    b = all_bds[bi]
                    st = stats_list[bi] if self.use_counts else None
                    for x in range(64):
                        grid_inv[x] += w * binding_predictive_prob(b, x, st)
                grid_inv = [clamp(v) for v in grid_inv]

                if ablation_mode != "remove_base_invariant_only":
                    experts["SHARED_INVARIANT"] = (ll_inv, grid_inv)

                # 5. INVARIANT_REVISED (strictly prequential selection vs out-of-sample verification!)
                if ablation_mode != "remove_scoped_revision_only":
                    min_vn = self.c["scope_gate_min_valid_n"]
                    min_vg = self.c["scope_gate_min_valid_log_gain"]
                    rev_ll_preq = 0.0
                    rev_active_steps = 0
                    # Evaluate strictly one-step-ahead: select scope on obs[:t], score on obs[t]
                    for t in range(len(obs)):
                        xt, yt = obs[t]
                        sc = _select_best_scope_revision(
                            best_b, obs[:t], self.use_counts, self.scope_gated, min_vn, min_vg
                        )
                        if sc is None:
                            p_t = binding_predictive_prob(best_b, xt, None)
                        else:
                            rev_active_steps += 1
                            if sc["pmask"][xt] == 0:
                                p_t = binding_predictive_prob(best_b, xt, None)
                            elif sc["exc_mode"] == "neg_base":
                                p_t = clamp(1.0 - binding_predictive_prob(best_b, xt, None))
                            else:
                                p_t = sc["exc_rate"]
                        rev_ll_preq += logprob(p_t, yt)

                    final_sc = _select_best_scope_revision(
                        best_b, obs, self.use_counts, self.scope_gated, min_vn, min_vg
                    )
                    if final_sc is not None and rev_active_steps >= 2:
                        scope_info = final_sc
                        # Complexity penalty for searching over ALL_PREDS (~2.5 nats)
                        ll_rev = rev_ll_preq - math.log(len(all_bds)) * 0.5 - 2.0
                        grid_rev = []
                        st_best = stats_list[best_bi] if self.use_counts else None
                        for x in range(64):
                            bp = binding_predictive_prob(best_b, x, st_best)
                            if final_sc["pmask"][x] == 0:
                                grid_rev.append(bp)
                            elif final_sc["exc_mode"] == "neg_base":
                                grid_rev.append(clamp(1.0 - bp))
                            else:
                                grid_rev.append(final_sc["exc_rate"])
                        experts["INVARIANT_REVISED"] = (ll_rev, [clamp(v) for v in grid_rev])
                        if (
                            self.scope_gated
                            and final_sc["valid_log_gain"] >= min_vg
                            and final_sc["exc_log_gain"] >= self.c["scope_verify_min_exc_gain"]
                            and ll_rev >= best_local_ll + 1.0
                            and not best_b["from_provisional"]
                        ):
                            rev_promoted = True

        # Bayesian Model Averaging across experts
        names = list(experts.keys())
        ws_exp = softmax_list([experts[n][0] for n in names])
        grid_final = [0.0] * 64
        for w, n in zip(ws_exp, names):
            g = experts[n][1]
            for x in range(64):
                grid_final[x] += w * g[x]
        map_idx = max(range(len(names)), key=lambda i: ws_exp[i])
        null_w = ws_exp[names.index("NULL")]
        struct_w = 1.0 - null_w

        if ablation_mode is None:
            self.verified_invariant_promoted = inv_promoted
            self.verified_revision_promoted = rev_promoted
            self.last_meta = {
                "map_hypothesis": names[map_idx],
                "struct_weight": round(struct_w, 5),
                "expert_weights": {n: round(w, 5) for n, w in zip(names, ws_exp)},
                "verified_invariant_promoted": inv_promoted,
                "verified_revision_promoted": rev_promoted,
                "scope_info": {k: v for k, v in scope_info.items() if k != "pmask"} if scope_info else None,
            }
        return [clamp(v) for v in grid_final], {
            "map_hypothesis": names[map_idx],
            "struct_weight": round(struct_w, 5),
            "verified_invariant_promoted": inv_promoted,
            "verified_revision_promoted": rev_promoted,
            "scope_info": {k: v for k, v in scope_info.items() if k != "pmask"} if scope_info else None,
        }


class Session19:
    """Worker RPC session orchestrating W1/W2 discovery, count-preserving invariants, and 10 W3 causal controls."""

    def __init__(self):
        self.c = None
        self.world_concepts = {}
        self.discovery_rels = []
        self.invariants = []
        self.outside_orbit_invariants = []
        self.agents = {}
        self.start_cpu = time.process_time()

    def init(self, config):
        self.c = config
        return {"ok": True, "policies": list(config["policies"])}

    def learn_discovery_world(self, world_idx, source_data, target_obs):
        c_dags = {}
        src_events = []
        for src_a in (0, 1):
            tr, va = source_data[str(src_a)]
            tr_obj = SourceConceptTracker(src_a, tr, va, self.c["source_gates"])
            ev = tr_obj.summary()
            if tr_obj.status == "APPROVED_CONCEPT":
                cid = f"W{world_idx}_C{src_a}"
                c_dags[cid] = tr_obj.approved_dag
                ev["cid"] = cid
            src_events.append(ev)
        self.world_concepts[world_idx] = c_dags
        rel = learn_discovery_relation_19(world_idx, target_obs, c_dags)
        self.discovery_rels.append(rel)
        return {
            "world_idx": world_idx,
            "sources": src_events,
            "n_concepts": len(c_dags),
            "relation": {
                "rid": rel["rid"],
                "arity": rel["arity"],
                "inputs": rel["inputs"],
                "counts": rel["counts"],
                "parent_deps": rel["parent_deps"],
                "effect_spread": rel["effect_spread"],
                "program_bytes": json_bytes(rel["lossless_prog"]),
            },
        }

    def discover_invariants(self, ident):
        self.invariants = discover_count_preserving_invariants(
            self.discovery_rels,
            min_pool_bf=self.c["invariant_min_pool_bf"],
            min_effect=self.c["invariant_min_effect"],
            top_m=self.c["invariant_top_alignments"],
        )
        self.outside_orbit_invariants = [
            build_outside_orbit_shuffled_invariant(inv, seed_key=f"{ident}/outside")
            for inv in self.invariants
        ]
        # Initialize all 10 isolated causal policy agents
        self.agents = {
            pname: PolicyAgent19(pname, self.c, self.invariants, self.outside_orbit_invariants, self.discovery_rels)
            for pname in self.c["policies"]
        }
        return {
            "invariants": self.invariants,
            "outside_orbit_min_hammings": [x["min_orbit_hamming"] for x in self.outside_orbit_invariants],
        }

    def init_w3(self, source_data):
        for ag in self.agents.values():
            ag.init_w3_sources(source_data)
        ref = self.agents["TOPDOWN"]
        return {
            "initial_sources": [ref.initial_src_status[0], ref.initial_src_status[1]],
            "scarce_unapproved_srcs": [a for a in (0, 1) if not ref.initial_src_status[a]["approved"]],
        }

    def observe_w3_target_batch(self, batch_obs):
        for ag in self.agents.values():
            ag.observe_w3_target(batch_obs)
        return {"n_w3_target_obs": len(self.agents["TOPDOWN"].w3_obs)}

    def propose_extra_source_probes(self, src_a, live_xs, shared_random_x):
        proposals = {}
        for pname, ag in self.agents.items():
            proposals[pname] = ag.select_next_source_probe(src_a, live_xs, shared_random_x)
        return {"proposals": proposals}

    def deliver_extra_source_outcomes(self, src_a, outcomes_by_policy):
        for pname, (x, y) in outcomes_by_policy.items():
            self.agents[pname].observe_source_probe(src_a, x, y)
        return {"ok": True}

    def lock_w3_predictions(self, sealed_xs, include_ablations=False):
        out = {}
        for pname, ag in self.agents.items():
            grid, meta = ag.predict_w3_grid(ablation_mode=None)
            entry = {
                "sealed_preds": [round(grid[x], 6) for x in sealed_xs],
                **meta,
                "final_sources": [ag.src_trackers[0].summary(), ag.src_trackers[1].summary()],
            }
            if include_ablations and pname == "TOPDOWN":
                abls = {}
                for mode in (
                    "remove_base_invariant_only",
                    "remove_scoped_revision_only",
                    "remove_both_invariants",
                    "remove_recovered_concept_only",
                ):
                    ag_grid, _ = ag.predict_w3_grid(ablation_mode=mode)
                    abls[mode] = [round(ag_grid[x], 6) for x in sealed_xs]
                entry["ablations"] = abls
            out[pname] = entry
        return {"policies": out}

    def finalize_summary(self):
        td = self.agents["TOPDOWN"]
        mem = {
            "concepts_bytes": json_bytes(self.world_concepts),
            "relations_bytes": json_bytes([r["lossless_prog"] for r in self.discovery_rels]),
            "counts_bytes": json_bytes([r["counts"] for r in self.discovery_rels]),
            "invariants_bytes": json_bytes(self.invariants),
        }
        mem["total_serialized_bytes"] = sum(mem.values())
        return {
            "memory_bytes": mem,
            "topdown_probe_trace": td.probe_trace,
        }


def serve():
    start = time.process_time()
    sess = Session19()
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
