"""Autonomous shared-invariant discovery, lossless executable compression, and 9 causal controls for H-B-INQUIRY-018."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import dag_value, encode_dag, fitted, logprob, predict, raw_masks
    from inquiry_014.policy import clamp, raw_poly_features, softmax_weights
    from inquiry_015.policy import AdaptiveFamily, build_raw_masks_priors, concept_factor_features, fit_logistic_laplace, laplace_probit_predict, logsumexp, table_grid_and_ident
    from inquiry_016.policy import PREDS_1BIT, PREDS_2BIT, fit_residual_scope
    from inquiry_018.compress import build_approx_dag_program, build_lossless_table_program, compression_audit, execute_program, json_bytes, program_dependencies
    from inquiry_018.invariant import discover_shared_invariants, enumerate_invariant_bindings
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
    AdaptiveFamily, build_raw_masks_priors, concept_factor_features, fit_logistic_laplace, laplace_probit_predict, logsumexp, table_grid_and_ident = (
        prior015.AdaptiveFamily, prior015.build_raw_masks_priors, prior015.concept_factor_features,
        prior015.fit_logistic_laplace, prior015.laplace_probit_predict, prior015.logsumexp, prior015.table_grid_and_ident,
    )
    PREDS_1BIT, PREDS_2BIT, fit_residual_scope = prior016.PREDS_1BIT, prior016.PREDS_2BIT, prior016.fit_residual_scope
    build_approx_dag_program, build_lossless_table_program, compression_audit, execute_program, json_bytes, program_dependencies = (
        comp_mod.build_approx_dag_program, comp_mod.build_lossless_table_program, comp_mod.compression_audit,
        comp_mod.execute_program, comp_mod.json_bytes, comp_mod.program_dependencies,
    )
    discover_shared_invariants, enumerate_invariant_bindings = inv_mod.discover_shared_invariants, inv_mod.enumerate_invariant_bindings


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
    ], len(stats)


def fit_source_concept_from_obs(train_obs, val_obs, source_gates):
    """Cold-start Bayesian source concept learner (same gate criteria as 010/017)."""
    model = fitted(train_obs, raw_masks(2), {})[0]
    grid = [predict(model, {}, x) for x in range(64)]
    ys = [y for _, y in val_obs]
    mean_y = sum(ys) / len(ys)
    null_ll = 0.0 if mean_y in (0, 1) else sum(logprob(mean_y, y) for y in ys)
    margin = sum(logprob(clamp(grid[x]), y) for x, y in val_obs) - null_ll
    passed = margin >= source_gates["source_log_margin"] and (max(grid) - min(grid)) >= source_gates["source_effect"]
    vec = [int(v >= 0.5) for v in grid]
    return passed, vec, margin


def learn_discovery_relation(world_idx, obs, concept_dags):
    """Learn the best compressed executable relation program calling parent concepts on W1/W2."""
    c_vecs = {cid: [dag_value(d, x) for x in range(64)] for cid, d in concept_dags.items()}
    cids = sorted(c_vecs.keys())
    best = None
    # Search candidate concept-based structures: (c0, c1) and (c0, c1, r_j)
    candidates = []
    if len(cids) >= 2:
        base = [("c", cids[0]), ("c", cids[1])]
        candidates.append(base)
        for r in range(6):
            candidates.append(base + [("r", r)])
    elif len(cids) == 1:
        for r in range(6):
            candidates.append([("c", cids[0]), ("r", r)])
    else:
        for r1 in range(6):
            for r2 in range(r1 + 1, 6):
                candidates.append([("r", r1), ("r", r2)])

    for inp in candidates:
        vecs = [c_vecs[ref] if k == "c" else [(x >> ref) & 1 for x in range(64)] for k, ref in inp]
        stats = {}
        for x, y in obs:
            key = tuple(v[x] for v in vecs)
            n, o = stats.get(key, (0, 0))
            stats[key] = (n + 1, o + y)
        mll = sum(
            math.lgamma(o + 0.5) + math.lgamma(n - o + 0.5) - math.lgamma(n + 1.0) - math.log(math.pi)
            for n, o in stats.values()
        ) - 0.8 * len(inp)
        if best is None or mll > best[0]:
            best = (mll, inp)

    _, best_inp = best
    lossless_prog = build_lossless_table_program(best_inp, obs, c_vecs)
    approx_prog = build_approx_dag_program(lossless_prog)
    dense_grid = execute_program(lossless_prog, c_vecs)
    comp_stats = compression_audit(dense_grid, lossless_prog, approx_prog, c_vecs)
    return {
        "rid": f"R_W{world_idx}",
        "world_idx": world_idx,
        "arity": len(best_inp),
        "inputs": best_inp,
        "kernel": lossless_prog["probs"],
        "lossless_prog": lossless_prog,
        "approx_prog": approx_prog,
        "dense_grid": dense_grid,
        "compression_audit": comp_stats,
    }


def make_policy_transfer_state(policy, w3_concepts, discovered_invariants, discovery_rels, config):
    """Initialize competing explanation pool on new independent evaluation world W3."""
    c_vecs = {cid: [dag_value(d, x) for x in range(64)] for cid, d in w3_concepts.items()}
    cids = sorted(c_vecs.keys())
    st = {
        "policy": policy,
        "c_vecs": c_vecs,
        "cids": cids,
        "obs": [],
        "log_ev": {},
        "fams": {},
        "invariants": discovered_invariants,
        "discovery_rels": discovery_rels,
        "last_grids": {},
        "last_meta": {},
        "inv_bindings": {},
        "rev_meta": None,
        "hier_prior_counts": None,
    }

    # Build hierarchical empirical-Bayes pooled prior over 3-input cells from W1, W2 (for STRONG_HIERARCHICAL_BASELINE)
    if policy == "STRONG_HIERARCHICAL_BASELINE":
        pooled_alpha = [0.5] * 8
        pooled_beta = [0.5] * 8
        for rel in discovery_rels:
            k = rel["kernel"]
            if len(k) == 8:
                for i, p in enumerate(k):
                    pooled_alpha[i] += 1.5 * p
                    pooled_beta[i] += 1.5 * (1.0 - p)
        st["hier_prior_counts"] = (pooled_alpha, pooled_beta)

    # Enumerate candidate bindings of Core-discovered invariants onto W3's concepts (ZERO oracle alignment!)
    use_inv = policy in ("INVARIANT_FULL", "SHUFFLED_ALIGNMENT", "ALWAYS_UNIFY")
    if use_inv and discovered_invariants and cids:
        all_b = {}
        for idx_i, inv in enumerate(discovered_invariants):
            s_seed = (7309 + idx_i * 97) if policy == "SHUFFLED_ALIGNMENT" else None
            all_b.update(enumerate_invariant_bindings(inv, c_vecs, shuffle_seed=s_seed))
        if all_b:
            st["inv_bindings"] = all_b
            b_keys = sorted(all_b.keys())
            b_priors = {k: -math.log(len(b_keys)) for k in b_keys}
            st["fams"]["SHARED_INVARIANT"] = AdaptiveFamily("SHARED_INVARIANT", b_keys, b_priors)

    if policy == "ALWAYS_UNIFY" and "SHARED_INVARIANT" in st["fams"]:
        st["log_ev"] = {"SHARED_INVARIANT": 0.0}
        return st

    log_ev = {"NULL": 0.0, "RAW_REFIT": -math.log(4.0)}
    rm2, rp2 = build_raw_masks_priors(2)
    st["fams"]["RAW_REFIT"] = AdaptiveFamily("RAW_REFIT", rm2, rp2)

    # Separate within-world concept learners (COMP_TABLE & COMP_FACTOR)
    if cids:
        t_keys, t_priors = [], {}
        bt = tuple(cids[:2])
        t_keys.append((bt, None))
        for r in range(6):
            t_keys.append((bt, r))
        for k in t_keys:
            t_priors[k] = math.log(0.5 if k[1] is None else 0.5 / 6.0)
        log_ev["COMP_TABLE"] = -math.log(4.0)
        st["fams"]["COMP_TABLE"] = AdaptiveFamily("COMP_TABLE", t_keys, t_priors)
        log_ev["COMP_FACTOR"] = -math.log(4.0)
        st["fams"]["COMP_FACTOR"] = AdaptiveFamily("COMP_FACTOR", t_keys, t_priors)

    if policy == "STRONG_HIERARCHICAL_BASELINE" and cids:
        h_keys = [r for r in range(6)]
        h_priors = {r: -math.log(6.0) for r in h_keys}
        log_ev["HIER_POOL"] = -math.log(2.0)
        st["fams"]["HIER_POOL"] = AdaptiveFamily("HIER_POOL", h_keys, h_priors)

    if policy == "CONTINUAL_017" and discovery_rels:
        # 017 style direct raw-grid recall from W1/W2 (no abstract invariant alignment!)
        r_keys = [r["rid"] for r in discovery_rels]
        log_ev["RECALL_RAW_017"] = -math.log(2.0)
        st["fams"]["RECALL_RAW_017"] = AdaptiveFamily("RECALL_RAW_017", r_keys, {k: -math.log(len(r_keys)) for k in r_keys})

    if "SHARED_INVARIANT" in st["fams"]:
        # Proper family-level prior on autonomous shared invariant + scoped revision of invariant!
        log_ev["SHARED_INVARIANT"] = -math.log(2.0)
        if policy == "INVARIANT_FULL":
            log_ev["INVARIANT_REVISED_1BIT"] = -math.log(12.0 * 2.0)
            log_ev["INVARIANT_REVISED_2BIT"] = -math.log(60.0 * 2.0)

    st["log_ev"] = log_ev
    return st


def build_transfer_grids(st, config):
    obs = st["obs"]
    log_ev = st["log_ev"]
    c_vecs = st["c_vecs"]
    cids = st["cids"]
    raw_bits = [[(x >> r) & 1 for x in range(64)] for r in range(6)]
    grids = {}
    meta = {}

    if "NULL" in log_ev:
        p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
        grids["NULL"] = [p_null] * 64

    if "RAW_REFIT" in log_ev:
        fam = st["fams"]["RAW_REFIT"]
        sg, sc = {}, {}
        for m in fam.sub_keys:
            g, kid = table_grid_and_ident(obs, m, {})
            sg[m], sc[m] = g, float(kid)
        grids["RAW_REFIT"], meta["RAW_REFIT"] = fam.predict_grid(sg, sc)

    if "RECALL_RAW_017" in log_ev:
        fam = st["fams"]["RECALL_RAW_017"]
        rmap = {r["rid"]: r["dense_grid"] for r in st["discovery_rels"]}
        sg = {k: rmap[k] for k in fam.sub_keys}
        grids["RECALL_RAW_017"], meta["RECALL_RAW_017"] = fam.predict_grid(sg, {k: 0.0 for k in fam.sub_keys})

    if "COMP_TABLE" in log_ev:
        fam = st["fams"]["COMP_TABLE"]
        sg, sc = {}, {}
        for k in fam.sub_keys:
            bt, r = k
            vecs = [c_vecs[cid] for cid in bt] + ([raw_bits[r]] if r is not None else [])
            g, kid = table_grid_vecs(obs, vecs)
            sg[k], sc[k] = g, float(kid)
        grids["COMP_TABLE"], meta["COMP_TABLE"] = fam.predict_grid(sg, sc)

    if "COMP_FACTOR" in log_ev:
        fam = st["fams"]["COMP_FACTOR"]
        sg, sc = {}, {}
        if not obs:
            for k in fam.sub_keys:
                sg[k], sc[k] = [0.5] * 64, 0.0
        else:
            y = [b for _, b in obs]
            for k in fam.sub_keys:
                bt, r = k
                cv = [c_vecs[cid] for cid in bt]
                X = [concept_factor_features(cv, r, x) for x, _ in obs]
                w, sigma, d_eff, _ = fit_logistic_laplace(X, y, config["logistic_l2"])
                sg[k] = [laplace_probit_predict(w, sigma, concept_factor_features(cv, r, x)) for x in range(64)]
                sc[k] = d_eff
        grids["COMP_FACTOR"], meta["COMP_FACTOR"] = fam.predict_grid(sg, sc)

    if "HIER_POOL" in log_ev:
        fam = st["fams"]["HIER_POOL"]
        pa, pb = st["hier_prior_counts"]
        sg, sc = {}, {}
        c0 = c_vecs[cids[0]]
        c1 = c_vecs[cids[1]] if len(cids) >= 2 else raw_bits[0]
        for r in fam.sub_keys:
            rb = raw_bits[r]
            counts = [[0, 0] for _ in range(8)]
            for x, y in obs:
                idx = 4 * c0[x] + 2 * c1[x] + rb[x]
                counts[idx][0] += 1
                counts[idx][1] += y
            sg[r] = [
                clamp((counts[4 * c0[x] + 2 * c1[x] + rb[x]][1] + pa[4 * c0[x] + 2 * c1[x] + rb[x]]) /
                      (counts[4 * c0[x] + 2 * c1[x] + rb[x]][0] + pa[4 * c0[x] + 2 * c1[x] + rb[x]] + pb[4 * c0[x] + 2 * c1[x] + rb[x]]))
                for x in range(64)
            ]
            sc[r] = 8.0
        grids["HIER_POOL"], meta["HIER_POOL"] = fam.predict_grid(sg, sc)

    top_inv_grid = None
    if "SHARED_INVARIANT" in log_ev:
        fam = st["fams"]["SHARED_INVARIANT"]
        sg = st["inv_bindings"]
        grids["SHARED_INVARIANT"], meta["SHARED_INVARIANT"] = fam.predict_grid(sg, {k: 0.0 for k in fam.sub_keys})
        iw = fam.weights()
        top_bk = max(iw, key=iw.get)
        top_inv_grid = sg[top_bk]
        meta["SHARED_INVARIANT"]["top_binding"] = top_bk

    if "INVARIANT_REVISED_1BIT" in log_ev:
        fb = {"INV_TOP": top_inv_grid} if top_inv_grid is not None else {}
        src_cv = [c_vecs[cid] for cid in cids[:2]]
        g1, i1 = fit_residual_scope(obs, PREDS_1BIT, fb, src_cv, False)
        grids["INVARIANT_REVISED_1BIT"] = g1
        meta["INVARIANT_REVISED_1BIT"] = i1
    if "INVARIANT_REVISED_2BIT" in log_ev:
        fb = {"INV_TOP": top_inv_grid} if top_inv_grid is not None else {}
        src_cv = [c_vecs[cid] for cid in cids[:2]]
        g2, i2 = fit_residual_scope(obs, PREDS_2BIT, fb, src_cv, False)
        grids["INVARIANT_REVISED_2BIT"] = g2
        meta["INVARIANT_REVISED_2BIT"] = i2

    st["last_grids"] = grids
    st["last_meta"] = meta
    return grids


def lock_transfer(st, contexts, config):
    grids = build_transfer_grids(st, config)
    w = softmax_weights(st["log_ev"])
    mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in contexts]
    return {"weights": w, "mixture": mix}


def observe_transfer(st, contexts, bits):
    grids = st["last_grids"]
    for m, g in grids.items():
        if m in st["log_ev"]:
            if m in st["fams"]:
                st["log_ev"][m] += st["fams"][m].update_exact_batch_log_marginal(contexts, bits)
            else:
                st["log_ev"][m] += sum(logprob(clamp(g[x]), y) for x, y in zip(contexts, bits))
    st["obs"].extend(zip(contexts, bits))


def run_autonomous_recall(w1_rel, w2_rel, w1_concepts, obs_batches, sealed_contexts):
    """Autonomous recall test (Section 10): ZERO phase/world-ID hint; Core decides from current obs only."""
    c_vecs = {cid: [dag_value(d, x) for x in range(64)] for cid, d in w1_concepts.items()}
    g_w1 = execute_program(w1_rel["lossless_prog"], c_vecs)
    g_w2 = w2_rel["dense_grid"]
    rm2, rp2 = build_raw_masks_priors(2)
    raw_fam = AdaptiveFamily("RAW_REFIT", rm2, rp2)
    log_ev = {
        "NULL": 0.0,
        "RECALL_W1": -math.log(3.0),
        "RECALL_W2": -math.log(3.0),
        "MODIFIED_W1": -math.log(12.0),
        "FRESH_RAW": -math.log(4.0),
    }
    obs = []
    for xs, bits in obs_batches:
        p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
        sg_raw, sc_raw = {}, {}
        for m in raw_fam.sub_keys:
            g, kid = table_grid_and_ident(obs, m, {})
            sg_raw[m], sc_raw[m] = g, float(kid)
        g_raw, _ = raw_fam.predict_grid(sg_raw, sc_raw)
        g_mod, _ = fit_residual_scope(obs, PREDS_1BIT, {"RECALL_W1": g_w1}, [], False)
        grids = {"NULL": [p_null] * 64, "RECALL_W1": g_w1, "RECALL_W2": g_w2, "MODIFIED_W1": g_mod, "FRESH_RAW": g_raw}
        for m, g in grids.items():
            if m == "FRESH_RAW":
                log_ev[m] += raw_fam.update_exact_batch_log_marginal(xs, bits)
            else:
                log_ev[m] += sum(logprob(clamp(g[x]), y) for x, y in zip(xs, bits))
        obs.extend(zip(xs, bits))
    # Final readout
    p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
    sg_raw, sc_raw = {}, {}
    for m in raw_fam.sub_keys:
        g, kid = table_grid_and_ident(obs, m, {})
        sg_raw[m], sc_raw[m] = g, float(kid)
    g_raw, _ = raw_fam.predict_grid(sg_raw, sc_raw)
    g_mod, mod_info = fit_residual_scope(obs, PREDS_1BIT, {"RECALL_W1": g_w1}, [], False)
    grids = {"NULL": [p_null] * 64, "RECALL_W1": g_w1, "RECALL_W2": g_w2, "MODIFIED_W1": g_mod, "FRESH_RAW": g_raw}
    w = softmax_weights(log_ev)
    mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in sealed_contexts]
    return {"mixture": mix, "map_route": max(w, key=w.get), "weights": w, "mod_info": mod_info}


class Session18:
    def __init__(self, config):
        self.c = config
        self.w_concepts = {}       # wi -> {cid: dag}
        self.discovery_rels = []   # learned compressed relations from W1, W2
        self.invariants = []       # autonomously discovered shared invariants from W1, W2
        self.policy_states = {}
        self.sealed = False

    def learn_world_sources(self, world_idx, source_data):
        sd = {int(k): v for k, v in source_data.items()}
        c_dags = {}
        events = []
        for src_a in (0, 1):
            tr, va = sd[src_a]
            passed, vec, margin = fit_source_concept_from_obs(tr, va, self.c["source_gates"])
            if passed:
                cid = f"W{world_idx}_C{src_a}"
                dag = encode_dag(vec)
                c_dags[cid] = {"root": dag["root"], "nodes": [list(n) for n in dag["nodes"]]}
                events.append({"source": src_a, "approved": True, "cid": cid, "margin": round(margin, 3)})
            else:
                events.append({"source": src_a, "approved": False, "margin": round(margin, 3)})
        self.w_concepts[world_idx] = c_dags
        return {"world_idx": world_idx, "events": events, "n_concepts": len(c_dags)}

    def learn_discovery_target(self, world_idx, obs):
        rel = learn_discovery_relation(world_idx, obs, self.w_concepts[world_idx])
        self.discovery_rels.append(rel)
        return {
            "rid": rel["rid"],
            "arity": rel["arity"],
            "inputs": rel["inputs"],
            "compression_audit": rel["compression_audit"],
        }

    def discover_invariants(self):
        self.invariants = discover_shared_invariants(
            self.discovery_rels,
            js_threshold=self.c["invariant_js_threshold"],
            min_effect=self.c["invariant_min_effect"],
        )
        return {"invariants": self.invariants}

    def zero_obs_lock(self, sealed_contexts):
        """Level-1 Transfer: Complete zero-observation forecast BEFORE W3 sources OR targets!"""
        out = {}
        for pol in self.c["policies"]:
            if pol == "CONTINUAL_017" and self.discovery_rels:
                g = self.discovery_rels[-1]["dense_grid"]
                out[pol] = [g[x] for x in sealed_contexts]
            else:
                out[pol] = [0.5] * len(sealed_contexts)
        return out

    def init_w3_transfer(self, sealed_contexts):
        """Level-2 Transfer: Post-source, zero-target-observation forecast on W3."""
        w3_c = self.w_concepts[3]
        post_src_preds = {}
        for pol in self.c["policies"]:
            st = make_policy_transfer_state(pol, w3_c, self.invariants, self.discovery_rels, self.c)
            self.policy_states[pol] = st
            post_src_preds[pol] = lock_transfer(st, sealed_contexts, self.c)["mixture"]
        return {"post_source_zero_target": post_src_preds}

    def w3_lock_batch(self, contexts, sealed_contexts):
        out = {}
        for pol, st in self.policy_states.items():
            live = lock_transfer(st, contexts, self.c)
            sealed = lock_transfer(st, sealed_contexts, self.c)["mixture"]
            out[pol] = {"live": live["mixture"], "sealed": sealed, "weights": live["weights"]}
        return out

    def w3_observe_batch(self, contexts, bits):
        for st in self.policy_states.values():
            observe_transfer(st, contexts, bits)
        return {"n_obs": len(self.policy_states["INVARIANT_FULL"]["obs"])}

    def finalize_w3_and_recall(self, w3_sealed, recall_batches, w1_sealed):
        self.sealed = True
        w3_final = {}
        for pol, st in self.policy_states.items():
            grids = build_transfer_grids(st, self.c)
            w = softmax_weights(st["log_ev"])
            mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in w3_sealed]
            map_h = max(w, key=w.get)
            rec = {
                "mixture": mix,
                "map_hypothesis": map_h,
                "weights": w,
                "struct_weight": 1.0 - w.get("NULL", 0.0),
                "meta": st["last_meta"],
            }
            if pol == "INVARIANT_FULL":
                # Independent promotion gate: VERIFIED_INVARIANT iff W3 log_ev of SHARED_INVARIANT / REVISED beats NULL & SEPARATE_COMP!
                inv_ev = max(
                    st["log_ev"].get("SHARED_INVARIANT", -1e9),
                    st["log_ev"].get("INVARIANT_REVISED_1BIT", -1e9),
                    st["log_ev"].get("INVARIANT_REVISED_2BIT", -1e9),
                )
                sep_ev = max(
                    st["log_ev"].get("NULL", -1e9),
                    st["log_ev"].get("RAW_REFIT", -1e9),
                    st["log_ev"].get("COMP_TABLE", -1e9),
                    st["log_ev"].get("COMP_FACTOR", -1e9),
                )
                verified = bool(self.invariants) and (inv_ev >= sep_ev + self.c["invariant_verify_min_log_gain"])
                rec["verified_invariant_promoted"] = verified

                # Single-component causal removal interventions (Section 11):
                # 1. Remove ONLY shared invariant (+ its revisions) -> exact INVARIANT_ABLATE!
                no_inv_keys = [m for m in w if m not in ("SHARED_INVARIANT", "INVARIANT_REVISED_1BIT", "INVARIANT_REVISED_2BIT")]
                w_no_inv = softmax_weights({m: st["log_ev"][m] for m in no_inv_keys})
                ablate_inv_only = [clamp(sum(w_no_inv[m] * grids[m][x] for m in w_no_inv)) for x in w3_sealed]

                # 2. Remove ONLY revised scope component (keep global SHARED_INVARIANT!)
                no_rev_keys = [m for m in w if m not in ("INVARIANT_REVISED_1BIT", "INVARIANT_REVISED_2BIT")]
                w_no_rev = softmax_weights({m: st["log_ev"][m] for m in no_rev_keys})
                ablate_rev_only = [clamp(sum(w_no_rev[m] * grids[m][x] for m in w_no_rev)) for x in w3_sealed]

                # 3. Remove ONLY COMP_TABLE (keep SHARED_INVARIANT, COMP_FACTOR, RAW_REFIT, NULL)
                no_ct_keys = [m for m in w if m != "COMP_TABLE"]
                w_no_ct = softmax_weights({m: st["log_ev"][m] for m in no_ct_keys})
                ablate_ct_only = [clamp(sum(w_no_ct[m] * grids[m][x] for m in w_no_ct)) for x in w3_sealed]

                # 4. Remove ONLY single source concept W3_C0 (re-evaluate without concept-based models using W3_C0)
                no_c_keys = [m for m in w if m in ("NULL", "RAW_REFIT")]
                w_no_c = softmax_weights({m: st["log_ev"][m] for m in no_c_keys})
                ablate_all_concepts = [clamp(sum(w_no_c[m] * grids[m][x] for m in w_no_c)) for x in w3_sealed]

                rec["single_ablations"] = {
                    "remove_invariant_only": ablate_inv_only,
                    "remove_revision_only": ablate_rev_only,
                    "remove_comp_table_only": ablate_ct_only,
                    "remove_all_concepts": ablate_all_concepts,
                }
            w3_final[pol] = rec

        # Populate explicit INVARIANT_ABLATE policy directly from INVARIANT_FULL's remove_invariant_only intervention
        w3_final["INVARIANT_ABLATE"]["mixture"] = w3_final["INVARIANT_FULL"]["single_ablations"]["remove_invariant_only"]

        # Approximate-DAG vs Lossless compression readout on W1 & W2
        w1_cvecs = {cid: [dag_value(d, x) for x in range(64)] for cid, d in self.w_concepts[1].items()}
        w1_lossless_sealed = [execute_program(self.discovery_rels[0]["lossless_prog"], w1_cvecs)[x] for x in w1_sealed]
        w1_approx_sealed = [execute_program(self.discovery_rels[0]["approx_prog"], w1_cvecs)[x] for x in w1_sealed]

        # Autonomous Recall W4 (NO world-ID hint!)
        recall_out = run_autonomous_recall(self.discovery_rels[0], self.discovery_rels[1], self.w_concepts[1], recall_batches, w1_sealed)

        # Memory accounting: compressed concepts + compressed relations + invariants vs dense 017
        inv_bytes = json_bytes(self.invariants)
        concepts_bytes = json_bytes(self.w_concepts)
        lossless_rel_bytes = sum(r["compression_audit"]["lossless_bytes"] for r in self.discovery_rels)
        dense_rel_bytes = sum(r["compression_audit"]["dense_bytes"] for r in self.discovery_rels)
        approx_rel_bytes = sum(r["compression_audit"]["approx_bytes"] for r in self.discovery_rels)

        return {
            "w3_final": w3_final,
            "w1_compression_sealed": {"lossless": w1_lossless_sealed, "approx_dag": w1_approx_sealed},
            "autonomous_recall": recall_out,
            "memory_bytes": {
                "concepts_bytes": concepts_bytes,
                "dense_rel_bytes": dense_rel_bytes,
                "lossless_rel_bytes": lossless_rel_bytes,
                "approx_rel_bytes": approx_rel_bytes,
                "invariants_bytes": inv_bytes,
                "total_compressed_core_bytes": concepts_bytes + lossless_rel_bytes + inv_bytes,
            },
        }


def worker():
    start = time.process_time()
    core = None
    for line in sys.stdin:
        args = json.loads(line)
        op = args.pop("op")
        if op == "finish":
            print(json.dumps({"cpu_seconds": time.process_time() - start}), flush=True)
            return
        if core is not None and core.sealed:
            raise ValueError("readout is sealed")
        if op == "init":
            core = Session18(**args)
            result = {"ok": True}
        elif op in (
            "learn_world_sources", "learn_discovery_target", "discover_invariants",
            "zero_obs_lock", "init_w3_transfer", "w3_lock_batch",
            "w3_observe_batch", "finalize_w3_and_recall",
        ):
            result = getattr(core, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
