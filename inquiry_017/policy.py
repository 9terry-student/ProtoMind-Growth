"""Continual Cold-Start learner with active read/write KnowledgeStore and 9 causal controls."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import Learner, RAW, fitted, logprob, predict, raw_masks
    from inquiry_014.policy import binary_entropy, clamp, raw_poly_features, sigmoid, softmax_weights
    from inquiry_015.policy import (
        AdaptiveFamily,
        build_raw_masks_priors,
        concept_factor_features,
        fit_logistic_laplace,
        invert_matrix,
        laplace_probit_predict,
        logsumexp,
        table_grid_and_ident,
    )
    from inquiry_016.policy import PREDS_1BIT, PREDS_2BIT, fit_residual_scope
    from inquiry_017.store import KnowledgeStore, json_bytes
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    import prior015
    import prior016
    import store as store_mod
    Learner, RAW, fitted, logprob, predict, raw_masks = (
        prior.Learner, prior.RAW, prior.fitted, prior.logprob, prior.predict, prior.raw_masks,
    )
    binary_entropy, clamp, raw_poly_features, sigmoid, softmax_weights = (
        prior014.binary_entropy, prior014.clamp, prior014.raw_poly_features, prior014.sigmoid, prior014.softmax_weights,
    )
    AdaptiveFamily, build_raw_masks_priors, concept_factor_features, fit_logistic_laplace, invert_matrix, laplace_probit_predict, logsumexp, table_grid_and_ident = (
        prior015.AdaptiveFamily, prior015.build_raw_masks_priors, prior015.concept_factor_features,
        prior015.fit_logistic_laplace, prior015.invert_matrix, prior015.laplace_probit_predict,
        prior015.logsumexp, prior015.table_grid_and_ident,
    )
    PREDS_1BIT, PREDS_2BIT, fit_residual_scope = prior016.PREDS_1BIT, prior016.PREDS_2BIT, prior016.fit_residual_scope
    KnowledgeStore, json_bytes = store_mod.KnowledgeStore, store_mod.json_bytes

PRED_MAP = {name: mask for name, mask in (PREDS_1BIT + PREDS_2BIT)}


def fit_weighted_logistic_laplace(X, y, sample_weights, l2, prior_mean=None, steps=12):
    """Weighted L2 logistic regression with optional warm-start prior_mean + Laplace covariance."""
    d = len(X[0]) if X else 22
    mu0 = prior_mean if prior_mean is not None else [0.0] * d
    if not y:
        sigma = [[0.0] * d for _ in range(d)]
        for j in range(d):
            sigma[j][j] = 1.0 / (0.1 * l2 if j == 0 else l2)
        return list(mu0), sigma
    w = list(mu0)
    pens = [0.1 * l2 if j == 0 else l2 for j in range(d)]
    for _ in range(steps):
        grad = [pens[j] * (w[j] - mu0[j]) for j in range(d)]
        H = [[0.0] * d for _ in range(d)]
        for j in range(d):
            H[j][j] = pens[j]
        for xi, yi, sw in zip(X, y, sample_weights):
            p = sigmoid(sum(wj * xij for wj, xij in zip(w, xi)))
            diff = sw * (p - yi)
            wt = sw * max(p * (1.0 - p), 1e-6)
            for j in range(d):
                grad[j] += diff * xi[j]
                xij = xi[j]
                for k in range(j, d):
                    H[j][k] += wt * xij * xi[k]
        for j in range(d):
            for k in range(j + 1, d):
                H[k][j] = H[j][k]
        inv_H = invert_matrix(H)
        delta = [sum(inv_H[j][k] * grad[k] for k in range(d)) for j in range(d)]
        norm = math.sqrt(sum(v * v for v in delta))
        scale = 1.0 if norm <= 2.0 else 2.0 / norm
        for j in range(d):
            w[j] -= scale * delta[j]
        if norm < 1e-5:
            break
    H = [[0.0] * d for _ in range(d)]
    for j in range(d):
        H[j][j] = pens[j]
    for xi, sw in zip(X, sample_weights):
        p = sigmoid(sum(wj * xij for wj, xij in zip(w, xi)))
        wt = sw * max(p * (1.0 - p), 1e-6)
        for j in range(d):
            xij = xi[j]
            for k in range(j, d):
                H[j][k] += wt * xij * xi[k]
    for j in range(d):
        for k in range(j + 1, d):
            H[k][j] = H[j][k]
    return w, invert_matrix(H)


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


def detect_failure_predicate_hint(obs, grid):
    """Identify the 2-bit or 1-bit region with highest residual error concentration on failed obs."""
    if len(obs) < 8:
        return None
    losses = [(-logprob(clamp(grid[x]), y), x) for x, y in obs]
    mean_l = sum(l for l, _ in losses) / len(losses)
    best = None
    for pname, pmask in (PREDS_2BIT + PREDS_1BIT):
        exc_l = [l for l, x in losses if pmask[x] == 1]
        in_l = [l for l, x in losses if pmask[x] == 0]
        if len(exc_l) < 2 or len(in_l) < 4:
            continue
        gap = (sum(exc_l) / len(exc_l)) - (sum(in_l) / len(in_l))
        if gap > 0.35 and (best is None or gap > best[0]):
            best = (gap, pname)
    return best[1] if best else None


def fit_source_concept_from_obs(train_obs, val_obs, source_gates):
    """Cold-start Bayesian source concept learner (same gate criteria as 010)."""
    model = fitted(train_obs, raw_masks(2), {})[0]
    grid = [predict(model, {}, x) for x in range(64)]
    ys = [y for _, y in val_obs]
    mean_y = sum(ys) / len(ys)
    null_ll = 0.0 if mean_y in (0, 1) else sum(logprob(mean_y, y) for y in ys)
    margin = sum(logprob(clamp(grid[x]), y) for x, y in val_obs) - null_ll
    passed = margin >= source_gates["source_log_margin"] and (max(grid) - min(grid)) >= source_gates["source_effect"]
    vec = [int(v >= 0.5) for v in grid]
    return passed, vec, margin


class ContinualAgent:
    """Single continual policy instance maintaining state across Phases 1..4."""

    def __init__(self, name, live, config):
        self.name = name
        self.live = list(live)
        self.c = config
        self.store = KnowledgeStore(
            enable_failure_memory=(name not in ("NO_FAILURE_MEMORY", "RESET")),
            enable_scope_memory=(name not in ("NO_SCOPE_MEMORY", "RESET")),
            enable_composition=(name != "NO_COMPOSITION"),
        )
        # Non-concept continual state for WEIGHT_CARRY / REPLAY_MEMORY / STRONG_CONTINUAL_RAW
        self.prev_weights = {2: [0.0] * 22, 3: [0.0] * 22}
        self.replay_buffers = {2: [], 3: []}
        self.stale_phase1_grids = {}
        self.phase1_snapshot = {}  # Frozen Phase-1 predictor per action for retroactive retention check
        self.phase_state = {}      # Current phase runtime state per action

    def to_checkpoint(self):
        return {
            "name": self.name,
            "live": list(self.live),
            "store": self.store.to_dict(),
            "prev_weights": deepcopy(self.prev_weights),
            "replay_buffers": deepcopy(self.replay_buffers),
            "stale_phase1_grids": deepcopy(self.stale_phase1_grids),
            "phase1_snapshot": deepcopy(self.phase1_snapshot),
        }

    @classmethod
    def from_checkpoint(cls, d, config):
        ag = cls(d["name"], d["live"], config)
        ag.store = KnowledgeStore.from_dict(d["store"])
        ag.prev_weights = deepcopy(d["prev_weights"])
        ag.replay_buffers = deepcopy(d["replay_buffers"])
        ag.stale_phase1_grids = deepcopy(d["stale_phase1_grids"])
        ag.phase1_snapshot = deepcopy(d["phase1_snapshot"])
        return ag

    def is_store_policy(self):
        return self.name in (
            "CONTINUAL_FULL",
            "RESET",
            "NO_FAILURE_MEMORY",
            "NO_SCOPE_MEMORY",
            "NO_COMPOSITION",
            "STALE_CARRY",
            "ONLINE_RANDOM",
            "ONLINE_GENERAL_ACTIVE",
            "ONLINE_JSD",
        )

    def start_phase(self, phase, source_data):
        """Process phase boundary and source observations (a=0, 1)."""
        if self.name == "RESET":
            self.store = KnowledgeStore(True, True, True)
            self.prev_weights = {2: [0.0] * 22, 3: [0.0] * 22}
            self.replay_buffers = {2: [], 3: []}

        source_events = []
        if self.is_store_policy():
            if self.name == "STALE_CARRY" and phase > 1:
                source_events.append({"status": "STALE_FROZEN"})
            else:
                for src_a in (0, 1):
                    tr, va = source_data[src_a]
                    passed, vec, margin = fit_source_concept_from_obs(tr, va, self.c["source_gates"])
                    if passed:
                        cid, dup = self.store.register_concept(vec, "source", phase, src_a)
                        source_events.append({"source": src_a, "approved": True, "cid": cid, "duplicate_rebound": dup, "margin": round(margin, 3)})
                    else:
                        source_events.append({"source": src_a, "approved": False, "margin": round(margin, 3)})

        self.phase_state = {}
        for action in (2, 3):
            self.phase_state[action] = self._init_action_phase(phase, action)
        return source_events

    def _init_action_phase(self, phase, action):
        st = {
            "phase": phase,
            "obs": [],
            "seen": set(),
            "log_ev": {},
            "fams": {},
            "recalled_rels": {},
            "hint_preds": [],
            "fail_counts": {},
            "saved_scopes": [],
            "last_grids": {},
            "last_meta": {},
            "active_cids": self.store.active_concept_cids(),
            "archived_cids": self.store.archived_source_cids(),
        }
        if self.name == "WEIGHT_CARRY":
            st["log_ev"] = {"WEIGHT_CARRY": 0.0}
            return st
        if self.name == "REPLAY_MEMORY":
            st["log_ev"] = {"REPLAY_MEMORY": 0.0}
            return st
        if self.name == "STRONG_CONTINUAL_RAW":
            st["log_ev"] = {
                "NULL": 0.0,
                "WEIGHT_CARRY": -math.log(4.0),
                "REPLAY_MEMORY": -math.log(4.0),
                "RAW_TABLE_3BIT": -math.log(4.0),
            }
            rm3, rp3 = build_raw_masks_priors(3)
            st["fams"]["RAW_TABLE_3BIT"] = AdaptiveFamily("RAW_TABLE_3BIT", rm3, rp3)
            return st
        if self.name == "STALE_CARRY" and phase > 1 and action in self.stale_phase1_grids:
            st["log_ev"] = {"STALE_P1": 0.0}
            return st

        # Store-based policies
        recalled = self.store.query_reusable_relations(phase, action) if phase > 1 else {}
        hint_preds, fail_counts = self.store.query_failure_hints(phase, action) if phase > 1 else ([], {})
        saved_scopes = self.store.query_saved_scopes(phase, action) if phase > 1 else []
        st["recalled_rels"] = recalled
        st["hint_preds"] = hint_preds
        st["fail_counts"] = fail_counts
        st["saved_scopes"] = saved_scopes

        log_ev = {"NULL": 0.0, "RAW_REFIT": -math.log(4.0)}
        rm2, rp2 = build_raw_masks_priors(2)
        st["fams"]["RAW_REFIT"] = AdaptiveFamily("RAW_REFIT", rm2, rp2)

        if recalled:
            log_ev["RECALL_REL"] = -math.log(2.0)
            r_keys = sorted(recalled.keys())
            # Active failure memory down-weights repeatedly failed relations while preserving recall!
            raw_p = {}
            for rk in r_keys:
                same_a_bonus = 0.35 if recalled[rk]["action"] == action else 0.0
                fc = fail_counts.get(rk, 0)
                raw_p[rk] = same_a_bonus - math.log(1.0 + fc)
            norm = logsumexp(list(raw_p.values()))
            st["fams"]["RECALL_REL"] = AdaptiveFamily("RECALL_REL", r_keys, {k: v - norm for k, v in raw_p.items()})

        cids = st["active_cids"]
        all_cids = list(cids) + st["archived_cids"]
        if cids and self.store.enable_composition:
            # Build concept-combination sub-masks: pairs of concepts + single concepts + optional extra raw bit
            c_sub_keys = []
            # Base: all active source concepts (first 2), plus any derived concept pairings
            src_cids = [self.store.active_by_source[a] for a in sorted(self.store.active_by_source)]
            der_cids = [c for c in self.store.derived_cids if c in cids]
            base_tuples = []
            if src_cids:
                base_tuples.append(tuple(src_cids))
            for dc in der_cids:
                base_tuples.append((dc,))
                for sc in src_cids:
                    base_tuples.append((dc, sc))
            # Also allow single active/archived source concepts for partial_shared
            for sc in all_cids:
                if (sc,) not in base_tuples:
                    base_tuples.append((sc,))
            # Deduplicate base tuples
            seen_bt = []
            for bt in base_tuples:
                if bt not in seen_bt:
                    seen_bt.append(bt)

            t_keys, t_priors = [], {}
            for bt in seen_bt:
                t_keys.append((bt, None))
                for r in range(6):
                    t_keys.append((bt, r))
            n_bt = len(seen_bt)
            for bt, r in t_keys:
                t_priors[(bt, r)] = math.log((0.5 if r is None else 0.5 / 6.0) / n_bt)

            log_ev["COMP_TABLE"] = -math.log(4.0)
            st["fams"]["COMP_TABLE"] = AdaptiveFamily("COMP_TABLE", t_keys, t_priors)

            log_ev["COMP_FACTOR"] = -math.log(4.0)
            st["fams"]["COMP_FACTOR"] = AdaptiveFamily("COMP_FACTOR", t_keys, t_priors)

        elif cids and not self.store.enable_composition:
            # NO_COMPOSITION: single-concept direct reuse only, no multi-concept composition
            s_keys = [((sc,), None) for sc in cids]
            s_priors = {k: -math.log(len(s_keys)) for k in s_keys}
            log_ev["SINGLE_CONCEPT"] = -math.log(3.0)
            st["fams"]["SINGLE_CONCEPT"] = AdaptiveFamily("SINGLE_CONCEPT", s_keys, s_priors)

        # Scope rescue experts (1-bit, 2-bit conjunctive, and active MEMORY_HINT_SCOPE!)
        n_bases = max(1, len(recalled) + (1 if cids and self.store.enable_composition else 0))
        if recalled or (cids and self.store.enable_composition):
            log_ev["RESIDUAL_SCOPE_1BIT"] = -math.log(12.0 * n_bases)
            log_ev["RESIDUAL_SCOPE_2BIT_CONJ"] = -math.log(60.0 * n_bases)
        # Active runtime lookup of failure hints & saved scopes from KnowledgeStore!
        mem_preds = []
        for p in hint_preds + saved_scopes:
            if p in PRED_MAP and p not in mem_preds:
                mem_preds.append(p)
        if mem_preds and (recalled or (cids and self.store.enable_composition)):
            st["mem_pred_list"] = [(p, PRED_MAP[p]) for p in mem_preds]
            # True MDL advantage: searching k remembered predicates instead of all 60!
            log_ev["MEMORY_HINT_SCOPE"] = -math.log(max(1.0, float(len(mem_preds))) * n_bases)
        else:
            st["mem_pred_list"] = []

        st["log_ev"] = log_ev
        return st

    def _build_grids(self, action):
        st = self.phase_state[action]
        obs = st["obs"]
        log_ev = st["log_ev"]
        grids = {}
        meta = {}

        if "STALE_P1" in log_ev:
            grids["STALE_P1"] = list(self.stale_phase1_grids[action])
            st["last_grids"] = grids
            return grids

        if "NULL" in log_ev:
            p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
            grids["NULL"] = [p_null] * 64

        if "WEIGHT_CARRY" in log_ev:
            prior_m = [0.7 * v for v in self.prev_weights[action]]
            X = [raw_poly_features(x) for x, _ in obs]
            y = [b for _, b in obs]
            w, sigma = fit_weighted_logistic_laplace(X, y, [1.0] * len(y), self.c["raw_logistic_l2"], prior_mean=prior_m)
            grids["WEIGHT_CARRY"] = [laplace_probit_predict(w, sigma, raw_poly_features(x)) for x in range(64)]
            meta["WEIGHT_CARRY"] = {"w": w}

        if "REPLAY_MEMORY" in log_ev:
            buf = self.replay_buffers[action]
            X = [raw_poly_features(x) for x, _ in obs] + [raw_poly_features(x) for x, _ in buf]
            y = [b for _, b in obs] + [b for _, b in buf]
            sw = [1.0] * len(obs) + [0.35] * len(buf)
            w, sigma = fit_weighted_logistic_laplace(X, y, sw, self.c["raw_logistic_l2"])
            grids["REPLAY_MEMORY"] = [laplace_probit_predict(w, sigma, raw_poly_features(x)) for x in range(64)]

        if "RAW_TABLE_3BIT" in log_ev:
            fam = st["fams"]["RAW_TABLE_3BIT"]
            sg, sc = {}, {}
            for m in fam.sub_keys:
                g, k_id = table_grid_and_ident(obs, m, {})
                sg[m], sc[m] = g, float(k_id)
            grids["RAW_TABLE_3BIT"], meta["RAW_TABLE_3BIT"] = fam.predict_grid(sg, sc)

        if "RAW_REFIT" in log_ev:
            fam = st["fams"]["RAW_REFIT"]
            sg, sc = {}, {}
            for m in fam.sub_keys:
                g, k_id = table_grid_and_ident(obs, m, {})
                sg[m], sc[m] = g, float(k_id)
            grids["RAW_REFIT"], meta["RAW_REFIT"] = fam.predict_grid(sg, sc)

        if "RECALL_REL" in log_ev:
            fam = st["fams"]["RECALL_REL"]
            sg = {rk: st["recalled_rels"][rk]["grid"] for rk in fam.sub_keys}
            sc = {rk: 0.0 for rk in fam.sub_keys}
            grids["RECALL_REL"], meta["RECALL_REL"] = fam.predict_grid(sg, sc)

        # Precompute concept vectors once
        c_cache = {cid: self.store.concept_vector(cid) for cid in set(st["active_cids"]) | set(st["archived_cids"])}
        raw_bits = [[(x >> r) & 1 for x in range(64)] for r in range(6)]

        if "SINGLE_CONCEPT" in log_ev:
            fam = st["fams"]["SINGLE_CONCEPT"]
            sg, sc = {}, {}
            for k in fam.sub_keys:
                bt, _ = k
                g, k_id = table_grid_vecs(obs, [c_cache[bt[0]]])
                sg[k], sc[k] = g, float(k_id)
            grids["SINGLE_CONCEPT"], meta["SINGLE_CONCEPT"] = fam.predict_grid(sg, sc)

        if "COMP_TABLE" in log_ev:
            fam = st["fams"]["COMP_TABLE"]
            sg, sc = {}, {}
            for k in fam.sub_keys:
                bt, r = k
                vecs = [c_cache[cid] for cid in bt] + ([raw_bits[r]] if r is not None else [])
                g, k_id = table_grid_vecs(obs, vecs)
                sg[k], sc[k] = g, float(k_id)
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
                    cvecs = [c_cache[cid] for cid in bt]
                    X = [concept_factor_features(cvecs, r, x) for x, _ in obs]
                    w, sigma, d_eff, _ = fit_logistic_laplace(X, y, self.c["logistic_l2"])
                    sg[k] = [laplace_probit_predict(w, sigma, concept_factor_features(cvecs, r, x)) for x in range(64)]
                    sc[k] = d_eff
            grids["COMP_FACTOR"], meta["COMP_FACTOR"] = fam.predict_grid(sg, sc)

        # Scope rescue experts using active source concept vectors + recalled relations
        src_cvecs = [c_cache[self.store.active_by_source[a]] for a in sorted(self.store.active_by_source) if self.store.active_by_source[a] in c_cache]
        # Keep top 3 recalled relations for fast, clean scope rescue base candidates
        frozen_bases = {}
        if st["recalled_rels"]:
            if obs:
                ranked_r = sorted(
                    st["recalled_rels"].keys(),
                    key=lambda rk: sum(logprob(clamp(st["recalled_rels"][rk]["grid"][x]), y) for x, y in obs),
                    reverse=True,
                )[:3]
            else:
                ranked_r = sorted(st["recalled_rels"].keys())[:3]
            frozen_bases = {rk: st["recalled_rels"][rk]["grid"] for rk in ranked_r}

        allow_new = bool(src_cvecs and self.store.enable_composition)
        if "RESIDUAL_SCOPE_1BIT" in log_ev:
            g1, i1 = fit_residual_scope(obs, PREDS_1BIT, frozen_bases, src_cvecs, allow_new)
            grids["RESIDUAL_SCOPE_1BIT"] = g1
            meta["RESIDUAL_SCOPE_1BIT"] = i1
        if "RESIDUAL_SCOPE_2BIT_CONJ" in log_ev:
            g2, i2 = fit_residual_scope(obs, PREDS_2BIT, frozen_bases, src_cvecs, allow_new)
            grids["RESIDUAL_SCOPE_2BIT_CONJ"] = g2
            meta["RESIDUAL_SCOPE_2BIT_CONJ"] = i2
        if "MEMORY_HINT_SCOPE" in log_ev:
            gm, im = fit_residual_scope(obs, st["mem_pred_list"], frozen_bases, src_cvecs, allow_new)
            grids["MEMORY_HINT_SCOPE"] = gm
            meta["MEMORY_HINT_SCOPE"] = im

        st["last_grids"] = grids
        st["last_meta"] = meta
        return grids

    def weights(self, action):
        return softmax_weights(self.phase_state[action]["log_ev"])

    def lock_predictions(self, action, contexts):
        grids = self._build_grids(action)
        w = self.weights(action)
        mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in contexts]
        return {"weights": w, "mixture": mix}

    def observe_batch(self, action, contexts, bits):
        st = self.phase_state[action]
        grids = st["last_grids"]
        for m, g in grids.items():
            if m in st["log_ev"]:
                if m in st["fams"]:
                    st["log_ev"][m] += st["fams"][m].update_exact_batch_log_marginal(contexts, bits)
                else:
                    st["log_ev"][m] += sum(logprob(clamp(g[x]), y) for x, y in zip(contexts, bits))
        st["obs"].extend(zip(contexts, bits))
        st["seen"].update(contexts)
        return {"weights": self.weights(action), "n_obs": len(st["obs"])}

    def select_online_batch(self, action, lottery, batch_index):
        st = self.phase_state[action]
        avail = [x for x in lottery if x not in st["seen"]]
        bs = self.c["adapt_batch_size"]
        if batch_index == 0 or self.name == "ONLINE_RANDOM":
            return {"contexts": avail[:bs]}
        grids = self._build_grids(action)
        w = self.weights(action)
        if self.name == "ONLINE_GENERAL_ACTIVE":
            seen = list(st["seen"])
            chosen = []
            pool = list(avail)
            for _ in range(bs):
                best_x = max(
                    pool,
                    key=lambda x: (
                        clamp(sum(w[m] * grids[m][x] for m in w)) * (1.0 - clamp(sum(w[m] * grids[m][x] for m in w)))
                        + 0.08 * (min(bin(x ^ s).count("1") for s in (seen + chosen)) if (seen + chosen) else 6)
                    ),
                )
                chosen.append(best_x)
                pool.remove(best_x)
            return {"contexts": chosen}
        # ONLINE_JSD
        jsd = {}
        for x in avail:
            pm = clamp(sum(w[m] * grids[m][x] for m in w))
            jsd[x] = max(0.0, binary_entropy(pm) - sum(w[m] * binary_entropy(grids[m][x]) for m in w))
        return {"contexts": sorted(avail, key=lambda x: -jsd[x])[:bs]}

    def finish_phase(self, phase, sealed_contexts):
        """Finalize phase readout, causal concept-removal ablation, and active KnowledgeStore updates."""
        readout = {}
        for action in (2, 3):
            grids = self._build_grids(action)
            w = self.weights(action)
            st = self.phase_state[action]
            full_grid = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in range(64)]
            mix_sealed = [full_grid[x] for x in sealed_contexts]
            map_hyp = max(w, key=w.get)

            # Direct causal intervention: remove ALL concept-dependent explanations (keep only NULL + RAW_REFIT)
            raw_only_keys = [m for m in w if m in ("NULL", "RAW_REFIT", "RAW_TABLE_3BIT", "WEIGHT_CARRY", "REPLAY_MEMORY")]
            if raw_only_keys:
                w_raw = softmax_weights({m: st["log_ev"][m] for m in raw_only_keys})
                ablate_concepts = [clamp(sum(w_raw[m] * grids[m][x] for m in w_raw)) for x in sealed_contexts]
            else:
                ablate_concepts = [0.5] * len(sealed_contexts)

            # Update non-concept continual state
            if "WEIGHT_CARRY" in st["last_meta"]:
                self.prev_weights[action] = list(st["last_meta"]["WEIGHT_CARRY"]["w"])
            if self.name in ("REPLAY_MEMORY", "STRONG_CONTINUAL_RAW"):
                cap = self.c["replay_buffer_cap"]
                self.replay_buffers[action] = (self.replay_buffers[action] + list(st["obs"]))[-cap:]

            # Freeze Phase-1 snapshot for retroactive forgetting audit (and STALE_CARRY)
            if phase == 1:
                self.phase1_snapshot[action] = list(full_grid)
                if self.name == "STALE_CARRY":
                    self.stale_phase1_grids[action] = list(full_grid)

            # Update active KnowledgeStore (for store policies other than RESET / STALE_CARRY)
            promoted_cid = None
            new_rid = None
            if self.is_store_policy() and self.name not in ("RESET", "STALE_CARRY"):
                obs = st["obs"]
                p_null = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
                null_ll = -sum(logprob(p_null, y) for _, y in obs) / len(obs)
                full_ll = -sum(logprob(full_grid[x], y) for x, y in obs) / len(obs)

                # Record failures of recalled past relations for active future runtime lookup!
                for rk, rel in st["recalled_rels"].items():
                    r_ll = -sum(logprob(clamp(rel["grid"][x]), y) for x, y in obs) / len(obs)
                    failed_xs = [x for x, y in obs if abs(rel["grid"][x] - y) > 0.5]
                    if r_ll > null_ll - 0.05 or len(failed_xs) >= 6:
                        hint = detect_failure_predicate_hint(obs, rel["grid"])
                        self.store.record_failure(rk, phase, action, failed_xs, r_ll, hint, st["active_cids"])

                # Record winning scope into scope memory
                for sm in ("MEMORY_HINT_SCOPE", "RESIDUAL_SCOPE_2BIT_CONJ", "RESIDUAL_SCOPE_1BIT"):
                    if map_hyp == sm and st["last_meta"].get(sm):
                        info = st["last_meta"][sm]
                        self.store.record_scope(info["predicate"], phase, action, info["valid_base"], info["exception_rescue"])

                # Mark recalled relation reuse
                if map_hyp == "RECALL_REL" and "RECALL_REL" in st["fams"]:
                    top_rk = max(st["fams"]["RECALL_REL"].weights(), key=st["fams"]["RECALL_REL"].weights().get)
                    self.store.mark_relation_reused(top_rk, phase, action)

                # Register validated target relation (if strictly better than NULL)
                scope_pred = "FULL"
                if map_hyp in ("MEMORY_HINT_SCOPE", "RESIDUAL_SCOPE_2BIT_CONJ", "RESIDUAL_SCOPE_1BIT") and st["last_meta"].get(map_hyp):
                    scope_pred = st["last_meta"][map_hyp]["predicate"]
                if map_hyp != "NULL" and full_ll < null_ll - 0.08:
                    new_rid = self.store.register_relation(
                        phase, action, full_grid, map_hyp, scope_pred,
                        deps=st["active_cids"] if map_hyp not in ("RAW_REFIT", "NULL") else (),
                        evidence=st["log_ev"][map_hyp],
                    )
                    # Promote strong validated concept target into a reusable derived concept (e.g., Phase-2 d2!)
                    if (
                        self.store.enable_composition
                        and phase in (2, 3)
                        and map_hyp in ("COMP_FACTOR", "COMP_TABLE")
                        and full_ll < null_ll - 0.14
                        and (max(full_grid) - min(full_grid)) >= 0.45
                    ):
                        dvec = [int(v >= 0.5) for v in full_grid]
                        promoted_cid, _ = self.store.register_concept(dvec, "derived", phase, action, parents=st["active_cids"])

            readout[str(action)] = {
                "mixture": mix_sealed,
                "ablate_concepts": ablate_concepts,
                "map_hypothesis": map_hyp,
                "weights": w,
                "struct_weight": 1.0 - w.get("NULL", 0.0),
                "meta": {k: v for k, v in st["last_meta"].items() if k != "WEIGHT_CARRY"},
                "registered_rid": new_rid,
                "promoted_derived_cid": promoted_cid,
            }

        return readout

    def retroactive_phase1_readout(self, sealed_contexts):
        """Evaluate end-of-Phase-4 memory of Phase-1 target laws (anti-forgetting audit)."""
        out = {}
        for action in (2, 3):
            if self.is_store_policy() and self.name != "RESET":
                # Retrieve Phase-1 relation directly from KnowledgeStore (or STALE_CARRY snapshot)
                p1_rels = [r for r in self.store.relations.values() if r["phase"] == 1 and r["action"] == action]
                if p1_rels:
                    grid = p1_rels[0]["grid"]
                elif action in self.stale_phase1_grids:
                    grid = self.stale_phase1_grids[action]
                else:
                    grid = self.phase1_snapshot.get(action, [0.5] * 64)
            elif self.name == "WEIGHT_CARRY":
                # Current overwritten weights at end of Phase 4 (measures catastrophic forgetting!)
                w = self.prev_weights[action]
                grid = [clamp(sigmoid(sum(wj * fj for wj, fj in zip(w, raw_poly_features(x))))) for x in range(64)]
            elif self.name in ("REPLAY_MEMORY", "STRONG_CONTINUAL_RAW"):
                buf = self.replay_buffers[action]
                if buf:
                    X = [raw_poly_features(x) for x, _ in buf]
                    y = [b for _, b in buf]
                    w, sigma = fit_weighted_logistic_laplace(X, y, [1.0] * len(y), self.c["raw_logistic_l2"])
                    grid = [laplace_probit_predict(w, sigma, raw_poly_features(x)) for x in range(64)]
                else:
                    grid = [0.5] * 64
            else:
                # RESET has zero memory of Phase 1!
                grid = [0.5] * 64
            out[str(action)] = [grid[x] for x in sealed_contexts]
        return out

    def diagnostics(self):
        st_bytes = self.store.storage_bytes()
        rep_bytes = json_bytes(self.replay_buffers)
        return {
            "n_concepts": len(self.store.concepts),
            "n_derived_concepts": sum(1 for c in self.store.concepts.values() if c["kind"] == "derived"),
            "n_relations": len(self.store.relations),
            "n_scopes": len(self.store.scopes),
            "n_failures": len(self.store.failures),
            "n_store_queries": len(self.store.query_log),
            "duplicate_rejections": self.store.duplicate_rejections,
            "active_duplicate_ratio": self.store.active_duplicate_ratio(),
            "store_bytes": st_bytes["total_store_bytes"],
            "replay_buffer_bytes": rep_bytes,
            "recalled_relations": sum(1 for r in self.store.relations.values() if r["reuse_count"] > 0),
        }


class Session17:
    def __init__(self, live, config):
        self.live = list(live)
        self.c = config
        all_pols = list(config["replay_policies"]) + list(config["online_policies"])
        self.agents = {p: ContinualAgent(p, live, config) for p in all_pols}
        self.sealed = False

    def start_phase(self, phase, source_data):
        # Convert JSON string keys back to int action IDs
        sd = {int(k): v for k, v in source_data.items()}
        events = {p: ag.start_phase(phase, sd) for p, ag in self.agents.items()}
        return {"phase": phase, "events": events}

    def zero_shot_lock(self, phase, contexts):
        return {
            p: {str(a): ag.lock_predictions(a, contexts)["mixture"] for a in (2, 3)}
            for p, ag in self.agents.items()
        }

    def replay_lock(self, action, contexts, sealed_contexts):
        if any(x not in self.live for x in contexts):
            raise ValueError("inaccessible live context")
        out = {}
        for p in self.c["replay_policies"]:
            ag = self.agents[p]
            live_pred = ag.lock_predictions(action, contexts)
            sealed_pred = ag.lock_predictions(action, sealed_contexts)["mixture"]
            out[p] = {"live": live_pred["mixture"], "sealed": sealed_pred, "weights": live_pred["weights"]}
        return out

    def replay_observe(self, action, contexts, bits):
        return {p: self.agents[p].observe_batch(action, contexts, bits) for p in self.c["replay_policies"]}

    def online_select(self, policy, action, lottery, batch_index, sealed_contexts):
        ag = self.agents[policy]
        sel = ag.select_online_batch(action, lottery, batch_index)
        live_pred = ag.lock_predictions(action, sel["contexts"])
        sealed_pred = ag.lock_predictions(action, sealed_contexts)["mixture"]
        return {"contexts": sel["contexts"], "live": live_pred["mixture"], "sealed": sealed_pred}

    def online_observe(self, policy, action, contexts, bits):
        return self.agents[policy].observe_batch(action, contexts, bits)

    def end_phase(self, phase, sealed_contexts):
        return {p: ag.finish_phase(phase, sealed_contexts) for p, ag in self.agents.items()}

    def final_summary(self, sealed_contexts):
        self.sealed = True
        return {
            "retention_p1": {p: ag.retroactive_phase1_readout(sealed_contexts) for p, ag in self.agents.items()},
            "diagnostics": {p: ag.diagnostics() for p, ag in self.agents.items()},
            "continual_checkpoint": self.agents["CONTINUAL_FULL"].to_checkpoint(),
        }

    def dump_agent(self, policy):
        return self.agents[policy].to_checkpoint()

    def restore_agent(self, policy, checkpoint):
        self.agents[policy] = ContinualAgent.from_checkpoint(checkpoint, self.c)
        return {"restored": policy}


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
            core = Session17(**args)
            result = {"policies": len(core.agents)}
        elif op in (
            "start_phase", "zero_shot_lock", "replay_lock", "replay_observe",
            "online_select", "online_observe", "end_phase", "final_summary",
            "dump_agent", "restore_agent",
        ):
            result = getattr(core, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
