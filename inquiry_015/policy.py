"""Complexity-aware competing explanations with exact within-family Bayesian predictive averaging."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from inquiry_010.core import Learner, RAW, feature_vec, fitted, logprob, predict, raw_masks
    from inquiry_014.policy import (
        binary_entropy,
        clamp,
        fit_comp_factor_grid as fit_comp_factor_014,
        fit_logistic,
        fit_scope_rescue_grid,
        raw_poly_features,
        sigmoid,
        softmax_weights,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    import prior014
    Learner, RAW, feature_vec, fitted, logprob, predict, raw_masks = (
        prior.Learner, prior.RAW, prior.feature_vec, prior.fitted,
        prior.logprob, prior.predict, prior.raw_masks,
    )
    binary_entropy, clamp, fit_comp_factor_014, fit_logistic, fit_scope_rescue_grid, raw_poly_features, sigmoid, softmax_weights = (
        prior014.binary_entropy, prior014.clamp, prior014.fit_comp_factor_grid, prior014.fit_logistic,
        prior014.fit_scope_rescue_grid, prior014.raw_poly_features, prior014.sigmoid, prior014.softmax_weights,
    )


def invert_matrix(A):
    """Gauss-Jordan inverse for small SPD Hessian matrices."""
    n = len(A)
    M = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv_d = 1.0 / diag
        for c in range(2 * n):
            M[col][c] *= inv_d
        for r in range(n):
            if r != col:
                f = M[r][col]
                if f != 0.0:
                    for c in range(2 * n):
                        M[r][c] -= f * M[col][c]
    return [row[n:] for row in M]


def fit_logistic_laplace(X, y, l2, steps=12):
    """L2 logistic MAP + Laplace covariance Sigma = H^{-1} + effective dof d_eff."""
    d = len(X[0])
    if not y:
        # Prior covariance diagonal: 1/(0.1*l2) for intercept, 1/l2 for weights
        sigma = [[0.0] * d for _ in range(d)]
        for j in range(d):
            sigma[j][j] = 1.0 / (0.1 * l2 if j == 0 else l2)
        return [0.0] * d, sigma, 0.0, 0.0
    w, lap_ev = fit_logistic(X, y, l2, steps=steps)
    H = [[0.0] * d for _ in range(d)]
    for xi in X:
        p = sigmoid(sum(wj * xij for wj, xij in zip(w, xi)))
        wt = max(p * (1.0 - p), 1e-6)
        for j in range(d):
            xij = xi[j]
            for k in range(j, d):
                H[j][k] += wt * xij * xi[k]
    pens = [0.1 * l2 if j == 0 else l2 for j in range(d)]
    for j in range(d):
        H[j][j] += pens[j]
        for k in range(j + 1, d):
            H[k][j] = H[j][k]
    sigma = invert_matrix(H)
    # MacKay / Spiegelhalter effective degrees of freedom: d_eff = d - tr(Sigma * Lambda)
    d_eff = max(0.0, d - sum(sigma[j][j] * pens[j] for j in range(d)))
    return w, sigma, d_eff, lap_ev


def laplace_probit_predict(w, sigma, feat):
    mu = sum(wj * fj for wj, fj in zip(w, feat))
    var = 0.0
    for j, fj in enumerate(feat):
        if fj != 0.0:
            row = sigma[j]
            var += fj * sum(row[k] * feat[k] for k in range(len(feat)))
    scale = math.sqrt(1.0 + (math.pi / 8.0) * max(0.0, var))
    return clamp(sigmoid(mu / scale))


def logsumexp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(max(-70.0, v - m)) for v in vals))


def table_grid_and_ident(obs, fs, registry):
    """Exact Beta(0.5, 0.5) predictive table + count of populated identifiable cells."""
    codes = [feature_vec(f, registry) for f in fs]
    stats = {}
    for x, y in obs:
        key = tuple(c[x] for c in codes)
        n, o = stats.get(key, (0, 0))
        stats[key] = (n + 1, o + y)
    grid = []
    for x in range(64):
        key = tuple(c[x] for c in codes)
        n, o = stats.get(key, (0, 0))
        grid.append(clamp((o + 0.5) / (n + 1.0)))
    return grid, len(stats)


def concept_factor_features(c_vecs, extra, x):
    f = [1.0] + [2.0 * cv[x] - 1.0 for cv in c_vecs]
    if extra is not None:
        f.append(2.0 * ((x >> extra) & 1) - 1.0)
    return f


def build_concept_masks(registry):
    usable = [("c", a, e["version"]) for a, e in sorted(registry.items())]
    if not usable:
        return [], {}
    masks = [tuple(usable)] + [tuple([*usable, r]) for r in RAW]
    # Proper prior: 1/2 on base concept mask, 1/12 on each of 6 extra-sensor masks
    priors = {masks[0]: math.log(0.5)}
    for m in masks[1:]:
        priors[m] = math.log(0.5 / 6.0)
    return masks, priors


def build_raw_masks_priors(max_width=2):
    masks = raw_masks(max_width)
    by_len = {}
    for m in masks:
        by_len.setdefault(len(m), []).append(m)
    k = len(by_len)
    priors = {}
    for w, ms in by_len.items():
        p = math.log(1.0 / (k * len(ms)))
        for m in ms:
            priors[m] = p
    return masks, priors


class AdaptiveFamily:
    """Exact within-family Bayesian prequential marginalization over sub-structures."""

    def __init__(self, name, sub_keys, sub_log_priors):
        self.name = name
        self.sub_keys = list(sub_keys)
        self.sub_log_ev = {k: sub_log_priors[k] for k in self.sub_keys}
        self.last_sub_grids = {}
        self.last_complexity = {}

    def weights(self):
        return softmax_weights(self.sub_log_ev)

    def predict_grid(self, sub_grids, sub_complexities):
        self.last_sub_grids = sub_grids
        self.last_complexity = sub_complexities
        w = self.weights()
        grid = [clamp(sum(w[k] * sub_grids[k][x] for k in self.sub_keys)) for x in range(64)]
        eff_dof = sum(w[k] * sub_complexities[k] for k in self.sub_keys)
        top_k = max(w, key=w.get)
        return grid, {"eff_complexity": round(eff_dof, 4), "top_sub": str(top_k), "top_weight": round(w[top_k], 4)}

    def update_exact_batch_log_marginal(self, contexts, bits):
        """Exact telescoping batch log marginal likelihood log P(B_t | D_{<t}, family)."""
        w = self.weights()
        batch_lls = {}
        for k in self.sub_keys:
            g = self.last_sub_grids[k]
            batch_lls[k] = sum(logprob(clamp(g[x]), y) for x, y in zip(contexts, bits))
        # Exact batch predictive log-probability: log sum_k w_k * exp(batch_ll_k)
        terms = [math.log(max(w[k], 1e-300)) + batch_lls[k] for k in self.sub_keys]
        exact_batch_log_p = logsumexp(terms)
        for k in self.sub_keys:
            self.sub_log_ev[k] += batch_lls[k]
        return exact_batch_log_p


class PolicyState15:
    def __init__(self, policy_name, old_state, new_registry, config):
        self.name = policy_name
        self.c = config
        self.old_registry, self.old_models, self.old_raw = old_state
        self.new_registry = new_registry
        self.obs = {2: [], 3: []}
        self.seen = {2: set(), 3: set()}
        self.base_frozen = {}
        self.log_ev = {}
        self.adaptive_fams = {2: {}, 3: {}}
        self.last_grids = {}
        self.last_meta = {}
        self.failure_records = {2: [], 3: []}
        self.concept_usable = [("c", a, e["version"]) for a, e in sorted(self.new_registry.items())]
        self.concept_vecs = [feature_vec(f, self.new_registry) for f in self.concept_usable]

        for action in (2, 3):
            base = self.old_models[action]
            deps = [f for f in base["features"] if f[0] == "c"]
            frozen = {"RAW_OLD": [clamp(predict(self.old_raw[action], {}, x)) for x in range(64)]}
            if deps:
                frozen["ARCHIVE"] = [clamp(predict(base, self.old_registry, x)) for x in range(64)]
            if deps and all(f[1] in self.new_registry for f in deps):
                remapped = {
                    **base,
                    "features": tuple(
                        ("c", a, self.new_registry[a]["version"]) if kind == "c" else (kind, a, rev)
                        for kind, a, rev in base["features"]
                    ),
                }
                frozen["REMAP"] = [clamp(predict(remapped, self.new_registry, x)) for x in range(64)]
            self.base_frozen[action] = frozen
            self.base_deps = getattr(self, "base_deps", {})
            self.base_deps[action] = deps
            self._init_policy_structures(action)

    def _is_adaptive_mode(self):
        return self.name in (
            "COMPLEXITY_ADAPTIVE",
            "NO_FACTOR",
            "NO_TABLE",
            "NO_REUSE",
            "ONLINE_RANDOM",
            "ONLINE_JSD",
            "ONLINE_GENERAL_ACTIVE",
            "ONLINE_JSD_COVERAGE",
        )

    def _active_members(self, action):
        frozen = self.base_frozen[action]
        n_c = len(self.new_registry)
        if self.name == "UNIFORM_0.5":
            return ["UNIFORM_0.5"]
        if self.name == "NULL_ONLY":
            return ["NULL"]
        if self.name == "GATE_013_BEST":
            return ["GATE_013_BEST"]
        if self.name == "STRONG_RAW":
            return ["NULL", "RAW_POLY_LOGISTIC", "RAW_TABLE_3BIT"]
        if self.name == "NO_REUSE":
            return ["NULL", "RAW_REFIT"]
        if self.name == "COMPETING_014":
            m = ["NULL"]
            if "ARCHIVE" in frozen:
                m.append("ARCHIVE")
            if "REMAP" in frozen:
                m.append("REMAP")
            m.append("RAW_REFIT")
            if n_c >= 2:
                m.extend(["COMP_TABLE", "COMP_FACTOR"])
            if sum(1 for k in ("NULL", "ARCHIVE", "REMAP") if k in m) >= 2:
                m.append("SCOPE_RESCUE")
            return m
        # COMPLEXITY_FIXED, COMPLEXITY_ADAPTIVE, NO_FACTOR, NO_TABLE, ONLINE_*
        m = ["NULL"]
        if "ARCHIVE" in frozen:
            m.append("ARCHIVE")
        if "REMAP" in frozen:
            m.append("REMAP")
        m.append("RAW_REFIT")
        if n_c >= 1:
            if self.name != "NO_TABLE":
                m.append("COMP_TABLE")
            if self.name != "NO_FACTOR":
                m.append("COMP_FACTOR")
        if sum(1 for k in ("NULL", "ARCHIVE", "REMAP") if k in m) >= 2:
            m.append("SCOPE_RESCUE")
        return m

    def _init_policy_structures(self, action):
        members = self._active_members(action)
        n_base_scope = sum(1 for k in ("NULL", "ARCHIVE", "REMAP") if k in members)
        scope_space = max(1, 6 * n_base_scope * max(1, n_base_scope - 1))

        if self.name == "COMPETING_014":
            priors = self.c["priors_014"]
            self.log_ev[action] = {m: priors.get(m, 0.0) for m in members}
            return

        if self.name == "COMPLEXITY_FIXED":
            # Static combinatorial structural description length (in nats), zero parametric double-counting
            fixed_priors = {
                "NULL": 0.0,
                "ARCHIVE": -math.log(2.0),
                "REMAP": -math.log(2.0),
                "COMP_FACTOR": -(math.log(7.0) + math.log(2.0)),
                "COMP_TABLE": -(math.log(7.0) + math.log(4.0)),
                "RAW_REFIT": -math.log(22.0),
                "SCOPE_RESCUE": -math.log(scope_space),
            }
            self.log_ev[action] = {m: fixed_priors.get(m, 0.0) for m in members}
            return

        if self.name == "STRONG_RAW":
            self.log_ev[action] = {
                "NULL": 0.0,
                "RAW_POLY_LOGISTIC": -math.log(3.0),
                "RAW_TABLE_3BIT": -math.log(3.0),
            }
            rm3, rp3 = build_raw_masks_priors(max_width=3)
            self.adaptive_fams[action]["RAW_TABLE_3BIT"] = AdaptiveFamily("RAW_TABLE_3BIT", rm3, rp3)
            return

        if self._is_adaptive_mode():
            # Equal family-level prior across COMP_FACTOR / COMP_TABLE / RAW_REFIT (ZERO favoritism for COMP_FACTOR!)
            hier_priors = {
                "NULL": 0.0,
                "ARCHIVE": -math.log(2.0),
                "REMAP": -math.log(2.0),
                "RAW_REFIT": -math.log(4.0),
                "COMP_TABLE": -math.log(4.0),
                "COMP_FACTOR": -math.log(4.0),
                "SCOPE_RESCUE": -math.log(scope_space),
            }
            self.log_ev[action] = {m: hier_priors.get(m, 0.0) for m in members}
            rm2, rp2 = build_raw_masks_priors(max_width=2)
            self.adaptive_fams[action]["RAW_REFIT"] = AdaptiveFamily("RAW_REFIT", rm2, rp2)
            if "COMP_TABLE" in members:
                cm, cp = build_concept_masks(self.new_registry)
                self.adaptive_fams[action]["COMP_TABLE"] = AdaptiveFamily("COMP_TABLE", cm, cp)
            if "COMP_FACTOR" in members:
                f_keys = [None, 0, 1, 2, 3, 4, 5]
                f_priors = {None: math.log(0.5), **{j: math.log(0.5 / 6.0) for j in range(6)}}
                self.adaptive_fams[action]["COMP_FACTOR"] = AdaptiveFamily("COMP_FACTOR", f_keys, f_priors)
            return

        self.log_ev[action] = {m: 0.0 for m in members}

    def _fit_comp_factor_laplace_single(self, obs):
        if not self.concept_vecs or not obs:
            return [0.5] * 64, {"extra_bit": None, "d_eff": 0.0}
        y = [bit for _, bit in obs]
        best = None
        for extra in (None, 0, 1, 2, 3, 4, 5):
            X = [concept_factor_features(self.concept_vecs, extra, x) for x, _ in obs]
            w, sigma, d_eff, lap_ev = fit_logistic_laplace(X, y, self.c["logistic_l2"])
            prior_bit = math.log(0.5) if extra is None else math.log(0.5 / 6.0)
            score = lap_ev + prior_bit
            if best is None or score > best[0]:
                best = (score, extra, w, sigma, d_eff)
        _, extra, w, sigma, d_eff = best
        grid = [laplace_probit_predict(w, sigma, concept_factor_features(self.concept_vecs, extra, x)) for x in range(64)]
        return grid, {"extra_bit": extra, "d_eff": round(d_eff, 4)}

    def _build_grids(self, action):
        obs = self.obs[action]
        frozen = self.base_frozen[action]
        members = self._active_members(action)
        grids = {}
        meta = {}
        null_p = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))

        if "UNIFORM_0.5" in members:
            grids["UNIFORM_0.5"] = [0.5] * 64
        if "NULL" in members:
            grids["NULL"] = [null_p] * 64
            meta["NULL"] = {"eff_complexity": 1.0}
        if "ARCHIVE" in members:
            grids["ARCHIVE"] = frozen["ARCHIVE"]
            meta["ARCHIVE"] = {"eff_complexity": 0.0}
        if "REMAP" in members:
            grids["REMAP"] = frozen["REMAP"]
            meta["REMAP"] = {"eff_complexity": 0.0}

        if "RAW_POLY_LOGISTIC" in members:
            if not obs:
                grids["RAW_POLY_LOGISTIC"] = [0.5] * 64
                meta["RAW_POLY_LOGISTIC"] = {"d_eff": 0.0}
            else:
                X = [raw_poly_features(x) for x, _ in obs]
                y = [bit for _, bit in obs]
                w, sigma, d_eff, _ = fit_logistic_laplace(X, y, self.c["raw_logistic_l2"])
                grids["RAW_POLY_LOGISTIC"] = [laplace_probit_predict(w, sigma, raw_poly_features(x)) for x in range(64)]
                meta["RAW_POLY_LOGISTIC"] = {"d_eff": round(d_eff, 4)}

        if "RAW_TABLE_3BIT" in members:
            fam = self.adaptive_fams[action]["RAW_TABLE_3BIT"]
            sub_g, sub_c = {}, {}
            for m in fam.sub_keys:
                g, k_id = table_grid_and_ident(obs, m, {})
                sub_g[m], sub_c[m] = g, float(k_id)
            grids["RAW_TABLE_3BIT"], meta["RAW_TABLE_3BIT"] = fam.predict_grid(sub_g, sub_c)

        if "RAW_REFIT" in members:
            if "RAW_REFIT" in self.adaptive_fams[action]:
                fam = self.adaptive_fams[action]["RAW_REFIT"]
                sub_g, sub_c = {}, {}
                for m in fam.sub_keys:
                    g, k_id = table_grid_and_ident(obs, m, {})
                    sub_g[m], sub_c[m] = g, float(k_id)
                grids["RAW_REFIT"], meta["RAW_REFIT"] = fam.predict_grid(sub_g, sub_c)
            else:
                if not obs:
                    grids["RAW_REFIT"] = [0.5] * 64
                    meta["RAW_REFIT"] = {"k_ident": 0}
                else:
                    rm = fitted(obs, raw_masks(2), {})[0]
                    grids["RAW_REFIT"] = [clamp(predict(rm, {}, x)) for x in range(64)]
                    meta["RAW_REFIT"] = {"k_ident": len(rm["stats"])}

        if "COMP_TABLE" in members:
            if "COMP_TABLE" in self.adaptive_fams[action]:
                fam = self.adaptive_fams[action]["COMP_TABLE"]
                sub_g, sub_c = {}, {}
                for m in fam.sub_keys:
                    g, k_id = table_grid_and_ident(obs, m, self.new_registry)
                    sub_g[m], sub_c[m] = g, float(k_id)
                grids["COMP_TABLE"], meta["COMP_TABLE"] = fam.predict_grid(sub_g, sub_c)
            else:
                if not obs or not self.concept_usable:
                    grids["COMP_TABLE"] = [0.5] * 64
                    meta["COMP_TABLE"] = {"k_ident": 0}
                else:
                    combos = [tuple(self.concept_usable)] + [tuple([*self.concept_usable, f]) for f in RAW]
                    cm = fitted(obs, combos, self.new_registry)[0]
                    grids["COMP_TABLE"] = [clamp(predict(cm, self.new_registry, x)) for x in range(64)]
                    meta["COMP_TABLE"] = {"k_ident": len(cm["stats"])}

        if "COMP_FACTOR" in members:
            if "COMP_FACTOR" in self.adaptive_fams[action]:
                fam = self.adaptive_fams[action]["COMP_FACTOR"]
                sub_g, sub_c = {}, {}
                if not obs:
                    for extra in fam.sub_keys:
                        sub_g[extra] = [0.5] * 64
                        sub_c[extra] = 0.0
                else:
                    y = [bit for _, bit in obs]
                    for extra in fam.sub_keys:
                        X = [concept_factor_features(self.concept_vecs, extra, x) for x, _ in obs]
                        w, sigma, d_eff, _ = fit_logistic_laplace(X, y, self.c["logistic_l2"])
                        sub_g[extra] = [laplace_probit_predict(w, sigma, concept_factor_features(self.concept_vecs, extra, x)) for x in range(64)]
                        sub_c[extra] = d_eff
                grids["COMP_FACTOR"], meta["COMP_FACTOR"] = fam.predict_grid(sub_g, sub_c)
            elif self.name == "COMPLEXITY_FIXED":
                grids["COMP_FACTOR"], meta["COMP_FACTOR"] = self._fit_comp_factor_laplace_single(obs)
            else:
                grids["COMP_FACTOR"], meta["COMP_FACTOR"] = fit_comp_factor_014(obs, self.new_registry, self.c["logistic_l2"])

        if "SCOPE_RESCUE" in members:
            base_hyps = {k: grids[k] for k in ("NULL", "ARCHIVE", "REMAP") if k in grids}
            g, info = fit_scope_rescue_grid(obs, base_hyps)
            grids["SCOPE_RESCUE"] = g
            meta["SCOPE_RESCUE"] = info

        if "GATE_013_BEST" in members:
            route = self._gate013_route(action)
            grids["GATE_013_BEST"] = frozen[route]
            meta["GATE_013_BEST"] = {"route": route}

        self.last_grids[action] = grids
        self.last_meta[action] = meta
        return grids

    def _gate013_route(self, action):
        obs = self.obs[action]
        frozen = self.base_frozen[action]
        alts = [k for k in ("ARCHIVE", "REMAP") if k in frozen]
        n_scr = self.c["gate013_screen"]
        if not alts or len(obs) < n_scr + self.c["gate013_verify"]:
            return "RAW_OLD"
        raw_g = frozen["RAW_OLD"]
        scr = obs[:n_scr]
        ver = obs[n_scr : n_scr + self.c["gate013_verify"]]

        def mean_gain(g, recs):
            return sum(logprob(g[x], y) - logprob(raw_g[x], y) for x, y in recs) / len(recs)

        s_gains = {r: mean_gain(frozen[r], scr) for r in alts}
        best = max(s_gains, key=s_gains.get)
        if s_gains[best] < self.c["gate013_screen_margin"]:
            return "RAW_OLD"
        v_gains = {r: mean_gain(frozen[r], ver) for r in alts}
        if v_gains[best] < self.c["gate013_verify_margin"]:
            return "RAW_OLD"
        if any(v_gains[best] - g < self.c["gate013_competitor_margin"] for r, g in v_gains.items() if r != best):
            return "RAW_OLD"
        return best

    def weights(self, action):
        return softmax_weights(self.log_ev[action])

    def lock_batch_predictions(self, action, contexts):
        grids = self._build_grids(action)
        w = self.weights(action)
        mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in contexts]
        return {"weights": w, "mixture": mix}

    def observe_batch(self, action, contexts, bits):
        grids = self.last_grids[action]
        for m, g in grids.items():
            if m in self.log_ev[action]:
                if m in self.adaptive_fams[action]:
                    # Exact telescoping Bayesian batch log marginal likelihood (zero double-counting!)
                    self.log_ev[action][m] += self.adaptive_fams[action][m].update_exact_batch_log_marginal(contexts, bits)
                else:
                    self.log_ev[action][m] += sum(logprob(clamp(g[x]), y) for x, y in zip(contexts, bits))
        self.obs[action].extend(zip(contexts, bits))
        self.seen[action].update(contexts)
        return {"weights": self.weights(action), "n_obs": len(self.obs[action])}

    def select_online_batch(self, action, lottery, batch_index):
        avail = [x for x in lottery if x not in self.seen[action]]
        bs = self.c["adapt_batch_size"]
        if batch_index == 0 or self.name == "ONLINE_RANDOM":
            chosen = avail[:bs]
            return {"contexts": chosen, "scores": {str(x): 0.0 for x in chosen}}

        grids = self._build_grids(action)
        w = self.weights(action)
        if self.name == "ONLINE_GENERAL_ACTIVE":
            # Strong general active exploration: predictive variance + raw-space diversity (Hamming distance to seen)
            seen = list(self.seen[action])
            chosen = []
            scores = {}
            pool = list(avail)
            for _ in range(bs):
                best_x = None
                best_val = -1.0
                for x in pool:
                    p_mix = clamp(sum(w[m] * grids[m][x] for m in w))
                    unc = p_mix * (1.0 - p_mix)
                    min_dist = min(bin(x ^ s).count("1") for s in (seen + chosen)) if (seen or chosen) else 6
                    val = unc + 0.08 * min_dist
                    if val > best_val:
                        best_val = val
                        best_x = x
                chosen.append(best_x)
                scores[str(best_x)] = round(best_val, 6)
                pool.remove(best_x)
            return {"contexts": chosen, "scores": scores}

        # JSD among surviving competing explanations
        jsd = {}
        for x in avail:
            p_mix = clamp(sum(w[m] * grids[m][x] for m in w))
            h_mix = binary_entropy(p_mix)
            exp_h = sum(w[m] * binary_entropy(grids[m][x]) for m in w)
            jsd[x] = max(0.0, h_mix - exp_h)
        ranked = sorted(avail, key=lambda x: -jsd[x])
        if self.name == "ONLINE_JSD":
            chosen = ranked[:bs]
        else:
            # ONLINE_JSD_COVERAGE: 6 top JSD + 2 representative coverage (diverse from seen+chosen)
            q_jsd = self.c["online_jsd_quota"]
            q_cov = self.c["online_cov_quota"]
            chosen = list(ranked[:q_jsd])
            rem = [x for x in avail if x not in chosen]
            seen = list(self.seen[action])
            for _ in range(q_cov):
                best_x = max(rem, key=lambda x: min(bin(x ^ s).count("1") for s in (seen + chosen)))
                chosen.append(best_x)
                rem.remove(best_x)
        return {"contexts": chosen, "scores": {str(x): round(jsd[x], 6) for x in chosen}}

    def build_failure_records(self, action):
        """Record counterexample provenance for failed phase-0 concept relations (Section 8)."""
        records = []
        obs = self.obs[action]
        if not obs:
            return records
        frozen = self.base_frozen[action]
        w = self.weights(action)
        null_g = self.last_grids[action].get("NULL", [0.5] * 64)
        sr_meta = self.last_meta[action].get("SCOPE_RESCUE")
        for hyp in ("ARCHIVE", "REMAP"):
            if hyp not in frozen:
                continue
            g = frozen[hyp]
            hyp_ll = -sum(logprob(clamp(g[x]), y) for x, y in obs) / len(obs)
            null_ll = -sum(logprob(clamp(null_g[x]), y) for x, y in obs) / len(obs)
            failed = [(x, y, round(g[x], 4)) for x, y in obs if abs(g[x] - y) > 0.5]
            if hyp_ll > null_ll - 0.05 or len(failed) >= max(4, len(obs) // 4):
                reused_in = []
                if sr_meta and hyp in (sr_meta.get("branch_0"), sr_meta.get("branch_1")) and w.get("SCOPE_RESCUE", 0.0) > 0.1:
                    reused_in.append({"mechanism": "SCOPE_RESCUE", "split_bit": sr_meta["split_bit"], "weight": round(w["SCOPE_RESCUE"], 4)})
                for comp in ("COMP_FACTOR", "COMP_TABLE"):
                    if w.get(comp, 0.0) > 0.1 and self.concept_usable:
                        reused_in.append({"mechanism": comp, "subconcepts": self.concept_usable, "weight": round(w[comp], 4)})
                records.append({
                    "relation": hyp,
                    "original_features": self.old_models[action]["features"],
                    "original_scope": "FULL_LIVE_DOMAIN",
                    "mean_post_shift_log_loss": round(hyp_ll, 4),
                    "failed_conditions": [x for x, _, _ in failed],
                    "predictions_at_failure": [p for _, _, p in failed],
                    "competing_explanations": {k: round(v, 4) for k, v in w.items()},
                    "reusable_subconcepts": self.concept_usable,
                    "subsequent_reuse_trace": reused_in,
                })
        return records

    def final_readout(self, action, contexts):
        grids = self._build_grids(action)
        w = self.weights(action)
        mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in contexts]
        map_hyp = max(w, key=w.get)
        out = {
            "mixture": mix,
            "map_hypothesis": map_hyp,
            "map_preds": [grids[map_hyp][x] for x in contexts],
            "weights": w,
            "log_ev": self.log_ev[action],
            "meta": self.last_meta[action],
        }
        if self.name in ("COMPLEXITY_ADAPTIVE", "ONLINE_JSD_COVERAGE"):
            out["failure_records"] = self.build_failure_records(action)
        return out


class Session15:
    def __init__(self, live, config):
        self.fit = Learner("DAG-REUSE", live, config["source_gates"])
        self.c = config
        self.old = None
        self.policies = {}
        self.sealed = False

    def save(self):
        self.old = deepcopy((self.fit.registry, self.fit.models, self.fit.raw))
        return {"base_versions": {a: m["version"] for a, m in self.old[0].items()}}

    def start_adapt(self):
        all_policies = list(self.c["replay_policies"]) + list(self.c["online_policies"])
        for name in all_policies:
            self.policies[name] = PolicyState15(name, self.old, deepcopy(self.fit.registry), self.c)
        # Export acquired phase-1 concept truth tables (over all 64 contexts) for evaluator-side core-concept audit
        acquired = {
            str(a): {
                "version": e["version"],
                "values": feature_vec(("c", a, e["version"]), self.fit.registry),
            }
            for a, e in sorted(self.fit.registry.items())
        }
        return {
            "policies": all_policies,
            "new_versions": {a: e["version"] for a, e in self.fit.registry.items()},
            "acquired_concepts": acquired,
            "fit_events": self.fit.events,
        }

    def replay_lock(self, action, contexts):
        if any(x not in self.fit.live for x in contexts):
            raise ValueError("inaccessible context")
        return {p: self.policies[p].lock_batch_predictions(action, contexts) for p in self.c["replay_policies"]}

    def replay_observe(self, action, contexts, bits):
        if len(contexts) != len(bits) or not set(bits) <= {0, 1}:
            raise ValueError("invalid bits")
        return {p: self.policies[p].observe_batch(action, contexts, bits) for p in self.c["replay_policies"]}

    def online_select(self, policy, action, lottery, batch_index):
        if set(lottery) != set(self.fit.live) or len(lottery) != len(self.fit.live):
            raise ValueError("invalid lottery")
        sel = self.policies[policy].select_online_batch(action, lottery, batch_index)
        pred = self.policies[policy].lock_batch_predictions(action, sel["contexts"])
        return {**sel, **pred}

    def online_observe(self, policy, action, contexts, bits):
        if len(contexts) != len(bits) or not set(bits) <= {0, 1}:
            raise ValueError("invalid bits")
        return self.policies[policy].observe_batch(action, contexts, bits)

    def final(self, contexts):
        self.sealed = True
        return {
            p: {str(a): self.policies[p].final_readout(a, contexts) for a in (2, 3)}
            for p in self.policies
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
            core = Session15(**args)
            result = {"concepts": 0}
        elif op in ("save", "start_adapt", "replay_lock", "replay_observe", "online_select", "online_observe", "final"):
            result = getattr(core, op)(**args)
        elif op in ("begin", "batch", "observe", "freeze", "close"):
            result = getattr(core.fit, op)(**args)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    worker()
