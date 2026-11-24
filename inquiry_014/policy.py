"""Cold-start competing-explanation revision, scope rescue, and factorized composition."""
from copy import deepcopy
import json
import math
from pathlib import Path
from random import Random
import sys
import time

if __package__:
    from inquiry_010.core import Learner, RAW, encode_dag, feature_vec, fitted, logprob, predict, raw_masks
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import prior
    Learner, RAW, encode_dag, feature_vec, fitted, logprob, predict, raw_masks = (
        prior.Learner, prior.RAW, prior.encode_dag, prior.feature_vec,
        prior.fitted, prior.logprob, prior.predict, prior.raw_masks,
    )


def clamp(p):
    return min(1.0 - 1e-4, max(1e-4, p))


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def binary_entropy(p):
    p = clamp(p)
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def solve_linear(A, b):
    """Gaussian elimination with partial pivoting for small SPD systems."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for r in range(col + 1, n):
            f = M[r][col] / diag
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        diag = M[r][r] if abs(M[r][r]) >= 1e-12 else 1e-12
        x[r] = s / diag
    return x


def logdet_spd(A):
    """Cholesky log-determinant for SPD matrix A."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    logdet = 0.0
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = max(A[i][i] - s, 1e-12)
                L[i][j] = math.sqrt(val)
                logdet += 2.0 * math.log(L[i][j])
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return logdet


def fit_logistic(X, y, l2, steps=12):
    """Damped Newton-Raphson L2-penalized logistic regression + Laplace log-evidence."""
    n = len(y)
    d = len(X[0])
    w = [0.0] * d
    for _ in range(steps):
        grad = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wj * xij for wj, xij in zip(w, xi)))
            diff = p - yi
            wt = max(p * (1.0 - p), 1e-6)
            for j in range(d):
                grad[j] += diff * xi[j]
                xij = xi[j]
                for k in range(j, d):
                    H[j][k] += wt * xij * xi[k]
        for j in range(d):
            pen = l2 if j > 0 else 0.1 * l2
            grad[j] += pen * w[j]
            H[j][j] += pen
            for k in range(j + 1, d):
                H[k][j] = H[j][k]
        delta = solve_linear(H, grad)
        step_norm = math.sqrt(sum(v * v for v in delta))
        scale = 1.0 if step_norm <= 2.0 else 2.0 / step_norm
        for j in range(d):
            w[j] -= scale * delta[j]
        if step_norm < 1e-6:
            break
    # Final log-likelihood and Laplace evidence
    ll = 0.0
    H = [[0.0] * d for _ in range(d)]
    for xi, yi in zip(X, y):
        p = clamp(sigmoid(sum(wj * xij for wj, xij in zip(w, xi))))
        ll += math.log(p if yi else 1.0 - p)
        wt = max(p * (1.0 - p), 1e-6)
        for j in range(d):
            xij = xi[j]
            for k in range(j, d):
                H[j][k] += wt * xij * xi[k]
    prior_quad = 0.0
    prior_logdet = 0.0
    for j in range(d):
        pen = l2 if j > 0 else 0.1 * l2
        H[j][j] += pen
        prior_quad += 0.5 * pen * w[j] * w[j]
        prior_logdet += math.log(pen)
        for k in range(j + 1, d):
            H[k][j] = H[j][k]
    laplace_ev = ll - prior_quad - 0.5 * (logdet_spd(H) - prior_logdet)
    return w, laplace_ev


def raw_poly_features(x):
    z = [1.0 if ((x >> i) & 1) else -1.0 for i in range(6)]
    feats = [1.0] + z
    for i in range(6):
        for j in range(i + 1, 6):
            feats.append(z[i] * z[j])
    return feats


def fit_raw_logistic_grid(obs, l2):
    if not obs:
        return [0.5] * 64
    X = [raw_poly_features(x) for x, _ in obs]
    y = [bit for _, bit in obs]
    w, _ = fit_logistic(X, y, l2)
    return [clamp(sigmoid(sum(wj * fj for wj, fj in zip(w, raw_poly_features(x))))) for x in range(64)]


def fit_comp_factor_grid(obs, registry, l2):
    usable = sorted(registry.keys())
    if len(usable) < 2 or not obs:
        return [0.5] * 64, {"extra_bit": None}
    c0 = feature_vec(("c", usable[0], registry[usable[0]]["version"]), registry)
    c1 = feature_vec(("c", usable[1], registry[usable[1]]["version"]), registry)
    y = [bit for _, bit in obs]
    best = None
    for extra in (None, 0, 1, 2, 3, 4, 5):
        def feat(x):
            base = [1.0, 2.0 * c0[x] - 1.0, 2.0 * c1[x] - 1.0]
            if extra is not None:
                base.append(2.0 * ((x >> extra) & 1) - 1.0)
            return base
        X = [feat(x) for x, _ in obs]
        w, ev = fit_logistic(X, y, l2)
        score = ev - (0.5 if extra is not None else 0.0)
        if best is None or score > best[0]:
            best = (score, extra, w)
    _, extra, w = best
    grid = []
    for x in range(64):
        f = [1.0, 2.0 * c0[x] - 1.0, 2.0 * c1[x] - 1.0]
        if extra is not None:
            f.append(2.0 * ((x >> extra) & 1) - 1.0)
        grid.append(clamp(sigmoid(sum(wj * fj for wj, fj in zip(w, f)))))
    return grid, {"extra_bit": extra, "weights": [round(v, 5) for v in w]}


def fit_scope_rescue_grid(obs, base_hyps):
    if len(obs) < 4 or len(base_hyps) < 2:
        return [0.5] * 64, None
    names = sorted(base_hyps.keys())
    best = None
    for s in range(6):
        obs0 = [(x, y) for x, y in obs if ((x >> s) & 1) == 0]
        obs1 = [(x, y) for x, y in obs if ((x >> s) & 1) == 1]
        if not obs0 or not obs1:
            continue
        scores0 = {h: sum(logprob(clamp(base_hyps[h][x]), y) for x, y in obs0) for h in names}
        scores1 = {h: sum(logprob(clamp(base_hyps[h][x]), y) for x, y in obs1) for h in names}
        for h0 in names:
            for h1 in names:
                if h0 == h1:
                    continue
                total = scores0[h0] + scores1[h1]
                key = (total, -s, h0, h1)
                if best is None or key > best[0]:
                    best = (key, s, h0, h1)
    if best is None:
        return [0.5] * 64, None
    _, s, h0, h1 = best
    g0, g1 = base_hyps[h0], base_hyps[h1]
    grid = [clamp(g0[x] if ((x >> s) & 1) == 0 else g1[x]) for x in range(64)]
    return grid, {"split_bit": s, "branch_0": h0, "branch_1": h1}


def shuffle_registry(registry, salt):
    out = deepcopy(registry)
    for a, entry in sorted(out.items()):
        vec = feature_vec(("c", a, entry["version"]), out)
        perm = list(vec)
        Random(salt + a * 97 + entry["version"] * 13).shuffle(perm)
        entry["value"] = encode_dag(perm) if entry["format"] == "dag" else perm
        entry["signature"] = sum(b << i for i, b in enumerate(perm))
    return out


def softmax_weights(log_scores):
    m = max(log_scores.values())
    exps = {k: math.exp(max(-60.0, v - m)) for k, v in log_scores.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


class PolicyState:
    def __init__(self, policy_name, old_state, new_registry, config):
        self.name = policy_name
        self.c = config
        self.old_registry, self.old_models, self.old_raw = old_state
        self.new_registry = new_registry
        if policy_name == "SHUFFLED_CONCEPT":
            self.old_registry = shuffle_registry(self.old_registry, 4109)
            self.new_registry = shuffle_registry(self.new_registry, 8219)
        self.obs = {2: [], 3: []}
        self.log_ev = {}
        self.base_frozen = {}
        self.last_grids = {}
        self.last_meta = {}
        self.seen = {2: set(), 3: set()}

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
            self.log_ev[action] = self._init_log_ev(action)

    def _active_members(self, action):
        frozen = self.base_frozen[action]
        has_2c = len(self.new_registry) >= 2
        if self.name == "NULL_ONLY":
            return ["NULL"]
        if self.name == "RAW_LOGISTIC":
            return ["RAW_LOGISTIC"]
        if self.name == "GATE_013_BEST":
            return ["GATE_013_BEST"]
        members = []
        if self.name != "NO_NULL":
            members.append("NULL")
        if "ARCHIVE" in frozen:
            members.append("ARCHIVE")
        if "REMAP" in frozen:
            members.append("REMAP")
        members.append("RAW_REFIT")
        if has_2c:
            members.append("COMP_TABLE")
            if self.name != "NO_FACTOR":
                members.append("COMP_FACTOR")
        if self.name != "NO_SCOPE":
            base_count = sum(1 for k in ("NULL", "ARCHIVE", "REMAP") if k in members)
            if base_count >= 2:
                members.append("SCOPE_RESCUE")
        return members

    def _init_log_ev(self, action):
        priors = self.c["priors"]
        return {m: priors.get(m, 0.0) for m in self._active_members(action)}

    def _build_grids(self, action):
        obs = self.obs[action]
        frozen = self.base_frozen[action]
        members = self._active_members(action)
        grids = {}
        meta = {}
        null_p = clamp((sum(y for _, y in obs) + 2.0) / (len(obs) + 4.0))
        if "NULL" in members:
            grids["NULL"] = [null_p] * 64
        if "ARCHIVE" in members:
            grids["ARCHIVE"] = frozen["ARCHIVE"]
        if "REMAP" in members:
            grids["REMAP"] = frozen["REMAP"]
        if "RAW_REFIT" in members:
            if not obs:
                grids["RAW_REFIT"] = [0.5] * 64
            else:
                rm = fitted(obs, raw_masks(2), {})[0]
                grids["RAW_REFIT"] = [clamp(predict(rm, {}, x)) for x in range(64)]
        if "COMP_TABLE" in members:
            if not obs:
                grids["COMP_TABLE"] = [0.5] * 64
            else:
                usable = [("c", a, e["version"]) for a, e in sorted(self.new_registry.items())]
                combos = [tuple(usable)] + [tuple([*usable, f]) for f in RAW]
                cm = fitted(obs, combos, self.new_registry)[0]
                grids["COMP_TABLE"] = [clamp(predict(cm, self.new_registry, x)) for x in range(64)]
        if "COMP_FACTOR" in members:
            g, info = fit_comp_factor_grid(obs, self.new_registry, self.c["logistic_l2"])
            grids["COMP_FACTOR"] = g
            meta["COMP_FACTOR"] = info
        if "SCOPE_RESCUE" in members:
            base_hyps = {k: grids[k] for k in ("NULL", "ARCHIVE", "REMAP") if k in grids}
            g, info = fit_scope_rescue_grid(obs, base_hyps)
            grids["SCOPE_RESCUE"] = g
            meta["SCOPE_RESCUE"] = info
        if "RAW_LOGISTIC" in members:
            grids["RAW_LOGISTIC"] = fit_raw_logistic_grid(obs, self.c["raw_logistic_l2"])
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
        return {"weights": w, "mixture": mix, "member_preds": {m: [grids[m][x] for x in contexts] for m in grids}}

    def observe_batch(self, action, contexts, bits):
        grids = self.last_grids[action]
        # Strictly prequential update using grids locked BEFORE observing bits
        for m, g in grids.items():
            if m in self.log_ev[action]:
                self.log_ev[action][m] += sum(logprob(clamp(g[x]), y) for x, y in zip(contexts, bits))
        self.obs[action].extend(zip(contexts, bits))
        self.seen[action].update(contexts)
        return {"weights": self.weights(action), "n_obs": len(self.obs[action])}

    def select_online_batch(self, action, lottery, batch_index):
        avail = [x for x in lottery if x not in self.seen[action]]
        bs = self.c["adapt_batch_size"]
        if batch_index == 0:
            return {"contexts": avail[:bs], "jsd": {str(x): 0.0 for x in avail[:bs]}}
        grids = self._build_grids(action)
        w = self.weights(action)
        jsd = {}
        for x in avail:
            p_mix = clamp(sum(w[m] * grids[m][x] for m in w))
            h_mix = binary_entropy(p_mix)
            exp_h = sum(w[m] * binary_entropy(grids[m][x]) for m in w)
            jsd[x] = max(0.0, h_mix - exp_h)
        ranked = sorted(avail, key=lambda x: -jsd[x])
        q_dis = self.c["online_disagreement_quota"]
        q_cov = self.c["online_coverage_quota"]
        chosen = ranked[:q_dis]
        rem = [x for x in avail if x not in chosen]
        chosen.extend(rem[:q_cov])
        return {"contexts": chosen, "jsd": {str(x): round(jsd[x], 6) for x in chosen}}

    def final_readout(self, action, contexts):
        grids = self._build_grids(action)
        w = self.weights(action)
        mix = [clamp(sum(w[m] * grids[m][x] for m in w)) for x in contexts]
        map_hyp = max(w, key=w.get)
        return {
            "mixture": mix,
            "map_hypothesis": map_hyp,
            "map_preds": [grids[map_hyp][x] for x in contexts],
            "weights": w,
            "log_ev": self.log_ev[action],
            "meta": self.last_meta[action],
        }


class Session14:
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
            self.policies[name] = PolicyState(name, self.old, deepcopy(self.fit.registry), self.c)
        return {
            "policies": all_policies,
            "new_versions": {a: e["version"] for a, e in self.fit.registry.items()},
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
            core = Session14(**args)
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
