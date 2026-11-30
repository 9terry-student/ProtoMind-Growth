"""NOUS-CPS-0 core (R009). Closed form, no gradient. CORE module: never imports world/evaluator code.

Knowledge = vocabulary of expressions over a predictive state; a structure is admitted only when it shortens the
two-part code length of the Core's own one-step predictions:
    L = sum_targets [ n/2 log RSS ] + (1/2) log n per coefficient + index cost log|candidates| per structure.
Expressions (tuples):
    ("ch", i)            observed channel i at time t
    ("act", b)           indicator 1[a_t = b] (action chosen at t, known when predicting t+1)
    ("prod", e1, e2)     product
    ("leak", p, e)       m_t = p m_{t-1} + e_t   (IIR memory; p = 1 integrator; includes current value)
    ("unit", name, args) learned operation unit (schema) applied to argument expressions (expanded on evaluation)
Data: O (E, T+1, d) observations, A (E, T) actions. Positions t = 0..T-1 predict O[:, t+1].
Provenance: EXTERNAL_RESEARCH_AGENT design; grammar = HUMAN_SPECIFIED_PRIOR; admitted structures = CORE_GENERATED.
"""
import itertools
import numpy as np

# ------------------------------------------------------------------ expressions
def key(e):
    if e[0] in ("ch", "act"):
        return e
    if e[0] == "prod":
        return ("prod",) + tuple(sorted([key(e[1]), key(e[2])], key=repr))
    if e[0] == "leak":
        return ("leak", round(float(e[1]), 3), key(e[2]))
    return ("unit", e[1], tuple(key(a) for a in e[2]))


def depth(e):
    if e[0] in ("ch", "act"):
        return 0
    if e[0] == "prod":
        return 1 + max(depth(e[1]), depth(e[2]))
    if e[0] == "leak":
        return 1 + depth(e[2])
    return 1 + max(depth(a) for a in e[2])


def subexprs(e):
    """all non-leaf sub-expressions (including e)."""
    if e[0] in ("ch", "act"):
        return []
    if e[0] == "prod":
        return [e] + subexprs(e[1]) + subexprs(e[2])
    if e[0] == "leak":
        return [e] + subexprs(e[2])
    return [e] + [s for a in e[2] for s in subexprs(a)]


def has_act(e):
    if e[0] == "act":
        return True
    if e[0] == "ch":
        return False
    if e[0] == "prod":
        return has_act(e[1]) or has_act(e[2])
    if e[0] == "leak":
        return has_act(e[2])
    return any(has_act(a) for a in e[2])


class Units:
    """learned operation units: name -> (template, n_args). Template uses ("arg", k) placeholders and ("pole", k)."""
    def __init__(self):
        self.table = {}

    def expand(self, e):
        if e[0] in ("ch", "act"):
            return e
        if e[0] == "prod":
            return ("prod", self.expand(e[1]), self.expand(e[2]))
        if e[0] == "leak":
            return ("leak", e[1], self.expand(e[2]))
        tmpl, poles = self.table[e[1]]
        args = [self.expand(a) for a in e[2]]
        return _subst(tmpl, args, e[3] if len(e) > 3 else poles)


def _subst(t, args, poles):
    if t[0] == "arg":
        return args[t[1]]
    if t[0] in ("ch", "act"):
        return t
    if t[0] == "prod":
        return ("prod", _subst(t[1], args, poles), _subst(t[2], args, poles))
    if t[0] == "leak":
        p = poles[t[1][1]] if isinstance(t[1], tuple) else t[1]
        return ("leak", float(p), _subst(t[2], args, poles))
    raise ValueError(t)


class Evaluator:
    """evaluates expressions on a dataset; values at positions t = 0..T-1, shape (E, T)."""
    def __init__(self, O, A, n_act, units=None):
        self.O, self.A, self.m = O, A, n_act
        self.E, self.T = A.shape
        self.cache = {}
        self.units = units

    def __call__(self, e):
        if e[0] == "unit":
            e = self.units.expand(e)
        k = key(e)
        v = self.cache.get(k)
        if v is not None:
            return v
        if e[0] == "ch":
            v = self.O[:, :self.T, e[1]]
        elif e[0] == "act":
            v = (self.A == e[1]).astype(float)
        elif e[0] == "prod":
            v = self(e[1]) * self(e[2])
        else:
            s = self(e[2]); v = np.empty_like(s); m = np.zeros(s.shape[0]); p = float(e[1])
            for t in range(s.shape[1]):
                m = p * m + s[:, t]; v[:, t] = m
        if len(self.cache) > 40000:
            self.cache.clear()
        self.cache[k] = v
        return v

    def col(self, e, rows=None):
        v = self(e).reshape(-1)
        return v if rows is None else v[rows]


# ------------------------------------------------------------------ grammar
def candidates(items, n_ch, n_act, mode="generic", poles=(0.5, 0.75, 0.9, 0.97), units=None, use_act=True):
    """one-step closure over sources S = channels (+ actions) + items (+ unit applications).
    generic : s, s*s', leak(s), leak(s*s'), leak(s)*s'                         (<= 2 operations)
    tailored: V10 diagnostic grammar, channels only, adds leak(s*s')*s'' (3 operations)."""
    ch = [("ch", i) for i in range(n_ch)]
    acts = [("act", b) for b in range(n_act)] if (use_act and mode != "tailored") else []
    S = ch + acts + list(items)
    out = list(S)
    pairs = [(s, t) for s, t in itertools.combinations_with_replacement(S, 2) if not (s[0] == "act" and t[0] == "act")]
    out += [("prod", s, t) for s, t in pairs]
    for p in poles:
        out += [("leak", p, s) for s in S if s[0] != "act" or mode == "generic"]
        out += [("leak", p, ("prod", s, t)) for s, t in pairs]
        out += [("prod", ("leak", p, s), t) for s in S for t in ch + acts if s[0] != "act"]
        if mode == "tailored":
            inner = list(itertools.combinations_with_replacement(ch, 2)) + [(s, t) for s in items for t in ch]
            out += [("prod", ("leak", p, ("prod", s, t)), u) for s, t in inner for u in ch]
    if mode == "generic3":                                  # human-widened grammar: all 3-operation shapes
        L = ch + list(items)
        Lp = list(itertools.combinations_with_replacement(L, 2))
        for p in poles:
            out += [("prod", ("leak", p, ("prod", s, t)), u) for s, t in Lp for u in ch]
            out += [("leak", p, ("prod", ("prod", s, t), u)) for s, t in Lp for u in ch]
            out += [("leak", p, ("prod", ("leak", p, s), t)) for s in L for t in ch]
            out += [("prod", ("leak", p, s), ("leak", p, t)) for s, t in Lp]
            out += [("leak", p, ("leak", p, ("prod", s, t))) for s, t in Lp]
        out += [("prod", ("prod", s, t), u) for s, t in Lp for u in ch]
    if units:                                               # learned operation units (templates), expanded
        L = ch + list(items)
        for tmpl, upoles in units:
            n_args = _n_args(tmpl)
            for args in itertools.product(L, repeat=n_args):
                e = _subst(tmpl, list(args), list(upoles))
                out.append(e)
                if n_args <= 2:
                    out += [("prod", e, u) for u in ch]
                    out += [("leak", p, e) for p in poles[-2:]]
    seen, uniq = set(), []
    for c in out:
        k = key(c)
        if k not in seen:
            seen.add(k); uniq.append(c)
    return uniq


def _n_args(t):
    if t[0] == "arg":
        return t[1] + 1
    if t[0] in ("ch", "act"):
        return 0
    if t[0] == "prod":
        return max(_n_args(t[1]), _n_args(t[2]))
    return _n_args(t[2])


# ------------------------------------------------------------------ code length (vectorised)
class Target:
    """one prediction target with a design whose code length can be extended by candidate columns.
    groups: optional array of group ids (action-split fitting): separate coefficients per group."""
    def __init__(self, y, base_cols, groups=None):
        self.y = y
        self.groups = groups
        self.gidx = [np.arange(len(y))] if groups is None else [np.where(groups == g)[0] for g in np.unique(groups)]
        self.set_cols(base_cols)

    def set_cols(self, cols):
        self.cols = list(cols)
        self.Q, self.r, self.rss = [], [], []
        X = np.stack(self.cols, 1)
        for ix in self.gidx:
            q, _ = np.linalg.qr(X[ix])
            res = self.y[ix] - q @ (q.T @ self.y[ix])
            self.Q.append(q); self.r.append(res); self.rss.append(float(res @ res))

    def resid(self):
        r = np.empty(len(self.y))
        for ix, rr in zip(self.gidx, self.r):
            r[ix] = rr
        return r

    def L(self):
        """data code length (nats, up to constants) + parameter cost."""
        n = len(self.y); k = len(self.cols) * len(self.gidx)
        return sum(0.5 * len(ix) * np.log(max(r, 1e-300) / len(ix)) for ix, r in zip(self.gidx, self.rss)) + 0.5 * k * np.log(n)

    def gains(self, C):
        """code-length reduction (data + parameter cost, no index cost) of adding each column of C (n, m)."""
        n = len(self.y); g = -0.5 * len(self.gidx) * np.log(n) * np.ones(C.shape[1])
        for ix, q, r, rss in zip(self.gidx, self.Q, self.r, self.rss):
            Cg = C[ix]
            Cp = Cg - q @ (q.T @ Cg)
            den = np.einsum("ij,ij->j", Cp, Cp)
            num = (Cp.T @ r) ** 2
            red = np.where(den > 1e-10 * len(ix), num / np.maximum(den, 1e-300), 0.0)
            new = np.maximum(rss - red, 1e-300)
            g += 0.5 * len(ix) * (np.log(rss) - np.log(new))
        return g


def fit_predict(cols_tr, y_tr, cols_te, groups_tr=None, groups_te=None, lam=1e-6):
    Xtr, Xte = np.stack(cols_tr, 1), np.stack(cols_te, 1)
    pred = np.empty(Xte.shape[0])
    gs = [None] if groups_tr is None else np.unique(groups_tr)
    for g in gs:
        itr = np.arange(len(y_tr)) if g is None else np.where(groups_tr == g)[0]
        ite = np.arange(Xte.shape[0]) if g is None else np.where(groups_te == g)[0]
        A = Xtr[itr]; w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y_tr[itr])
        pred[ite] = Xte[ite] @ w
    return pred


# ------------------------------------------------------------------ formation
class Config:
    def __init__(self, **kw):
        self.grammar = "generic"          # generic | tailored
        self.objective = "per_target"     # per_target | joint
        self.action_split = False
        self.admission = "insample"       # insample | live
        self.order = "core"               # core (global greedy over all channels) | evaluator (fixed list)
        self.eval_targets = None          # list of channels for evaluator order
        self.budget = None                # None (exhaustive) or (pool, select)
        self.poles = (0.5, 0.75, 0.9, 0.97)
        self.refine = True
        self.swap = True
        self.vocab = True                 # admitted structures become sources
        self.units = []                   # learned operation units: list of (template, default poles)
        self.init_items = []              # vocabulary carried from an earlier life
        self.max_feat = 3
        self.max_items = 24
        self.seed = 0
        self.__dict__.update(kw)


class CPS0:
    def __init__(self, n_ch, n_act, cfg, units=None):
        self.d, self.m, self.cfg = n_ch, n_act, cfg
        self.units = units
        self.items = list(cfg.init_items)  # vocabulary (expressions)
        self.item_meta = {key(x): dict(gain=None, born="prior_life", target=None, depth=depth(x), act=has_act(x)) for x in self.items}                # key -> dict(gain, born, target, deps)
        self.S = {}                        # target -> admitted structures
        self.log = []
        self.rng = np.random.default_rng(cfg.seed)
        self.n_cand_evals = 0
        self.birth = {}

    # ---- data views
    def _targets(self, ev, rows=None):
        O = ev.O; E, T = ev.A.shape
        if self.cfg.objective == "joint":
            ys = {j: (O[:, 1:T + 1, j] - O[:, :T, j]).reshape(-1) for j in range(self.d)}
        else:
            ys = {j: O[:, 1:T + 1, j].reshape(-1) for j in range(self.d)}
        if self.cfg.order == "evaluator" and self.cfg.eval_targets is not None:
            ys = {j: ys[j] for j in self.cfg.eval_targets}
        if rows is not None:
            ys = {j: y[rows] for j, y in ys.items()}
        return ys

    def _base(self, ev, j, rows):
        one = np.ones(ev.E * ev.T)
        if self.cfg.objective == "joint":
            cols = [one] + [ev.col(("ch", i)) for i in range(self.d)]
        else:
            cols = [one, ev.col(("ch", j))]
        return [c[rows] for c in cols]

    def _cands(self):
        its = self.items if self.cfg.vocab else []
        C = candidates(its, self.d, self.m, self.cfg.grammar, self.cfg.poles, units=self.cfg.units)
        return C

    # ---- one formation pass on data rows (all positions if rows None)
    def form(self, ev, rows=None, born=None):
        cfg = self.cfg
        if rows is None:
            rows = np.arange(ev.E * ev.T)
        groups = ev.A.reshape(-1)[rows] if cfg.action_split else None
        ys = self._targets(ev, rows)
        if cfg.objective == "joint":
            keys = ["joint"]
        else:
            keys = list(ys)
        tg = {}
        for j in keys:
            if j == "joint":
                tg[j] = {jj: Target(ys[jj], self._base(ev, jj, rows), groups) for jj in ys}
            else:
                tg[j] = {j: Target(ys[j], self._base(ev, j, rows), groups)}
            for e in self.S.get(j, []):
                for t in tg[j].values():
                    t.set_cols(t.cols + [ev.col(e, rows)])
        for sweep in range(2):
            self._forward(ev, rows, tg, keys, born)
            if not (cfg.swap and cfg.vocab) or sweep == 1:
                break
            for j in keys:                                   # revisit with the final vocabulary
                if self.S.get(j):
                    self._swap(ev, rows, tg[j], j, born)
                    self._add_items(self.S[j], j, 0.0, born)
        return self

    def _forward(self, ev, rows, tg, keys, born):
        cfg = self.cfg
        while True:
            C = self._cands()
            pool = C
            if cfg.budget is not None:
                pool = [C[i] for i in self.rng.choice(len(C), min(cfg.budget[0], len(C)), replace=False)]
            cost = np.log(len(pool))
            best = None
            for j in keys:
                if len(self.S.get(j, [])) >= cfg.max_feat:
                    continue
                have = {key(e) for e in self.S.get(j, [])}
                cand = [c for c in pool if (key(c) if c[0] != "unit" else c) not in have]
                if not cand:
                    continue
                if cfg.budget is None and len(cand) > 1500:      # chunked exhaustive scoring
                    gbest, ibest = -np.inf, 0
                    for c0 in range(0, len(cand), 1500):
                        Mc = np.stack([ev.col(c, rows) for c in cand[c0:c0 + 1500]], 1)
                        gc = sum(t.gains(Mc) for t in tg[j].values()) - cost
                        self.n_cand_evals += Mc.shape[1] * len(tg[j])
                        k = int(np.argmax(gc))
                        if gc[k] > gbest: gbest, ibest = gc[k], c0 + k
                    if best is None or gbest > best[0]:
                        best = (gbest, j, cand[ibest])
                    continue
                M = np.stack([ev.col(c, rows) for c in cand], 1)
                if cfg.budget is not None:                       # screen by |corr| with current residuals
                    Mz = (M - M.mean(0)) / (M.std(0) + 1e-12)
                    sc = sum(np.abs(Mz.T @ t.resid()) for t in tg[j].values())
                    keep = np.argsort(-sc)[:cfg.budget[1]]
                    M = M[:, keep]; cand = [cand[i] for i in keep]
                g = sum(t.gains(M) for t in tg[j].values()) - cost
                self.n_cand_evals += M.shape[1] * len(tg[j])
                i = int(np.argmax(g))
                if best is None or g[i] > best[0]:
                    best = (g[i], j, cand[i])
            if best is None or best[0] <= 0:
                break
            gain, j, e = best
            if cfg.refine:
                e = self._refine(ev, rows, tg[j], e)
            self.S.setdefault(j, []).append(e)
            self.birth.setdefault(key(e), born)
            for t in tg[j].values():
                t.set_cols(t.cols + [ev.col(e, rows)])
            self.log.append(dict(event="admit", target=j, expr=repr(e), gain=float(gain), born=born))
            if cfg.swap:
                self._swap(ev, rows, tg[j], j, born)
            if cfg.vocab:
                self._add_items(self.S[j], j, gain, born)

    def _refine(self, ev, rows, tgs, e):
        """golden-section refinement of every pole of e on the code length."""
        paths = _pole_paths(e)
        for path in paths:
            def f(p):
                ee = _set_pole(e, path, p)
                c = ev.col(ee, rows)[:, None]
                return float(sum(t.gains(c)[0] for t in tgs.values()))
            lo, hi, gr = 0.3, 1.0, (np.sqrt(5) - 1) / 2
            a, b = hi - gr * (hi - lo), lo + gr * (hi - lo); fa, fb = f(a), f(b)
            for _ in range(14):
                if fa > fb: hi, b, fb = b, a, fa; a = hi - gr * (hi - lo); fa = f(a)
                else: lo, a, fa = a, b, fb; b = lo + gr * (hi - lo); fb = f(b)
            cur = _get_pole(e, path)
            best = max([(f(cur), cur), (fa, a), (fb, b), (f(1.0), 1.0)])
            e = _set_pole(e, path, float(best[1]))
        return e

    def _swap(self, ev, rows, tgs, j, born, passes=2):
        C = self._cands(); cost = np.log(len(C))
        for _ in range(passes):
            improved = False
            i = -1
            while i + 1 < len(self.S[j]):
                i += 1
                cur = self.S[j]
                rest = cur[:i] + cur[i + 1:]
                base_cols = {jj: t.cols[:len(t.cols) - len(cur)] for jj, t in tgs.items()}
                for jj, t in tgs.items():
                    t.set_cols(base_cols[jj] + [ev.col(e, rows) for e in rest])
                have = {key(x) for x in rest}
                cand = [c for c in C if key(c) not in have]
                g = np.concatenate([sum(t.gains(np.stack([ev.col(c, rows) for c in cand[c0:c0 + 1500]], 1)) for t in tgs.values())
                                    for c0 in range(0, len(cand), 1500)]) - cost
                self.n_cand_evals += len(cand) * len(tgs)
                gi = int(np.argmax(g))
                gcur = sum(t.gains(ev.col(cur[i], rows)[:, None])[0] for t in tgs.values()) - cost
                if g[gi] > gcur + 1e-6 and key(cand[gi]) != key(cur[i]):
                    new = cand[gi]
                    if self.cfg.refine:
                        new = self._refine(ev, rows, tgs, new)
                    cur = rest[:i] + [new] + rest[i:]
                    improved = True
                    self.log.append(dict(event="swap", target=j, out=repr(self.S[j][i]), inp=repr(new), born=born))
                    self.birth.setdefault(key(new), born)
                elif gcur <= 0:
                    cur = rest
                    self.log.append(dict(event="delete", target=j, out=repr(self.S[j][i]), born=born))
                    improved = True
                    i -= 1
                self.S[j] = cur
                for jj, t in tgs.items():
                    t.set_cols(base_cols[jj] + [ev.col(e, rows) for e in cur])
            if not improved:
                break

    def _add_items(self, feats, j, gain, born):
        for f in feats:
            for s in subexprs(f):
                k = key(s)
                if k in self.item_meta or len(self.items) >= self.cfg.max_items:
                    continue
                self.items.append(s)
                self.item_meta[k] = dict(gain=float(gain), born=born, target=j, depth=depth(s), act=has_act(s))

    # ---- prediction
    def predict_nmse(self, ev_tr, ev_te, targets):
        out = {}
        g_tr = ev_tr.A.reshape(-1) if self.cfg.action_split else None
        g_te = ev_te.A.reshape(-1) if self.cfg.action_split else None
        for j in targets:
            feats = []
            if self.cfg.objective == "joint":
                feats = self.S.get("joint", [])
            else:
                feats = self.S.get(j, [])
            def cols(ev):
                base = [np.ones(ev.E * ev.T), ev.col(("ch", j))]
                if self.cfg.objective == "joint":
                    base = [np.ones(ev.E * ev.T)] + [ev.col(("ch", i)) for i in range(self.d)]
                return base + [ev.col(e) for e in feats]
            ytr = ev_tr.O[:, 1:ev_tr.T + 1, j].reshape(-1); yte = ev_te.O[:, 1:ev_te.T + 1, j].reshape(-1)
            if self.cfg.objective == "joint":
                ytr = ytr - ev_tr.col(("ch", j)); off = ev_te.col(("ch", j))
            else:
                off = 0.0
            p = fit_predict(cols(ev_tr), ytr, cols(ev_te), g_tr, g_te) + off
            out[j] = float(((p - yte) ** 2).mean() / yte.var())
        return out


def _pole_paths(e, path=()):
    if e[0] in ("ch", "act", "unit"):
        return []
    if e[0] == "prod":
        return _pole_paths(e[1], path + (1,)) + _pole_paths(e[2], path + (2,))
    return [path] + _pole_paths(e[2], path + (2,))


def _set_pole(e, path, p):
    if not path:
        return ("leak", p, e[2])
    l = list(e); l[path[0]] = _set_pole(e[path[0]], path[1:], p); return tuple(l)


def _get_pole(e, path):
    return e[1] if not path else _get_pole(e[path[0]], path[1:])


def to_tree(e, units=None):
    """convert a CPS expression to the R008 tree format (x / mem / prod / act) for structure_match."""
    if e[0] == "unit":
        e = units.expand(e)
    if e[0] == "ch":
        return ("x", int(e[1]))
    if e[0] == "act":
        return ("act", int(e[1]))
    if e[0] == "prod":
        return ("prod", to_tree(e[1], units), to_tree(e[2], units))
    return ("mem", float(e[1]), to_tree(e[2], units))
