"""V10 (rev1). Feasibility: evidence-driven formation with a knowledge vocabulary on a CompWorld8-like world.

R008 E2/E8: in CompWorld8 (passive 64 episodes x 50 steps) the KC-LOOM generators formed the true gen1
in 0-2/10 roots and nothing deeper. Question: does evidence/MDL formation, where admitted structures
become vocabulary for later structures, form the hierarchy from the same amount of passive data?

The world is an INDEPENDENT re-implementation from the R008 worlds8.py docstring and f() (read-only);
it is not R008 code and the numbers are not comparable with R008 NMSE values.
  drivers x' = lam[:,a] x + off[:,a] + noise;  h1 = p1 h1 + (1-p1) x_a x_b;  h2 = p2 h2 + (1-p2) h1 x_c
  h3 = p3 h3 + (1-p3) x_c x_d;  y0' = .3 y0 + k0 (h1 - .5);  y1' = .3 y1 + k1 h1 x_c
  y2' = .3 y2 + 3 k2 (h3 - .5);  y3' = .3 y3 + 4 k3 h2 x_d   (comp8h: y0 is an unrelated AR channel)
Observed: 8 channels (x0..x3, y0..y3). Targets: one-step y0..y3. Passive uniform actions.

Grammar over sources S (channels, plus stored knowledge items in KB arms):
  s | s*s' | leak(p, s) | leak(p, s*s') | leak(p, s)*s' | leak(p, s*s')*s''     (leak includes the current value)
Admission per target: greedy, log-evidence gain > log(#candidates) (MDL index cost); poles refined by
golden section on evidence after admission. Every admitted expression and its leak-subexpressions are
stored as knowledge items (KB arms), so later targets can reference them at index cost.
Arms: LIN (AR + channels), NOK (grammar over channels only), KB (grammar over channels + items, targets
processed y0, y2, y1, y3), KB_WRONG (items formed on a different root's world), ORACLE (true features).

Exploratory, numpy, seeds 971501-971510 (comp8), 971511-971520 (comp8h), 971531-971550 (wrong-item source).
"""
import itertools
import numpy as np
from common import lower_priority, evidence_ridge, tci, label, save

lower_priority()
NE, NTEST, T = 64, 32, 50
GRID = (0.75, 0.9)


class World:
    def __init__(self, rng, hidden):
        self.hidden = hidden
        self.lam = rng.uniform(0.45, 0.95, (4, 4)); self.off = rng.uniform(-0.7, 0.7, (4, 4))
        lv = rng.permutation(4); self.a_, self.b_, self.c_, self.d_ = map(int, lv)
        self.p1, self.p2, self.p3 = rng.uniform(.86, .94), rng.uniform(.76, .84), rng.uniform(.86, .94)
        self.k = rng.uniform(.9, 1.4, 4) * rng.choice([-1, 1], 4)

    def episodes(self, rng, n):
        O = np.zeros((n, T, 8))
        for e in range(n):
            x = rng.normal(0, 1, 4); y = rng.normal(0, .3, 4); h1 = h2 = h3 = 0.0
            for t in range(T):
                O[e, t, :4], O[e, t, 4:] = x, y
                a = rng.integers(4)
                h1 = self.p1 * h1 + (1 - self.p1) * x[self.a_] * x[self.b_]
                h2 = self.p2 * h2 + (1 - self.p2) * h1 * x[self.c_]
                h3 = self.p3 * h3 + (1 - self.p3) * x[self.c_] * x[self.d_]
                yn = np.empty(4)
                yn[0] = .3 * y[0] + self.k[0] * (h1 - .5) if not self.hidden else .7 * y[0] + rng.normal(0, .3)
                yn[1] = .3 * y[1] + self.k[1] * h1 * x[self.c_]
                yn[2] = .3 * y[2] + 3 * self.k[2] * (h3 - .5)
                yn[3] = .3 * y[3] + 4 * self.k[3] * h2 * x[self.d_]
                x = self.lam[:, a] * x + self.off[:, a] + rng.normal(0, .15, 4) + rng.normal(0, .02, 4)
                y = yn + rng.normal(0, .02, 4)
        return O + rng.normal(0, .02, O.shape)

    def oracle(self):
        a, b, c, d = self.a_, self.b_, self.c_, self.d_
        g1 = ("leak", self.p1, ("prod", ("ch", a), ("ch", b)))
        g3 = ("leak", self.p2, ("prod", g1, ("ch", c)))
        return {0: [g1], 1: [("prod", g1, ("ch", c))], 2: [("leak", self.p3, ("prod", ("ch", c), ("ch", d)))],
                3: [("prod", g3, ("ch", d))]}


def key(e):
    if e[0] == "ch": return e
    if e[0] == "prod": return ("prod",) + tuple(sorted([key(e[1]), key(e[2])], key=repr))
    return ("leak", round(e[1], 3), key(e[2]))


class Evaluator:
    def __init__(self, O):
        self.O, self.cache = O, {}

    def __call__(self, e):
        k = key(e)
        if k not in self.cache:
            if e[0] == "ch":
                v = self.O[:, :, e[1]]
            elif e[0] == "prod":
                v = self(e[1]) * self(e[2])
            else:
                s = self(e[2]); v = np.zeros_like(s); m = np.zeros(s.shape[0])
                for t in range(s.shape[1]):
                    m = e[1] * m + s[:, t]; v[:, t] = m
            if len(self.cache) > 60000: self.cache.clear()
            self.cache[k] = v
        return self.cache[k]


def design(ev, feats, j):
    X = [ev(("ch", 4 + j))[:, :-1].reshape(-1)] + [ev(f)[:, :-1].reshape(-1) for f in feats]
    return np.stack(X + [np.ones(X[0].shape)], 1), ev.O[:, 1:, 4 + j].reshape(-1)


def logev(ev, feats, j):
    X, y = design(ev, feats, j)
    return evidence_ridge(X, y, taus=(1e-3, 1e-1, 10.0))[2]


def candidates(items):
    ch = [("ch", i) for i in range(8)]
    S = ch + items
    out = list(S)
    pairs = list(itertools.combinations_with_replacement(S, 2))
    out += [("prod", s, t) for s, t in pairs]
    for p in GRID:
        out += [("leak", p, s) for s in S]
        out += [("leak", p, ("prod", s, t)) for s, t in pairs]
        out += [("prod", ("leak", p, s), t) for s in S for t in ch]
        inner = [(s, t) for s, t in itertools.combinations_with_replacement(ch, 2)] + [(s, t) for s in items for t in ch]
        out += [("prod", ("leak", p, ("prod", s, t)), u) for s, t in inner for u in ch]
    return out


def refine(ev, feats, i, j):
    """golden-section refinement of every pole inside feature i."""
    def poles(e, path=()):
        if e[0] == "ch": return []
        if e[0] == "prod": return poles(e[1], path + (1,)) + poles(e[2], path + (2,))
        return [path] + poles(e[2], path + (2,))

    def setp(e, path, p):
        if not path: return ("leak", p, e[2])
        lst = list(e); lst[path[0]] = setp(e[path[0]], path[1:], p); return tuple(lst)

    def getp(e, path):
        return e[1] if not path else getp(e[path[0]], path[1:])

    for path in poles(feats[i]):
        f = lambda p: logev(ev, feats[:i] + [setp(feats[i], path, p)] + feats[i + 1:], j)
        lo, hi, g = 0.4, 0.99, (np.sqrt(5) - 1) / 2
        a, b = hi - g * (hi - lo), lo + g * (hi - lo); fa, fb = f(a), f(b)
        for _ in range(14):
            if fa > fb: hi, b, fb = b, a, fa; a = hi - g * (hi - lo); fa = f(a)
            else: lo, a, fa = a, b, fb; b = lo + g * (hi - lo); fb = f(b)
        cur = getp(feats[i], path)
        best = max([(f(cur), cur), (fa, a), (fb, b)])
        feats = feats[:i] + [setp(feats[i], path, float(best[1]))] + feats[i + 1:]
    return feats


def subexprs(e):
    if e[0] == "ch": return []
    if e[0] == "prod": return subexprs(e[1]) + subexprs(e[2])
    return [e] + subexprs(e[2])


def form(ev, j, items, max_feat=3):
    C = candidates(items)
    cost = np.log(len(C))
    feats, base = [], logev(ev, [], j)
    while len(feats) < max_feat:
        best = None
        for c in C:
            if any(key(c) == key(f) for f in feats): continue
            g = logev(ev, feats + [c], j) - base - cost
            if best is None or g > best[0]: best = (g, c)
        if best is None or best[0] <= 0: break
        feats = refine(ev, feats + [best[1]], len(feats), j)
        base = logev(ev, feats, j)
    return feats


def nmse(evtr, evte, feats, j):
    Xtr, ytr = design(evtr, feats, j); Xte, yte = design(evte, feats, j)
    r = evidence_ridge(Xtr, ytr)[0]
    return float(((Xte @ r - yte) ** 2).mean() / yte.var())


def match(f, g, tol=0.05):
    if f[0] != g[0]: return False
    if f[0] == "ch": return f[1] == g[1]
    if f[0] == "leak": return abs(f[1] - g[1]) < tol and match(f[2], g[2], tol)
    return (match(f[1], g[1], tol) and match(f[2], g[2], tol)) or (match(f[1], g[2], tol) and match(f[2], g[1], tol))


def contains(feats, target):
    """structural match up to pole tolerance and scale; knowledge items are expanded expressions already."""
    return any(match(f, target) for f in feats)


def run_arm(arm, W, evtr, evte, wrong_items):
    order = (0, 2, 1, 3)
    items = list(wrong_items) if arm == "KB_WRONG" else []
    out = {}
    for j in order:
        if arm == "LIN":
            feats = [("ch", i) for i in range(8) if i != 4 + j]
        elif arm == "ORACLE":
            feats = W.oracle()[j]
        else:
            feats = form(evtr, j, items if arm != "NOK" else [])
            if arm in ("KB", "KB_WRONG"):
                for f in feats:
                    for s in [f] + subexprs(f):
                        if s[0] != "ch" and all(key(s) != key(i) for i in items):
                            items.append(s)
        out[j] = {"nmse": nmse(evtr, evte, feats, j), "formed": bool(contains(feats, W.oracle()[j][0])),
                  "feats": repr(feats)[:400]}
    return out, items


def one(seed, hidden, wrong_seed):
    rng = np.random.default_rng(seed)
    W = World(rng, hidden)
    evtr, evte = Evaluator(W.episodes(rng, NE)), Evaluator(W.episodes(rng, NTEST))
    rw = np.random.default_rng(wrong_seed); Ww = World(rw, hidden)
    _, wrong_items = run_arm("KB", Ww, Evaluator(Ww.episodes(rw, NE)), Evaluator(Ww.episodes(rw, 4)), [])
    res = {}
    for arm in ("LIN", "NOK", "KB", "KB_WRONG", "ORACLE"):
        res[arm] = run_arm(arm, W, evtr, evte, wrong_items)[0]
    return res


if __name__ == "__main__":
    out = {}
    for hidden, base, tag in ((False, 971501, "comp8"), (True, 971511, "comp8h")):
        rows = []
        for i in range(10):
            r = one(base + i, hidden, 971531 + i + (10 if hidden else 0))
            rows.append(r)
            print(tag, i, {a: [round(r[a][j]["nmse"], 3) for j in range(4)] for a in r},
                  {a: [int(r[a][j]["formed"]) for j in range(4)] for a in ("NOK", "KB", "KB_WRONG")}, flush=True)
        summ = {}
        for j in range(4):
            summ[f"y{j}"] = {"median_nmse": {a: float(np.median([r[a][j]["nmse"] for r in rows])) for a in rows[0]},
                             "formed": {a: int(sum(r[a][j]["formed"] for r in rows)) for a in ("NOK", "KB", "KB_WRONG")}}
            comps = {}
            for a, b in (("KB", "NOK"), ("KB_WRONG", "KB"), ("KB", "ORACLE"), ("NOK", "LIN")):
                c = tci([np.log(r[a][j]["nmse"] / r[b][j]["nmse"]) for r in rows]); c["label"] = label(c); comps[f"{a}/{b}"] = c
            summ[f"y{j}"]["comparisons"] = comps
            print(tag, f"y{j}", summ[f"y{j}"]["median_nmse"], summ[f"y{j}"]["formed"],
                  {k: (round(v["ratio"], 3), round(v["lo"], 3), round(v["hi"], 3), v["wins"], v["label"]) for k, v in comps.items()}, flush=True)
        out[tag] = {"summary": summ, "rows": rows}
    print("sha", save("V10_COMP8_FORMATION_RESULTS.json", out))
