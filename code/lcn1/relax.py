"""NOUS-LCN-1 cross-cell joint falsification: minimal relaxation as MODEL SELECTION over the Core's dependency graph
(Study A; CORE: never imports world / evaluator code).

Graph G: cells (cid -> type, value, optional borrowed prior (mu, P)); functions j -> features (source channel, word of
cell ROLES with multiplicities); bindings (context c, function j, role) -> actual cell; per-function local extra
cells. Every function's nuisances (a_j, c_j, gains) are profiled out (OLS) -> l_cj(theta). Joint objective
    Lj(G) = sum_c sum_j l_cj(theta) - 1/2 sum_{cells with prior} (v - mu)' P (v - mu)
Score (smaller is better):  S(G) = -Lj(G) + 1/2 k_free log n ,  k_free = continuous parameters of used cells WITHOUT a
borrowed prior (a borrowed prior pins its cell: no Occam cost, but its Mahalanobis misfit is paid).

Firing (which part of the graph is strained) - F014-O L5: a single-cell test that moves ONE cell with the others fixed
at the (contaminated) joint values loses power because compensation hides the error. Here each function j is refitted
with PRIVATE copies of ALL its shared / prior-carrying cells (all move together, prior dropped):
    strain_j = 2 (l_j(private) - l_j(joint))  ~  chi2(k_j) under a correct graph (k_j = private parameters)
fired_j = strain_j > chi2_{0.99}(k_j).

Relaxation operators generated from the Core's own graph around the fired functions (nothing evaluator-given):
  untie(a, S)        cell a split: users in S get a new copy (all 2-partitions of a's users)           (R6)
  untie_ctx(a, S, c) as untie but only in context c                                                   (R6 scoped)
  ctxshift(a, c)     every use of a in context c gets a new value                                     (R1 scope)
  local(j)           function-local structural error: an extra pole cell in j's main feature         (R2)
  drop_prior(a)      the borrowed prior of a is removed                                               (R4)
Search: all singles in the neighbourhood, then pairs of the best 5 singles (different targets), joint refits
(L-BFGS-B, warm start). Choose min S. ABSTAIN when the runner-up with a non-nested operator set is within dS < 2
(Bayes factor < e under the BIC approximation): the data do not identify the cause -> inquiry (more data).
Re-verification: the strains of the chosen graph are recomputed; remaining fired functions are reported."""
import copy, itertools
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2
from lcn0 import fitting as F

NP = {"pole": 1, "zero": 1, "pair": 2, "zpair": 2, "res": 3, "delay": 0}
BND = {"pole": [(-0.99, 0.995)], "zero": [(-0.99, 0.99)], "pair": [(0.05, 0.995), (0.02, 3.12)], "zpair": [(0.05, 1.4), (0.02, 3.12)],
       "res": [(0.05, 0.995), (0.02, 3.12), (-0.99, 0.99)]}
COUNT = {"fits": 0, "evals": 0}


def factors(t, v):
    if t == "res":
        return [("pair", float(v[0]), float(v[1])), ("zero", float(v[2]))]
    if t == "delay":
        return [("delay", int(round(v[0])))]
    return [(t,) + tuple(float(x) for x in v)]


class Graph:
    def __init__(self, cells, funcs, nctx=1):
        self.cells = {k: dict(type=c["type"], v=np.array(c["v"], float), prior=c.get("prior")) for k, c in cells.items()}
        self.funcs = {j: [dict(src=f["src"], word=list(f["word"])) for f in fs] for j, fs in funcs.items()}
        self.bind = {}; self.local = {}; self.nctx = nctx; self.ops = []; self._n = 0

    def copy(self):
        g = copy.deepcopy(self); return g

    def actual(self, c, j, role):
        return self.bind.get((c, j, role), role)

    def roles_of(self, j):
        return [role for f in self.funcs[j] for role, _ in f["word"]]

    def used(self):
        u = set()
        for c in range(self.nctx):
            for j in self.funcs:
                u |= {self.actual(c, j, r) for r in self.roles_of(j)}
                u |= set(self.local.get(j, []))
        return u

    def users(self, a):
        return sorted({j for c in range(self.nctx) for j in self.funcs if a in {self.actual(c, j, r) for r in self.roles_of(j)} | set(self.local.get(j, []))})

    def new_cid(self, base):
        self._n += 1; return f"{base}~{self._n}"

    def cols(self, ld, c, j):
        out = []
        for k, f in enumerate(self.funcs[j]):
            fs = []
            for role, m in f["word"]:
                a = self.actual(c, j, role); fs += factors(self.cells[a]["type"], self.cells[a]["v"]) * m
            if k == 0:
                for a in self.local.get(j, []):
                    fs += factors(self.cells[a]["type"], self.cells[a]["v"])
            out.append(ld.lti(fs, f["src"]))
        return out

    def lj(self, lds, j):
        tot = 0.0
        for c, ld in enumerate(lds):
            tot += F.loglik(F.sse_cols(ld.base(j), ld.y(j), self.cols(ld, c, j)), ld.n)
        return tot

    def logprior(self):
        s = 0.0
        for a in self.used():
            p = self.cells[a]["prior"]
            if p is not None:
                d = self.cells[a]["v"] - p[0]; s -= 0.5 * float(d @ np.asarray(p[1]) @ d)
        return s

    def free_params(self, only=None):
        return [a for a in sorted(self.used()) if NP[self.cells[a]["type"]] and (only is None or a in only)]

    def k_free(self):
        return sum(NP[self.cells[a]["type"]] for a in self.free_params() if self.cells[a]["prior"] is None)


MULTISTART = [0]          # exploratory A-X: number of extra jittered restarts per joint fit (0 = registered behaviour)


def fit(g, lds, only=None, funcs=None, maxiter=200):
    if MULTISTART[0] > 0 and only is None and funcs is None:
        best = _fit(g.copy(), lds, maxiter=maxiter); rng = np.random.default_rng(len(g.cells) * 7919 + MULTISTART[0])
        for k in range(MULTISTART[0]):
            h = g.copy()
            for a in h.free_params():
                lo_hi = BND[h.cells[a]["type"]]; v = h.cells[a]["v"]
                h.cells[a]["v"] = np.array([min(max(x + rng.normal(0, 0.15 * (hi - lo)), lo + 1e-3), hi - 1e-3) for x, (lo, hi) in zip(v, lo_hi)])
            cand = _fit(h, lds, maxiter=maxiter)
            if cand[1] < best[1]:
                best = cand
        return best
    return _fit(g, lds, only, funcs, maxiter)


def _fit(g, lds, only=None, funcs=None, maxiter=200):
    """L-BFGS-B on the continuous values of `only` (default all used cells); objective over `funcs` (default all)."""
    cids = g.free_params(only); fj = list(funcs or g.funcs)
    if not cids:
        return g, -(sum(g.lj(lds, j) for j in fj) + g.logprior())
    sizes = [NP[g.cells[a]["type"]] for a in cids]; th0 = np.concatenate([g.cells[a]["v"] for a in cids])
    bnds = sum((BND[g.cells[a]["type"]] for a in cids), [])
    th0 = np.array([min(max(x, lo + 1e-6), hi - 1e-6) for x, (lo, hi) in zip(th0, bnds)])

    def put(th):
        k = 0
        for a, s in zip(cids, sizes):
            g.cells[a]["v"] = np.array(th[k:k + s]); k += s

    def obj(th):
        COUNT["evals"] += 1; put(th); return -(sum(g.lj(lds, j) for j in fj) + g.logprior())
    r = minimize(obj, th0, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=maxiter, eps=1e-5))
    put(r.x); COUNT["fits"] += 1
    return g, float(r.fun)


def n_total(g, lds):
    return sum(ld.n for ld in lds) * len(g.funcs)


def score(g, lds, nll):
    return nll + 0.5 * g.k_free() * np.log(n_total(g, lds))


# ------------------------------------------------------------------ strain (firing)
def shared_or_prior(g, j):
    out = set()
    for c in range(g.nctx):
        for r in g.roles_of(j):
            a = g.actual(c, j, r)
            if NP[g.cells[a]["type"]] and (len(g.users(a)) > 1 or g.cells[a]["prior"] is not None):
                out.add(a)
    return sorted(out)


def strains(g, lds, alpha=0.01):
    out = {}
    for j in g.funcs:
        sh = shared_or_prior(g, j)
        if not sh:
            out[j] = dict(strain=0.0, k=0, fired=False); continue
        l0 = g.lj(lds, j); h = g.copy(); priv = []
        for a in sh:
            b = h.new_cid(a); h.cells[b] = dict(type=h.cells[a]["type"], v=h.cells[a]["v"].copy(), prior=None); priv.append(b)
            for c in range(h.nctx):
                for r in h.roles_of(j):
                    if h.actual(c, j, r) == a:
                        h.bind[(c, j, r)] = b
            if a in h.local.get(j, []):
                h.local[j] = [b if x == a else x for x in h.local[j]]
        h, _ = fit(h, lds, only=set(priv), funcs=[j])
        l1 = h.lj(lds, j); k = sum(NP[h.cells[b]["type"]] for b in priv); st = max(2 * (l1 - l0), 0.0)
        out[j] = dict(strain=float(st), k=int(k), fired=bool(st > chi2.ppf(1 - alpha, k)), cells=sh)
    return out


# ------------------------------------------------------------------ operators
def canon_subsets(users):
    users = sorted(users); out = []
    for r in range(1, len(users)):
        for S in itertools.combinations(users, r):
            comp = tuple(u for u in users if u not in S)
            key = min(S, comp)
            if key == S:
                out.append(frozenset(S))
    return out


def apply(g, op):
    h = g.copy(); kind = op[0]
    if kind in ("untie", "untie_ctx"):
        a, S = op[1], op[2]; ctxs = range(h.nctx) if kind == "untie" else [op[3]]
        b = h.new_cid(a); h.cells[b] = dict(type=h.cells[a]["type"], v=h.cells[a]["v"].copy(), prior=None)
        for c in ctxs:
            for j in S:
                for r in h.roles_of(j):
                    if h.actual(c, j, r) == a:
                        h.bind[(c, j, r)] = b
    elif kind == "ctxshift":
        a, c = op[1], op[2]; b = h.new_cid(a); h.cells[b] = dict(type=h.cells[a]["type"], v=h.cells[a]["v"].copy(), prior=None)
        for j in h.funcs:
            for r in h.roles_of(j):
                if h.actual(c, j, r) == a:
                    h.bind[(c, j, r)] = b
    elif kind == "local":
        j = op[1]; b = h.new_cid(f"L{j}"); h.cells[b] = dict(type="pole", v=np.array([0.5]), prior=None); h.local.setdefault(j, []).append(b)
    elif kind == "drop_prior":
        h.cells[op[1]]["prior"] = None
    h.ops = g.ops + [op]
    return h


def op_key(op):
    if op[0] in ("untie", "untie_ctx"):
        return (op[0], op[1], tuple(sorted(op[2]))) + tuple(op[3:])
    return tuple(op)


def generate(g, fired_funcs, scope="neighbourhood"):
    ops = []
    if scope == "neighbourhood":
        cells = sorted({a for j in fired_funcs for a in shared_or_prior(g, j)}); fj = sorted(fired_funcs)
    else:
        cells = sorted({a for j in g.funcs for a in shared_or_prior(g, j)}); fj = sorted(g.funcs)
    for a in cells:
        us = g.users(a)
        if len(us) > 1:
            for S in canon_subsets(us):
                ops.append(("untie", a, S))
                if g.nctx > 1:
                    ops.append(("untie_ctx", a, S, g.nctx - 1))
        if g.nctx > 1:
            ops.append(("ctxshift", a, g.nctx - 1))
        if g.cells[a]["prior"] is not None:
            ops.append(("drop_prior", a))
    ops += [("local", j) for j in fj]
    return ops


def target_of(op):
    return op[1]


def search(g0, lds, scope="neighbourhood", top=5, alpha=0.01, d_abstain=2.0):
    """returns dict(choice ops, scores, fired, abstain, runner_up, n_fits, graph)."""
    c0 = dict(COUNT)
    g0, nll0 = fit(g0.copy(), lds); s0 = score(g0, lds, nll0)
    st = strains(g0, lds, alpha); fired = [j for j, v in st.items() if v["fired"]]
    cands = [((), s0, g0)]
    if fired or scope == "exhaustive":
        singles = []
        for op in generate(g0, fired, scope):
            h, nl = fit(apply(g0, op), lds); singles.append(((op_key(op),), score(h, lds, nl), h))
        cands += singles
        best = sorted(singles, key=lambda t: t[1])[:top]
        for (o1, _, _), (o2, _, _) in itertools.combinations(best, 2):
            if target_of(o1[0]) == target_of(o2[0]):
                continue
            h = apply(apply(g0, o1[0]), o2[0]); h, nl = fit(h, lds); cands.append(((o1[0], o2[0]), score(h, lds, nl), h))
    cands.sort(key=lambda t: t[1]); best = cands[0]
    runner = next((c for c in cands[1:] if not (set(c[0]) <= set(best[0]) or set(best[0]) <= set(c[0]))), None)
    abstain = runner is not None and runner[1] - best[1] < d_abstain and len(best[0]) > 0
    st_after = strains(best[2], lds, alpha)
    return dict(choice=[list(map(str, o)) for o in best[0]], ops=best[0], score=float(best[1]), score_keep=float(s0), fired=fired,
                strains={str(k): v["strain"] for k, v in st.items()}, abstain=bool(abstain),
                runner_up=[list(map(str, o)) for o in runner[0]] if runner else None, d_runner=float(runner[1] - best[1]) if runner else None,
                residual_fired=[j for j, v in st_after.items() if v["fired"]], n_fits=COUNT["fits"] - c0["fits"], n_evals=COUNT["evals"] - c0["evals"],
                n_candidates=len(cands), graph=best[2], top=[(list(map(str, o)), float(s)) for o, s, _ in cands[:6]])


def single_cell(g0, lds, alpha=0.01):
    """LCN-0-style comparator (ONE cell): among the shared / prior cells of the most strained function, take the cell
    whose per-user estimates (private copy for one user, others fixed at the joint values) disperse most, or whose
    data-only pooled estimate departs most from its borrowed prior; relax only that cell (untie at the largest gap /
    drop the prior); accept if the score improves over keeping the graph."""
    c0 = dict(COUNT); g0, nll0 = fit(g0.copy(), lds)
    st = strains(g0, lds, alpha); fired = [j for j, v in st.items() if v["fired"]]
    if not fired:
        return dict(choice=[], ops=(), fired=[], n_fits=COUNT["fits"] - c0["fits"], graph=g0)
    jmax = max(fired, key=lambda j: st[j]["strain"]); best = None
    for a in shared_or_prior(g0, jmax):
        us = g0.users(a); est = {}
        if len(us) > 1:
            for j in us:
                h = apply(g0, ("untie", a, frozenset([j]))); b = [x for x in h.cells if x not in g0.cells][0]
                h, _ = fit(h, lds, only={b}, funcs=[j]); est[j] = h.cells[b]["v"].copy()
            X = np.array(list(est.values())); d_users = float(np.max(np.abs(X - X.mean(0))))
        else:
            d_users = 0.0
        d_prior = 0.0
        if g0.cells[a]["prior"] is not None:
            h = apply(g0, ("drop_prior", a)); h, _ = fit(h, lds, only={a}); d_prior = float(np.max(np.abs(h.cells[a]["v"] - g0.cells[a]["prior"][0])))
        for d, kind in ((d_users, "untie"), (d_prior, "drop_prior")):
            if d > 0 and (best is None or d > best[0]):
                best = (d, kind, a, est)
    if best is None:
        return dict(choice=[], ops=(), fired=fired, n_fits=COUNT["fits"] - c0["fits"], graph=g0)
    _, kind, a, est = best
    if kind == "untie":
        xs = sorted((float(v[0]), j) for j, v in est.items()); gaps = [xs[k + 1][0] - xs[k][0] for k in range(len(xs) - 1)]; cut = int(np.argmax(gaps))
        S = frozenset(j for _, j in xs[:cut + 1]); us = g0.users(a); comp = frozenset(us) - S
        S = min(tuple(sorted(S)), tuple(sorted(comp))); op = ("untie", a, frozenset(S))
    else:
        op = ("drop_prior", a)
    h, nl = fit(apply(g0, op), lds)
    if score(h, lds, nl) >= score(g0, lds, nll0):
        return dict(choice=[], ops=(), fired=fired, n_fits=COUNT["fits"] - c0["fits"], graph=g0, tried=list(map(str, op_key(op))))
    return dict(choice=[list(map(str, op_key(op)))], ops=(op_key(op),), fired=fired, n_fits=COUNT["fits"] - c0["fits"], graph=h)


def test_nmse(g, lds_tr, lds_te):
    """per-function held-out NMSE: nuisances refitted on the training contexts' data (context c uses its own bindings)."""
    out = {}
    for j in g.funcs:
        num = den = 0.0
        for c, (ld, lt) in enumerate(zip(lds_tr, lds_te)):
            D = np.c_[ld.base(j), np.stack([x.reshape(-1) for x in g.cols(ld, c, j)], 1)]; Dt = np.c_[lt.base(j), np.stack([x.reshape(-1) for x in g.cols(lt, c, j)], 1)]
            b = np.linalg.lstsq(D, ld.y(j), rcond=None)[0]; yt = lt.y(j); num += float(((Dt @ b - yt) ** 2).sum()); den += float(((yt - yt.mean()) ** 2).sum())
        out[j] = num / den
    return out
