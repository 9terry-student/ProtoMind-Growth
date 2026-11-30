"""Expression-tree coordinates and recursive hypothesis generation (R007 §5).

A coordinate is an expression tree over observations with operation nodes
    ("x", i)            leaf: standardised observation i
    ("prod", e1, e2)    product
    ("mem", l, e)       memory  m_t = l m_{t-1} + (1 - l) e_t      (one state slot)
    ("gate", e, j)      x_j * sigmoid(4 e)
Every R003-R006 grammar coordinate of these families is a tree of depth 1 (prod, mem) and every R006 composite is a
tree of depth 2 (cmem(prod) = mem(prod), cprod(prod, x)); trees reproduce them exactly (P0 check). Depth = number
of operation nodes on the longest root-leaf path.

Generators (each returns at most `budget` new candidate trees per grammar round; the screening and the
prequential ledger that judge candidates are the same for every generator):
  enum        all trees up to max_depth built from leaves only, in a fixed order (depth ascending)
  random      random trees up to max_depth from leaves only
  knowledge   one operation applied to ADMITTED trees (LIVE coordinates as subtrees: COMPOSE / MODIFY), plus depth-1
              trees; this is how earlier knowledge becomes a component of the next hypothesis
  *_resid     a 4x larger pool of the same generator, pre-ranked by |corr| with the current one-step residual of the
              LIVE system (residual-conditioned), top `budget` kept
Parent control for R7-E6: `parents` = which admitted trees a knowledge generator may use (all | none | half |
decoy). Lineage: every candidate records the admitted trees it was built from; the ledger records when it was born,
admitted, certified or retired.
Provenance: operation families and generator rules EXTERNAL_RESEARCH_AGENT; tree instances, admissions and lineage
CORE_GENERATED."""
import numpy as np
import torch
from kcloom import grammar as G
from kcloom.grammar import Coord

POLES_T = (0.78, 0.91, 0.97)


# ------------------------------------------------------------------ expressions
def sig(e):
    k = e[0]
    if k == "x":
        return f"x{e[1]}"
    if k == "prod":
        return f"prod({sig(e[1])},{sig(e[2])})"
    if k == "mem":
        return f"mem{e[1]}({sig(e[2])})"
    if k == "gate":
        return f"gate({sig(e[1])},{e[2]})"
    raise ValueError(k)


def canon(e):
    k = e[0]
    if k == "x":
        return e
    if k == "prod":
        a, b = canon(e[1]), canon(e[2])
        return ("prod",) + tuple(sorted((a, b), key=sig))
    if k == "mem":
        return ("mem", e[1], canon(e[2]))
    if k == "gate":
        return ("gate", canon(e[1]), e[2])
    raise ValueError(k)


def depth(e):
    k = e[0]
    if k == "x":
        return 0
    if k == "prod":
        return 1 + max(depth(e[1]), depth(e[2]))
    return 1 + depth(e[2] if k == "mem" else e[1])


def n_mem(e):
    k = e[0]
    if k == "x":
        return 0
    if k == "prod":
        return n_mem(e[1]) + n_mem(e[2])
    if k == "mem":
        return 1 + n_mem(e[2])
    return n_mem(e[1])


def to_list(e):
    return [to_list(x) if isinstance(x, tuple) else x for x in e]


def from_list(v):
    return tuple(from_list(x) if isinstance(x, list) else x for x in v)


def tree_coord(e, born=-1, parents=(), provenance="CORE_GENERATED"):
    e = canon(e)
    c = Coord("tree", (to_list(e),), sig(e), born, provenance)
    c.expr = e; c.parents = list(parents)
    return c


def expr_of(c):
    if not hasattr(c, "expr") or c.expr is None:
        c.expr = from_list(c.args[0])
    return c.expr


# ------------------------------------------------------------------ evaluation (torch, batched)
def _val(e, x, st, k):
    """Value of e at observation x with mem states st[k[0]...] (preorder); advances the counter."""
    t = e[0]
    if t == "x":
        return x[:, e[1]]
    if t == "prod":
        return _val(e[1], x, st, k) * _val(e[2], x, st, k)
    if t == "mem":
        v = st[:, k[0]]; k[0] += 1
        _skip(e[2], k); return v
    return x[:, e[2]] * torch.sigmoid(4.0 * _val(e[1], x, st, k))


def _skip(e, k):
    k[0] += n_mem(e)


def _adv(e, x_new, st, k, out):
    """New value of e at x_new with NEW mem states (post-order), writing new states into out (preorder slots)."""
    t = e[0]
    if t == "x":
        return x_new[:, e[1]]
    if t == "prod":
        return _adv(e[1], x_new, st, k, out) * _adv(e[2], x_new, st, k, out)
    if t == "mem":
        slot = k[0]; k[0] += 1
        child = _adv(e[2], x_new, st, k, out)
        v = e[1] * st[:, slot] + (1 - e[1]) * child
        out[slot] = v
        return v
    return x_new[:, e[2]] * torch.sigmoid(4.0 * _adv(e[1], x_new, st, k, out))


class TreeLift(G.Lift):
    """Lift whose coordinates may be trees (kind 'tree'); other kinds are evaluated by kcloom.grammar.Lift."""

    def copy(self):
        return TreeLift(list(self.coords))

    def _ns(self, c):
        return n_mem(expr_of(c)) if c.kind == "tree" else c.nstate

    def init_state(self, B, dtype=torch.float64):
        return torch.zeros(B, sum(self._ns(c) for c in self.coords), dtype=dtype)

    def values(self, x, S):
        if self.k == 0:
            return x[:, :0]
        cols = []; j = 0
        for c in self.coords:
            n = self._ns(c)
            if c.kind == "tree":
                cols.append(_val(expr_of(c), x, S[:, j:j + n], [0]))
            elif c.kind == "lagprod":
                cols.append(S[:, j + 1])
            elif c.hist:
                cols.append(S[:, j])
            else:
                cols.append(G.meas_value(c, x))
            j += n
        return torch.stack(cols, 1)

    def advance(self, S, x_new, a_prev):
        if S.shape[1] == 0:
            return S
        cols = []; j = 0
        for c in self.coords:
            n = self._ns(c)
            if n == 0:
                continue
            if c.kind == "tree":
                out = [None] * n
                _adv(expr_of(c), x_new, S[:, j:j + n], [0], out)
                cols.extend(out)
            else:
                cols.extend(list(G.Lift([c]).advance(S[:, j:j + n], x_new, a_prev).unbind(1)))
            j += n
        return torch.stack(cols, 1)

    def episode(self, X, A):
        with torch.no_grad():
            Xt = torch.as_tensor(X, dtype=torch.float64); S = self.init_state(1)
            out = [self.values(Xt[:1], S)]
            for t in range(len(A)):
                S = self.advance(S, Xt[t + 1:t + 2], torch.tensor([int(A[t])])); out.append(self.values(Xt[t + 1:t + 2], S))
            return torch.cat(out, 0).numpy()

    def episodes(self, Xs, As):
        with torch.no_grad():
            Xt = torch.as_tensor(Xs, dtype=torch.float64); At = torch.as_tensor(As)
            S = self.init_state(Xt.shape[0]); out = [self.values(Xt[:, 0], S)]
            for t in range(Xt.shape[1] - 1):
                S = self.advance(S, Xt[:, t + 1], At[:, t]); out.append(self.values(Xt[:, t + 1], S))
            return torch.stack(out, 1).numpy()


_patched = {"on": False}


def install():
    """kcloom.knowledge uses TreeLift inside this process (files unchanged); Coord.hist / nstate know trees."""
    if _patched["on"]:
        return
    from kcloom import knowledge as K
    base_hist = Coord.hist.fget if isinstance(Coord.__dict__.get("hist"), property) else None

    def hist(self):
        if self.kind == "tree":
            return n_mem(expr_of(self)) > 0
        return self.kind in ("mem", "amem", "lagprod", "cmem")

    def nstate(self):
        if self.kind == "tree":
            return n_mem(expr_of(self))
        return 2 if self.kind == "lagprod" else (1 if self.kind in ("mem", "amem", "cmem") else 0)
    Coord.hist = property(hist); Coord.nstate = property(nstate)
    K.Lift = TreeLift; G.Lift.__init__  # noqa
    _patched["on"] = True


# ------------------------------------------------------------------ generators
def leaves(d_o):
    return [("x", i) for i in range(d_o)]


def depth1(d_o):
    L = leaves(d_o); C = []
    for i in range(d_o):
        for j in range(i, d_o):
            C.append(("prod", L[i], L[j]))
    for l in POLES_T:
        for e in L:
            C.append(("mem", l, e))
    for e in L:
        for j in range(d_o):
            C.append(("gate", e, j))
    return C


def grow(base, d_o, partners):
    """One operation applied to each tree of `base` (with leaves / partners as second arguments)."""
    out = []
    for e in base:
        for l in POLES_T:
            out.append(("mem", l, e))
        for p in partners:
            out.append(("prod", e, p))
        for j in range(d_o):
            out.append(("gate", e, j))
    return out


def enum_trees(d_o, max_depth):
    """All leaf-built trees up to max_depth (depth 1 complete; deeper levels grow from the previous level)."""
    levels = [depth1(d_o)]; L = leaves(d_o)
    while len(levels) < max_depth:
        levels.append(grow(levels[-1], d_o, L + levels[0]))
    out, seen = [], set()
    for lev in levels:
        for e in lev:
            e = canon(e); s = sig(e)
            if s not in seen and depth(e) <= max_depth:
                seen.add(s); out.append(e)
    return out


def enum_iter(d_o, max_depth):
    """Lazy version of enum_trees: the same canonical, de-duplicated trees in the same order; a level is built only
    when the walk reaches it."""
    L = leaves(d_o); lev0 = depth1(d_o); seen = set()

    def emit(lst):
        for e in lst:
            e = canon(e); s = sig(e)
            if s not in seen and depth(e) <= max_depth:
                seen.add(s); yield e
    yield from emit(lev0)
    prev, k = lev0, 1
    while k < max_depth:
        cur = grow(prev, d_o, L + lev0)
        yield from emit(cur)
        prev, k = cur, k + 1


def random_tree(d_o, max_depth, rng):
    def rec(dleft):
        if dleft == 0 or rng.random() < 0.3:
            return ("x", int(rng.integers(d_o)))
        k = rng.choice(["prod", "mem", "gate"])
        if k == "prod":
            return ("prod", rec(dleft - 1), rec(dleft - 1))
        if k == "mem":
            return ("mem", float(rng.choice(POLES_T)), rec(dleft - 1))
        return ("gate", rec(dleft - 1), int(rng.integers(d_o)))
    while True:
        e = canon(rec(max_depth))
        if e[0] != "x":
            return e


def generate(strategy, d_o, live, budget, rng, max_depth=3, existing=(), residual=None, parents="all", decoys=None,
             screened=()):
    """Returns a list of (expr, parent_sigs). `live` = admitted Coord objects (any kind; only trees can be parents).
    `screened` = signatures screened in earlier rounds without birth. Novelty rule (all generators, R007 P1): trees
    never screened come before re-screens (stable order otherwise), so a fixed budget walks through the pool instead
    of re-screening the same prefix every round. Knowledge generator: children of the most recently admitted parent
    first."""
    ex = set(existing); scr = set(screened)
    base = strategy.replace("_resid", "")
    live_trees = [c for c in live if c.kind == "tree"]
    if base == "knowledge":
        if parents == "none":
            P = []
        elif parents == "half":
            P = [c for i, c in enumerate(sorted(live_trees, key=lambda c: c.sig)) if i % 2 == 0]
        elif parents == "decoy":
            P = list(decoys or [])
        else:
            P = live_trees
        pool = [(e, []) for e in depth1(d_o)]
        for c in P:
            pe = expr_of(c)
            if depth(pe) >= max_depth:
                continue
            for e in grow([pe], d_o, leaves(d_o) + [expr_of(q) for q in P]):
                pool.append((e, [c.sig] + [q.sig for q in P if expr_of(q) in (e[1:] if e[0] == "prod" else ())]))
    elif base == "enum":
        pool = None
    elif base == "random":
        pool = [(random_tree(d_o, max_depth, rng), []) for _ in range(8 * budget)]
    else:
        raise ValueError(strategy)
    out, seen = [], set()
    if pool is None:
        # lazy walk of enum_trees order (identical result, D7-12): stop once `need` unscreened trees are found;
        # if the enumeration is exhausted first, the screened ones follow in order (= the stable sort below)
        need = budget * 4 if strategy.endswith("_resid") else budget; later = []
        for e in enum_iter(d_o, max_depth):
            s = sig(e)
            if s in ex:
                continue
            if s in scr:
                later.append((e, []))
            else:
                out.append((e, []))
                if len(out) >= need:
                    break
        if len(out) < need:
            out = out + later
    for e, par in (pool or []):
        e = canon(e); s = sig(e)
        if s in ex or s in seen or depth(e) > max_depth:
            continue
        seen.add(s); out.append((e, sorted(set(par))))
    if base == "random":
        rng.shuffle(out)
    else:
        out.sort(key=lambda o: sig(o[0]) in scr)
    if strategy.endswith("_resid") and residual is not None and len(out) > budget:
        out = residual_rank(out, residual, budget * 4)[:budget]
    elif base == "random":
        out = out[:budget]
    else:
        out = out[: budget] if strategy != "knowledge" else _knowledge_order(out, budget, scr, [c.sig for c in P])
    return out


def _knowledge_order(out, budget, scr=(), order=()):
    """Unscreened before re-screened; within that, parent-built candidates first (they carry earlier knowledge), the
    children of the most recently admitted parent first; then depth-1 trees, within the same budget."""
    rk = {g: i for i, g in enumerate(order)}

    def key(o):
        new = sig(o[0]) not in scr
        pr = max([rk.get(g, -1) for g in o[1]] or [-1])
        return (not new, not o[1], -pr)
    return sorted(out, key=key)[:budget]


def residual_rank(cands, residual, pool_size):
    """residual = (fn(exprs) -> values (N, n), R (N, q), A (N,)) ; rank by max_action max_output |corr|."""
    fn, R, A = residual
    cands = cands[:pool_size]
    V = fn([e for e, _ in cands])
    score = np.zeros(len(cands))
    for b in np.unique(A):
        k = A == b
        if k.sum() < 8:
            continue
        Vk = V[k] - V[k].mean(0); Rk = R[k] - R[k].mean(0)
        num = np.abs(Vk.T @ Rk); den = np.outer(np.linalg.norm(Vk, axis=0), np.linalg.norm(Rk, axis=0)) + 1e-12
        score = np.maximum(score, (num / den).max(1))
    order = np.argsort(-score)
    return [cands[i] for i in order]


# ------------------------------------------------------------------ abstraction over variable roles (R7-E5)
def abstract(e, mapping=None):
    """Replace observation leaves by role variables ('v', k) numbered by first appearance (preorder)."""
    mapping = {} if mapping is None else mapping
    t = e[0]
    if t == "x":
        if e[1] not in mapping:
            mapping[e[1]] = len(mapping)
        return ("v", mapping[e[1]])
    if t == "prod":
        return ("prod", abstract(e[1], mapping), abstract(e[2], mapping))
    if t == "mem":
        return ("mem", e[1], abstract(e[2], mapping))
    return ("gate", abstract(e[1], mapping), e[2])          # gate index refers to an observation slot: kept


def n_vars(s):
    t = s[0]
    if t == "v":
        return s[1] + 1
    if t == "prod":
        return max(n_vars(s[1]), n_vars(s[2]))
    if t == "mem":
        return n_vars(s[2])
    return n_vars(s[1])


def bind(s, b):
    t = s[0]
    if t == "v":
        return ("x", int(b[s[1]]))
    if t == "prod":
        return ("prod", bind(s[1], b), bind(s[2], b))
    if t == "mem":
        return ("mem", s[1], bind(s[2], b))
    return ("gate", bind(s[1], b), s[2])


def instantiate(s, d_o):
    """All injective bindings of the schema's role variables to observation slots."""
    import itertools
    out, seen = [], set()
    for b in itertools.permutations(range(d_o), n_vars(s)):
        e = canon(bind(s, b)); g = sig(e)
        if g not in seen:
            seen.add(g); out.append(e)
    return out
