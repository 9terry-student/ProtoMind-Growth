"""EVALUATOR_ONLY.  Independent assessment of a knowledge snapshot.

Nothing in this module is imported by fkc001.core.  It rebuilds the agent's theory
from a snapshot (laws + concept definitions) and measures it against ground truth
computed by exhaustive execution, with an evaluator written independently of the
Core's numpy Evaluator (plain Python loops over assignments).
"""
import itertools
from collections import defaultdict

import numpy as np

from fkc001.core.bank import NV, Bank
from fkc001.core.theory import Theory
from fkc001.core.world import Evaluator, World


# ---------------------------------------------------------------- rebuild
def rebuild(snap, k, prims, active_only=True):
    bank = Bank()
    world = World(k, prims)
    for sym, name, arity in world.prims:
        bank.add_sym(sym, arity, name)
    for c in snap["concepts"]:
        bank.add_sym(c["sym"], c["arity"], c["name"])
        world.add_op(c["sym"], c["arity"], c["table"])
    th = Theory(bank)
    for i, L in enumerate(snap["laws"]):
        if active_only and not L["active"]:
            continue
        l = bank.from_nested(L["lhs"])
        r = bank.from_nested(L["rhs"])
        th.add(l, r, 0, L["origin"])
    return bank, world, th


# ---------------------------------------------------------------- independent semantics
class IndependentSemantics:
    """Evaluates nested terms point-wise; concepts are unfolded through their bodies,
    so concept tables are re-derived from the primitives."""

    def __init__(self, k, prims, concepts):
        self.k = k
        self.prim = {}
        for sym, (name, arity, table) in enumerate(prims):
            self.prim[sym] = (arity, np.asarray(table).reshape(-1).tolist())
        self.conc = {c["sym"]: c for c in concepts}

    def val(self, t, env):
        if isinstance(t, int):
            return env[t]
        sym = t[0]
        args = [self.val(a, env) for a in t[1:]]
        if sym in self.prim:
            ar, tab = self.prim[sym]
            idx = 0
            for a in args:
                idx = idx * self.k + a
            return tab[idx] if ar else tab[0]
        c = self.conc[sym]
        return self.val(c["body"], args if args else [0] * 8)

    def nvars(self, t, acc=None):
        if acc is None:
            acc = set()
        if isinstance(t, int):
            acc.add(t)
        else:
            for a in t[1:]:
                self.nvars(a, acc)
        return acc

    def holds(self, l, r):
        vs = sorted(self.nvars(l) | self.nvars(r))
        n = (max(vs) + 1) if vs else 1
        for env in itertools.product(range(self.k), repeat=n):
            if self.val(l, list(env)) != self.val(r, list(env)):
                return False
        return True

    def concept_table_ok(self, c):
        r = c["arity"]
        tab = c["table"]
        if r == 0:
            n = len(self.nvars(c["body"]))
            return all(self.val(c["body"], list(env)) == tab[0]
                       for env in itertools.product(range(self.k), repeat=max(n, 1)))
        for i, env in enumerate(itertools.product(range(self.k), repeat=r)):
            if self.val(c["body"], list(env)) != tab[i]:
                return False
        return True


def soundness_audit(snap, k, prims):
    sem = IndependentSemantics(k, prims, snap["concepts"])
    bad_laws = [i for i, L in enumerate(snap["laws"]) if not sem.holds(L["lhs"], L["rhs"])]
    bad_conc = [c["name"] for c in snap["concepts"] if not sem.concept_table_ok(c)]
    return dict(laws_checked=len(snap["laws"]), laws_false=len(bad_laws),
                concepts_checked=len(snap["concepts"]), concept_tables_false=len(bad_conc))


# ---------------------------------------------------------------- canonicity
def random_prim_term(bank, prim_syms, rng, s, m):
    if s == 0:
        return int(rng.integers(m))
    pool = prim_syms if s == 1 else [x for x in prim_syms if bank.arity[x] > 0]
    sym = pool[int(rng.integers(len(pool)))]
    ar = bank.arity[sym]
    if ar == 0:
        return bank.mk(sym, ())
    if ar == 1:
        parts = [s - 1]
    else:
        cuts = np.sort(rng.integers(0, s, size=ar - 1))
        pts = [0] + cuts.tolist() + [s - 1]
        parts = [pts[i + 1] - pts[i] for i in range(ar)]
    return bank.mk(sym, tuple(random_prim_term(bank, prim_syms, rng, p, m) for p in parts))


def canonicity(snap, k, prims, m, n_terms, smax, seed):
    """Random primitive-only terms over m variables.  rho = #tables / #normal forms
    (1 = the theory decides equality on the sample); PC = fraction of semantically equal
    pairs that get the same normal form."""
    bank, world, th = rebuild(snap, k, prims)
    pw = World(k, prims)
    pbank = Bank()
    for sym, name, arity in pw.prims:
        pbank.add_sym(sym, arity, name)
    ev = Evaluator(pw, pbank, m)
    rng = np.random.default_rng(seed)
    prim_syms = [s for s, _, _ in pw.prims]
    groups = defaultdict(list)
    seen = set()
    for _ in range(n_terms):
        s = int(rng.integers(1, smax + 1))
        t = random_prim_term(pbank, prim_syms, rng, s, m)
        if t in seen:
            continue
        seen.add(t)
        tb = ev.ev(t).tobytes()
        nf = th.nf(bank.from_nested(pbank.to_nested(t)))
        groups[tb].append(nf)
    n_t = sum(len(v) for v in groups.values())
    n_nf = len({x for v in groups.values() for x in v})
    pairs = same = 0
    classes_ok = 0
    for v in groups.values():
        n = len(v)
        pairs += n * (n - 1) // 2
        cnt = defaultdict(int)
        for x in v:
            cnt[x] += 1
        same += sum(c * (c - 1) // 2 for c in cnt.values())
        classes_ok += len(cnt) == 1
    return dict(m=m, terms=n_t, tables=len(groups), nfs=n_nf,
                rho=len(groups) / max(n_nf, 1), pairs=pairs,
                PC=(same / pairs) if pairs else None,
                class_complete=classes_ok / max(len(groups), 1))


# ---------------------------------------------------------------- known bases (literature)
def parse(s, bank, symmap):
    """Tiny prefix parser: 'f(f(x,y),z)'; variables x y z u v w."""
    s = s.replace(" ", "")
    pos = [0]
    vars_ = "xyzuvw"

    def term():
        c = s[pos[0]]
        if c in vars_:
            pos[0] += 1
            return vars_.index(c)
        j = pos[0]
        while pos[0] < len(s) and s[pos[0]].isalnum():
            pos[0] += 1
        name = s[j:pos[0]]
        sym = symmap[name]
        args = []
        if pos[0] < len(s) and s[pos[0]] == "(":
            pos[0] += 1
            while True:
                args.append(term())
                if s[pos[0]] == ",":
                    pos[0] += 1
                    continue
                pos[0] += 1
                break
        return bank.mk(sym, tuple(args))

    return term()


def _bool_macros(op):
    """Huntington-style basis for Boolean algebra, written in a primitive via macros."""
    if op == "NAND":
        N = lambda a: f"f({a},{a})"
        OR = lambda a, b: f"f({N(a)},{N(b)})"
    elif op == "NOR":
        N = lambda a: f"f({a},{a})"
        OR = lambda a, b: N(f"f({a},{b})")
    elif op == "IMPF":
        N = lambda a: f"f({a},bot)"
        OR = lambda a, b: f"f({N(a)},{b})"
    else:
        return None
    ax = [
        (OR("x", "y"), OR("y", "x")),
        (OR(OR("x", "y"), "z"), OR("x", OR("y", "z"))),
        (OR(N(OR(N("x"), "y")), N(OR(N("x"), N("y")))), "x"),
    ]
    # tie the primitive to the macros so that the basis is complete for the primitive
    if op == "NAND":
        ax.append(("f(x,y)", OR(N("x"), N("y"))))
    elif op == "NOR":
        ax.append(("f(x,y)", N(OR("x", "y"))))
    elif op == "IMPF":
        ax.append(("f(x,y)", OR(N("x"), "y")))
        ax.append(("bot", N(OR("x", N("x")))))
    return ax


KNOWN_BASES = {
    "AND": [("f(x,x)", "x"), ("f(x,y)", "f(y,x)"), ("f(f(x,y),z)", "f(x,f(y,z))")],
    "XOR": [("f(x,y)", "f(y,x)"), ("f(f(x,y),z)", "f(x,f(y,z))"), ("f(f(x,x),y)", "y")],
    "IMP": [("f(f(x,y),x)", "x"), ("f(f(x,y),y)", "f(f(y,x),x)"),
            ("f(x,f(y,z))", "f(y,f(x,z))")],
}

# Paper (arXiv 2606.28747) statements, as tautologies t = T (T written x->x).
PAPER_TAUTOLOGIES = {
    "Ax1 A->(B->A)": "f(x,f(y,x))",
    "Ax2 (A->(B->C))->((A->B)->(A->C))": "f(f(x,f(y,z)),f(f(x,y),f(x,z)))",
    "Ax3 (~A->~B)->(B->A)": "f(f(f(x,bot),f(y,bot)),f(y,x))",
    "Thm1 ~A->(A->B)": "f(f(x,bot),f(x,y))",
    "Thm2 (A->(B->C))->(D->((A->B)->(A->C)))": "f(f(x,f(y,z)),f(u,f(f(x,y),f(x,z))))",
    "L01 (A->B)->((C->A)->(C->B))": "f(f(x,y),f(f(z,x),f(z,y)))",
    "L02 (A->(B->C))->(B->(A->C))": "f(f(x,f(y,z)),f(y,f(x,z)))",
    "Target (A->B)->((B->C)->(A->C))": "f(f(x,y),f(f(y,z),f(x,z)))",
    "Peirce ((A->B)->A)->A": "f(f(f(x,y),x),x)",
}


def basis_check(snap, k, prims, world_name):
    bank, world, th = rebuild(snap, k, prims)
    symmap = {name: sym for sym, name, _ in world.prims}
    ax = KNOWN_BASES.get(world_name) or _bool_macros(world_name)
    out = {}
    if ax:
        sem = IndependentSemantics(k, prims, [])
        res = []
        for l, r in ax:
            lt, rt = parse(l, bank, symmap), parse(r, bank, symmap)
            assert sem.holds(bank.to_nested(lt), bank.to_nested(rt)), (world_name, l, r)
            res.append(th.nf(lt) == th.nf(rt))
        out["basis_derived"] = sum(res)
        out["basis_size"] = len(res)
    if world_name in ("IMP", "IMPF"):
        top = th.nf(parse("f(x,x)", bank, symmap))
        pr = {}
        sem = IndependentSemantics(k, prims, [])
        for name, s in PAPER_TAUTOLOGIES.items():
            if "bot" in s and world_name == "IMP":
                continue
            t = parse(s, bank, symmap)
            assert sem.holds(bank.to_nested(t), bank.to_nested(parse("f(x,x)", bank, symmap)))
            pr[name] = th.nf(t) == top
        out["paper_tautologies"] = pr
    return out


# ---------------------------------------------------------------- concept naming (k = 2)
def _named2():
    out = {}
    import itertools as it
    names = {
        "NOT": (1, lambda a: 1 - a), "TRUE": (0, None), "FALSE": (0, None),
        "AND": (2, lambda a, b: a & b), "OR": (2, lambda a, b: a | b),
        "NAND": (2, lambda a, b: 1 - (a & b)), "NOR": (2, lambda a, b: 1 - (a | b)),
        "XOR": (2, lambda a, b: a ^ b), "XNOR": (2, lambda a, b: 1 - (a ^ b)),
        "IMP": (2, lambda a, b: (1 - a) | b), "NIMP": (2, lambda a, b: a & (1 - b)),
        "MAJ": (3, lambda a, b, c: int(a + b + c >= 2)),
        "MUX": (3, lambda a, b, c: b if a else c),
        "XOR3": (3, lambda a, b, c: a ^ b ^ c),
        "AND3": (3, lambda a, b, c: a & b & c), "OR3": (3, lambda a, b, c: a | b | c),
    }
    for nm, (ar, fn) in names.items():
        if ar == 0:
            continue
        tab = [fn(*env) for env in it.product((0, 1), repeat=ar)]
        out.setdefault((ar, tuple(tab)), nm)
    return out


def name_concept(c, k):
    if k != 2:
        return None
    if c["arity"] == 0:
        return "TRUE" if c["table"][0] == 1 else "FALSE"
    r = c["arity"]
    tab = np.array(c["table"]).reshape((2,) * r)
    named = _named2()
    for perm in itertools.permutations(range(r)):
        t2 = tuple(np.transpose(tab, perm).reshape(-1).tolist())
        if (r, t2) in named:
            return named[(r, t2)] + ("" if perm == tuple(range(r)) else "*")
    # negated-input variants
    for flips in itertools.product((0, 1), repeat=r):
        if not any(flips):
            continue
        t = tab.copy()
        for i, f in enumerate(flips):
            if f:
                t = np.flip(t, axis=i)
        for perm in itertools.permutations(range(r)):
            t2 = tuple(np.transpose(t, perm).reshape(-1).tolist())
            if (r, t2) in named:
                return named[(r, t2)] + "~"
    return None


# ---------------------------------------------------------------- capability (k = 2)
def min_sizes(k, prims, concepts, m, smax=12):
    """Exhaustive observational-equivalence BFS by term size with the vocabulary
    (primitives + concepts as opaque operations).  Returns {table: min size}."""
    ops = []
    for sym, (name, arity, table) in enumerate(prims):
        ops.append((arity, np.asarray(table, dtype=np.int64).reshape(-1)))
    for c in concepts:
        ops.append((c["arity"], np.asarray(c["table"], dtype=np.int64)))
    N = k ** m
    a = np.arange(N)
    level = defaultdict(list)
    best = {}
    for i in range(m):
        v = ((a // k ** (m - 1 - i)) % k)
        tb = v.astype(np.uint8).tobytes()
        if tb not in best:
            best[tb] = 0
            level[0].append(v)
    for s in range(1, smax + 1):
        for ar, tab in ops:
            if ar == 0:
                if s == 1:
                    v = np.full(N, tab[0])
                    tb = v.astype(np.uint8).tobytes()
                    if tb not in best:
                        best[tb] = 1
                        level[1].append(v)
                continue
            for parts in _compositions(s - 1, ar):
                lists = [level[p] for p in parts]
                if any(len(x) == 0 for x in lists):
                    continue
                tot = 1
                for x in lists:
                    tot *= len(x)
                if tot > 3_000_000:
                    continue
                arrs = [np.stack(x) for x in lists]
                idx = np.zeros((1, N), dtype=np.int64)
                for A in arrs:
                    idx = (idx[:, None, :] * k + A[None, :, :]).reshape(-1, N)
                res = tab[idx].astype(np.uint8)
                for row in np.unique(res, axis=0):
                    tb = row.tobytes()
                    if tb not in best:
                        best[tb] = s
                        level[s].append(row.astype(np.int64))
    return best


def _compositions(n, r):
    if r == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, r - 1):
            yield (i,) + rest
