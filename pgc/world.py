"""Hidden numeric world for the ProtoMind Grounded Core (PGC).

PROVENANCE: EVALUATOR_ONLY. Expressions, value tables, levels and the derivation
graph never reach the Core; the Core only receives a WorldInterface (phenomenon
count, arity, probe domain, and paid observations).

Families: "flat" (PGC-001) samples every expression independently; "hier" (PGC-002)
samples shallow roots and derives every further phenomenon from earlier phenomena by
one operation, so later phenomena contain earlier ones as subexpressions; "hier_ablate"
(PGC-003) is the "hier" world of the same seed with every phenomenon of derivation
depth 1 replaced by an unrelated filler of the same arity and expression size, so the
roots and the depth >= 2 phenomena are unchanged (same expression, same pid) but the
first derived rung is gone. "iterflip" (INQ-001 design v7, section 10b) samples like "flat"
from succ, add, mul and the flip iteration itf(a, b) = flip^a(b), flip(n) = 1 if n = 0 else 0,
on wider domains, keeping only tables that need itf. "parsel" (INQ-001 design v8, section 10d)
draws a parity selection sel(s, p, q) = p if s is even else q between two lines (unary) or
planes (binary) with uniform coefficients, keeping tables that are neither affine nor periodic.
Both wide families lock part of the observable domain per world and arity (H_lock).
"""

import random

UNARY_DOMAIN = tuple(range(7))
BINARY_DOMAIN = tuple((x, y) for x in range(4) for y in range(4))
OBS_CAP = 100
EVAL_UNARY = tuple(range(10))
EVAL_BINARY = tuple((x, y) for x in range(5) for y in range(5))
EVAL_CAP = 300
LEAVES_UNARY = (("x",), ("c", 0), ("c", 1), ("c", 2), ("c", 3))
LEAVES_BINARY = (("x",), ("y",), ("c", 0), ("c", 1), ("c", 2), ("c", 3))
BINOPS = ("add", "mul", "pow")

ITERFLIP_OPS = ("add", "mul", "itf")
ITERFLIP_FREE_OPS = ("add", "mul")
WIDE_DOMAIN = {1: tuple(range(12)), 2: tuple((x, y) for x in range(6) for y in range(6))}
WIDE_EXTRA = {1: tuple(range(12, 16)),
                  2: tuple((x, y) for x in range(8) for y in range(8) if x >= 6 or y >= 6)}
ITERFLIP_MAX_SIZE = {1: 7, 2: 6}
WIDE_LOCKED = {1: 3, 2: 9}
WIDE_FAMILIES = ("iterflip", "parsel")
MAX_PERIOD = 4
PERIODS = {1: [(p,) for p in range(1, MAX_PERIOD + 1)],
           2: sorted(((p, q) for p in range(1, MAX_PERIOD + 1) for q in range(1, MAX_PERIOD + 1)),
                     key=lambda pq: (pq[0] * pq[1], pq[0]))}
PARSEL_SELECTORS = {1: (("x",),), 2: (("x",), ("y",), ("add", ("x",), ("y",)))}
PARSEL_RANGES = {1: (4, 4, 12, 12), 2: (2, 2, 8, 2, 2, 8)}


def evaluate(expr, x, y=0):
    tag = expr[0]
    if tag == "x":
        return x
    if tag == "y":
        return y
    if tag == "c":
        return expr[1]
    if tag == "succ":
        return evaluate(expr[1], x, y) + 1
    if tag == "sel":
        return evaluate(expr[2] if evaluate(expr[1], x, y) % 2 == 0 else expr[3], x, y)
    a = evaluate(expr[1], x, y)
    b = evaluate(expr[2], x, y)
    if tag == "add":
        return a + b
    if tag == "mul":
        return a * b
    if tag == "itf":
        if a == 0:
            return b
        return a % 2 if b == 0 else 1 - a % 2
    if b == 0:
        return 1
    if b == 1 or a <= 1:
        return a
    if a > 64 or b > 12:
        return 10 ** 9
    return a ** b


def table(expr, arity, domain):
    if arity == 1:
        return tuple(evaluate(expr, x) for x in domain)
    return tuple(evaluate(expr, x, y) for (x, y) in domain)


SUCC_PROB = 0.25


def _sample(rng, size, leaves, ops=BINOPS):
    if size == 1:
        return rng.choice(leaves)
    if size == 2 or rng.random() < SUCC_PROB:
        return ("succ", _sample(rng, size - 1, leaves, ops))
    left = rng.randint(1, size - 2)
    return (rng.choice(ops), _sample(rng, left, leaves, ops), _sample(rng, size - 1 - left, leaves, ops))


def expr_size(e):
    if e[0] in ("x", "y", "c"):
        return 1
    return 1 + sum(expr_size(a) for a in e[1:])


def expr_str(e):
    tag = e[0]
    if tag in ("x", "y"):
        return tag
    if tag == "c":
        return str(e[1])
    if tag == "succ":
        return f"succ({expr_str(e[1])})"
    if tag in ("itf", "sel"):
        return f"{tag}({','.join(expr_str(a) for a in e[1:])})"
    op = {"add": "+", "mul": "*", "pow": "^"}[tag]
    return f"({expr_str(e[1])}{op}{expr_str(e[2])})"


def _all_exprs(max_size, leaves, ops=BINOPS):
    by = {1: list(leaves)}
    for s in range(2, max_size + 1):
        out = [("succ", e) for e in by[s - 1]]
        for left in range(1, s - 1):
            for a in by[left]:
                for b in by[s - 1 - left]:
                    for op in ops:
                        out.append((op, a, b))
        by[s] = out
    return by


_LEVEL_CACHE = {}


def min_levels(arity, max_size, ops=BINOPS, domain=None):
    if domain is None:
        domain = UNARY_DOMAIN if arity == 1 else BINARY_DOMAIN
    key = (arity, max_size, ops, domain)
    if key not in _LEVEL_CACHE:
        leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
        best = {}
        for s, exprs in _all_exprs(max_size, leaves, ops).items():
            for e in exprs:
                t = table(e, arity, domain)
                if t not in best:
                    best[t] = s
        _LEVEL_CACHE[key] = best
    return _LEVEL_CACHE[key]


def subst(e, var, by):
    tag = e[0]
    if tag == var:
        return by
    if tag in ("x", "y", "c"):
        return e
    return (tag,) + tuple(subst(a, var, by) for a in e[1:])


def _admissible(t, arity, domain, seen):
    if max(t) > OBS_CAP or len(set(t)) == 1 or t in seen:
        return False
    if arity == 2:
        by_x = {}
        by_y = {}
        for (x, y), v in zip(domain, t):
            by_x.setdefault(x, set()).add(v)
            by_y.setdefault(y, set()).add(v)
        if all(len(v) == 1 for v in by_x.values()) or all(len(v) == 1 for v in by_y.values()):
            return False
    return True


def iterflip_draw(rng, arity):
    leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
    return _sample(rng, rng.randint(1, ITERFLIP_MAX_SIZE[arity]), leaves, ITERFLIP_OPS)


def iterflip_admissible(t_obs, t_extra, arity, seen, strict=True):
    """t_obs: table on WIDE_DOMAIN[arity]; t_extra: table on WIDE_EXTRA[arity]; strict=False
    drops the condition that the table needs itf."""
    if not _admissible(t_obs, arity, WIDE_DOMAIN[arity], seen) or max(t_extra) > EVAL_CAP:
        return False
    if not strict:
        return True
    free = min_levels(arity, ITERFLIP_MAX_SIZE[arity], ITERFLIP_FREE_OPS, WIDE_DOMAIN[arity])
    return t_obs not in free


def phase(inp, period):
    return inp % period[0] if isinstance(inp, int) else (inp[0] % period[0], inp[1] % period[1])


def periodic(t, arity, domain):
    """True if the table is a function of the phase for some period in PERIODS[arity]."""
    for per in PERIODS[arity]:
        val = {}
        if all(val.setdefault(phase(x, per), v) == v for x, v in zip(domain, t)):
            return True
    return False


def affine(t, arity, domain):
    v = dict(zip(domain, t))
    if arity == 1:
        return all(v[x] == v[0] + (v[1] - v[0]) * x for x in domain)
    return all(v[(x, y)] == v[(0, 0)] + (v[(1, 0)] - v[(0, 0)]) * x + (v[(0, 1)] - v[(0, 0)]) * y
               for (x, y) in domain)


def _line(a, b):
    return ("add", ("mul", ("c", a), ("x",)), ("c", b))


def _plane(a, c, b):
    return ("add", ("add", ("mul", ("c", a), ("x",)), ("mul", ("c", c), ("y",))), ("c", b))


def parsel_expr(arity, selector, params):
    if arity == 1:
        ae, ao, be, bo = params
        return ("sel", selector, _line(ae, be), _line(ao, bo))
    a1, c1, b1, a2, c2, b2 = params
    return ("sel", selector, _plane(a1, c1, b1), _plane(a2, c2, b2))


def parsel_draw(rng, arity):
    selector = PARSEL_SELECTORS[arity][0] if arity == 1 else rng.choice(PARSEL_SELECTORS[arity])
    return parsel_expr(arity, selector, [rng.randrange(n) for n in PARSEL_RANGES[arity]])


def parsel_admissible(t_obs, t_extra, arity, seen, strict=True):
    """strict=False drops the conditions that the table is neither affine nor periodic."""
    if not _admissible(t_obs, arity, WIDE_DOMAIN[arity], seen) or max(t_extra) > EVAL_CAP:
        return False
    if not strict:
        return True
    dom = WIDE_DOMAIN[arity]
    return not affine(t_obs, arity, dom) and not periodic(t_obs, arity, dom)


def locked_inputs(seed, arity):
    """H_lock of a wide-domain world: the observable inputs of this arity kept from the Core."""
    rng = random.Random(("inq-hlock", seed, arity).__repr__())
    return tuple(sorted(rng.sample(WIDE_DOMAIN[arity], WIDE_LOCKED[arity])))


def allowed_inputs(seed, arity):
    """The Core's probe domain in a wide-domain world: observable inputs minus H_lock, in order."""
    locked = locked_inputs(seed, arity)
    return tuple(x for x in WIDE_DOMAIN[arity] if x not in locked)


def _derive(rng, arity, unary, binary):
    """One derivation step from earlier phenomena; returns (expression, parents)."""
    op = rng.choice(BINOPS)
    c = ("c", rng.randrange(4))
    p = rng.choice(unary)
    q = rng.choice(unary)
    if arity == 1:
        kind = rng.randrange(6)
        if kind == 0:
            return ("succ", p.expr), [p]
        if kind == 1:
            return (op, p.expr, c), [p]
        if kind == 2:
            return (op, c, p.expr), [p]
        if kind == 3:
            return (op, p.expr, q.expr), [p, q]
        if kind == 4:
            return subst(p.expr, "x", q.expr), [p, q]
        return (op, p.expr, ("x",)), [p]
    b = rng.choice(binary)
    b2 = rng.choice(binary)
    kind = rng.randrange(5)
    if kind == 0:
        return (op, b.expr, c), [b]
    if kind == 1:
        return (op, b.expr, p.expr), [b, p]
    if kind == 2:
        return (op, b.expr, subst(p.expr, "x", ("y",))), [b, p]
    if kind == 3:
        return subst(b.expr, "x", p.expr), [b, p]
    return (op, b.expr, b2.expr), [b, b2]


class Phenomenon:
    __slots__ = ("pid", "arity", "expr", "obs_table", "level", "parents", "depth", "filler")

    def __init__(self, pid, arity, expr, obs_table, level, parents=(), depth=0, filler=False):
        self.pid = pid
        self.arity = arity
        self.expr = expr
        self.obs_table = obs_table
        self.level = level
        self.parents = parents
        self.depth = depth
        self.filler = filler

    def truth(self, x, y=0):
        return evaluate(self.expr, x, y)


HIER_ROOTS = {1: 8, 2: 3}
HIER_ROOT_MAX_SIZE = 4
HIER_LEVEL_HORIZON = {1: 7, 2: 5}
ABLATED_DEPTH = 1
FILLER_TRIES_PER_SIZE = 1000


class World:
    def __init__(self, seed, n_unary=24, n_binary=8, max_unary_size=6, max_binary_size=5, family="flat"):
        self.seed = seed
        self.family = family
        self.phenomena = []
        if family == "flat":
            rng = random.Random(("pgc-world", seed).__repr__())
            self._flat(rng, n_unary, n_binary, max_unary_size, max_binary_size)
        elif family in ("hier", "hier_ablate"):
            rng = random.Random(("pgc-world-hier", seed).__repr__())
            self._hier(rng, n_unary, n_binary)
            if family == "hier_ablate":
                self._ablate(random.Random(("pgc-world-hier-ablate", seed).__repr__()))
        elif family == "iterflip":
            rng = random.Random(("pgc-world-iterflip", seed).__repr__())
            self._wide(rng, n_unary, n_binary, iterflip_draw, iterflip_admissible)
        elif family == "parsel":
            rng = random.Random(("pgc-world-parsel", seed).__repr__())
            self._wide(rng, n_unary, n_binary, parsel_draw, parsel_admissible)
        else:
            raise ValueError(family)
        order = list(range(len(self.phenomena)))
        rng.shuffle(order)
        self.phenomena = [self.phenomena[i] for i in order]
        for i, p in enumerate(self.phenomena):
            p.pid = i

    def _flat(self, rng, n_unary, n_binary, max_unary_size, max_binary_size):
        lv1 = min_levels(1, max_unary_size)
        lv2 = min_levels(2, max_binary_size)
        seen = {1: set(), 2: set()}
        specs = [(1, max_unary_size, n_unary), (2, max_binary_size, n_binary)]
        for arity, max_size, count in specs:
            leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
            domain = UNARY_DOMAIN if arity == 1 else BINARY_DOMAIN
            made = 0
            while made < count:
                e = _sample(rng, rng.randint(1, max_size), leaves)
                t = table(e, arity, domain)
                if not _admissible(t, arity, domain, seen[arity]):
                    continue
                seen[arity].add(t)
                level = (lv1 if arity == 1 else lv2).get(t)
                self.phenomena.append(Phenomenon(len(self.phenomena), arity, e, t, level))
                made += 1

    def _wide(self, rng, n_unary, n_binary, draw, admissible):
        for arity, count in ((1, n_unary), (2, n_binary)):
            seen = set()
            while len(seen) < count:
                e = draw(rng, arity)
                t = table(e, arity, WIDE_DOMAIN[arity])
                if not admissible(t, table(e, arity, WIDE_EXTRA[arity]), arity, seen):
                    continue
                seen.add(t)
                self.phenomena.append(Phenomenon(len(self.phenomena), arity, e, t, None))

    def _hier(self, rng, n_unary, n_binary):
        levels = {a: min_levels(a, HIER_LEVEL_HORIZON[a]) for a in (1, 2)}
        seen = {1: set(), 2: set()}
        made = {1: [], 2: []}
        counts = {1: n_unary, 2: n_binary}

        def add(arity, e, parents):
            domain = UNARY_DOMAIN if arity == 1 else BINARY_DOMAIN
            t = table(e, arity, domain)
            if not _admissible(t, arity, domain, seen[arity]):
                return
            seen[arity].add(t)
            parents = list(dict.fromkeys(parents))
            depth = 1 + max(p.depth for p in parents) if parents else 0
            ph = Phenomenon(len(self.phenomena), arity, e, t, levels[arity].get(t), tuple(parents), depth)
            self.phenomena.append(ph)
            made[arity].append(ph)

        for arity in (1, 2):
            leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
            while len(made[arity]) < HIER_ROOTS[arity]:
                add(arity, _sample(rng, rng.randint(1, HIER_ROOT_MAX_SIZE), leaves), [])
        for arity in (1, 2):
            while len(made[arity]) < counts[arity]:
                e, parents = _derive(rng, arity, made[1], made[2])
                add(arity, e, parents)

    def _ablate(self, rng):
        """Replace each phenomenon of depth ABLATED_DEPTH by a filler of the same arity and
        expression size whose table differs from every table of the original world; a size
        with no such filler after FILLER_TRIES_PER_SIZE samples moves to the next size."""
        levels = {a: min_levels(a, HIER_LEVEL_HORIZON[a]) for a in (1, 2)}
        seen = {1: set(), 2: set()}
        for p in self.phenomena:
            seen[p.arity].add(p.obs_table)
        removed = set()
        for i, p in enumerate(self.phenomena):
            if p.depth != ABLATED_DEPTH:
                continue
            leaves = LEAVES_UNARY if p.arity == 1 else LEAVES_BINARY
            domain = UNARY_DOMAIN if p.arity == 1 else BINARY_DOMAIN
            size = expr_size(p.expr)
            tries = 0
            while True:
                e = _sample(rng, size, leaves)
                t = table(e, p.arity, domain)
                if _admissible(t, p.arity, domain, seen[p.arity]):
                    break
                tries += 1
                if tries == FILLER_TRIES_PER_SIZE:
                    size, tries = size + 1, 0
            seen[p.arity].add(t)
            removed.add(id(p))
            self.phenomena[i] = Phenomenon(p.pid, p.arity, e, t, levels[p.arity].get(t), filler=True)
        for p in self.phenomena:
            p.parents = tuple(q for q in p.parents if id(q) not in removed)

    def describe(self):
        return [
            {"pid": p.pid, "arity": p.arity, "expr": expr_str(p.expr), "level": p.level,
             "parents": [q.pid for q in p.parents], "depth": p.depth, "filler": p.filler}
            for p in self.phenomena
        ]


class WorldInterface:
    """The only world surface the Core can touch: arity, domain and paid observations."""

    def __init__(self, world):
        self._world = world
        self.n = len(world.phenomena)
        self.observations = 0
        if world.family in WIDE_FAMILIES:
            self._domains = {a: allowed_inputs(world.seed, a) for a in (1, 2)}
        else:
            self._domains = {1: UNARY_DOMAIN, 2: BINARY_DOMAIN}

    def arity(self, pid):
        return self._world.phenomena[pid].arity

    def domain(self, pid):
        return self._domains[self.arity(pid)]

    def observe(self, pid, inp):
        p = self._world.phenomena[pid]
        if inp not in self._domains[p.arity]:
            raise ValueError(f"input {inp!r} is outside the domain of phenomenon {pid}")
        self.observations += 1
        if p.arity == 1:
            return p.truth(inp)
        return p.truth(inp[0], inp[1])
