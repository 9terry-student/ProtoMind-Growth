"""Hidden numeric world for the ProtoMind Grounded Core (PGC).

PROVENANCE: EVALUATOR_ONLY. Expressions, value tables and levels never reach
the Core; the Core only receives a WorldInterface (phenomenon count, arity,
probe domain, and paid observations).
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
    a = evaluate(expr[1], x, y)
    b = evaluate(expr[2], x, y)
    if tag == "add":
        return a + b
    if tag == "mul":
        return a * b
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


def _sample(rng, size, leaves):
    if size == 1:
        return rng.choice(leaves)
    if size == 2 or rng.random() < 0.25:
        return ("succ", _sample(rng, size - 1, leaves))
    left = rng.randint(1, size - 2)
    return (rng.choice(BINOPS), _sample(rng, left, leaves), _sample(rng, size - 1 - left, leaves))


def expr_str(e):
    tag = e[0]
    if tag in ("x", "y"):
        return tag
    if tag == "c":
        return str(e[1])
    if tag == "succ":
        return f"succ({expr_str(e[1])})"
    op = {"add": "+", "mul": "*", "pow": "^"}[tag]
    return f"({expr_str(e[1])}{op}{expr_str(e[2])})"


def _all_exprs(max_size, leaves):
    by = {1: list(leaves)}
    for s in range(2, max_size + 1):
        out = [("succ", e) for e in by[s - 1]]
        for left in range(1, s - 1):
            for a in by[left]:
                for b in by[s - 1 - left]:
                    for op in BINOPS:
                        out.append((op, a, b))
        by[s] = out
    return by


_LEVEL_CACHE = {}


def min_levels(arity, max_size):
    key = (arity, max_size)
    if key not in _LEVEL_CACHE:
        leaves = LEAVES_UNARY if arity == 1 else LEAVES_BINARY
        domain = UNARY_DOMAIN if arity == 1 else BINARY_DOMAIN
        best = {}
        for s, exprs in _all_exprs(max_size, leaves).items():
            for e in exprs:
                t = table(e, arity, domain)
                if t not in best:
                    best[t] = s
        _LEVEL_CACHE[key] = best
    return _LEVEL_CACHE[key]


class Phenomenon:
    __slots__ = ("pid", "arity", "expr", "obs_table", "level")

    def __init__(self, pid, arity, expr, obs_table, level):
        self.pid = pid
        self.arity = arity
        self.expr = expr
        self.obs_table = obs_table
        self.level = level

    def truth(self, x, y=0):
        return evaluate(self.expr, x, y)


class World:
    def __init__(self, seed, n_unary=24, n_binary=8, max_unary_size=6, max_binary_size=5):
        rng = random.Random(("pgc-world", seed).__repr__())
        self.seed = seed
        self.phenomena = []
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
                if max(t) > OBS_CAP or len(set(t)) == 1 or t in seen[arity]:
                    continue
                if arity == 2:
                    by_x = {}
                    by_y = {}
                    for (x, y), v in zip(domain, t):
                        by_x.setdefault(x, set()).add(v)
                        by_y.setdefault(y, set()).add(v)
                    if all(len(v) == 1 for v in by_x.values()) or all(len(v) == 1 for v in by_y.values()):
                        continue
                seen[arity].add(t)
                level = (lv1 if arity == 1 else lv2).get(t)
                self.phenomena.append(Phenomenon(len(self.phenomena), arity, e, t, level))
                made += 1
        order = list(range(len(self.phenomena)))
        rng.shuffle(order)
        self.phenomena = [self.phenomena[i] for i in order]
        for i, p in enumerate(self.phenomena):
            p.pid = i

    def describe(self):
        return [
            {"pid": p.pid, "arity": p.arity, "expr": expr_str(p.expr), "level": p.level}
            for p in self.phenomena
        ]


class WorldInterface:
    """The only world surface the Core can touch: arity, domain and paid observations."""

    def __init__(self, world):
        self._world = world
        self.n = len(world.phenomena)
        self.observations = 0

    def arity(self, pid):
        return self._world.phenomena[pid].arity

    def domain(self, pid):
        return UNARY_DOMAIN if self.arity(pid) == 1 else BINARY_DOMAIN

    def observe(self, pid, inp):
        p = self._world.phenomena[pid]
        self.observations += 1
        if p.arity == 1:
            return p.truth(inp)
        return p.truth(inp[0], inp[1])
