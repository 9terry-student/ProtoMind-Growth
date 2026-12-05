"""Executable binary terms and a metered exact primitive evaluator."""
from fkc001.core.instances import make_prims
from fkc022.packed import operation, projections


def shape(term):
    if isinstance(term, int):
        return (term,)
    return (-1,) + shape(term[0]) + shape(term[1])


def nodes(term):
    return (len(shape(term)) - 1) // 2


def sites(term, prefix=()):
    yield prefix, term
    if isinstance(term, tuple):
        yield from sites(term[0], prefix + (0,))
        yield from sites(term[1], prefix + (1,))


def replace(term, path, value):
    if not path:
        return value
    side = path[0]
    return (replace(term[0], path[1:], value), term[1]) if side == 0 else (
        term[0], replace(term[1], path[1:], value))


def random_term(rng, rank, calls):
    if calls == 0:
        return rng.randrange(rank)
    left = rng.randrange(calls)
    return random_term(rng, rank, left), random_term(rng, rank, calls - 1 - left)


def freeze(ast):
    return tuple(map(freeze, ast)) if isinstance(ast, list) else ast


class Exact:
    def __init__(self, world, rank):
        self.k, operations = make_prims(world)
        flat = [a for row in operations[0][2] for a in row]
        self.roots, self.width = projections(self.k, rank)
        self.op = operation(self.k, flat, (1 << self.width) - 1)
        self.memo = {}
        self.queries = self.calls = self.hits = 0

    def evaluate(self, term):
        self.queries += 1
        if isinstance(term, int):
            return self.roots[term]
        lhs, rhs = map(self.evaluate, term)
        return self.combine(lhs, rhs)

    def combine(self, lhs, rhs):
        key = (lhs, rhs)
        if key not in self.memo:
            self.memo[key] = self.op(lhs, rhs)
            self.calls += 1
        else:
            self.hits += 1
        return self.memo[key]

    def counterexample(self, lhs, rhs):
        difference = 0
        for a, b in zip(lhs, rhs, strict=True):
            difference |= a ^ b
        return None if not difference else (difference & -difference).bit_length() - 1
