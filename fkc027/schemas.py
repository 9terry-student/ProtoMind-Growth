"""Lift native collisions into portable equalities and apply them to syntax."""
from .terms import nodes, replace, shape, sites


def variables(term):
    return {x for _, x in sites(term) if isinstance(x, int)}


def order(pair):
    return tuple(sorted(pair, key=lambda t: (nodes(t), shape(t))))


def canonical(pair):
    def rename(first, second):
        ids = {}

        def visit(term):
            if isinstance(term, int):
                return ids.setdefault(term, len(ids))
            return visit(term[0]), visit(term[1])

        return visit(first), visit(second)

    lhs, rhs = pair
    versions = (rename(lhs, rhs), rename(rhs, lhs))
    return min(versions, key=lambda t: (nodes(t[0]), shape(t[0]), shape(t[1])))


def lift(pair, rank):
    lhs, rhs = pair
    spare = set(range(rank)) - (variables(lhs) | variables(rhs))
    common = ({term for _, term in sites(lhs) if isinstance(term, tuple) and term != lhs}
              & {term for _, term in sites(rhs) if isinstance(term, tuple) and term != rhs})
    if not spare or not common:
        return None
    subtree = min(common, key=lambda t: (-nodes(t), shape(t)))
    variable = min(spare)

    def replace_all(term):
        if term == subtree:
            return variable
        if isinstance(term, int):
            return term
        return replace_all(term[0]), replace_all(term[1])

    return replace_all(lhs), replace_all(rhs)


def extract(pair, exact, rank):
    proposal = lift(pair, rank)
    counterexample = None
    if proposal:
        a, b = map(exact.evaluate, proposal)
        counterexample = exact.counterexample(a, b)
    result = proposal if proposal and counterexample is None else pair
    return canonical(result), {"proposal": proposal, "counterexample": counterexample}


def bind(pattern, actual, env):
    if isinstance(pattern, int):
        return env.setdefault(pattern, actual) == actual
    return isinstance(actual, tuple) and bind(pattern[0], actual[0], env) and bind(pattern[1], actual[1], env)


def fill(term, env):
    if isinstance(term, int):
        return env[term]
    return fill(term[0], env), fill(term[1], env)


def rewrite(term, pair, literal):
    first, second = pair
    if literal:
        return second if first == term else None
    env = {}
    if bind(first, term, env) and variables(second) <= env.keys():
        return fill(second, env)
    return None


def alter(term, ticket, delta, rank):
    leaves = [(path, value) for path, value in sites(term) if isinstance(value, int)]
    path, value = leaves[ticket % len(leaves)]
    return replace(term, path, (value + delta) % rank)
