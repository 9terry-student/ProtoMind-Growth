"""Induce, certify, and execute exact distribution recurrences."""
from collections import Counter
from fractions import Fraction


def weights(edges):
    return [Counter(row) for row in edges]


def advance(dist, operator):
    out = [0] * len(operator)
    for count, row in zip(dist, operator, strict=True):
        if count:
            for dest, times in row.items():
                out[dest] += count * times
    return out


def observed(dist, profiles):
    by_profile = Counter()
    for count, profile in zip(dist, profiles, strict=True):
        by_profile[tuple(map(tuple, profile))] += count
    return by_profile


def induce(edges, cap):
    operator = weights(edges)
    dist = [1] + [0] * (len(edges) - 1)
    states, basis = [], []
    arithmetic = 0
    for order in range(cap + 1):
        reduced = list(map(Fraction, dist))
        history = [Fraction(0)] * order + [Fraction(1)]
        for pivot, direction, combination in basis:
            factor = reduced[pivot]
            if factor:
                reduced = [a - factor * b for a, b in zip(reduced, direction, strict=True)]
                for i, val in enumerate(combination):
                    history[i] -= factor * val
                arithmetic += len(direction) + len(combination)
        pivot = next((i for i, value in enumerate(reduced) if value), None)
        if pivot is None:
            coefficients = [-n for n in history[:-1]]
            if any(n.denominator != 1 for n in coefficients):
                raise ValueError("The monic minimal relation of an integer matrix must be integral")
            return {"status": "certified", "coefficients": list(map(int, coefficients)),
                    "initial": states, "dependency": dist, "pivots": [q[0] for q in basis],
                    "elimination_entries": arithmetic}
        base = reduced[pivot]
        basis.append((pivot, [a / base for a in reduced], [a / base for a in history]))
        states.append(dist)
        dist = advance(dist, operator)
    return {"status": "cutoff", "terms": len(states), "elimination_entries": arithmetic}


def power_coefficients(degree, coefficients):
    """Find the residual of x ** degree modulo the certified monic polynomial."""
    order = len(coefficients)

    def multiply(a, b):
        tmp = [0] * (2 * order - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    if y:
                        tmp[i + j] += x * y
        for i in range(len(tmp) - 1, order - 1, -1):
            if tmp[i]:
                for j, c in enumerate(coefficients):
                    if c:
                        tmp[i - order + j] += tmp[i] * c
        return tmp[:order]

    result = [1] + [0] * (order - 1)
    base = [0, 1] + [0] * (order - 2) if order > 1 else coefficients[:]
    while degree:
        if degree & 1:
            result = multiply(result, base)
        degree >>= 1
        if degree:
            base = multiply(base, base)
    return result


def predict(degree, law, profiles):
    coefs = power_coefficients(degree, law["coefficients"])
    dist = [sum(c * x for c, x in zip(coefs, column, strict=True))
            for column in zip(*law["initial"], strict=True)]
    return [[profile, format(n, "x")] for profile, n in sorted(observed(dist, profiles).items())]


def propagate(edges, profiles, lengths):
    dist = [1] + [0] * (len(edges) - 1)
    op = weights(edges)
    output = {}
    for n in range(max(lengths) + 1):
        if n in lengths:
            output[str(n)] = [[p, format(c, "x")] for p, c in sorted(observed(dist, profiles).items())]
        if n < max(lengths):
            dist = advance(dist, op)
    return output


def matrix_counts(edges, profiles, lengths):
    largest = max(lengths)
    levels = [weights(edges)]
    for _ in range(1, largest.bit_length()):
        matrix = levels[-1]
        next_rows = []
        for row in matrix:
            result = Counter()
            for middle, factor in row.items():
                for dest, number in matrix[middle].items():
                    result[dest] += factor * number
            next_rows.append(result)
        levels.append(next_rows)
    output = {}
    for n in lengths:
        dist = [1] + [0] * (len(edges) - 1)
        for i, matrix in enumerate(levels):
            if n >> i & 1:
                dist = advance(dist, matrix)
        output[str(n)] = [[p, format(c, "x")] for p, c in sorted(observed(dist, profiles).items())]
    return output
