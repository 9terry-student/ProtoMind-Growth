"""Auditable source-level factoring using exact candidate definitions."""
from functools import cache

from fkc007.readout import calls, tuple_key


def refactoring(candidate, symbol, constant=False):
    pattern = tuple_key(candidate)

    @cache
    def count(t):
        return calls(t)

    def fits(p, t, bindings):
        if isinstance(p, int):
            if p not in bindings:
                bindings[p] = t
            return bindings[p] == t
        return (not isinstance(t, int) and len(p) == len(t) and p[0] == t[0]
                and all(fits(x, y, bindings) for x, y in zip(p[1:], t[1:])))

    @cache
    def transform(t):
        if isinstance(t, int):
            return t
        rebuilt = (t[0], *(transform(c) for c in t[1:]))
        substitutions = {}
        if fits(pattern, t, substitutions):
            args = () if constant else tuple(transform(substitutions[i])
                                             for i in range(len(substitutions)))
            folded = (symbol, *args)
            if count(folded) < count(rebuilt):
                return folded
        return rebuilt

    return transform


def measure(corpus, transform, evaluate, charge):
    programs = gross = 0
    witness = None
    for fingerprint, term in corpus.items():
        reduced = transform(term)
        saved = calls(term) - calls(reduced)
        if saved > 0:
            if evaluate(reduced).tobytes() != fingerprint:
                raise ValueError("Refactored program changed its function")
            programs += 1
            gross += saved
            if witness is None:
                witness = {"original": term, "refactored": reduced, "savings": saved,
                           "function": fingerprint.hex()}
    return {"programs": programs, "gross": gross, "net": gross - charge, "witness": witness}
