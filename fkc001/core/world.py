"""The initial foundation: an executable finite algebra.

PROVENANCE: HUMAN_SPECIFIED_PRIOR.
The human supplies a carrier {0..k-1} and one or more primitive operations, each given
only as an executable table.  No law, axiom, named concept or example term is supplied.
`Evaluator` is the execution mechanism: it runs a term on every assignment of m
variables and returns the value vector (length k**m).
"""
import numpy as np

from .bank import NV


class World:
    def __init__(self, k, prims):
        """prims: list of (name, arity, table) where table has k**arity entries
        (nested lists or array, row-major in the arguments)."""
        self.k = k
        self.ops = {}
        self.prims = []
        for sym, (name, arity, table) in enumerate(prims):
            flat = np.asarray(table, dtype=np.uint8).reshape(-1)
            assert flat.size == k ** arity, (name, flat.size)
            self.ops[sym] = (arity, flat)
            self.prims.append((sym, name, arity))

    def add_op(self, sym, arity, flat):
        self.ops[sym] = (arity, np.asarray(flat, dtype=np.uint8).reshape(-1))


class Evaluator:
    CACHE_MAX = 600_000

    def __init__(self, world, bank, m):
        self.w = world
        self.b = bank
        self.m = m
        k = world.k
        self.k = k
        self.N = k ** m
        a = np.arange(self.N)
        self.proj = [((a // k ** (m - 1 - i)) % k).astype(np.uint8) for i in range(m)]
        self.cache = {}
        self.nevals = 0

    def ev(self, t):
        if t < NV:
            return self.proj[t]
        c = self.cache.get(t)
        if c is not None:
            return c
        b = self.b
        ar, tab = self.w.ops[b.sym[t]]
        args = b.args[t]
        if ar == 0:
            res = np.full(self.N, tab[0], dtype=np.uint8)
        elif ar == 1:
            res = tab[self.ev(args[0])]
        elif ar == 2:
            res = tab[self.ev(args[0]).astype(np.intp) * self.k + self.ev(args[1])]
        else:
            idx = self.ev(args[0]).astype(np.intp)
            for a in args[1:]:
                idx = idx * self.k + self.ev(a)
            res = tab[idx]
        if len(self.cache) > self.CACHE_MAX:
            self.cache.clear()
        self.cache[t] = res
        self.nevals += 1
        return res
