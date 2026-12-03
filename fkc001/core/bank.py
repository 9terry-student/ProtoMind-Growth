"""Hash-consed term bank and the term order.

PROVENANCE: HUMAN_SPECIFIED_PRIOR (representation only; encodes no domain knowledge).

A term is an int id.  Ids 0..NV-1 are variables x0..x{NV-1}.  Every other id is an
application node (sym, args).  Equal terms have equal ids, so term equality is int equality.

Term order (used to orient laws): weight (number of tokens), then the root symbol, then
the arguments left to right.  Variables are smaller than every symbol.  This is a
Knuth-Bendix-style order with unit weights in which variables are treated as constants.
It is total, well founded on terms over finitely many symbols and variables, and
monotone (replacing a subterm by a smaller one makes the whole term smaller), so ordered
rewriting with it always terminates.
"""
import sys

sys.setrecursionlimit(20000)

NV = 64


class Bank:
    def __init__(self):
        self.sym = [-1] * NV
        self.args = [()] * NV
        self.size = [0] * NV          # number of operator nodes
        self.weight = [1] * NV        # number of tokens
        self.key = [(1, i - NV) for i in range(NV)]
        self.vmask = [1 << i for i in range(NV)]
        self.index = {}
        self.arity = {}
        self.names = {}

    def add_sym(self, sym, arity, name):
        self.arity[sym] = arity
        self.names[sym] = name

    def mk(self, sym, args):
        k = (sym, args)
        i = self.index.get(k)
        if i is None:
            i = len(self.sym)
            sz = 1
            w = 1
            vm = 0
            for a in args:
                sz += self.size[a]
                w += self.weight[a]
                vm |= self.vmask[a]
            self.sym.append(sym)
            self.args.append(args)
            self.size.append(sz)
            self.weight.append(w)
            self.vmask.append(vm)
            self.key.append((w, sym) + tuple(self.key[a] for a in args))
            self.index[k] = i
        return i

    # ---------- utilities ----------
    def var_order(self, t, out=None):
        if out is None:
            out = []
        if t < NV:
            if t not in out:
                out.append(t)
        else:
            for a in self.args[t]:
                self.var_order(a, out)
        return out

    def nvars(self, t):
        return bin(self.vmask[t]).count("1")

    def subst(self, t, sigma, memo=None):
        if memo is None:
            memo = {}
        if t < NV:
            return sigma.get(t, t)
        r = memo.get(t)
        if r is not None:
            return r
        args = self.args[t]
        na = tuple(self.subst(a, sigma, memo) for a in args)
        r = t if na == args else self.mk(self.sym[t], na)
        memo[t] = r
        return r

    def replace(self, t, u, z, memo=None):
        """Replace every occurrence of subterm u in t by z."""
        if t == u:
            return z
        if t < NV:
            return t
        if memo is None:
            memo = {}
        r = memo.get(t)
        if r is not None:
            return r
        args = self.args[t]
        na = tuple(self.replace(a, u, z, memo) for a in args)
        r = t if na == args else self.mk(self.sym[t], na)
        memo[t] = r
        return r

    def subterms(self, t, out=None):
        """Distinct non-variable subterms (including t)."""
        if out is None:
            out = set()
        if t >= NV and t not in out:
            out.add(t)
            for a in self.args[t]:
                self.subterms(a, out)
        return out

    def occurrences(self, t, out=None):
        """Non-variable subterm occurrences with multiplicity (preorder)."""
        if out is None:
            out = []
        if t >= NV:
            out.append(t)
            for a in self.args[t]:
                self.occurrences(a, out)
        return out

    def occurs(self, u, t):
        if t == u:
            return True
        if t < NV:
            return False
        return any(self.occurs(u, a) for a in self.args[t])

    def var_paths(self, t, v, path=(), out=None):
        if out is None:
            out = []
        if t < NV:
            if t == v:
                out.append(path)
        else:
            for i, a in enumerate(self.args[t]):
                self.var_paths(a, v, path + (i,), out)
        return out

    def replace_at(self, t, path, z):
        if not path:
            return z
        args = list(self.args[t])
        args[path[0]] = self.replace_at(args[path[0]], path[1:], z)
        return self.mk(self.sym[t], tuple(args))

    def depth(self, t):
        if t < NV:
            return 0
        return 1 + max((self.depth(a) for a in self.args[t]), default=0)

    # ---------- canonical law form ----------
    def rename_first_occurrence(self, l, r):
        order = self.var_order(l)
        self.var_order(r, order)
        sigma = {v: i for i, v in enumerate(order)}
        return self.subst(l, sigma), self.subst(r, sigma), len(order)

    def canonical_law(self, l, r):
        """Canonical representative of the unordered alpha-class of l = r.
        Returns (big, small, nvars) with key(big) >= key(small)."""
        c1 = self.rename_first_occurrence(l, r)
        c2 = self.rename_first_occurrence(r, l)
        cands = []
        for a, b, n in (c1, c2):
            if self.key[a] < self.key[b]:
                a, b = b, a
            cands.append((self.key[a], self.key[b], a, b, n))
        best = max(cands)
        return best[2], best[3], best[4]

    # ---------- serialization ----------
    def to_nested(self, t):
        if t < NV:
            return t
        return [self.sym[t]] + [self.to_nested(a) for a in self.args[t]]

    def from_nested(self, x):
        if isinstance(x, int):
            return x
        return self.mk(x[0], tuple(self.from_nested(a) for a in x[1:]))

    def show(self, t):
        if t < NV:
            return "xyzuvwabcdefgh"[t] if t < 14 else f"x{t}"
        name = self.names.get(self.sym[t], f"s{self.sym[t]}")
        args = self.args[t]
        if not args:
            return name
        return name + "(" + ",".join(self.show(a) for a in args) + ")"
