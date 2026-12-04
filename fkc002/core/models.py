"""Imagined worlds: every algebra of a small size over the primitive signature.

PROVENANCE: HUMAN_SPECIFIED_PRIOR (finite model enumeration, as in Mace-style model
finders).  No domain knowledge: the candidate set is all operation tables of size n.

Use.  A model B of the agent's axioms E that violates an identity s = t certifies that
s = t is NOT a consequence of E (soundness of equational logic).  So a gap witnessed by
such a B is a certified theory gap even when completion does not terminate, and an
axiom with a model of the other axioms that violates it is certified independent.
Small models cannot certify completeness: a theory may be incomplete with every
countermodel large (e.g. Hall's 81-element non-medial distributive Steiner quasigroup).
"""
import numpy as np

from fkc001.core.bank import NV


class SmallModels:
    def __init__(self, bank, prims, n):
        """prims: list of (sym, arity).  Holds all n-element algebras of the signature."""
        self.b = bank
        self.n = n
        self.prims = prims
        sizes = [n ** (n ** a) for _, a in prims]
        self.N = int(np.prod(sizes))
        self.tables = {}
        idx = np.arange(self.N)
        div = 1
        for (sym, a), sz in zip(prims, sizes):
            code = (idx // div) % sz
            div *= sz
            cols = n ** a
            digits = np.empty((self.N, cols), dtype=np.int64)
            c = code.copy()
            for j in range(cols - 1, -1, -1):
                digits[:, j] = c % n
                c //= n
            self.tables[sym] = digits
        self.alive = np.ones(self.N, dtype=bool)

    def _assign(self, v):
        a = np.arange(self.n ** v)
        return [((a // self.n ** (v - 1 - i)) % self.n) for i in range(v)]

    def eval(self, t, v, rows, memo=None, proj=None):
        """Values of term t (primitive symbols only) in models `rows` on all n**v
        assignments: array (len(rows), n**v)."""
        if proj is None:
            proj = self._assign(v)
        if memo is None:
            memo = {}
        r = memo.get(t)
        if r is not None:
            return r
        b = self.b
        if t < NV:
            r = np.broadcast_to(proj[t], (len(rows), self.n ** v))
        else:
            tab = self.tables[b.sym[t]][rows]
            args = b.args[t]
            if not args:
                r = np.broadcast_to(tab[:, :1], (len(rows), self.n ** v))
            else:
                code = np.zeros((len(rows), self.n ** v), dtype=np.int64)
                for a in args:
                    code = code * self.n + self.eval(a, v, rows, memo, proj)
                r = np.take_along_axis(tab, code, axis=1)
        memo[t] = r
        return r

    def holds(self, l, r, rows):
        """Boolean mask over `rows`: does l = r hold in that model?"""
        v = max(self.b.var_order(l) + self.b.var_order(r) + [-1]) + 1
        v = max(v, 1)
        memo = {}
        proj = self._assign(v)
        return np.all(self.eval(l, v, rows, memo, proj) == self.eval(r, v, rows, memo, proj), axis=1)

    def models_of(self, eqs, rows=None):
        """Rows of all models satisfying every equation (primitive terms)."""
        if rows is None:
            rows = np.arange(self.N)
        for l, r in eqs:
            if len(rows) == 0:
                break
            rows = rows[self.holds(l, r, rows)]
        return rows

    def violation_profile(self, eqs, rows=None, max_viol=1):
        """For every model violating at most `max_viol` of the equations: the list of
        violated equation indices.  Models violating more are dropped early."""
        if rows is None:
            rows = np.arange(self.N)
        viol = {int(x): [] for x in rows}
        for i, (l, r) in enumerate(eqs):
            if not len(rows):
                break
            ok = self.holds(l, r, rows)
            keep = []
            for x, good in zip(rows.tolist(), ok.tolist()):
                if not good:
                    viol[x].append(i)
                    if len(viol[x]) > max_viol:
                        continue
                keep.append(x)
            rows = np.array(keep, dtype=np.int64)
        return {x: viol[x] for x in rows.tolist()}


def representative(bank, body, arity):
    """Body through which a concept is unfolded.  A nullary concept names a body that is
    constant in the algebra; it is read at the instance sending every variable to x0,
    which has its value in every model where that body is constant (constancy_law)."""
    if arity or not bank.vmask[body]:
        return body
    return bank.subst(body, {v: 0 for v in bank.var_order(body)})


def constancy_law(bank, body):
    """body(xs) = body(z, .., z) with z fresh: holds exactly in the models where body is
    constant (None for a closed body)."""
    vs = bank.var_order(body)
    if not vs:
        return None
    z = max(vs) + 1
    return body, bank.subst(body, {v: z for v in vs})


def unfold_concepts(bank, t, bodies, memo=None):
    """Expand every concept symbol through its definition (bodies: sym -> body term
    over x0..x(r-1)) so that the term mentions primitive symbols only."""
    if memo is None:
        memo = {}
    if t < NV:
        return t
    r = memo.get(t)
    if r is None:
        args = tuple(unfold_concepts(bank, a, bodies, memo) for a in bank.args[t])
        body = bodies.get(bank.sym[t])
        if body is None:
            r = bank.mk(bank.sym[t], args) if args != bank.args[t] else t
        else:
            r = unfold_concepts(bank, bank.subst(body, dict(enumerate(args))), bodies, memo)
        memo[t] = r
    return r
