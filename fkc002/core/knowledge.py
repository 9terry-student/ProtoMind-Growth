"""Knowledge of the FKC-002 agent: theory, inference procedure, bridge memory.

PROVENANCE: mechanism HUMAN_SPECIFIED_PRIOR; every stored equation CORE_GENERATED.

E  axioms induced from the agent's own gaps.  An axiom later proved from the other
   axioms is demoted (kept as a recorded lemma, no longer independent knowledge).
R  ordered completion of E (fkc002.core.completion).  R COMPLETE = ground convergent:
   normal forms decide every consequence of E at every arity.
M  decision memory, never counted as theory.  origin "bridge": instances of an axiom of
   E that completion has not absorbed yet, added so that normal forms close the gap that
   produced the axiom (derivable from E).  origin "memory": verified laws not known to
   follow from E (unresolved laws of a level diagnosed MEMORIZING, or instances whose
   generalisation did not enter E).
U  unfolded concepts: concept symbols expanded through their definitions before
   normalisation (the concept stays a construction tool outside the reasoning language).

nf(t) = fixed point of R- and M-normalisation of expand_U(t).
"""
from fkc001.core.bank import NV
from fkc001.core.theory import Theory

from .completion import Completion


class Axiom:
    __slots__ = ("idx", "l", "r", "nvars", "origin", "level", "t", "gap", "kind", "demoted_at",
                 "cert", "indep")

    def __init__(self, idx, l, r, nvars, origin, level, t, gap):
        self.idx = idx
        self.l = l
        self.r = r
        self.nvars = nvars
        self.origin = origin      # gen | inst | def | schema | library
        self.level = level
        self.t = t
        self.gap = gap            # kind of the gap that produced it (see Agent.root_law)
        self.kind = "axiom"       # axiom | lemma (demoted: proved from the other axioms)
        self.demoted_at = None
        self.cert = False         # it eliminated a small model of the earlier axioms
        self.indep = False        # last compaction: a small model of all others violates it


class KB:
    def __init__(self, bank, max_weight=23, gj_max_vars=5, reduce_every=8):
        self.bank = bank
        self.cmp = Completion(bank, max_weight=max_weight, gj_max_vars=gj_max_vars,
                              reduce_every=reduce_every)
        self.mem = Theory(bank)
        self.laws = []            # Axiom records in arrival order
        self.sigs = {}
        self.unfold = {}          # concept sym -> body over x0..x(r-1)
        self._exp = {}
        self._memo = {}
        self._mver = None
        self.gen = 0              # completion generation (restarts), keeps versions monotone

    # ---------------- state ----------------
    @property
    def version(self):
        return (self.gen, self.cmp.version, self.mem.version, len(self.unfold))

    def fresh_completion(self, budget_s):
        """Complete the current axioms from scratch (all at once) instead of along the
        order in which they were learned."""
        c = Completion(self.bank, max_weight=self.cmp.max_weight, gj_max_vars=self.cmp.gj_max_vars,
                       reduce_every=self.cmp.reduce_every)
        for a in self.laws:
            c.add_axiom(a.l, a.r, a.idx)
        c.run(budget_s=budget_s)
        return c

    def install(self, c):
        self.cmp = c
        self.gen += 1

    def axioms(self):
        return [a for a in self.laws if a.kind == "axiom"]

    def independent(self):
        return [a for a in self.laws if a.kind == "axiom" and a.origin != "def"]

    # ---------------- normal forms ----------------
    def expand(self, t):
        if t < NV or not self.unfold:
            return t
        r = self._exp.get(t)
        if r is None:
            b = self.bank
            args = tuple(self.expand(a) for a in b.args[t])
            body = self.unfold.get(b.sym[t])
            if body is None:
                r = b.mk(b.sym[t], args) if args != b.args[t] else t
            else:
                r = self.expand(b.subst(body, dict(enumerate(args))))
            self._exp[t] = r
        return r

    def nf(self, t):
        v = self.version
        if v != self._mver:
            self._memo = {}
            self._mver = v
        r = self._memo.get(t)
        if r is not None:
            return r
        cur = self.expand(t)
        rth = self.cmp.th
        while True:
            a = rth.nf(cur)
            c = self.mem.nf(a) if self.mem.laws else a
            if c == a:
                break
            cur = c
        self._memo[t] = a
        return a

    # ---------------- updates ----------------
    def add_axiom(self, l, r, nvars, origin, level, t, gap):
        sig = (l, r)
        if sig in self.sigs:
            return None
        a = Axiom(len(self.laws), l, r, nvars, origin, level, t, gap)
        self.laws.append(a)
        self.sigs[sig] = a.idx
        self.cmp.add_axiom(l, r, a.idx)
        return a

    def add_bridge(self, l, r, nvars, origin):
        return self.mem.add(l, r, nvars, origin, kind="lemma")

    def prune_bridges(self):
        """Drop bridge lemmas that R alone now joins."""
        dead = 0
        for law in self.mem.laws:
            if law.active and self.cmp.th.nf(law.lhs) == self.cmp.th.nf(law.rhs):
                law.active = False
                dead += 1
        if dead:
            self.mem.reindex()
        return dead

    def n_bridges(self, origin=None):
        return sum(1 for law in self.mem.laws if law.active and origin in (None, law.origin))
