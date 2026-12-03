"""Theory = set of verified laws used as ordered rewrite rules.

PROVENANCE of the mechanism: HUMAN_SPECIFIED_PRIOR (the logic of equality: substitution,
congruence, transitivity, realised as ordered rewriting).  The laws themselves are
CORE_GENERATED.

nf(t): rewrite t with every active law in either direction, applying an instance only
when it makes the term strictly smaller in the bank order.  Variables of the result
side that the matched side does not bind are instantiated with x0 (the least term),
which keeps every step an instance of a valid identity.  Rewriting terminates because
each step strictly decreases a monotone well-founded order.

Soundness: every law is semantically verified before it is added, so nf(s) == nf(t)
implies s = t holds in the algebra.  Completeness is not guaranteed and is what the
agent learns.
"""
from .bank import NV


class Law:
    __slots__ = ("idx", "lhs", "rhs", "nvars", "origin", "level", "epoch", "t",
                 "active", "removed_at", "uses", "kind", "demoted_at")

    def __init__(self, idx, lhs, rhs, nvars, origin, level, epoch, t, kind="axiom"):
        self.idx = idx
        self.lhs = lhs
        self.rhs = rhs
        self.nvars = nvars
        self.origin = origin
        self.level = level
        self.epoch = epoch
        self.t = t
        self.active = True
        self.removed_at = None
        self.uses = 0
        self.kind = kind          # axiom: not derivable from earlier axioms when added
        self.demoted_at = None    # lemma: derivable (compiled consequence)


class Theory:
    def __init__(self, bank):
        self.bank = bank
        self.laws = []
        self.sigs = {}          # (lhs, rhs) canonical -> law idx
        self.rules = {}         # sym -> list of (pattern, other, law idx)
        self.memo = {}
        self.version = 0
        self.nsteps = 0
        self._trace = None

    # ---------- maintenance ----------
    def _add_rules(self, law):
        for pat, oth in ((law.lhs, law.rhs), (law.rhs, law.lhs)):
            if pat < NV or pat == oth:
                continue
            self.rules.setdefault(self.bank.sym[pat], []).append((pat, oth, law.idx))

    def reindex(self):
        self.rules = {}
        for law in self.laws:
            if law.active:
                self._add_rules(law)
        self.memo.clear()
        self.version += 1

    def add(self, lhs, rhs, nvars, origin, level=-1, epoch=-1, t=0.0, kind="axiom"):
        sig = (lhs, rhs)
        if sig in self.sigs:
            law = self.laws[self.sigs[sig]]
            if not law.active:
                law.active = True
                law.removed_at = None
                self.reindex()
                return law
            return None
        law = Law(len(self.laws), lhs, rhs, nvars, origin, level, epoch, t, kind)
        self.laws.append(law)
        self.sigs[sig] = law.idx
        self._add_rules(law)
        self.memo.clear()
        self.version += 1
        return law

    def active(self):
        return [l for l in self.laws if l.active]

    def axioms(self):
        return [l for l in self.laws if l.active and l.kind == "axiom"]

    # ---------- rewriting ----------
    def _match(self, p, t, b):
        if p < NV:
            bt = b.get(p)
            if bt is None:
                b[p] = t
                return True
            return bt == t
        bank = self.bank
        if t < NV or bank.sym[p] != bank.sym[t]:
            return False
        for pa, ta in zip(bank.args[p], bank.args[t]):
            if not self._match(pa, ta, b):
                return False
        return True

    def _inst(self, p, b):
        if p < NV:
            return b.get(p, 0)
        bank = self.bank
        return bank.mk(bank.sym[p], tuple(self._inst(a, b) for a in bank.args[p]))

    def root_step(self, u, exclude=-1):
        """Smallest strictly smaller term reachable from u by one root rewrite, or None."""
        bank = self.bank
        rules = self.rules.get(bank.sym[u])
        if not rules:
            return None
        best = None
        bestli = -1
        bestkey = bank.key[u]
        for pat, oth, li in rules:
            if li == exclude:
                continue
            b = {}
            if self._match(pat, u, b):
                cand = self._inst(oth, b)
                ck = bank.key[cand]
                if ck < bestkey:
                    best = cand
                    bestkey = ck
                    bestli = li
        if best is not None:
            self.laws[bestli].uses += 1
            if self._trace is not None:
                self._trace.add(bestli)
        return best

    def nf(self, t, exclude=-1, memo=None):
        if t < NV:
            return t
        if memo is None:
            memo = self.memo
        r = memo.get(t)
        if r is not None:
            return r
        bank = self.bank
        cur = t
        while True:
            args = bank.args[cur]
            if args:
                na = tuple([a if a < NV else self.nf(a, exclude, memo) for a in args])
                if na != args:
                    cur = bank.mk(bank.sym[cur], na)
            nxt = self.root_step(cur, exclude)
            if nxt is None:
                break
            self.nsteps += 1
            cur = nxt
            if cur < NV:
                break
        memo[t] = cur
        return cur

    def trace_nf(self, t):
        """Normal form plus the set of laws used, computed without the shared memo."""
        self._trace = set()
        try:
            r = self.nf(t, -1, {})
            return r, self._trace
        finally:
            self._trace = None

    def derives(self, l, r):
        return self.nf(l) == self.nf(r)

    # ---------- consolidation ----------
    def consolidate(self, facts, extra_check=64, rng=None, protected=("def",), budget_check=None):
        """Remove laws that the rest of the theory still derives.
        facts: list of [a, b, used_law_set].  A law L is removed only if (1) its two sides
        have equal normal forms without L and (2) every fact whose recorded derivation used
        L, plus a random sample of other facts, stays explained without L.
        Returns the list of removed law indices."""
        removed = []
        cands = [l for l in self.laws if l.active and l.origin not in protected]
        cands.sort(key=lambda l: (self.bank.key[l.lhs], self.bank.key[l.rhs]), reverse=True)
        for law in cands:
            if budget_check is not None and budget_check():
                break
            memo = {}
            ex = law.idx
            if self.nf(law.lhs, ex, memo) != self.nf(law.rhs, ex, memo):
                continue
            rel = [f for f in facts if ex in f[2]]
            if rng is not None and facts and extra_check:
                for q in rng.integers(0, len(facts), size=min(extra_check, len(facts))):
                    rel.append(facts[int(q)])
            if all(self.nf(f[0], ex, memo) == self.nf(f[1], ex, memo) for f in rel):
                law.active = False
                removed.append(ex)
                self.reindex()
                for f in facts:
                    if ex in f[2]:
                        ra, ta = self.trace_nf(f[0])
                        rb, tb = self.trace_nf(f[1])
                        f[2] = ta | tb
        return removed
