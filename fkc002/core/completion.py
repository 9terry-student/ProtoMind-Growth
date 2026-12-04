"""Unfailing (ordered) Knuth-Bendix completion.

PROVENANCE: HUMAN_SPECIFIED_PRIOR (inference machinery: equational logic realised as
ordered completion, Bachmair-Dershowitz-Plaisted 1989).  It holds no domain knowledge:
its inputs are the agent's own axioms and every equation it produces is a deductive
consequence of them, valid in every model of the axioms.

Order.  Knuth-Bendix order with unit weights, precedence = symbol id, lexicographic
status.  On ground terms (variables read as constants x0 < x1 < ... below every symbol)
it is exactly Bank.key, the order of the ground normaliser (fkc001 Theory.nf).

Certificate.  When the passive queue and the deferred set are both empty, every ordered
critical pair of the active set has been joined or subsumed, so ordered rewriting with
the active set is ground convergent over the signature extended with any constants:
for terms s, t of any arity (variables read as constants), Axioms |- s = t iff
nf(s) == nf(t).  If deferred equations remain (over the weight or variable bound) the
procedure is only a sound semi-decision.
"""
import heapq
import time
from collections import Counter

from fkc001.core.bank import NV
from fkc001.core.theory import Theory

OFF = 32          # rename-apart offset; every stored equation has fewer than OFF variables
MIN = NV - 1      # in ground-joinability tests: the least ground term (x0), never a variable


class Eq:
    __slots__ = ("id", "l", "r", "rule", "alive", "parents", "law", "t")

    def __init__(self, id_, l, r, rule, parents, t):
        self.id = id_
        self.l = l
        self.r = r
        self.rule = rule          # True: oriented l -> r (l > r); False: unorientable equation
        self.alive = True
        self.parents = parents
        self.law = None
        self.t = t


class Completion:
    def __init__(self, bank, max_weight=23, gj_max_vars=5, reduce_every=8):
        self.b = bank
        self.max_weight = max_weight
        self.gj_max_vars = gj_max_vars
        self.reduce_every = reduce_every
        self.th = Theory(bank)            # ground ordered rewriting with the active set
        self.eqs = []
        self.index = {}                   # root sym -> [(pattern, other, eq, oriented)]
        self.passive = []
        self.seen = set()
        self.deferred = []
        self.seq = 0
        self.version = 0
        self.inputs = []                  # (l, r, tag) axioms in arrival order
        self._gt = {}
        self._vc = {}
        self._nf = {}
        self._pos = {}
        self.stats = Counter()
        self.cpu = 0.0
        self.certifiable = True           # False after restoring an unfinished state

    # ------------------------------------------------------------------ order
    def vc(self, t):
        r = self._vc.get(t)
        if r is None:
            if t < NV:
                r = {t: 1}
            else:
                r = {}
                for a in self.b.args[t]:
                    for v, c in self.vc(a).items():
                        r[v] = r.get(v, 0) + c
            self._vc[t] = r
        return r

    def gt(self, s, t):
        """s >_KBO t on terms with variables."""
        if s == t or s < NV:
            return False
        b = self.b
        if t < NV:
            return bool(b.vmask[s] >> t & 1)
        key = (s, t)
        r = self._gt.get(key)
        if r is not None:
            return r
        ws, wt = b.weight[s], b.weight[t]
        if ws < wt:
            r = False
        else:
            cs = self.vc(s)
            if any(cs.get(v, 0) < c for v, c in self.vc(t).items()):
                r = False
            elif ws > wt:
                r = True
            elif b.sym[s] != b.sym[t]:
                r = b.sym[s] > b.sym[t]
            else:
                r = False
                for x, y in zip(b.args[s], b.args[t]):
                    if x != y:
                        r = self.gt(x, y)
                        break
        self._gt[key] = r
        return r

    def gt_c(self, s, t, rank, memo):
        """KBO under the constraint that distinct variables are ordered by rank.  Same
        definition as gt except that two distinct variables compare by rank and MIN is
        the least ground constant (weight 1, below every variable instance); for every
        ground substitution respecting the ranks, gt_c(s, t) implies s.sigma > t.sigma."""
        if s == t or s == MIN:
            return False
        if t == MIN:
            return True
        if s < NV:
            return t < NV and rank[s] > rank[t]
        b = self.b
        if t < NV:
            return bool(b.vmask[s] >> t & 1)
        key = (s, t)
        r = memo.get(key)
        if r is not None:
            return r
        ws, wt = b.weight[s], b.weight[t]
        if ws < wt:
            r = False
        else:
            cs = self.vc(s)
            if any(cs.get(v, 0) < c for v, c in self.vc(t).items() if v != MIN):
                r = False
            elif ws > wt:
                r = True
            elif b.sym[s] != b.sym[t]:
                r = b.sym[s] > b.sym[t]
            else:
                r = False
                for x, y in zip(b.args[s], b.args[t]):
                    if x != y:
                        r = self.gt_c(x, y, rank, memo)
                        break
        memo[key] = r
        return r

    # ------------------------------------------------------------------ terms
    def match(self, p, t, bind):
        if p < NV:
            v = bind.get(p)
            if v is None:
                bind[p] = t
                return True
            return v == t
        b = self.b
        if t < NV or b.sym[p] != b.sym[t]:
            return False
        for x, y in zip(b.args[p], b.args[t]):
            if not self.match(x, y, bind):
                return False
        return True

    def inst(self, p, bind):
        if p < NV:
            return bind[p]
        b = self.b
        return b.mk(b.sym[p], tuple(self.inst(a, bind) for a in b.args[p]))

    def _walk(self, t, sub):
        while t < NV and t in sub:
            t = sub[t]
        return t

    def _occurs(self, v, t, sub):
        t = self._walk(t, sub)
        if t == v:
            return True
        if t < NV:
            return False
        return any(self._occurs(v, a, sub) for a in self.b.args[t])

    def unify(self, s, t):
        b = self.b
        sub = {}
        stack = [(s, t)]
        while stack:
            x, y = stack.pop()
            x = self._walk(x, sub)
            y = self._walk(y, sub)
            if x == y:
                continue
            if x < NV:
                if self._occurs(x, y, sub):
                    return None
                sub[x] = y
            elif y < NV:
                if self._occurs(y, x, sub):
                    return None
                sub[y] = x
            elif b.sym[x] != b.sym[y]:
                return None
            else:
                stack.extend(zip(b.args[x], b.args[y]))
        return sub

    def resolve(self, t, sub, memo):
        if t < NV:
            u = sub.get(t)
            return t if u is None else self.resolve(u, sub, memo)
        r = memo.get(t)
        if r is None:
            b = self.b
            args = b.args[t]
            na = tuple(self.resolve(a, sub, memo) for a in args)
            r = t if na == args else b.mk(b.sym[t], na)
            memo[t] = r
        return r

    def positions(self, t):
        r = self._pos.get(t)
        if r is None:
            r = []
            stack = [((), t)]
            b = self.b
            while stack:
                p, u = stack.pop()
                if u >= NV:
                    r.append((p, u))
                    for i, a in enumerate(b.args[u]):
                        stack.append((p + (i,), a))
            self._pos[t] = r
        return r

    def shift(self, t):
        return self.b.subst(t, {v: v + OFF for v in range(OFF)})

    # ------------------------------------------------------------------ rewriting
    def _apply(self, t, pat, oth, oriented):
        bind = {}
        if not self.match(pat, t, bind):
            return None
        if oriented:
            return self.inst(oth, bind)
        if self.b.vmask[oth] & ~self.b.vmask[pat]:
            return None
        c = self.inst(oth, bind)
        return c if self.gt(t, c) else None

    def _root(self, t):
        for pat, oth, eq, oriented in self.index.get(self.b.sym[t], ()):
            if eq.alive:
                c = self._apply(t, pat, oth, oriented)
                if c is not None:
                    return c
        return None

    def nf(self, t):
        """Normal form under non-ground ordered rewriting with the active set."""
        if t < NV:
            return t
        r = self._nf.get(t)
        if r is not None:
            return r
        b = self.b
        cur = t
        while True:
            if cur < NV:
                break
            args = b.args[cur]
            na = tuple(self.nf(a) for a in args)
            if na != args:
                cur = b.mk(b.sym[cur], na)
            nxt = self._root(cur)
            if nxt is None:
                break
            cur = nxt
        self._nf[t] = cur
        return cur

    def _nf_c(self, t, rank, gmemo, nmemo, exclude=None):
        """Ordered rewriting where equations may also use the variable-rank constraint."""
        if t < NV:
            return t
        r = nmemo.get(t)
        if r is not None:
            return r
        b = self.b
        cur = t
        while cur >= NV:
            args = b.args[cur]
            na = tuple(self._nf_c(a, rank, gmemo, nmemo, exclude) for a in args)
            if na != args:
                cur = b.mk(b.sym[cur], na)
            nxt = None
            for pat, oth, eq, oriented in self.index.get(b.sym[cur], ()):
                if not eq.alive or eq is exclude:
                    continue
                bind = {}
                if not self.match(pat, cur, bind):
                    continue
                if oriented:
                    nxt = self.inst(oth, bind)
                    break
                extra = b.vmask[oth] & ~b.vmask[pat]
                if extra:
                    for v in range(OFF):
                        if extra >> v & 1:
                            bind[v] = MIN
                c = self.inst(oth, bind)
                if self.gt_c(cur, c, rank, gmemo):
                    nxt = c
                    break
            if nxt is None:
                break
            cur = nxt
        nmemo[t] = cur
        return cur

    def ground_joinable(self, s, t, exclude=None):
        """Sound test that every ground instance of s = t is joinable (Martin-Nipkow):
        for every ordering of the variables (ties allowed, by merging variables), the
        two sides must reach the same normal form under rank-constrained rewriting
        (without the equation `exclude`).  The least ground term MIN takes the lowest
        block, so variables instantiated by it and extra-variable steps are covered."""
        b = self.b
        vs = b.var_order(s)
        b.var_order(t, vs)
        if not vs or len(vs) > self.gj_max_vars:
            return False
        cases = [op for op in _ordered_partitions(vs + [MIN]) if MIN in op[0]]
        cases.sort(key=len, reverse=True)
        for blocks in cases:
            sub = {}
            rank = {}
            for i, blk in enumerate(blocks):
                rep = MIN if MIN in blk else blk[0]
                for v in blk:
                    sub[v] = rep
                rank[rep] = i
            s2 = b.subst(s, sub)
            t2 = b.subst(t, sub)
            gmemo, nmemo = {}, {}
            if (self._nf_c(s2, rank, gmemo, nmemo, exclude)
                    != self._nf_c(t2, rank, gmemo, nmemo, exclude)):
                return False
        return True

    def _reduce_active(self):
        """Delete active equations that the rest of the active set joins on every ground
        instance (they became redundant after later equations were added)."""
        killed = 0
        for a in self.eqs:
            if a.alive and self.ground_joinable(a.l, a.r, exclude=a):
                self._kill(a)
                killed += 1
        if killed:
            self.th.reindex()
            self._changed()
            self.index = {}
            for a in self.eqs:
                if a.alive:
                    self._index_eq(a)
            self.stats["redundant_active"] += killed

    def _reducible_by(self, t, eq):
        dirs = [(eq.l, eq.r)] if eq.rule else [(eq.l, eq.r), (eq.r, eq.l)]
        for _, u in self.positions(t):
            for pat, oth in dirs:
                if pat >= NV and self._apply(u, pat, oth, eq.rule) is not None:
                    return True
        return False

    # ------------------------------------------------------------------ queue
    def _canon(self, s, t):
        """Canonical representative of the unordered alpha-class of s = t."""
        b = self.b
        s1, t1, n = b.rename_first_occurrence(s, t)
        s2, t2, _ = b.rename_first_occurrence(t, s)
        a, c = (s1, t1) if (b.key[s1], b.key[t1]) >= (b.key[s2], b.key[t2]) else (s2, t2)
        return a, c, n

    def push(self, s, t, parents, force=False):
        """force: re-queue an equation removed by interreduction even if it was seen."""
        if s == t:
            return
        a, c, n = self._canon(s, t)
        if (a, c) in self.seen and not force:
            self.stats["dup"] += 1
            return
        self.seen.add((a, c))
        if n >= OFF:
            self.deferred.append((a, c, parents))
            self.stats["deferred_vars"] += 1
            return
        self.seq += 1
        b = self.b
        heapq.heappush(self.passive, (b.weight[a] + b.weight[c], self.seq, a, c, parents))

    def add_axiom(self, l, r, tag):
        self.inputs.append((l, r, tag))
        self.push(l, r, ("ax", tag))

    # ------------------------------------------------------------------ inference
    def _subsumed(self, s, t):
        b = self.b
        while True:
            for root in {b.sym[s] if s >= NV else None, b.sym[t] if t >= NV else None}:
                for pat, oth, eq, oriented in self.index.get(root, ()):
                    if not eq.alive:
                        continue
                    for x, y in ((s, t), (t, s)):
                        bind = {}
                        if self.match(pat, x, bind) and self.match(oth, y, bind):
                            return True
            if s < NV or t < NV or b.sym[s] != b.sym[t]:
                return False
            diff = [(x, y) for x, y in zip(b.args[s], b.args[t]) if x != y]
            if len(diff) != 1:
                return False
            s, t = diff[0]

    def _index_eq(self, e):
        if e.rule:
            entries = [(e.l, e.r, True)]
        else:
            entries = [(e.l, e.r, False), (e.r, e.l, False)]
        for pat, oth, oriented in entries:
            if pat >= NV:
                self.index.setdefault(self.b.sym[pat], []).append((pat, oth, e, oriented))

    def _activate(self, l, r, rule, parents):
        law_idx = self.th.sigs.get((l, r))
        if law_idx is not None and self.th.laws[law_idx].active:
            for a in self.eqs:
                if a.alive and a.law is self.th.laws[law_idx]:
                    return a
        e = Eq(len(self.eqs), l, r, rule, parents, self.cpu)
        self.eqs.append(e)
        self._index_eq(e)
        n = len(set(self.b.var_order(l)) | set(self.b.var_order(r)))
        e.law = self.th.add(l, r, n, "completion", kind="lemma")
        self._changed()
        return e

    def _kill(self, e):
        e.alive = False
        if e.law is not None:
            e.law.active = False
        self.stats["killed"] += 1

    def _changed(self):
        self.version += 1
        self._nf = {}

    def _interreduce(self, e):
        killed = False
        for a in self.eqs:
            if not a.alive or a is e:
                continue
            if self._reducible_by(a.l, e) or (not a.rule and self._reducible_by(a.r, e)):
                self._kill(a)
                killed = True
                self.push(a.l, a.r, a.parents, force=True)
            elif a.rule and self._reducible_by(a.r, e):
                self._kill(a)
                killed = True
                self._activate(a.l, self.nf(a.r), True, a.parents)
                self.stats["composed"] += 1
        if killed:
            self.th.reindex()
            self._changed()
            self.index = {}
            for a in self.eqs:
                if a.alive:
                    self._index_eq(a)

    def _dirs(self, e):
        out = [(e.l, e.r, e.rule)]
        if not e.rule:
            out.append((e.r, e.l, False))
        return [d for d in out if d[0] >= NV]

    def _cps(self, e):
        b = self.b
        n = 0
        for a in self.eqs:
            if not a.alive:
                continue
            pairs = [(e, a)] if a is e else [(e, a), (a, e)]
            for inner, outer in pairs:
                for l1, r1, o1 in self._dirs(inner):
                    l1s, r1s = self.shift(l1), self.shift(r1)
                    for l2, r2, o2 in self._dirs(outer):
                        trivial_root = (inner is outer and l1 == l2
                                        and not b.vmask[r1] & ~b.vmask[l1])
                        for p, u in self.positions(l2):
                            if not p and trivial_root:
                                continue
                            if b.sym[u] != b.sym[l1s]:
                                continue
                            sub = self.unify(u, l1s)
                            if sub is None:
                                continue
                            memo = {}
                            L1 = self.resolve(l1s, sub, memo)
                            R1 = self.resolve(r1s, sub, memo)
                            if not o1 and (R1 == L1 or self.gt(R1, L1)):
                                continue
                            L2 = self.resolve(l2, sub, memo)
                            R2 = self.resolve(r2, sub, memo)
                            if not o2 and (R2 == L2 or self.gt(R2, L2)):
                                continue
                            self.push(R2, b.replace_at(L2, p, R1), (inner.id, outer.id))
                            n += 1
        self.stats["cps"] += n

    def step(self):
        _, _, s, t, parents = heapq.heappop(self.passive)
        s = self.nf(s)
        t = self.nf(t)
        if s == t:
            self.stats["joined"] += 1
            return
        if self._subsumed(s, t):
            self.stats["subsumed"] += 1
            return
        b = self.b
        if max(b.weight[s], b.weight[t]) > self.max_weight:
            self.deferred.append((s, t, parents))
            self.stats["deferred_weight"] += 1
            return
        s, t, n = self._canon(s, t)
        if n >= OFF:
            self.deferred.append((s, t, parents))
            self.stats["deferred_vars"] += 1
            return
        if (s < NV and not b.vmask[t] >> s & 1) or (t < NV and not b.vmask[s] >> t & 1):
            # x = u with x absent from u: only trivial models; such a side cannot be
            # indexed for rewriting, so negative answers are no longer certified
            self.certifiable = False
            self.stats["trivializing"] += 1
        if self.ground_joinable(s, t):
            self.stats["ground_joinable"] += 1
            return
        if self.gt(s, t):
            e = self._activate(s, t, True, parents)
        elif self.gt(t, s):
            e = self._activate(t, s, True, parents)
        else:
            e = self._activate(s, t, False, parents)
        self._interreduce(e)
        self.stats["activated"] += 1
        if self.stats["activated"] % self.reduce_every == 0:
            self._reduce_active()
            if not e.alive:
                return
        self._cps(e)

    def _retry_deferred(self):
        keep = []
        for s, t, parents in self.deferred:
            s2, t2 = self.nf(s), self.nf(t)
            if s2 == t2 or self._subsumed(s2, t2):
                self.stats["deferred_resolved"] += 1
                continue
            b = self.b
            if max(b.weight[s2], b.weight[t2]) <= self.max_weight and bin(b.vmask[s2] | b.vmask[t2]).count("1") < OFF:
                self.seen.discard(self._canon(s2, t2)[:2])
                self.push(s2, t2, parents)
            else:
                keep.append((s, t, parents))
        self.deferred = keep

    def run(self, budget_s=None, max_steps=None, goal=None):
        """Process the passive queue.  Stops when it is empty (then the deferred set is
        retried once), when the CPU budget or step limit is reached, or when the goal
        pair (s, t) becomes joinable by ground ordered rewriting."""
        t0 = time.process_time()
        steps = 0
        while True:
            if goal is not None and self.joinable(*goal):
                break
            if not self.passive:
                if self.deferred:
                    n0 = len(self.deferred)
                    self._retry_deferred()
                    if self.passive or len(self.deferred) < n0:
                        continue
                break
            if budget_s is not None and time.process_time() - t0 > budget_s:
                break
            if max_steps is not None and steps >= max_steps:
                break
            self.step()
            steps += 1
        self.cpu += time.process_time() - t0
        return self.status()

    # ------------------------------------------------------------------ queries
    @property
    def complete(self):
        return self.certifiable and not self.passive and not self.deferred

    def status(self):
        if self.complete:
            return "COMPLETE"
        if not self.passive:
            return "BOUNDED" if self.certifiable else "UNCERTIFIABLE"
        return "RUNNING"

    def restore(self, eqs, complete):
        """Reinstall an active set saved from an earlier state.  A COMPLETE set keeps its
        certificate; an unfinished one lost its pending critical pairs, so it is marked
        uncertifiable (sound for proofs, never claims ground convergence)."""
        for l, r, rule in eqs:
            self._activate(l, r, rule, ("restored",))
        self.certifiable = bool(complete)

    def joinable(self, s, t):
        return self.th.nf(s) == self.th.nf(t)

    def active(self):
        return [e for e in self.eqs if e.alive]


def _ordered_partitions(items):
    """All ordered set partitions (weak orders) of a list of variables."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for op in _ordered_partitions(rest):
        for i in range(len(op)):
            yield op[:i] + [[first] + op[i]] + op[i + 1:]
        for i in range(len(op) + 1):
            yield op[:i] + [[first]] + op[i:]


ENGINE_VERSION = 2


def prove(bank, axioms, s, t, budget_s=2.0, max_weight=23):
    """Goal-directed use of completion.  True: Axioms |- s = t (a proof was found).
    False: completion terminated without joining the pair, so s = t is NOT a consequence
    of the axioms (certified by ground convergence).  None: undecided within the budget."""
    c = Completion(bank, max_weight=max_weight)
    for i, (l, r) in enumerate(axioms):
        c.add_axiom(l, r, i)
    c.run(budget_s=budget_s, goal=(s, t))
    if c.joinable(s, t):
        return True
    if c.complete:
        return False
    return None
