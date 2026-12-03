"""ProtoMind FKC-001 autonomous knowledge-construction agent (CORE).

Loop (all data come from the agent's own executions; no problems, datasets, curricula,
laws or target functions are supplied):

  experience   build terms from the current vocabulary and execute them (Evaluator)
  prediction   the theory predicts that distinct normal forms denote distinct functions
  gap          a refuted prediction: two distinct normal forms with equal semantics
  law          the gap is localised, generalised (subterms -> variables, every step
               verified by execution) and added; refuted generalisations are counted
  theory       laws act as ordered rewrite rules; consolidation removes laws that the
               rest still derives while the recorded facts stay explained
  concepts     MDL compression of the agent's own constructions -> new operations
  schemas      laws with their operation symbols abstracted; a shape seen for >= 2
               operation tuples is conjectured for the other operations and tested
  curriculum   the agent picks the arity level to explore by recent law yield per CPU
               second; zero-yield probes count as evidence
  saturation   a closure level is certified when a full pass finds no new class and no
               gap (see docs: the normal forms then decide every identity of that arity);
               a sample level is called saturated after many consecutive gap-free probes
"""
import heapq
import itertools
import time
from collections import Counter

import numpy as np

from .bank import NV, Bank
from .egraph import derivable
from .theory import Theory
from .world import Evaluator, World

DEFAULT_CFG = dict(
    generalize=True,
    consolidate=True,
    abstraction=True,
    schemas=True,
    curriculum="gap",        # gap | fixed | nonneg
    inherit_reps=True,
    slice=0.5,               # CPU s per epoch
    m_max=None,              # highest arity level the agent may open (resource bound)
    vmax=None,               # max variables in one verification
    closure_cap=400,         # closure mode while a level has at most this many classes
    tri_per_rep=40,
    smax=10,
    open_after=2,
    sat_probes=3000,
    consolidate_growth=0.5,  # consolidate when the axiom set grew by this fraction
    consolidate_min=8,
    consolidate_time=3.0,
    eg_nodes=300,            # e-graph bound for the per-gap derivability check
    eg_iters=3,
    eg_steps=15000,
    egc_nodes=1200,          # larger bound used by consolidation
    egc_iters=6,
    egc_steps=80000,
    use_egraph=True,
    law_vmax=None,           # representational bound on variables per law (E4 only)
    abstraction_every=6,
    mdl_tau=16.0,            # bits
    max_concepts=8,
    concept_max_arity=3,
    frag_max_size=7,
    corpus_max=3000,
    split_trials=6,
    schema_max_tests=300,
    decay=0.7,
    stop_on_saturation=True,
    snapshots=(0.1, 0.25, 0.5, 0.75, 1.0),
)


class Level:
    def __init__(self, m):
        self.m = m
        self.mode = "closure"
        self.reps = {}          # table bytes -> normal-form term id
        self.order = []         # table bytes in insertion order
        self.tabs = []          # np.intp tables, parallel to order
        self.heap = []
        self.seq = 0
        self.state = None       # certification pass state
        self.cert_version = None
        self.first_cert_t = None
        self.seen = set()
        self.zero_run = 0
        self.probes = 0
        self.hist = []
        self.n_gaps = 0
        self.n_laws = 0
        self.n_terms = 0
        self.n_dups = 0
        self.n_unclosed = 0
        self.cost = 0.0
        self.closure_exhausted_t = None


class Agent:
    def __init__(self, k, prims, cfg=None, seed=0):
        c = dict(DEFAULT_CFG)
        if cfg:
            c.update(cfg)
        if c["m_max"] is None:
            c["m_max"] = 5 if k == 2 else 3
        if c["vmax"] is None:
            c["vmax"] = 7 if k == 2 else 5
        self.cfg = c
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.bank = Bank()
        self.world = World(k, prims)
        for sym, name, arity in self.world.prims:
            self.bank.add_sym(sym, arity, name)
        self.prim_syms = [s for s, _, _ in self.world.prims]
        self.th = Theory(self.bank)
        self.evals = {}
        self.levels = {}
        self.opened = []
        self.facts = []          # [a, b, used-law set]
        self.fact_set = set()
        self.concepts = []
        self.schema_inst = {}
        self.schema_neg = set()
        self.schema_tested = set()
        self.stats = Counter()
        self.tstat = Counter()
        self.log = []
        self.snaps = []
        self.epoch = 0
        self.active_at_consol = 0
        self.checked = {}
        self.saturated_t = None
        self.t0 = time.process_time()
        self.rr = 0
        self._open(1)

    # ---------------- clock ----------------
    def elapsed(self):
        return time.process_time() - self.t0

    # ---------------- execution ----------------
    def evaluator(self, m):
        e = self.evals.get(m)
        if e is None:
            e = Evaluator(self.world, self.bank, m)
            self.evals[m] = e
        return e

    def valid(self, l, r):
        b = self.bank
        vs = b.var_order(l)
        b.var_order(r, vs)
        n = len(vs)
        if n > self.cfg["vmax"]:
            return None
        if vs != list(range(n)):
            sigma = {v: i for i, v in enumerate(vs)}
            l = b.subst(l, sigma)
            r = b.subst(r, sigma)
        ev = self.evaluator(max(n, 1))
        self.stats["verifications"] += 1
        return bool(np.array_equal(ev.ev(l), ev.ev(r)))

    def syms(self):
        return sorted(self.bank.arity)

    # ---------------- laws ----------------
    def add_law(self, l, r, origin, m, kind="axiom"):
        b = self.bank
        cl, cr, n = b.canonical_law(l, r)
        if cl == cr:
            return None
        lv = self.cfg["law_vmax"]
        if lv is not None and n > lv and origin != "def":
            self.stats["unrepresentable_laws"] += 1
            return None
        law = self.th.add(cl, cr, n, origin, m, self.epoch, self.elapsed(), kind)
        if law is not None:
            self.stats[kind + "_" + origin] += 1
            if origin != "def" and kind == "axiom":
                self._register_schema(law)
        return law

    def derivable_from_axioms(self, s, t, exclude=-1, big=False):
        if not self.cfg["use_egraph"]:
            return False
        t0 = time.process_time()
        laws = [(l.lhs, l.rhs) for l in self.th.laws
                if l.active and l.kind == "axiom" and l.idx != exclude]
        c = self.cfg
        if big:
            ok = derivable(self.bank, laws, s, t, c["egc_nodes"], c["egc_iters"], c["egc_steps"])
        else:
            ok = derivable(self.bank, laws, s, t, c["eg_nodes"], c["eg_iters"], c["eg_steps"])
        self.tstat["egraph"] += time.process_time() - t0
        self.stats["eg_calls"] += 1
        self.stats["eg_proved"] += int(ok)
        return ok

    def generalize(self, l, r):
        b = self.bank
        cands = sorted(b.subterms(l) | b.subterms(r), key=lambda u: b.key[u], reverse=True)
        for u in cands:
            if u == l or u == r:
                continue
            if not (b.occurs(u, l) or b.occurs(u, r)):
                continue
            used = set(b.var_order(l)) | set(b.var_order(r))
            z = next(i for i in range(NV) if i not in used)
            l2 = b.replace(l, u, z)
            r2 = b.replace(r, u, z)
            if l2 == r2:
                continue
            ok = self.valid(l2, r2)
            if ok:
                l, r = l2, r2
                self.stats["gen_accept"] += 1
            elif ok is False:
                self.stats["gen_refuted"] += 1
        trials = 0
        changed = True
        while changed and trials < self.cfg["split_trials"]:
            changed = False
            vs = b.var_order(l)
            b.var_order(r, vs)
            for v in vs:
                pl = b.var_paths(l, v)
                pr = b.var_paths(r, v)
                if len(pl) + len(pr) < 2:
                    continue
                z = next(i for i in range(NV) if i not in vs)
                for side, path in [(0, p) for p in pl] + [(1, p) for p in pr]:
                    if trials >= self.cfg["split_trials"]:
                        break
                    trials += 1
                    if side == 0:
                        l2, r2 = b.replace_at(l, path, z), r
                    else:
                        l2, r2 = l, b.replace_at(r, path, z)
                    ok = self.valid(l2, r2)
                    if ok:
                        l, r = l2, r2
                        changed = True
                        self.stats["split_accept"] += 1
                        break
                    elif ok is False:
                        self.stats["split_refuted"] += 1
                if changed:
                    break
        return l, r

    def root_law(self, a, b_, m):
        """A localised gap.  If the axioms already prove a = b_ (possibly through larger
        terms) the gap is a decision failure only: the instance is compiled as a lemma.
        Otherwise it is new knowledge: the generalised law becomes an axiom."""
        b = self.bank
        l, r = (a, b_) if b.key[a] > b.key[b_] else (b_, a)
        added = 0
        nf = self.th.nf
        if self.derivable_from_axioms(a, b_):
            if self.add_law(l, r, "derived", m, kind="lemma"):
                added += 1
        else:
            gl, gr = (self.generalize(l, r) if self.cfg["generalize"] else (l, r))
            if self.add_law(gl, gr, "gen" if (gl, gr) != (l, r) else "inst", m):
                added += 1
            if nf(a) != nf(b_):
                if self.add_law(l, r, "inst", m, kind="lemma"):
                    added += 1
        if nf(a) == nf(b_):
            self.stats["facts"] += 1
        else:
            self.stats["unclosed_gaps"] += 1
        return added

    def explain_gap(self, a, b_, m):
        t0 = time.process_time()
        try:
            return self._explain_gap(a, b_, m)
        finally:
            self.tstat["law_extraction"] += time.process_time() - t0

    def _explain_gap(self, a, b_, m):
        b = self.bank
        nf = self.th.nf
        ev = self.evaluator(m)
        added = 0
        stack = [(a, b_)]
        while stack:
            x, y = stack.pop()
            x = nf(x)
            y = nf(y)
            if x == y:
                continue
            if x >= NV and y >= NV and b.sym[x] == b.sym[y]:
                diff = [(p, q) for p, q in zip(b.args[x], b.args[y]) if p != q]
                if all(np.array_equal(ev.ev(p), ev.ev(q)) for p, q in diff):
                    stack.extend(diff)
                    self.stats["gap_descend"] += 1
                    continue
            added += self.root_law(x, y, m)
        return added

    # ---------------- experience at one level ----------------
    def _add_rep(self, L, tb, t):
        L.reps[tb] = t
        L.order.append(tb)
        L.tabs.append(np.frombuffer(tb, dtype=np.uint8).astype(np.intp))
        if L.mode == "closure":
            self._push_new(L, len(L.order) - 1)

    def _push(self, L, w, item):
        L.seq += 1
        heapq.heappush(L.heap, (w, L.seq) + item)

    def _push_new(self, L, i, only_sym=None):
        """Queue every combination of rep i with the reps known so far."""
        b = self.bank
        wts = [b.weight[L.reps[tb]] for tb in L.order]
        wi = wts[i]
        n = len(L.order)
        for s in (self.syms() if only_sym is None else [only_sym]):
            ar = b.arity[s]
            if ar == 1:
                self._push(L, 1 + wi, (s, i))
            elif ar == 2:
                for j in range(i + 1):
                    self._push(L, 1 + wi + wts[j], (s, i, j))
                    if j != i:
                        self._push(L, 1 + wi + wts[j], (s, j, i))
            elif ar >= 3:
                for _ in range(self.cfg["tri_per_rep"]):
                    js = [i] + [int(x) for x in self.rng.integers(0, n, size=ar - 1)]
                    self.rng.shuffle(js)
                    self._push(L, 1 + sum(wts[j] for j in js), (s,) + tuple(js))

    def _push_sym(self, L, s):
        """A new operation: queue its combinations with all known reps."""
        b = self.bank
        ar = b.arity[s]
        n = len(L.order)
        wts = [b.weight[L.reps[tb]] for tb in L.order]
        if ar == 1:
            for i in range(n):
                self._push(L, 1 + wts[i], (s, i))
        elif ar == 2:
            for i in range(n):
                for j in range(n):
                    self._push(L, 1 + wts[i] + wts[j], (s, i, j))
        elif ar >= 3:
            for _ in range(self.cfg["tri_per_rep"] * n):
                js = [int(x) for x in self.rng.integers(0, n, size=ar)]
                self._push(L, 1 + sum(wts[j] for j in js), (s,) + tuple(js))

    def _open(self, m):
        if m in self.levels:
            return
        L = Level(m)
        self.levels[m] = L
        self.opened.append(m)
        ev = self.evaluator(m)
        init = list(range(m))
        for s in self.syms():
            if self.bank.arity[s] == 0:
                init.append(self.th.nf(self.bank.mk(s, ())))
        prev = self.levels.get(m - 1)
        if prev is not None and self.cfg["inherit_reps"]:
            init += [self.th.nf(prev.reps[tb]) for tb in prev.order]
        for t in init:
            tb = ev.ev(t).tobytes()
            if tb not in L.reps:
                self._add_rep(L, tb, t)
                if len(L.order) >= self.cfg["closure_cap"]:
                    break

    def _table(self, L, item):
        s = item[0]
        ar, tab = self.world.ops[s]
        k = self.k
        if ar == 1:
            return tab[L.tabs[item[1]]]
        if ar == 2:
            return tab[L.tabs[item[1]] * k + L.tabs[item[2]]]
        idx = L.tabs[item[1]]
        for j in item[2:]:
            idx = idx * k + L.tabs[j]
        return tab[idx]

    def _handle(self, L, tb, c):
        """Returns (gap, laws_added, new_class)."""
        rep = L.reps.get(tb)
        if rep is None:
            self._add_rep(L, tb, c)
            return False, 0, True
        if rep == c:
            return False, 0, False
        nf = self.th.nf
        rep2 = nf(rep)
        if rep2 == c:
            L.reps[tb] = c
            return False, 0, False
        L.n_gaps += 1
        self.stats["gaps"] += 1
        n0 = len(self.th.laws)
        self.explain_gap(c, rep2, L.m)
        added = len(self.th.laws) - n0
        a2, b2 = nf(c), nf(rep2)
        if a2 != b2:
            L.n_unclosed += 1
        L.reps[tb] = a2 if self.bank.key[a2] <= self.bank.key[b2] else b2
        return True, added, False

    def _item(self, L, item, counters):
        b = self.bank
        args = tuple(L.reps[L.order[j]] for j in item[1:])
        term = b.mk(item[0], args)
        c = self.th.nf(term)
        L.n_terms += 1
        gap, added, new = self._handle(L, self._table(L, item).astype(np.uint8).tobytes(), c)
        if gap:
            counters["gaps"] += 1
            L.n_laws += added
        if new:
            counters["new"] += 1

    def _start_cert(self, L):
        nf = self.th.nf
        for tb in L.order:
            L.reps[tb] = nf(L.reps[tb])
        n = len(L.order)
        items = []
        for s in self.prim_syms:
            ar = self.bank.arity[s]
            if ar == 1:
                items += [(s, i) for i in range(n)]
            elif ar == 2:
                items += [(s, i, j) for i in range(n) for j in range(n)]
            elif ar >= 3:
                items += [(s,) + t for t in itertools.product(range(n), repeat=ar)]
        L.state = dict(ver0=self.th.version, n=n, items=items, pos=0, gaps=0, new=0)

    def closure_step(self, L, deadline):
        while self.elapsed() < deadline:
            if L.heap:
                cnt = {"gaps": 0, "new": 0}
                for _ in range(64):
                    if not L.heap:
                        break
                    it = heapq.heappop(L.heap)
                    self._item(L, it[2:], cnt)
                if cnt["gaps"] or cnt["new"]:
                    L.state = None
            else:
                if L.state is None:
                    self._start_cert(L)
                st = L.state
                end = min(st["pos"] + 256, len(st["items"]))
                for q in range(st["pos"], end):
                    self._item(L, st["items"][q], st)
                st["pos"] = end
                if end >= len(st["items"]):
                    L.state = None
                    if (st["gaps"] == 0 and st["new"] == 0 and self.th.version == st["ver0"]
                            and len(L.order) == st["n"]):
                        L.cert_version = self.th.version
                        if L.first_cert_t is None:
                            L.first_cert_t = self.elapsed()
                        self.stats["certifications"] += 1
                        return
            if len(L.order) > self.cfg["closure_cap"]:
                L.mode = "sample"
                L.heap = []
                L.state = None
                L.closure_exhausted_t = self.elapsed()
                self.stats["closure_exhausted"] += 1
                return

    def random_term(self, s, m):
        b = self.bank
        syms = self.syms()
        rng = self.rng
        if s == 0:
            return int(rng.integers(m))
        pool = syms if s == 1 else [x for x in syms if b.arity[x] > 0]
        sym = pool[int(rng.integers(len(pool)))]
        ar = b.arity[sym]
        if ar == 0:
            return b.mk(sym, ())
        if ar == 1:
            parts = [s - 1]
        else:
            cuts = np.sort(rng.integers(0, s, size=ar - 1))
            pts = [0] + cuts.tolist() + [s - 1]
            parts = [pts[i + 1] - pts[i] for i in range(ar)]
        return b.mk(sym, tuple(self.random_term(p, m) for p in parts))

    def sample_step(self, L, deadline):
        nf = self.th.nf
        ev = self.evaluator(L.m)
        smax = self.cfg["smax"]
        while self.elapsed() < deadline:
            for _ in range(32):
                s = int(self.rng.integers(1, smax + 1))
                c = nf(self.random_term(s, L.m))
                L.n_terms += 1
                if c in L.seen:
                    L.n_dups += 1
                    L.zero_run += 1
                    continue
                if len(L.seen) > 300_000:
                    L.seen.clear()
                L.seen.add(c)
                gap, added, _ = self._handle(L, ev.ev(c).tobytes(), c)
                if gap:
                    L.zero_run = 0
                    L.n_laws += added
                else:
                    L.zero_run += 1

    # ---------------- curriculum and saturation ----------------
    def _level_done(self, L):
        if self.cfg["curriculum"] == "nonneg":
            return False
        if L.mode == "closure":
            return L.cert_version == self.th.version
        return L.zero_run >= self.cfg["sat_probes"]

    def select_level(self):
        c = self.cfg
        top = max(self.opened)
        if top < c["m_max"] and self.levels[top].probes >= c["open_after"]:
            self._open(top + 1)
        if c["curriculum"] == "fixed":
            for m in range(1, c["m_max"] + 1):
                self._open(m)
            ms = sorted(self.levels)
            m = ms[self.rr % len(ms)]
            self.rr += 1
            return m
        cands = [m for m in self.opened if not self._level_done(self.levels[m])]
        if not cands:
            if max(self.opened) < c["m_max"]:
                self._open(max(self.opened) + 1)
                return max(self.opened)
            return None
        best, bests = None, -1.0
        g = c["decay"]
        for m in cands:
            L = self.levels[m]
            wl = wc = 0.0
            w = 1.0
            for laws, cost in reversed(L.hist[-12:]):
                wl += w * laws
                wc += w * cost
                w *= g
            score = (wl + 1.0) / (wc + 1.0)
            if score > bests + 1e-12:
                best, bests = m, score
        return best

    # ---------------- consolidation ----------------
    def consolidate(self, deadline):
        """Theory unification: an axiom that the other axioms prove is demoted to a lemma
        (it stays usable for rewriting but no longer counts as independent knowledge)."""
        before = len(self.th.axioms())
        na = len(self.th.axioms())
        cands = [l for l in self.th.axioms() if l.origin != "def"
                 and self.checked.get(l.idx, -1) < na]
        cands.sort(key=lambda l: (self.bank.key[l.lhs], self.bank.key[l.rhs]), reverse=True)
        demoted = 0
        for law in cands:
            if self.elapsed() > deadline:
                break
            self.checked[law.idx] = len(self.th.axioms())
            if self.derivable_from_axioms(law.lhs, law.rhs, exclude=law.idx, big=True):
                law.kind = "lemma"
                law.demoted_at = self.elapsed()
                demoted += 1
        self.stats["axioms_demoted"] += demoted
        self.active_at_consol = len(self.th.axioms())
        return before, self.active_at_consol

    # ---------------- concepts ----------------
    def _fragment(self, u, d):
        b = self.bank
        pmap = {}

        def go(t, depth):
            if t < NV or depth == d:
                if t not in pmap:
                    pmap[t] = len(pmap)
                return pmap[t]
            return b.mk(b.sym[t], tuple(go(a, depth + 1) for a in b.args[t]))

        pat = go(u, 0)
        if len(pmap) > self.cfg["concept_max_arity"]:
            return None
        sz = b.size[pat]
        if sz < 2 or sz > self.cfg["frag_max_size"]:
            return None
        return pat

    def _concept_redundancy(self, r, tab):
        k = self.k
        ev = self.evaluator(max(r, 1))
        if r == 0:
            return "no-params"
        shp = tab.reshape((k,) * r)
        dep = [not np.all(shp == np.take(shp, [0], axis=i)) for i in range(r)]
        if not any(dep):
            for s in self.syms():
                if self.bank.arity[s] == 0 and self.world.ops[s][1][0] == tab[0]:
                    return "duplicate"
            return None
        if not all(dep):
            return "inessential"
        for i in range(r):
            if np.array_equal(tab, ev.proj[i]):
                return "projection"
        for s in self.syms():
            if self.bank.arity[s] != r:
                continue
            other = self.world.ops[s][1].reshape((k,) * r)
            for perm in itertools.permutations(range(r)):
                if np.array_equal(np.transpose(other, perm), shp):
                    return "duplicate"
        return None

    def abstraction(self):
        if len(self.concepts) >= self.cfg["max_concepts"]:
            return 0
        b = self.bank
        nf = self.th.nf
        corpus = set()
        for L in self.levels.values():
            for tb in L.order:
                t = nf(L.reps[tb])
                if t >= NV and b.size[t] >= 2:
                    corpus.add(t)
        corpus = sorted(corpus, key=lambda t: b.key[t])[: self.cfg["corpus_max"]]
        counts = Counter()
        for t in corpus:
            for u in b.occurrences(t):
                if b.size[u] < 2:
                    continue
                fr = set()
                for d in (1, 2, 3, 99):
                    p = self._fragment(u, d)
                    if p is not None:
                        fr.add(p)
                for p in fr:
                    counts[p] += 1
        # Description length (bits) of the agent's own constructions under an adaptive
        # symbol code: sum over tokens of -log2 p(token), p = empirical frequency, tokens
        # = operation symbols and one VAR token (+ log2 m for which variable).  A concept
        # is added if corpus + concept body get shorter.  This is the only criterion.
        cnt = Counter()
        n_leaves = 0
        for t in corpus:
            for u in b.occurrences(t):
                cnt[b.sym[u]] += 1
            n_leaves += b.weight[t] - b.size[t]
        lv = np.log2(max(self.cfg["m_max"], 2))

        def dl(c, nl):
            tot = sum(c.values()) + nl
            out = nl * (np.log2(tot / nl) + lv) if nl > 0 else 0.0
            for v in c.values():
                if v > 0:
                    out += v * np.log2(tot / v)
            return out

        dl0 = dl(cnt, n_leaves)
        V = len(self.bank.arity)
        scored = []
        for p, uses in counts.items():
            if uses < 2:
                continue
            sz = b.size[p]
            r = b.nvars(p)
            leaf_occ = b.weight[p] - sz
            c1 = Counter(cnt)
            for u in b.occurrences(p):
                c1[b.sym[u]] -= uses
            if min(c1.values()) < 0:
                continue
            c1["new"] = uses
            nl1 = n_leaves - uses * (leaf_occ - r)
            body = b.weight[p] * np.log2(V + 2) + leaf_occ * np.log2(max(r, 2))
            score = dl0 - (dl(c1, max(nl1, 1)) + body)
            if score > self.cfg["mdl_tau"]:
                scored.append((score, b.key[p], p))
        scored.sort(reverse=True)
        for score, _, p in scored[:60]:
            r = b.nvars(p)
            tab = self.evaluator(max(r, 1)).ev(p).copy()
            why = self._concept_redundancy(r, tab)
            if why is not None:
                self.stats["concept_reject_" + why] += 1
                continue
            const = bool(np.all(tab == tab[0]))
            self._make_concept(p, r, tab, score, const)
            return 1
        return 0

    def _make_concept(self, body, r, tab, score, const):
        b = self.bank
        sym = max(b.arity) + 1
        name = f"c{len(self.concepts) + 1}"
        if const:
            b.add_sym(sym, 0, name)
            self.world.add_op(sym, 0, [int(tab[0])])
            head = b.mk(sym, ())
        else:
            b.add_sym(sym, r, name)
            self.world.add_op(sym, r, tab)
            head = b.mk(sym, tuple(range(r)))
        self.add_law(body, head, "def", -1)
        self.concepts.append(dict(sym=sym, name=name, arity=0 if const else r,
                                  body=b.to_nested(body), table=[int(x) for x in tab],
                                  score=float(score), epoch=self.epoch, t=round(self.elapsed(), 3)))
        self.stats["concepts"] += 1
        for L in self.levels.values():
            L.zero_run = 0
            for tb in L.order:
                L.reps[tb] = self.th.nf(L.reps[tb])
            if const:
                tb = self.evaluator(L.m).ev(head).tobytes()
                if tb not in L.reps:
                    self._add_rep(L, tb, head)
            elif L.mode == "closure":
                self._push_sym(L, sym)
        if self.cfg["schemas"]:
            self.schema_transfer()

    # ---------------- schemas ----------------
    def _shape(self, l, r):
        b = self.bank
        smap = {}

        def go(t):
            if t < NV:
                return ("v", t)
            s = b.sym[t]
            if s not in smap:
                smap[s] = len(smap)
            return (smap[s], b.arity[s]) + tuple(go(a) for a in b.args[t])

        sh = (go(l), go(r))
        return sh, tuple(sorted(smap, key=smap.get))

    def _register_schema(self, law):
        sh, syms = self._shape(law.lhs, law.rhs)
        self.schema_inst.setdefault(sh, set()).add(syms)

    def _instantiate(self, node, mp):
        if node[0] == "v":
            return node[1]
        return self.bank.mk(mp[node[0]], tuple(self._instantiate(x, mp) for x in node[2:]))

    @staticmethod
    def _shape_arities(sh):
        ar = {}

        def go(n):
            if n[0] == "v":
                return
            ar[n[0]] = n[1]
            for x in n[2:]:
                go(x)

        go(sh[0])
        go(sh[1])
        return [ar[i] for i in range(len(ar))]

    def schema_transfer(self):
        t0 = time.process_time()
        b = self.bank
        nf = self.th.nf
        tests = 0
        added = 0
        syms = self.syms()
        try:
            for sh, insts in list(self.schema_inst.items()):
                if len(insts) < 2:
                    continue
                ars = self._shape_arities(sh)
                if len(ars) > 2:
                    continue
                pools = [[s for s in syms if b.arity[s] == a] for a in ars]
                for combo in itertools.product(*pools):
                    if combo in insts or (sh, combo) in self.schema_tested:
                        continue
                    self.schema_tested.add((sh, combo))
                    mp = dict(enumerate(combo))
                    l = self._instantiate(sh[0], mp)
                    r = self._instantiate(sh[1], mp)
                    if l == r:
                        continue
                    if nf(l) == nf(r):
                        self.stats["schema_already_derivable"] += 1
                        insts.add(combo)
                        continue
                    tests += 1
                    ok = self.valid(l, r)
                    if ok:
                        kind = "lemma" if self.derivable_from_axioms(l, r) else "axiom"
                        if self.add_law(l, r, "schema", -1, kind=kind):
                            added += 1
                        insts.add(combo)
                    elif ok is False:
                        self.schema_neg.add((sh, combo))
                        self.stats["schema_refuted"] += 1
                    if tests >= self.cfg["schema_max_tests"]:
                        return added
            return added
        finally:
            self.tstat["schema"] += time.process_time() - t0

    # ---------------- main loop ----------------
    def run(self, budget):
        self.t0 = time.process_time()
        c = self.cfg
        snaps = list(c["snapshots"])
        while self.elapsed() < budget:
            m = self.select_level()
            if m is None:
                self.saturated_t = self.elapsed()
                if c["stop_on_saturation"]:
                    break
                m = self.opened[self.epoch % len(self.opened)]
            L = self.levels[m]
            t_start = self.elapsed()
            deadline = min(t_start + c["slice"], budget)
            n_laws0 = len(self.th.laws)
            gaps0 = L.n_gaps
            if L.mode == "closure":
                self.closure_step(L, deadline)
            else:
                self.sample_step(L, deadline)
            cost = self.elapsed() - t_start
            self.tstat["explore"] += cost
            laws = len(self.th.laws) - n_laws0
            L.probes += 1
            L.cost += cost
            if c["curriculum"] != "nonneg" or laws > 0:
                L.hist.append((laws, cost))
            maint = {}
            t1 = self.elapsed()
            na = len(self.th.axioms())
            if c["consolidate"] and na - self.active_at_consol >= max(
                    c["consolidate_min"], c["consolidate_growth"] * self.active_at_consol):
                maint["consol"] = self.consolidate(min(self.elapsed() + c["consolidate_time"], budget))
            t2 = self.elapsed()
            if c["abstraction"] and self.epoch % c["abstraction_every"] == c["abstraction_every"] - 1:
                maint["concept"] = self.abstraction()
            t3 = self.elapsed()
            if c["schemas"] and self.epoch % c["abstraction_every"] == 0:
                maint["schema"] = self.schema_transfer()
            self.tstat["consolidate"] += t2 - t1
            self.tstat["abstraction"] += t3 - t2
            self.log.append(dict(ep=self.epoch, t=round(self.elapsed(), 3), m=m, mode=L.mode,
                                 gaps=L.n_gaps - gaps0, laws=laws, A=len(self.th.axioms()),
                                 T=len(self.th.active()),
                                 Tall=len(self.th.laws), C=len(self.concepts),
                                 cert=[x for x in sorted(self.levels)
                                       if self.levels[x].cert_version == self.th.version],
                                 **maint))
            self.epoch += 1
            while snaps and self.elapsed() >= snaps[0] * budget:
                self.snaps.append(self.snapshot(snaps.pop(0)))
        while snaps:
            self.snaps.append(self.snapshot(snaps.pop(0)))
        return self.summary()

    @classmethod
    def from_snapshot(cls, k, prims, snap, cfg=None, seed=0, kinds=True):
        """Restore knowledge (concepts + laws) without any level experience."""
        ag = cls(k, prims, cfg=cfg, seed=seed)
        b = ag.bank
        for c in snap["concepts"]:
            b.add_sym(c["sym"], c["arity"], c["name"])
            ag.world.add_op(c["sym"], c["arity"], c["table"])
            ag.concepts.append(dict(c))
        for L in snap["laws"]:
            if not L["active"]:
                continue
            l = b.from_nested(L["lhs"])
            r = b.from_nested(L["rhs"])
            kind = L.get("kind", "axiom") if kinds else "axiom"
            law = ag.th.add(l, r, 0, L["origin"], L["level"], -1, 0.0, kind)
            if law is not None and kind == "axiom" and L["origin"] != "def":
                ag._register_schema(law)
        ag.levels = {}
        ag.opened = []
        return ag

    def probe_level(self, m, budget):
        """Explore one level only (used by the transfer experiment)."""
        self.t0 = time.process_time()
        self._open(m)
        L = self.levels[m]
        trace = []
        while self.elapsed() < budget:
            n0 = len(self.th.laws)
            g0 = L.n_gaps
            t0_ = self.elapsed()
            if L.mode == "closure":
                self.closure_step(L, min(t0_ + self.cfg["slice"], budget))
            else:
                self.sample_step(L, min(t0_ + self.cfg["slice"], budget))
            trace.append((round(self.elapsed(), 3), L.n_terms, L.n_gaps - g0, len(self.th.laws) - n0,
                          len(self.th.axioms())))
            if L.mode == "closure" and L.cert_version == self.th.version:
                break
        return dict(trace=trace, level=self.level_summary(L), axioms=len(self.th.axioms()),
                    laws=len(self.th.laws), stats=dict(self.stats))

    # ---------------- reporting ----------------
    def snapshot(self, frac):
        b = self.bank
        return dict(
            frac=frac, t=round(self.elapsed(), 3), epoch=self.epoch,
            concepts=[dict(cn) for cn in self.concepts],
            laws=[dict(lhs=b.to_nested(l.lhs), rhs=b.to_nested(l.rhs), origin=l.origin,
                       kind=l.kind, active=l.active, level=l.level, t=round(l.t, 3), uses=l.uses,
                       demoted_at=l.demoted_at)
                  for l in self.th.laws],
            levels={m: self.level_summary(L) for m, L in self.levels.items()},
            saturated_t=self.saturated_t,
        )

    def level_summary(self, L):
        return dict(mode=L.mode, classes=len(L.order), certified=L.cert_version == self.th.version,
                    first_cert_t=L.first_cert_t, zero_run=L.zero_run, probes=L.probes,
                    gaps=L.n_gaps, laws=L.n_laws, terms=L.n_terms, dups=L.n_dups,
                    cost=round(L.cost, 3), closure_exhausted_t=L.closure_exhausted_t,
                    heap=len(L.heap), unclosed=L.n_unclosed, state=self.self_assess(L))

    def self_assess(self, L):
        """The agent's own classification of a level (uses only its own records)."""
        recent = L.hist[-5:]
        recent_laws = sum(x[0] for x in recent)
        if L.mode == "closure" and L.cert_version == self.th.version:
            return "CERTIFIED_COMPLETE"
        if L.n_unclosed > 0 and recent_laws == 0:
            return "REPRESENTATION_LIMITED"
        if L.mode == "sample" and L.zero_run >= self.cfg["sat_probes"]:
            return "STATISTICALLY_SATURATED"
        if L.probes == 0:
            return "UNEXPLORED"
        if recent_laws > 0:
            return "STILL_LEARNING"
        return "STAGNANT_UNCERTIFIED"

    def summary(self):
        return dict(
            t=round(self.elapsed(), 3), epochs=self.epoch, saturated_t=self.saturated_t,
            laws_total=len(self.th.laws), laws_active=len(self.th.active()),
            axioms=len(self.th.axioms()),
            concepts=len(self.concepts), facts=len(self.facts),
            nevals=sum(e.nevals for e in self.evals.values()), rewrite_steps=self.th.nsteps,
            stats=dict(self.stats), tstat={k_: round(v, 3) for k_, v in self.tstat.items()},
            levels={m: self.level_summary(L) for m, L in self.levels.items()},
        )
