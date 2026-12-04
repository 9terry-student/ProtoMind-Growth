"""ProtoMind FKC-002 autonomous knowledge-construction agent (CORE).

Extends the frozen FKC-001 loop (fkc001.core.agent.Agent: closure exploration over
normal forms, gap -> localise -> generalise, MDL concepts, schemas, curriculum) and
replaces how knowledge is organised and judged:

  K1 theory / inference separation.  Axioms E (induced from gaps) are completed by
     ordered completion into R.  R COMPLETE certifies that normal forms decide every
     consequence of E at every arity.
  K2 gap classification before induction.  A gap is a THEORY gap when R is complete or
     when an imagined small world satisfying E violates it (both certify that the gap is
     not a consequence of E), an INFERENCE gap when goal-directed completion proves it,
     otherwise UNRESOLVED.  Inference gaps add no axiom.
  K3 knowledge organisation.  A level whose recent axioms no longer change the class of
     small models of E is diagnosed MEMORIZING: its further unresolved laws go to the
     decision memory M (used by normal forms, never counted as theory).  Axioms proved
     from the others are demoted; axioms violated by a small model of the others are
     certified independent.
  K4 concept representation.  A new concept enters the reasoning language (its
     definition joins E: fold) only if E plus the definition still completes; otherwise
     it is a construction tool expanded before reasoning (unfold).
  K5 self-diagnosis acts on the curriculum (stagnant levels are paused with back-off;
     the run stops when every level is certified or recognised as stagnant).
  K6 saturation is arity-indexed; no global saturation is ever asserted.
"""
import itertools
import time
from collections import Counter

import numpy as np

from fkc001.core.agent import Agent as Agent1
from fkc001.core.bank import NV

from .completion import ENGINE_VERSION, Completion, prove
from .knowledge import KB
from .models import SmallModels, constancy_law, representative, unfold_concepts

FKC2_CFG = dict(
    cmp_max_weight=23,
    gj_max_vars=5,
    reduce_every=8,
    cmp_slice=0.25,          # CPU s of completion per epoch while R is incomplete ...
    cmp_decay=0.9,           # ... multiplied by this after each incomplete slice
    cmp_slice_min=0.02,
    absorb_s=0.02,           # completion CPU s right after an axiom, before bridging
    restart_every_s=5.0,     # completion CPU without finishing before R is rebuilt ...
    restart_s=1.0,           # ... from the current axioms with this budget
    final_cmp_s=10.0,        # when every level is done: one rebuild of R (all-arity decision)
    deduce=True,             # goal-directed completion for uncertified gaps
    deduce_gap_s=0.03,
    models=(2, 3),           # sizes of imagined worlds kept as models of E
    certify_models=True,
    diagnose=True,
    diag_window=10,          # recent axioms of a level inspected by the diagnosis
    diag_min=8,
    diag_cert_frac=0.1,      # <= this fraction changed the model class -> MEMORIZING
    diag_inference_frac=0.5,
    pause0=4,                # epochs; doubles at every repeated stagnation diagnosis
    stop_after=3,            # stagnation diagnoses before a level counts as exhausted
    stop_on_stagnation=True,  # False: STAGNATION_RECOGNIZED does not end the run (paused levels resume)
    compact=True,
    demote_each_s=0.3,
    concept_mode="auto",     # auto | fold | unfold
    concept_auto_s=2.0,
    library=None,            # law shapes carried over from earlier lifetimes
    library_max_tests=400,
)


class SeenUnder(set):
    """Normal forms already decided by the current procedure.  A normal form seen under an
    earlier procedure may no longer join its class, so the set empties when it changes."""

    def __init__(self, version):
        super().__init__()
        self.version = version
        self.at = version()

    def _sync(self):
        v = self.version()
        if v != self.at:
            self.clear()
            self.at = v

    def __contains__(self, x):
        self._sync()
        return set.__contains__(self, x)

    def add(self, x):
        self._sync()
        set.add(self, x)


class Agent(Agent1):
    def __init__(self, k, prims, cfg=None, seed=0):
        c = dict(FKC2_CFG)
        c.update(cfg or {})
        super().__init__(k, prims, cfg=c, seed=seed)
        c = self.cfg
        self.th = KB(self.bank, c["cmp_max_weight"], c["gj_max_vars"], c["reduce_every"])
        self.levels = {}
        self.opened = []
        self.bodies = {}
        self._umemo = {}
        self.sm = {}
        self.rows = {}
        if c["certify_models"]:
            sig = [(s, a) for s, _, a in self.world.prims]
            for n in c["models"]:
                self.sm[n] = SmallModels(self.bank, sig, n)
                self.rows[n] = np.arange(self.sm[n].N)
        self.gaplog = []
        self.diaglog = []
        self.stop_reason = None
        self.first_exhausted = None
        self.probes_at_first_exhaustion = None
        self.cmp_slice = c["cmp_slice"]
        self._final_done = False
        self._restart_n = 0
        self._restart_mark = 0.0
        self._prune_ver = -1
        self.ded_fail = 0
        self.ded_skip = 0
        self.lib_tested = set()
        self.compact_at = 0
        self._open(1)

    # ---------------- levels ----------------
    def _open(self, m):
        new = m not in self.levels
        super()._open(m)
        if new:
            L = self.levels[m]
            L.g = Counter()
            L.hist2 = []
            L.win = []
            L.pause_until = -1
            L.pause_len = self.cfg["pause0"]
            L.stagnant = 0
            L.memo_only = False
            L.zv = None
            L.seen = SeenUnder(lambda: self.th.version)

    # ---------------- imagined worlds ----------------
    def _unf(self, t):
        return unfold_concepts(self.bank, t, self.bodies, self._umemo)

    def _model_violates(self, l, r):
        l, r = self._unf(l), self._unf(r)
        for n, sm in self.sm.items():
            rows = self.rows[n]
            if len(rows) and not np.all(sm.holds(l, r, rows)):
                return True
        return False

    def _filter_models(self, l, r):
        l, r = self._unf(l), self._unf(r)
        elim = False
        for n, sm in self.sm.items():
            rows = self.rows[n]
            if not len(rows):
                continue
            ok = sm.holds(l, r, rows)
            if not ok.all():
                elim = True
                self.rows[n] = rows[ok]
        return elim

    # ---------------- laws ----------------
    def _nv(self, l, r):
        b = self.bank
        return len(set(b.var_order(l)) | set(b.var_order(r)))

    def add_law(self, l, r, origin, m, kind="axiom", gap="none"):
        b = self.bank
        kb = self.th
        l, r = kb.expand(l), kb.expand(r)
        cl, cr, n = b.canonical_law(l, r)
        if cl == cr:
            return None
        lv = self.cfg["law_vmax"]
        if lv is not None and n > lv and origin != "def":
            self.stats["unrepresentable_laws"] += 1
            return None
        if kind == "lemma":
            if kb.add_bridge(cl, cr, n, "bridge") is not None:
                self.stats["bridge_" + origin] += 1
            return None
        t0 = time.process_time()
        a = kb.add_axiom(cl, cr, n, origin, m, self.elapsed(), gap)
        if a is None:
            return None
        if origin != "def":
            a.cert = self._filter_models(cl, cr) if self.sm else False
            sh, syms = self._shape(cl, cr)
            self.schema_inst.setdefault(sh, set()).add(syms)
        self.tstat["models"] += time.process_time() - t0
        self.stats["axiom_" + origin] += 1
        return a

    def derivable_from_axioms(self, s, t):
        """A proof from E: joined by R alone (memory is not known to follow from E)."""
        kb = self.th
        s, t = kb.expand(s), kb.expand(t)
        if kb.cmp.joinable(s, t):
            return True
        if not self.cfg["deduce"]:
            return False
        t0 = time.process_time()
        kb.cmp.run(budget_s=self.cfg["deduce_gap_s"], goal=(s, t))
        self.tstat["deduce"] += time.process_time() - t0
        return kb.cmp.joinable(s, t)

    def root_law(self, a, b_, m):
        """K2: classify a localised gap, then learn from it."""
        b = self.bank
        kb = self.th
        c = self.cfg
        a, b_ = kb.expand(a), kb.expand(b_)
        l, r = (a, b_) if b.key[a] > b.key[b_] else (b_, a)
        L = self.levels.get(m)
        kind = None
        if kb.cmp.complete:
            kind = "theory_completion"
        elif self.sm and self._model_violates(l, r):
            kind = "theory_model"
        elif c["deduce"]:
            if self.ded_skip > 0:
                self.ded_skip -= 1
            else:
                t0 = time.process_time()
                kb.cmp.run(budget_s=c["deduce_gap_s"], goal=(l, r))
                self.tstat["deduce"] += time.process_time() - t0
                self.stats["deduce_calls"] += 1
                if kb.cmp.joinable(l, r):
                    kind = "inference"
                    self.ded_fail = 0
                elif kb.cmp.complete:
                    kind = "theory_completion"
                else:
                    self.ded_fail += 1
                    if self.ded_fail >= 20:          # cost-aware back-off of failed deduction
                        self.ded_skip = min(2 ** (self.ded_fail // 20), 256)
        if kind is None:
            kind = "unresolved"
        self.stats["gap_" + kind] += 1
        self.gaplog.append((round(self.elapsed(), 3), m, kind))
        if L is not None:
            L.g[kind] += 1
        if kind == "inference":
            return 0
        gl, gr = self.generalize(l, r) if c["generalize"] else (l, r)
        origin = "gen" if (gl, gr) != (l, r) else "inst"
        glaw = b.canonical_law(kb.expand(gl), kb.expand(gr))
        if kind == "unresolved" and L is not None and L.memo_only:
            if kb.add_bridge(*glaw, "memory") is not None:
                self.stats["memory_" + origin] += 1
            if kb.nf(l) != kb.nf(r):
                kb.add_bridge(l, r, self._nv(l, r), "memory")
            return 0
        ax = self.add_law(gl, gr, origin, m, gap=kind)
        added = 1 if ax is not None else 0
        if ax is not None and L is not None:
            L.win.append(kind != "unresolved" or ax.cert)
        if kb.nf(l) != kb.nf(r):
            t0 = time.process_time()
            kb.cmp.run(budget_s=c["absorb_s"])
            self.tstat["completion"] += time.process_time() - t0
            if kb.nf(l) != kb.nf(r):
                kb.add_bridge(l, r, self._nv(l, r), "bridge" if glaw[:2] in kb.sigs else "memory")
        return added

    # ---------------- K4 concepts ----------------
    def _concept_mode(self, body, head):
        mode = self.cfg["concept_mode"]
        if mode != "auto":
            return mode
        kb = self.th
        if not kb.cmp.complete:
            return "unfold"
        t0 = time.process_time()
        test = Completion(self.bank, self.cfg["cmp_max_weight"], self.cfg["gj_max_vars"],
                          self.cfg["reduce_every"])
        for x in kb.laws:
            test.add_axiom(x.l, x.r, x.idx)
        test.add_axiom(body, head, -1)
        test.run(budget_s=self.cfg["concept_auto_s"])
        self.tstat["representation"] += time.process_time() - t0
        return "fold" if test.complete else "unfold"

    def _make_concept(self, body, r, tab, score, const):
        b = self.bank
        kb = self.th
        sym = max(b.arity) + 1
        name = f"c{len(self.concepts) + 1}"
        arity = 0 if const else r
        b.add_sym(sym, arity, name)
        self.world.add_op(sym, arity, [int(tab[0])] if const else tab)
        head = b.mk(sym, ()) if const else b.mk(sym, tuple(range(r)))
        body_e = kb.expand(body)
        mode = self._concept_mode(body_e, head)
        self._install_body(sym, body, arity, mode)
        if mode == "fold":
            self.add_law(body_e, head, "def", -1)
        self.concepts.append(dict(sym=sym, name=name, arity=arity, body=b.to_nested(body),
                                  table=[int(x) for x in tab], score=float(score), mode=mode,
                                  epoch=self.epoch, t=round(self.elapsed(), 3)))
        self.stats["concepts"] += 1
        self.stats["concept_" + mode] += 1
        for L in self.levels.values():
            L.zero_run = 0
            for tb in L.order:
                L.reps[tb] = kb.nf(L.reps[tb])
            if const:
                tb = self.evaluator(L.m).ev(head).tobytes()
                if tb not in L.reps:
                    self._add_rep(L, tb, kb.nf(head))
            elif L.mode == "closure":
                self._push_sym(L, sym)
        if self.cfg["schemas"]:
            self.schema_transfer()
        if self.cfg["library"]:
            self.library_transfer(getattr(self, "_deadline", None))

    def _install_body(self, sym, body, arity, mode):
        """Imagined worlds (and reasoning, in unfold mode) read a concept through its
        body.  A folded nullary concept puts its definition into E, whose models are
        exactly the worlds where the body is constant."""
        b = self.bank
        kb = self.th
        rep = representative(b, body, arity)
        self.bodies[sym] = rep
        self._umemo = {}
        if mode == "unfold":
            e = kb.expand(rep)
            kb.unfold[sym] = e
            kb._exp = {}
        elif arity == 0 and self.sm:
            law = constancy_law(b, self._unf(body))
            if law is not None:
                self._filter_models(*law)

    # ---------------- K3 organisation ----------------
    def compact(self, deadline):
        """Demote axioms proved from the others; certify independence of the rest by a
        small model of the others that violates them (a.indep, relative to all others)."""
        kb = self.th
        cands = [a for a in kb.independent()]
        cands.sort(key=lambda a: -a.t)
        const = [constancy_law(self.bank, self._unf(self.bank.from_nested(cn["body"])))
                 for cn in self.concepts if cn["arity"] == 0 and cn["mode"] == "fold"]
        const = [x for x in const if x is not None]
        demoted = indep = 0
        for a in cands:
            if self.elapsed() > deadline:
                break
            others = [(x.l, x.r) for x in kb.axioms() if x is not a]
            a.indep = False
            if self.sm:
                l, r = self._unf(a.l), self._unf(a.r)
                uo = const + [(self._unf(x), self._unf(y)) for x, y in others]
                for n, sm in self.sm.items():
                    rows = sm.models_of(uo)
                    if len(rows) and not np.all(sm.holds(l, r, rows)):
                        a.indep = True
                        break
            if a.indep:
                indep += 1
                continue
            if prove(self.bank, others, a.l, a.r, budget_s=self.cfg["demote_each_s"]):
                a.kind = "lemma"
                a.demoted_at = self.elapsed()
                demoted += 1
        self.stats["axioms_demoted"] += demoted
        self.compact_at = len(kb.independent())
        return dict(demoted=demoted, independent=indep)

    # ---------------- K5 diagnosis ----------------
    def _decider(self):
        """Exact normal-form version behind a statistical saturation streak."""
        return self.th.version

    def _certified(self, L):
        return L.mode == "closure" and L.cert_version == self.th.version

    def _sampled(self, L):
        return (L.mode == "sample" and L.zero_run >= self.cfg["sat_probes"]
                and L.zv == self._decider())

    def _sample(self, L, deadline):
        """A zero-gap streak counts only probes decided by one procedure."""
        if L.zv != self._decider():
            L.zero_run = 0
            L.zv = self._decider()
        self.sample_step(L, deadline)

    def diagnose(self, L):
        c = self.cfg
        if self._certified(L):
            return "CERTIFIED_COMPLETE"
        if self._sampled(L):
            return "STATISTICALLY_SATURATED"
        recent = L.hist[-5:]
        if L.n_unclosed > 0 and sum(x[0] for x in recent) == 0 and self.stats["unrepresentable_laws"]:
            return "REPRESENTATION_LIMITED"
        if L.probes == 0:
            return "UNEXPLORED"
        w = L.win[-c["diag_window"]:]
        if len(w) >= c["diag_min"] and sum(w) <= c["diag_cert_frac"] * len(w):
            return "MEMORIZING"
        g = Counter()
        for d in L.hist2[-5:]:
            g.update(d)
        tot = sum(g.values())
        if tot >= c["diag_min"] and g["inference"] >= c["diag_inference_frac"] * tot:
            return "INFERENCE_LIMITED"
        if g["theory_completion"] + g["theory_model"] > 0:
            return "THEORY_GROWING"
        if sum(x[0] for x in recent) > 0:
            return "STILL_LEARNING"
        return "STAGNANT_UNCERTIFIED"

    def _act(self, L, diag):
        if not self.cfg["diagnose"]:
            return
        if diag in ("MEMORIZING", "INFERENCE_LIMITED"):
            if diag == "MEMORIZING":
                L.memo_only = True
            L.stagnant += 1
            L.pause_until = self.epoch + L.pause_len
            L.pause_len *= 2
            self.diaglog.append((round(self.elapsed(), 3), L.m, diag, L.stagnant))
        elif diag in ("THEORY_GROWING", "CERTIFIED_COMPLETE"):
            L.pause_len = self.cfg["pause0"]

    def self_assess(self, L):
        return self.diagnose(L)

    def _level_done(self, L):
        if self.cfg["curriculum"] == "nonneg":
            return False
        if self._certified(L) or self._sampled(L):
            return True
        return self.cfg["diagnose"] and L.pause_until > self.epoch

    def _exhausted(self):
        """No level can be opened and every level is certified (closure pass at the
        current normal forms), statistically saturated, or recognised as stagnant:
        returns the reason, else None."""
        c = self.cfg
        if max(self.opened) < c["m_max"]:
            return None
        lv = list(self.levels.values())
        if all(self._certified(L) for L in lv):
            return "ALL_LEVELS_CERTIFIED"
        if all(self._certified(L) or self._sampled(L) for L in lv):
            return "CERTIFIED_OR_SAMPLED"
        if c["diagnose"] and all(self._certified(L) or self._sampled(L) or L.stagnant >= c["stop_after"]
                                 for L in lv):
            return "STAGNATION_RECOGNIZED"
        return None

    # ---------------- library (lifetimes) ----------------
    def library_transfer(self, deadline=None):
        t0 = time.process_time()
        b = self.bank
        tests = added = 0
        limit = self.cfg["library_max_tests"]
        syms = self.syms()
        for sh in self.cfg["library"]:
            ars = self._shape_arities(sh)
            pools = [[s for s in syms if b.arity[s] == a] for a in ars]
            for combo in itertools.product(*pools):
                if tests >= limit or (deadline is not None and self.elapsed() >= deadline):
                    break
                if len(set(combo)) < len(combo) or (sh, combo) in self.lib_tested:
                    continue
                self.lib_tested.add((sh, combo))
                mp = dict(enumerate(combo))
                l = self._instantiate(sh[0], mp)
                r = self._instantiate(sh[1], mp)
                if l == r or self.th.nf(l) == self.th.nf(r):
                    continue
                tests += 1
                if self.valid(l, r):
                    if self.add_law(l, r, "library", -1, gap="library") is not None:
                        added += 1
        self.stats["library_tests"] += tests
        self.stats["library_added"] += added
        self.tstat["library"] += time.process_time() - t0
        return added

    def library_shapes(self):
        """Shapes of the retained non-definition axioms, not necessarily certified
        independent (operation symbols abstracted): the part of
        this lifetime's knowledge that another lifetime can instantiate."""
        out = []
        for a in self.th.independent():
            sh, _ = self._shape(a.l, a.r)
            if sh not in out:
                out.append(sh)
        return out

    # ---------------- main loop ----------------
    def _try_restart(self, budget_s):
        """Rebuild R from the current axioms; install it only if it completes."""
        t0 = time.process_time()
        c = self.th.fresh_completion(budget_s)
        self.tstat["restart"] += time.process_time() - t0
        self.stats["restart_tries"] += 1
        self._restart_n = len(self.th.laws)
        self._restart_mark = self.th.cmp.cpu
        if c.complete:
            self.th.install(c)
            self._restart_mark = c.cpu
            self._prune_ver = -1
            self.stats["restart_installed"] += 1
            return True
        return False

    def _deduction_slice(self, L, budget):
        kb = self.th
        c = self.cfg
        if kb.cmp.complete or self.cmp_slice <= 0:
            return
        if L is not None and L.state is not None and not L.heap:
            return                                   # keep a certification pass intact
        t0 = time.process_time()
        kb.cmp.run(budget_s=min(self.cmp_slice, max(budget - self.elapsed(), 0.0)))
        self.tstat["completion"] += time.process_time() - t0
        if not kb.cmp.complete:
            self.cmp_slice = max(self.cmp_slice * c["cmp_decay"], c["cmp_slice_min"])
            if (kb.cmp.cpu - self._restart_mark >= c["restart_every_s"]
                    and len(kb.laws) != self._restart_n):
                self._try_restart(min(c["restart_s"], max(budget - self.elapsed(), 0.0)))
        if kb.cmp.version != self._prune_ver:
            kb.prune_bridges()
            self._prune_ver = kb.cmp.version

    def run(self, budget):
        self.t0 = time.process_time()
        self._deadline = budget
        c = self.cfg
        if c["library"]:
            self.library_transfer(budget)
        snaps = list(c["snapshots"])
        while self.elapsed() < budget:
            m = self.select_level()
            if m is None:
                reason = self._exhausted()
                if reason is not None and self.first_exhausted is None:
                    self.first_exhausted = (round(self.elapsed(), 3), reason)
                    self.probes_at_first_exhaustion = sum(L.probes for L in self.levels.values())
                if reason is not None and (c["stop_on_stagnation"] or reason != "STAGNATION_RECOGNIZED"):
                    if not self.th.cmp.complete and c["final_cmp_s"] > 0 and not self._final_done:
                        # finish completion once, then freeze R: every level is re-certified
                        # against the new normal forms before the run may stop
                        self._final_done = True
                        v0 = self.th.version
                        self._try_restart(min(c["final_cmp_s"], max(budget - self.elapsed(), 0.0)))
                        self.cmp_slice = 0.0
                        if self.th.version != v0:
                            continue
                    self.saturated_t = self.elapsed()
                    self.stop_reason = reason
                    if c["stop_on_saturation"]:
                        break
                self._deduction_slice(None, budget)
                self.epoch += 1
                paused = [L.pause_until for L in self.levels.values() if L.pause_until > self.epoch]
                if paused and (self.th.cmp.complete or self.cmp_slice <= c["cmp_slice_min"]):
                    self.epoch = min(paused)
                continue
            L = self.levels[m]
            self._deduction_slice(L, budget)
            t_start = self.elapsed()
            deadline = min(t_start + c["slice"], budget)
            ax0 = len(self.th.laws)
            g0 = Counter(L.g)
            if L.mode == "closure":
                self.closure_step(L, deadline)
            else:
                self._sample(L, deadline)
            cost = self.elapsed() - t_start
            self.tstat["explore"] += cost
            laws = len(self.th.laws) - ax0
            L.probes += 1
            L.cost += cost
            if c["curriculum"] != "nonneg" or laws > 0:
                L.hist.append((laws, cost))
            L.hist2.append(L.g - g0)
            L.diag = self.diagnose(L)
            self._act(L, L.diag)
            maint = {}
            t1 = self.elapsed()
            ni = len(self.th.independent())
            if c["compact"] and ni - self.compact_at >= max(c["consolidate_min"],
                                                           c["consolidate_growth"] * self.compact_at):
                maint["compact"] = self.compact(min(self.elapsed() + c["consolidate_time"], budget))
            t2 = self.elapsed()
            if c["abstraction"] and self.epoch % c["abstraction_every"] == c["abstraction_every"] - 1:
                maint["concept"] = self.abstraction()
            t3 = self.elapsed()
            if c["schemas"] and self.epoch % c["abstraction_every"] == 0:
                maint["schema"] = self.schema_transfer()
            self.tstat["consolidate"] += t2 - t1
            self.tstat["abstraction"] += t3 - t2
            self.log.append(dict(ep=self.epoch, t=round(self.elapsed(), 3), m=m, mode=L.mode,
                                 gaps=dict(L.hist2[-1]), laws=laws, E=len(self.th.independent()),
                                 R=len(self.th.cmp.active()), R_status=self.th.cmp.status(),
                                 M=self.th.n_bridges(), C=len(self.concepts), diag=L.diag,
                                 models={n: int(len(v)) for n, v in self.rows.items()},
                                 cert=[x for x in sorted(self.levels) if self._certified(self.levels[x])],
                                 **maint))
            self.epoch += 1
            while snaps and self.elapsed() >= snaps[0] * budget:
                self.snaps.append(self.snapshot(snaps.pop(0)))
        while snaps:
            self.snaps.append(self.snapshot(snaps.pop(0)))
        return self.summary()

    def probe_level(self, m, budget):
        """Explore one level only (transfer experiment): stops when it is certified."""
        self.t0 = time.process_time()
        self._deadline = budget
        if self.cfg["library"]:
            self.library_transfer(budget)
        self._open(m)
        L = self.levels[m]
        trace = []
        while self.elapsed() < budget:
            self._deduction_slice(L, budget)
            ax0 = len(self.th.laws)
            g0 = Counter(L.g)
            t0_ = self.elapsed()
            if L.mode == "closure":
                self.closure_step(L, min(t0_ + self.cfg["slice"], budget))
            else:
                self._sample(L, min(t0_ + self.cfg["slice"], budget))
            L.probes += 1
            trace.append((round(self.elapsed(), 3), L.n_terms, dict(L.g - g0), len(self.th.laws) - ax0,
                          len(self.th.independent()), self.th.cmp.status()))
            if self._certified(L):
                break
        return dict(trace=trace, level=self.level_summary(L), axioms=len(self.th.independent()),
                    gaps=dict(L.g), cert_t=L.first_cert_t, stats=dict(self.stats),
                    tstat={k_: round(v, 3) for k_, v in self.tstat.items()})

    # ---------------- persistence and reporting ----------------
    def snapshot(self, frac):
        b = self.bank
        kb = self.th
        return dict(
            cmp_version=ENGINE_VERSION,
            frac=frac, t=round(self.elapsed(), 3), epoch=self.epoch,
            concepts=[dict(cn) for cn in self.concepts],
            laws=[dict(lhs=b.to_nested(a.l), rhs=b.to_nested(a.r), origin=a.origin, kind=a.kind,
                       gap=a.gap, cert=bool(a.cert), level=a.level, t=round(a.t, 3),
                       demoted_at=a.demoted_at, active=True) for a in kb.laws],
            R=[dict(lhs=b.to_nested(e.l), rhs=b.to_nested(e.r), rule=e.rule) for e in kb.cmp.active()],
            R_status=kb.cmp.status(), R_passive=len(kb.cmp.passive), R_deferred=len(kb.cmp.deferred),
            bridges=[dict(lhs=b.to_nested(x.lhs), rhs=b.to_nested(x.rhs), origin=x.origin)
                     for x in kb.mem.laws if x.active],
            unfold=sorted(kb.unfold),
            models={str(n): int(len(v)) for n, v in self.rows.items()},
            levels={m: self.level_summary(L) for m, L in self.levels.items()},
            saturated_t=self.saturated_t, stop_reason=self.stop_reason,
        )

    @classmethod
    def from_snapshot(cls, k, prims, snap, cfg=None, seed=0):
        """Restore knowledge (concepts, axioms, R, decision memory) without experience.
        Only snapshots tagged with the current ENGINE_VERSION reuse R; older snapshots
        rebuild R from the restored axioms so pre-fix certificates are never trusted."""
        ag = cls(k, prims, cfg=cfg, seed=seed)
        b = ag.bank
        kb = ag.th
        for cn in snap["concepts"]:
            b.add_sym(cn["sym"], cn["arity"], cn["name"])
            ag.world.add_op(cn["sym"], cn["arity"], cn["table"])
            ag._install_body(cn["sym"], b.from_nested(cn["body"]), cn["arity"], cn["mode"])
            ag.concepts.append(dict(cn))
        kb._exp = {}
        if snap.get("cmp_version") == ENGINE_VERSION:
            kb.cmp.restore([(b.from_nested(e["lhs"]), b.from_nested(e["rhs"]), e["rule"]) for e in snap["R"]],
                           snap["R_status"] == "COMPLETE")
        for x in snap["laws"]:
            l, r = b.from_nested(x["lhs"]), b.from_nested(x["rhs"])
            a = kb.add_axiom(l, r, ag._nv(l, r), x["origin"], x["level"], 0.0, x["gap"])
            if a is not None:
                a.kind = x["kind"]
                a.cert = x["cert"]
                if x["origin"] != "def":
                    ag._filter_models(l, r)
                    sh, syms = ag._shape(l, r)
                    ag.schema_inst.setdefault(sh, set()).add(syms)
        t0 = time.process_time()
        kb.cmp.run(budget_s=ag.cfg["restart_s"])
        ag.tstat["restore"] += time.process_time() - t0
        for x in snap["bridges"]:
            l, r = b.from_nested(x["lhs"]), b.from_nested(x["rhs"])
            kb.add_bridge(l, r, ag._nv(l, r), x.get("origin", "memory"))
        ag.levels = {}
        ag.opened = []
        ag._open(1)
        return ag

    def level_summary(self, L):
        out = super().level_summary(L)
        out.update(gaps_by_kind=dict(getattr(L, "g", {})), memo_only=getattr(L, "memo_only", False),
                   stagnant=getattr(L, "stagnant", 0))
        return out

    def summary(self):
        kb = self.th
        return dict(
            t=round(self.elapsed(), 3), epochs=self.epoch, saturated_t=self.saturated_t,
            stop_reason=self.stop_reason, first_exhausted=self.first_exhausted,
            probes_at_first_exhaustion=self.probes_at_first_exhaustion,
            axioms=len(kb.independent()), axioms_all=len(kb.laws),
            axioms_certified=sum(1 for a in kb.independent() if a.cert or a.gap.startswith("theory")),
            R=len(kb.cmp.active()), R_status=kb.cmp.status(), M=kb.n_bridges(),
            M_memory=kb.n_bridges("memory"),
            concepts=len(self.concepts),
            models={str(n): int(len(v)) for n, v in self.rows.items()},
            nevals=sum(e.nevals for e in self.evals.values()),
            stats=dict(self.stats), tstat={k_: round(v, 3) for k_, v in self.tstat.items()},
            cmp_stats=dict(kb.cmp.stats),
            levels={m: self.level_summary(L) for m, L in self.levels.items()},
            diaglog=self.diaglog,
        )


