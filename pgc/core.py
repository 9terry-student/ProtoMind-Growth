"""ProtoMind Grounded Core (PGC-001, PGC-002).

PROVENANCE
- HUMAN_SPECIFIED_PRIOR: the {S, K} substrate and its reducer (protomind_core.sk_engine),
  the Church-numeral sensory encoding and its decoder, cost-ordered enumeration with
  either uniform leaf costs (size order) or contribution costs (the code length of an
  atom under Laplace-smoothed counts of its leaf occurrences in the Core's currently
  established explanations), the shortest-consistent-hypothesis preference, the probe
  and establishment rules, and every budget below.
- CORE_GENERATED: every library atom beyond S and K, every hypothesis, probe choice,
  establishment, retraction, the construction provenance of each atom, and the
  contribution counts that set the search order.
- The Core never reads world expressions, tables or levels; it only calls
  WorldInterface.observe and pays one observation per call.
"""

import math
import random
import time
from dataclasses import dataclass, field, asdict

from protomind_core.sk_engine import DEFAULT_LIMITS, eval_demand, description_length, is_intrinsic_relevant_tool

NUMERIC_LIMITS = dict(
    max_steps=2000,
    max_allocs=6000,
    max_visits=24000,
    max_arity=6,
    max_lambda_depth=12,
    max_canon_tree=1200,
)

_I = (("S", "K"), "K")
_B = (("S", ("K", "S")), "K")
_SUCC = ("S", _B)


def church_term(n):
    t = ("K", _I)
    for _ in range(n):
        t = (_SUCC, t)
    return t


def decode_key(key):
    arity, body = key
    if arity == 2 and body == 1:
        return 0
    if arity == 1 and body == 0:
        return 1
    if arity != 2:
        return None
    n = 0
    while isinstance(body, tuple) and len(body) == 2 and body[0] == 0:
        n += 1
        body = body[1]
    if body == 1 and n >= 2:
        return n
    return None


class Substrate:
    """Interned canonical behaviours, memoised application and compute accounting.

    Construction and first screening run under the legacy Core's DEFAULT_LIMITS;
    numeric read-outs of screened elements run under NUMERIC_LIMITS. Each limit
    regime has its own memo so a bounded failure never masks the other.
    """

    def __init__(self):
        self.limits = NUMERIC_LIMITS
        self.rules = []
        self.keys = []
        self.key_id = {}
        self.app = {}
        self.app_num = {}
        self.evals = 0
        self.allocs = 0
        self.fails = 0
        self._decoded = {}
        self.K = self.intern_term("K")
        self.S = self.intern_term("S")
        self._num = {}

    def intern_term(self, term):
        ok, rsn, ca, raw, cb, _ps, _ms, ea, cal = eval_demand(term, rules=self.rules, need_raw=True, **self.limits)
        if not ok:
            raise RuntimeError(f"substrate term failed: {rsn}")
        return self._intern(ca, cb, raw)

    def _intern(self, ca, cb, raw):
        k = (ca, cb)
        e = self.key_id.get(k)
        if e is None:
            e = len(self.keys)
            self.keys.append(k)
            self.rules.append(raw)
            self.key_id[k] = e
        return e

    def numeral(self, n):
        e = self._num.get(n)
        if e is None:
            e = self.intern_term(church_term(n))
            self._num[n] = e
        return e

    def apply(self, f, a, numeric=False):
        memo = self.app_num if numeric else self.app
        p = (f, a)
        r = memo.get(p)
        if r is not None:
            return None if r < 0 else r
        limits = NUMERIC_LIMITS if numeric else DEFAULT_LIMITS
        ok, _rsn, ca, raw, cb, _ps, _ms, ea, cal = eval_demand(
            (("D", f), ("D", a)), rules=self.rules, need_raw=True, **limits
        )
        self.evals += 1
        self.allocs += ea + cal
        if not ok:
            self.fails += 1
            memo[p] = -1
            return None
        e = self._intern(ca, cb, raw)
        memo[p] = e
        return e

    def decode(self, e):
        v = self._decoded.get(e, -2)
        if v == -2:
            v = decode_key(self.keys[e])
            self._decoded[e] = v
        return v


@dataclass
class CoreConfig:
    seed: int = 0
    periods: int = 12
    allocs_per_period: int = 25000000
    probes_per_period: int = 8
    initial_probes: int = 3
    max_size: int = 16
    top_k: int = 6
    min_obs_to_establish: int = 4
    reuse: str = "explain"
    probe_choice: str = "disagree"
    order: str = "size"
    contrib_alpha: float = 1.0
    cost_units_per_bit: int = 4
    yoke: list = field(default_factory=list)
    fork_period: int = 0
    withdraw: str = "none"


class Core:
    def __init__(self, iface, cfg, intervention=None):
        """intervention(core) -> atoms, called by the experimenter at the start of period
        cfg.fork_period + 1 when cfg.withdraw is "keep", "control" or "remove"; the Core
        receives no information from it other than the change to its own library."""
        if (cfg.withdraw == "none") != (intervention is None):
            raise ValueError("an intervention needs withdraw in (keep, control, remove) and vice versa")
        self.iface = iface
        self.cfg = cfg
        self.intervention = intervention
        self.withdrawn = {}
        self.rebuilt = set()
        self.gone_mask = 0
        self.rng = random.Random(("pgc-core", cfg.seed).__repr__())
        self.sub = Substrate()
        sub = self.sub
        self.library = [sub.K, sub.S]
        self.atom_meta = {
            sub.K: {"source": "primitive", "label": "K"},
            sub.S: {"source": "primitive", "label": "S"},
        }
        self.size_now = {sub.K: 1, sub.S: 1}
        self.parent = {}
        self.atom_bit = {}
        self.mask_now = {sub.K: 0, sub.S: 0}
        self.first = {}
        self.screened = set()
        self.unary_cap = set()
        self.binary_cap = set()
        self.out1 = {}
        self.out2 = {}
        n = iface.n
        self.n = n
        self.arity = [iface.arity(i) for i in range(n)]
        self.domain = [iface.domain(i) for i in range(n)]
        self.pids_by_arity = {}
        for pid, ar in enumerate(self.arity):
            self.pids_by_arity.setdefault(ar, []).append(pid)
        self.battery = {}
        for ar in sorted(self.pids_by_arity):
            dom = list(self.domain[self.pids_by_arity[ar][0]])
            self.battery[ar] = self.rng.sample(dom, cfg.initial_probes)
        self.obs = [dict() for _ in range(n)]
        self.cands = [[] for _ in range(n)]
        self.status = ["open"] * n
        self.expl = [None] * n
        self.expl_tree = {}
        self.passed = [dict() for _ in range(n)]
        self.visited = 0
        self.order_cpu = 0.0
        self.events = []
        self.period_logs = []
        self.period = 0
        self.promotions = []
        self._dl = {}

    # ---- internal experiments on the Core's own constructions -------------------

    def _read_out(self, memo, e, inp, numeric, compute):
        # A value resolved under the smaller construction limits is final under any larger limits.
        vc = memo.get((e, inp, False), -2)
        if vc is not None and vc != -2:
            return vc
        if not numeric:
            if vc == -2:
                vc = compute(False)
                memo[(e, inp, False)] = vc
            return vc
        vn = memo.get((e, inp, True), -2)
        if vn == -2:
            vn = compute(True)
            memo[(e, inp, True)] = vn
        return vn

    def out_u(self, e, x, numeric=True):
        sub = self.sub

        def compute(num):
            r = sub.apply(e, sub.numeral(x), num)
            return None if r is None else sub.decode(r)

        return self._read_out(self.out1, e, x, numeric, compute)

    def out_b(self, e, xy, numeric=True):
        sub = self.sub

        def compute(num):
            r = sub.apply(e, sub.numeral(xy[0]), num)
            r = None if r is None else sub.apply(r, sub.numeral(xy[1]), num)
            return None if r is None else sub.decode(r)

        return self._read_out(self.out2, e, xy, numeric, compute)

    def predict(self, e, pid, inp):
        return self.out_u(e, inp) if self.arity[pid] == 1 else self.out_b(e, inp)

    def unresolved(self, e, pid, inp):
        """Why the already computed prediction of e at inp is None, read from the numeric memo
        without computing: "limit" when an application failed under the numeric limits,
        "non_numeral" when it terminated in a term that is not a Church numeral."""
        f = e
        for x in ((inp,) if self.arity[pid] == 1 else inp):
            f = self.sub.app_num[(f, self.sub._num[x])]
            if f < 0:
                return "limit"
        return "non_numeral"

    def consistent(self, e, pid):
        for inp, y in self.obs[pid].items():
            if self.predict(e, pid, inp) != y:
                return False
        return True

    def screen(self, e):
        self.screened.add(e)
        for ar, pids in self.pids_by_arity.items():
            probe = self.battery[ar][0]
            out = self.out_u(e, probe, numeric=False) if ar == 1 else self.out_b(e, probe, numeric=False)
            if out is None:
                continue
            (self.unary_cap if ar == 1 else self.binary_cap).add(e)
            for pid in pids:
                if self.consistent(e, pid):
                    self.cands[pid].append(e)

    # ---- construction ------------------------------------------------------------

    def leaf_costs(self, lib):
        """Integer leaf costs and application cost. Size order: every leaf 1, application 0.
        Contribution order: one bit per tree node plus -log2 p(a) per leaf, p(a) Laplace-smoothed
        over leaf occurrences in currently established explanation trees, in 1/units-per-bit bits.
        With no established explanation every leaf has the same cost, so both orders coincide."""
        if self.cfg.order == "size":
            return {e: 1 for e in lib}, 0
        if self.cfg.order != "contrib":
            raise ValueError(self.cfg.order)
        t0 = time.process_time()
        use = {}
        for t in self.expl_tree.values():
            for a in _flatten(t):
                if a is not None:
                    use[a] = use.get(a, 0) + 1
        alpha = self.cfg.contrib_alpha
        q = self.cfg.cost_units_per_bit
        denom = sum(use.get(e, 0) for e in lib) + alpha * len(lib)
        leaf = {e: max(1, round(q * (1 - math.log2((use.get(e, 0) + alpha) / denom)))) for e in lib}
        self.order_cpu += time.process_time() - t0
        return leaf, q

    def enumerate(self, until):
        sub = self.sub
        lib = list(dict.fromkeys(self.library))
        leaf, app = self.leaf_costs(lib)
        by_cost = {}
        for e in lib:
            by_cost.setdefault(leaf[e], []).append(e)
            self.size_now[e] = 1
            self.mask_now[e] = (1 << self.atom_bit[e]) if e in self.atom_bit else 0
        seen = set()
        lo = min(by_cost)
        c_max = max(by_cost) * self.cfg.max_size + app * (self.cfg.max_size - 1)
        full = lo
        started = lo
        max_size = 1
        c = lo
        stop = False
        while c <= c_max and not stop:
            started = c
            # an atom already reached by a cheaper construction keeps that cheaper place
            new = [e for e in by_cost.get(c, ()) if e not in seen]
            seen.update(new)
            by_cost[c] = new
            for cl in sorted(k for k in by_cost if k <= c - app - lo):
                right = by_cost.get(c - app - cl)
                if not right:
                    continue
                for f in by_cost[cl]:
                    for a in right:
                        if sub.allocs >= until:
                            stop = True
                            break
                        self.visited += 1
                        r = sub.apply(f, a)
                        if r is None or r in seen:
                            continue
                        seen.add(r)
                        new.append(r)
                        if r in leaf:
                            continue
                        if r in self.withdrawn:
                            self.rebuilt.add(r)
                        s = self.size_now[f] + self.size_now[a]
                        max_size = max(max_size, s)
                        self.size_now[r] = s
                        self.parent[r] = (f, a)
                        mask = self.mask_now[f] | self.mask_now[a]
                        self.mask_now[r] = mask
                        # provenance first recorded through a withdrawn atom restarts at the rebuild
                        if r not in self.first or self.first[r][2] & self.gone_mask:
                            self.first[r] = (self.period, s, mask)
                        if r not in self.screened:
                            self.screen(r)
                    if stop:
                        break
                if stop:
                    break
            if not stop:
                full = c
            c += 1
        return full, started, len(seen), max_size, stop

    def tree(self, e, depth=0):
        # A withdrawn atom's construction pointer dates from before its promotion and may lead
        # back through terms later built on it; it is a leaf until rebuilt after withdrawal.
        if e in self.atom_meta or (e in self.withdrawn and e not in self.rebuilt):
            return e
        if depth > 64 or e not in self.parent:
            return None
        f, a = self.parent[e]
        return [self.tree(f, depth + 1), self.tree(a, depth + 1)]

    # ---- inquiry -----------------------------------------------------------------

    def ranked(self, pid):
        return sorted(self.cands[pid], key=lambda e: (self.size_now.get(e, 99), e))

    def _disagreement(self, pid, top, unobs):
        best_x, best, split = None, 1, 0
        for inp in unobs:
            preds = {self.predict(e, pid, inp) for e in top}
            split += len(preds) > 1
            if len(preds) > best:
                best_x, best = inp, len(preds)
        return best_x, best, split

    def choose_probes(self):
        tasks = []
        for pid in range(self.n):
            unobs = [x for x in self.domain[pid] if x not in self.obs[pid]]
            if not unobs:
                continue
            ranked = self.ranked(pid)
            if not ranked:
                continue
            top = ranked[: self.cfg.top_k]
            if self.status[pid] == "open":
                bx, score, split = self._disagreement(pid, top, unobs)
                lead = top[0]
                where = {"inputs_split": split, "unobserved": len(unobs), "max_distinct": score}
                if bx is not None:
                    tasks.append(((0, -score, pid), pid, "question", bx, unobs, where))
                elif self.passed[pid].get(lead, 0) == 0:
                    tasks.append(((1, pid), pid, "risky_test", None, unobs, where))
            else:
                tasks.append(((2, self.rng.random()), pid, "spot_check", None, unobs, None))
        tasks.sort(key=lambda t: t[0])
        chosen = []
        for _prio, pid, kind, bx, unobs, where in tasks[: self.cfg.probes_per_period]:
            if kind == "question" and self.cfg.probe_choice == "disagree":
                inp = bx
            else:
                inp = unobs[self.rng.randrange(len(unobs))]
            chosen.append((pid, kind, inp, where))
        self.events.append({
            "type": "probe_plan", "period": self.period, "candidates": len(tasks),
            "open_split": [[pid, kind, w["max_distinct"], w["inputs_split"]]
                           for _prio, pid, kind, _bx, _unobs, w in tasks if w is not None],
            "chosen": [pid for pid, _kind, _inp, _where in chosen],
        })
        return chosen

    def observe(self, pid, inp, kind, where=None):
        """`where`: the split of the top candidates over the unobserved inputs, as computed when
        the probe was chosen (None when choosing it computed none)."""
        ranked = self.ranked(pid)
        lead = ranked[0] if ranked else None
        top = ranked[: self.cfg.top_k]
        status = self.status[pid]
        before = {"n_obs": len(self.obs[pid]), "top_sizes": [self.size_now.get(e) for e in top],
                  "top_passed": [self.passed[pid].get(e, 0) for e in top]}
        pred = self.predict(lead, pid, inp) if lead is not None else None
        y = self.iface.observe(pid, inp)
        self.obs[pid][inp] = y
        if lead is not None and pred == y:
            self.passed[pid][lead] = self.passed[pid].get(lead, 0) + 1
        self.cands[pid] = [e for e in self.cands[pid] if self.predict(e, pid, inp) == y]
        after = self.ranked(pid)
        # The screening above computed every top candidate's prediction; these reads add no computation.
        preds = [self.predict(e, pid, inp) for e in top]
        self.events.append({
            "type": "probe", "period": self.period, "pid": pid, "kind": kind, "status": status,
            "input": list(inp) if isinstance(inp, tuple) else inp, "observed": y,
            "top": top, "top_predictions": preds,
            "top_unresolved": [self.unresolved(e, pid, inp) if v is None else None for e, v in zip(top, preds)],
            "candidates_before": len(ranked), "candidates_after": len(after),
            "lead_after": after[0] if after else None, "disagreement": where, **before,
        })
        if self.status[pid] == "established" and self.predict(self.expl[pid], pid, inp) != y:
            h = self.expl[pid]
            self.status[pid] = "open"
            self.expl[pid] = None
            self.expl_tree.pop(pid, None)
            self.passed[pid].pop(h, None)
            self.events.append({
                "type": "retract", "period": self.period, "pid": pid, "eid": h,
                "input": list(inp) if isinstance(inp, tuple) else inp, "observed": y,
                "atom_kept": h in self.atom_meta,
            })
        return y

    # ---- establishment and knowledge reuse ------------------------------------------

    def establish(self):
        newly = []
        for pid in range(self.n):
            if self.status[pid] != "open" or len(self.obs[pid]) < self.cfg.min_obs_to_establish:
                continue
            ranked = self.ranked(pid)
            if not ranked:
                continue
            lead = ranked[0]
            if self.passed[pid].get(lead, 0) < 1:
                continue
            self.status[pid] = "established"
            self.expl[pid] = lead
            tree = self.tree(lead)
            self.expl_tree[pid] = tree
            newly.append((pid, lead))
            self.events.append({
                "type": "establish", "period": self.period, "pid": pid, "eid": lead,
                "size": self.size_now.get(lead), "tree": tree, "n_obs": len(self.obs[pid]),
            })
        return newly

    def _add_atoms(self, batch):
        trees = {e: self.tree(e) for e, _ in batch}
        for e, meta in batch:
            if e in self.atom_meta:
                continue
            first_period, first_size, first_mask = self.first[e]
            meta = dict(meta)
            meta.setdefault("pids", [meta["pid"]] if "pid" in meta else [])
            meta["period"] = self.period
            meta["size_at_promotion"] = self.size_now.get(e)
            meta["tree"] = trees[e]
            meta["parents"] = sorted({x for x in _flatten(trees[e]) if x is not None})
            meta["first_period"] = first_period
            meta["first_size"] = first_size
            meta["first_parents"] = sorted(a for a, bit in self.atom_bit.items() if first_mask >> bit & 1)
            meta["generation"] = 1 + max(((self.atom_meta.get(b) or self.withdrawn[b])["generation"]
                                          for b in meta["first_parents"]), default=0)
            self.atom_meta[e] = meta
            self.atom_bit[e] = len(self.atom_bit)
            self.library.append(e)
            self.promotions.append({"period": self.period, "eid": e, "size": meta["size_at_promotion"], "source": meta["source"]})

    def dl(self, e):
        v = self._dl.get(e)
        if v is None:
            k = self.sub.keys[e]
            v = description_length(k[0], k[1])
            self._dl[e] = v
        return v

    def promote(self, newly):
        mode = self.cfg.reuse
        if mode in ("explain", "explain_gen1"):
            batch = {}
            for pid, e in newly:
                if e in self.withdrawn:
                    continue
                if e in self.atom_meta:
                    self.atom_meta[e]["pids"].append(pid)
                elif mode == "explain_gen1" and self.first[e][2] != 0:
                    continue
                elif e in batch:
                    batch[e]["pids"].append(pid)
                else:
                    batch[e] = {"source": "explanation", "pid": pid, "pids": [pid]}
            self._add_atoms(list(batch.items()))
            return
        if mode == "none":
            return
        quota = [y for y in self.cfg.yoke if y["period"] == self.period]
        if not quota:
            return
        if mode == "intrinsic":
            pool = [
                e for e in self.size_now
                if e not in self.atom_meta and is_intrinsic_relevant_tool(self.sub.keys[e])
            ]
            pool.sort(key=lambda e: (self.dl(e), e))
            self._add_atoms([(e, {"source": "intrinsic_dl"}) for e in pool[: len(quota)]])
            return
        if mode == "random":
            chosen = self._matched_draw([q["size"] for q in quota], self.rng, set())
            self._add_atoms([(e, {"source": "random_matched_size"}) for e in chosen])
            return
        raise ValueError(mode)

    def _matched_draw(self, sizes, rng, excluded, accept=None):
        """One constructed behaviour per requested size, drawn uniformly among non-atoms of that
        size (any size if none), excluding `excluded` and earlier draws; a draw that `accept`
        rejects is excluded and redrawn."""
        chosen = []
        excluded = set(excluded)
        for size in sizes:
            while True:
                taken = set(chosen)
                free = [e for e in self.size_now if e not in self.atom_meta and e not in excluded and e not in taken]
                pool = [e for e in free if self.size_now[e] == size] or free
                if not pool:
                    break
                pool.sort()
                e = pool[rng.randrange(len(pool))]
                if accept is None or accept(e):
                    chosen.append(e)
                    break
                excluded.add(e)
        return chosen

    def recorded_mask(self, e):
        """Atom bits of the term's last and first recorded constructions."""
        return self.mask_now.get(e, 0) | self.first.get(e, (0, 0, 0))[2]

    def built_on(self, e, atoms, mask):
        """Whether term e's recorded construction uses an atom of `atoms` (whose bits are `mask`)."""
        return bool(self.recorded_mask(e) & mask) or bool(atoms & set(_flatten(self.tree(e))))

    def withdraw(self, atoms):
        """Remove acquired atoms from the library for all later construction, and drop every
        candidate hypothesis built on them unless it is a current explanation; a dropped
        hypothesis is screened afresh if search rebuilds it. Under withdraw="control" each atom
        is replaced by a behaviour of the same promotion size drawn from the Core's own
        constructions that is not built on a withdrawn atom and was no candidate or explanation
        of any phenomenon at the fork."""
        atoms = [a for a in self.library if a in atoms and self.atom_meta[a]["source"] == "explanation"]
        if self.cfg.withdraw == "keep" or not atoms:
            return
        if self.cfg.withdraw not in ("control", "remove"):
            raise ValueError(self.cfg.withdraw)
        gone = set(atoms)
        mask = 0
        for a in atoms:
            mask |= 1 << self.atom_bit[a]
        self.gone_mask |= mask
        explanations = {e for e in self.expl if e is not None}
        grounded = {e for c in self.cands for e in c} | explanations
        dropped = {e for c in self.cands for e in c if e not in explanations and self.built_on(e, gone, mask)}
        purged = 0
        for pid in range(self.n):
            kept = [e for e in self.cands[pid] if e not in dropped]
            purged += len(self.cands[pid]) - len(kept)
            self.cands[pid] = kept
        self.screened -= dropped
        sizes = [self.atom_meta[a]["size_at_promotion"] for a in atoms]
        chosen = []
        if self.cfg.withdraw == "control":
            excluded = grounded | gone | {e for e in self.size_now if self.recorded_mask(e) & mask}
            rng = random.Random(("pgc-control", self.cfg.seed).__repr__())
            chosen = self._matched_draw(sizes, rng, excluded,
                                        lambda e: not gone & set(_flatten(self.tree(e))))
        for a in atoms:
            self.withdrawn[a] = {**self.atom_meta.pop(a), "withdrawn_period": self.period}
            self.library.remove(a)
            self.size_now[a] = self.first[a][1]
        self._add_atoms([(e, {"source": "control_matched_size"}) for e in chosen])
        self.events.append({"type": "withdraw", "period": self.period, "atoms": atoms,
                            "controls": chosen, "purged_candidates": purged})

    # ---- lifetime ----------------------------------------------------------------

    def run(self):
        for pid in range(self.n):
            for inp in self.battery[self.arity[pid]]:
                self.obs[pid][inp] = self.iface.observe(pid, inp)
        cpu0 = time.process_time()
        for p in range(1, self.cfg.periods + 1):
            self.period = p
            if self.intervention is not None and p == self.cfg.fork_period + 1:
                self.withdraw(self.intervention(self))
            full, started, seen, max_size, budget_stop = self.enumerate(p * self.cfg.allocs_per_period)
            allocs_after_enumeration = self.sub.allocs
            probes = self.choose_probes()
            kinds = {}
            for pid, kind, inp, where in probes:
                self.observe(pid, inp, kind, where)
                kinds[kind] = kinds.get(kind, 0) + 1
            newly = self.establish()
            self.promote(newly)
            self.period_logs.append({
                "period": p, "full_cost": full, "started_cost": started, "max_size": max_size,
                "budget_stop": budget_stop, "seen": seen, "visited": self.visited,
                "allocs_after_enumeration": allocs_after_enumeration,
                "order_cpu_sec": round(self.order_cpu, 4),
                "library": len(self.library), "evals": self.sub.evals, "allocs": self.sub.allocs,
                "fails": self.sub.fails, "bank": len(self.sub.keys), "probes": kinds,
                "observations": self.iface.observations,
                "established": sum(1 for s in self.status if s == "established"),
                "newly_established": len(newly),
                "cpu_sec": round(time.process_time() - cpu0, 2),
            })
        return self.record()

    def record(self):
        keys = self.sub.keys
        atoms = {}
        for e, m in list(self.atom_meta.items()) + list(self.withdrawn.items()):
            atoms[str(e)] = {**m, "key": _key_json(keys[e])}
        phen = []
        for pid in range(self.n):
            h = self.expl[pid]
            ranked = self.ranked(pid)
            phen.append({
                "pid": pid,
                "arity": self.arity[pid],
                "status": self.status[pid],
                "explanation": h,
                "explanation_tree": self.tree(h) if h is not None else None,
                "explanation_size": self.size_now.get(h) if h is not None else None,
                "n_candidates": len(self.cands[pid]),
                "leading": ranked[0] if ranked else None,
                "observations": [[list(k) if isinstance(k, tuple) else k, v] for k, v in sorted(self.obs[pid].items())],
            })
        return {
            "config": asdict(self.cfg),
            "atoms": atoms,
            "library_order": list(self.library),
            "phenomena": phen,
            "events": self.events,
            "period_logs": self.period_logs,
            "promotions": self.promotions,
            "totals": {
                "evals": self.sub.evals, "allocs": self.sub.allocs, "fails": self.sub.fails,
                "bank": len(self.sub.keys), "observations": self.iface.observations,
            },
        }


def _flatten(t):
    if t is None:
        return [None]
    if isinstance(t, int):
        return [t]
    out = []
    for c in t:
        out.extend(_flatten(c))
    return out


def _key_json(k):
    def conv(x):
        if isinstance(x, tuple):
            return [conv(y) for y in x]
        return x
    return [k[0], conv(k[1])]
