"""Pure {S, K} learner with unified 3-state executable dependency tracking (FKC-034).

Resolves FKC-033 P2-3 structurally: tracks both uncompiled parent edges (left, right)
and compiled rule edges (('D', v) inside raw_body) via a strict 3-state DAG refcounter:
  MODE_DEAD   = 0  (evicted, uncomp_ref == 0, comp_ref == 0, rules[u] is None)
  MODE_UNCOMP = 1  ((active or uncomp_ref > 0) and comp_ref == 0 and rules[u] is None)
  MODE_COMP   = 2  (rules[u] is not None and (active or comp_ref > 0))

Compiled tombstones stay live with full storage charged in effective_retention_nodes:
  effective_retention_nodes = active_retention_nodes
                              + 2 * tombstone_uncomp_count
                              + 2 * tombstone_comp_count
                              + tombstone_comp_raw_nodes

Reuses verified SparseBucketPairScheduler from fkc033.sk_learner (hashed in provenance).
"""

from collections import Counter, deque
from dataclasses import dataclass
from random import Random
import heapq
import statistics
import time

from fkc033.sk_learner import ABSTAIN_KEYS, PAIR_SHIFT, SparseBucketPairScheduler
from fkc034.sk_core import (
    count_dangling_in_term,
    description_length,
    eval_demand,
    expr_to_json,
    extract_comp_deps,
    is_proper_canon,
    is_relevant_entry,
    is_relevant_proper,
    proper_leaves,
    sig_code,
    structural_flags,
    summarize_sig_counts,
    tree_node_count,
)

MODE_DEAD = 0
MODE_UNCOMP = 1
MODE_COMP = 2


@dataclass
class Entry:
    eid: int
    left: int
    right: int
    key: tuple
    arity: int
    dl: int
    prim_leaves: int
    dag_depth: int
    window: int
    admit_exec_alloc: int
    is_proper: bool
    is_relevant: bool
    is_u_hard: bool
    is_u5_a4: bool
    is_u5_a4_dl_ge12: bool
    is_beyond_sk7: bool
    is_rel_ge6: bool
    is_rel_ge8: bool
    sig: int
    compiled: bool = False
    raw_nodes: int = 0
    use_count: int = 0
    attempts: int = 0


class SKLearner:
    """Bounded or unbounded pure {S, K} learner with exact transitive dependency integrity."""

    def __init__(
        self,
        name,
        panels,
        limits,
        total_budget,
        seed=34123,
        compiled_exec=True,
        lazy_compile_at=None,
        sched_key_mode="prim_leaves",
        max_admit_dl=None,
        k_cap=None,
        evict_policy=None,
        core_frac=0.75,
        tenure_grace=500,
        record_stream=False,
        check_integrity_every_step=False,
    ):
        assert sched_key_mode in ("prim_leaves", "dl")
        if k_cap is not None:
            assert evict_policy in (
                "static_small", "dl_compact", "dual_tier",
                "backbone_tenured", "fifo_recent", "random_evict",
            )
        self.name = name
        self.panels = panels
        self.limits = dict(limits)
        self.max_allocs = limits["max_allocs"]
        self.total_budget = total_budget
        self.seed = seed
        self.compiled_exec = compiled_exec
        self.lazy_compile_at = lazy_compile_at if compiled_exec else None
        self.sched_key_mode = sched_key_mode
        self.max_admit_dl = max_admit_dl
        self.k_cap = k_cap
        self.evict_policy = evict_policy
        self.core_cap = (
            max(1, int(round(k_cap * core_frac)))
            if (k_cap is not None and evict_policy == "dual_tier")
            else None
        )
        self.res_cap = (k_cap - self.core_cap) if self.core_cap is not None else None
        self.tenure_grace = tenure_grace
        self.record_stream = record_stream
        self.check_integrity_every_step = check_integrity_every_step

        self.bank = []
        self.rules = [] if compiled_exec else None
        self.seen = {}  # canonical key -> active eid
        self.tried = set()

        # First canonical eid per distinct behavioral key (for equational streams)
        self.first_admit_eid = {}
        self.id_to_canon = []

        # Counters & alloc ledger
        self.attempts = 0
        self.admitted = 0
        self.duplicates = 0
        self.abstains = 0
        self.abstain_reasons = {k: 0 for k in ABSTAIN_KEYS}
        self.prim_steps = 0
        self.macro_steps = 0
        self.eval_allocs = 0
        self.canon_allocs = 0
        self.compile_allocs = 0
        self.exec_allocs = 0
        self.rewrite_allocs = 0
        self.lazy_compile_attempts = 0
        self.lazy_compile_failures = 0
        self.compiled_derived_count = 0
        self.filtered_count = 0
        self.runtime_dangling_hits = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0

        # Online law-shortcutting counters (E3c)
        self.skip_theory = None
        self.charge_rewrite_steps = False
        self.verify_skips = False
        self.online_skips = 0
        self.online_skip_wrong = 0
        self.online_rewrite_steps_total = 0

        # Unified 3-state retention & tombstone accounting
        self.active_retention_nodes = 0
        self.peak_effective_retention_nodes = 0
        self.peak_tombstone_comp_count = 0
        self.peak_tombstone_comp_raw_nodes = 0
        self.uncomp_ref = []
        self.comp_ref = []
        self.node_mode = []
        self.node_tomb = []
        self.tomb_raw = []
        self.comp_deps = []
        self.tombstone_uncomp_count = 0
        self.tombstone_comp_count = 0
        self.tombstone_comp_raw_nodes = 0

        self.sched = SparseBucketPairScheduler(seed)

        # Bounded working-bank state
        self.active_ids = set() if k_cap is not None else None
        self.active_all = {0, 1} if k_cap is not None else None
        self.evictions = 0
        self.rejected_by_cap = 0
        self.reconstructions = 0
        self._eval_evicted_ever = set()

        # Policy-specific structures
        self.dl_heap = []
        self.prev_cap_dl_max = None
        self.dl_max_monotone_violations = 0

        self.core_ids = set() if evict_policy == "dual_tier" else None
        self.core_heap = []
        self.res_ids = set() if evict_policy == "dual_tier" else None
        self.res_q = deque()

        self.fifo_q = deque()
        self.rand_list = []
        self.rand_pos = {}
        self.evict_rng = Random(seed * 20011 + 31) if evict_policy == "random_evict" else None

        self.live_children = []
        self.bb_heap = []
        self.matured_ids = set() if evict_policy == "backbone_tenured" else None
        self.pending_q = deque()
        self.admit_seq = 0
        self.bb_victim_lc_sum = 0
        self.bb_victim_nonzero_lc = 0
        self.bb_victim_age_sum = 0
        self.bb_victim_min_age = None
        self.bb_fallback_evictions = 0

        # Collision & novel event streams by window (when record_stream=True)
        self.dups_by_window = {}
        self.novs_by_window = {}
        self.admits_by_window = {}

        # Strictly EVALUATOR_ONLY 3-tier hit sets (never read by learner)
        self.all_generated_keys = set()
        self.gen_proper = set()
        self.gen_u_core = set()
        self.gen_u_ext = set()
        self.gen_u_hard = set()
        self.gen_u5_a3 = set()
        self.gen_u5_a4 = set()
        self.gen_u5_a4_dl_ge12 = set()
        self.gen_bsk7 = set()
        self.gen_rel_ge6 = set()
        self.gen_rel_ge8 = set()

        self.adm_u_core = set()
        self.adm_u_ext = set()
        self.adm_u_hard = set()
        self.adm_u5_a3 = set()
        self.adm_u5_a4 = set()
        self.adm_u5_a4_dl_ge12 = set()
        self.adm_bsk7 = set()
        self.adm_rel_ge6 = set()
        self.adm_rel_ge8 = set()

        self.discovered_sig_counts = Counter()
        self.windows = []
        self.integrity_all_windows_ok = True
        self.integrity_reports = []
        self._init_primitives()

    def _effective_retention(self):
        return (
            self.active_retention_nodes
            + 2 * self.tombstone_uncomp_count
            + 2 * self.tombstone_comp_count
            + self.tombstone_comp_raw_nodes
        )

    def _update_peak_retention(self):
        eff = self._effective_retention()
        if eff > self.peak_effective_retention_nodes:
            self.peak_effective_retention_nodes = eff
        if self.tombstone_comp_count > self.peak_tombstone_comp_count:
            self.peak_tombstone_comp_count = self.tombstone_comp_count
        if self.tombstone_comp_raw_nodes > self.peak_tombstone_comp_raw_nodes:
            self.peak_tombstone_comp_raw_nodes = self.tombstone_comp_raw_nodes

    def _update_tomb_entry(self, u):
        is_act = u in self.active_ids
        m = self.node_mode[u]
        want_t = 0 if (is_act or m == MODE_DEAD) else m
        want_r = self.bank[u].raw_nodes if want_t == MODE_COMP else 0
        old_t = self.node_tomb[u]
        old_r = self.tomb_raw[u]
        if old_t == want_t and old_r == want_r:
            return
        if old_t == MODE_UNCOMP:
            self.tombstone_uncomp_count -= 1
        elif old_t == MODE_COMP:
            self.tombstone_comp_count -= 1
            self.tombstone_comp_raw_nodes -= old_r
        if want_t == MODE_UNCOMP:
            self.tombstone_uncomp_count += 1
        elif want_t == MODE_COMP:
            self.tombstone_comp_count += 1
            self.tombstone_comp_raw_nodes += want_r
        self.node_tomb[u] = want_t
        self.tomb_raw[u] = want_r

    def _uncomp_parents(self, u):
        eu = self.bank[u]
        la, ra = eu.left, eu.right
        if la >= 2 and ra >= 2:
            return (la,) if la == ra else (la, ra)
        if la >= 2:
            return (la,)
        if ra >= 2:
            return (ra,)
        return ()

    def _sync_node(self, start_eids):
        """Exact amortized O(1) 3-state transition over strict acyclic DAG (dep < u)."""
        stack = [start_eids] if isinstance(start_eids, int) else list(start_eids)
        while stack:
            u = stack.pop()
            if u < 2:
                continue
            is_act = u in self.active_ids
            has_rule = (self.rules is not None and self.rules[u] is not None)
            cr = self.comp_ref[u]
            ur = self.uncomp_ref[u]
            if is_act:
                want = MODE_COMP if has_rule else MODE_UNCOMP
            elif cr > 0:
                assert has_rule, f"Dangling invariant breach: evicted eid={u} comp_ref={cr} rules[u]=None"
                want = MODE_COMP
            elif ur > 0:
                want = MODE_UNCOMP
            else:
                want = MODE_DEAD

            have = self.node_mode[u]
            if have != want:
                eu = self.bank[u]
                old_cd = self.comp_deps[u] if have == MODE_COMP else ()
                new_cd = self.comp_deps[u] if want == MODE_COMP else ()
                u_parents = self._uncomp_parents(u) if (have == MODE_UNCOMP or want == MODE_UNCOMP) else ()

                # Increment new outgoing refs BEFORE decrementing old refs.
                if want == MODE_COMP:
                    for v in new_cd:
                        self.comp_ref[v] += 1
                        stack.append(v)
                elif want == MODE_UNCOMP:
                    for p in u_parents:
                        self.uncomp_ref[p] += 1
                        stack.append(p)

                if have == MODE_COMP and want != MODE_COMP:
                    self.rules[u] = None
                    eu.compiled = False
                    eu.raw_nodes = 0
                    self.comp_deps[u] = ()

                if have == MODE_COMP:
                    for v in old_cd:
                        self.comp_ref[v] -= 1
                        assert self.comp_ref[v] >= 0
                        stack.append(v)
                elif have == MODE_UNCOMP:
                    for p in u_parents:
                        self.uncomp_ref[p] -= 1
                        assert self.uncomp_ref[p] >= 0
                        stack.append(p)

                self.node_mode[u] = want
            self._update_tomb_entry(u)

    def verify_executable_integrity(self):
        """Independent transitive BFS verifying compiled and uncompiled dependencies."""
        if self.k_cap is None:
            dangling = 0
            if self.rules is not None:
                for u in range(2, len(self.bank)):
                    r = self.rules[u]
                    if r is not None:
                        for v in extract_comp_deps(r[1]):
                            if self.rules[v] is None:
                                dangling += 1
            return {
                "ok": dangling == 0 and self.runtime_dangling_hits == 0,
                "dangling_refs": dangling,
                "leaked_dead_rules": 0,
                "bfs_uncomp_tombs": 0,
                "tracked_uncomp_tombs": 0,
                "bfs_comp_tombs": 0,
                "tracked_comp_tombs": 0,
                "bfs_comp_raw_nodes": 0,
                "tracked_comp_raw_nodes": 0,
                "runtime_dangling_hits": self.runtime_dangling_hits,
            }

        visited = set()
        stack = [u for u in self.active_ids if u >= 2]
        dangling = 0
        bfs_uncomp = 0
        bfs_comp = 0
        bfs_comp_raw = 0
        while stack:
            u = stack.pop()
            if u < 2 or u in visited:
                continue
            visited.add(u)
            is_act = u in self.active_ids
            has_rule = (self.rules is not None and self.rules[u] is not None)
            if has_rule:
                if not is_act:
                    bfs_comp += 1
                    bfs_comp_raw += tree_node_count(self.rules[u][1])
                for v in extract_comp_deps(self.rules[u][1]):
                    if self.rules[v] is None:
                        dangling += 1
                    elif v not in visited:
                        stack.append(v)
            else:
                if not is_act:
                    bfs_uncomp += 1
                eu = self.bank[u]
                if eu.left >= 2 and eu.left not in visited:
                    stack.append(eu.left)
                if eu.right >= 2 and eu.right not in visited:
                    stack.append(eu.right)

        leaked = 0
        if self.rules is not None:
            for u in range(2, len(self.bank)):
                if u not in visited and self.rules[u] is not None:
                    leaked += 1

        ok = (
            dangling == 0
            and leaked == 0
            and self.runtime_dangling_hits == 0
            and bfs_uncomp == self.tombstone_uncomp_count
            and bfs_comp == self.tombstone_comp_count
            and bfs_comp_raw == self.tombstone_comp_raw_nodes
        )
        return {
            "ok": ok,
            "dangling_refs": dangling,
            "leaked_dead_rules": leaked,
            "bfs_uncomp_tombs": bfs_uncomp,
            "tracked_uncomp_tombs": self.tombstone_uncomp_count,
            "bfs_comp_tombs": bfs_comp,
            "tracked_comp_tombs": self.tombstone_comp_count,
            "bfs_comp_raw_nodes": bfs_comp_raw,
            "tracked_comp_raw_nodes": self.tombstone_comp_raw_nodes,
            "runtime_dangling_hits": self.runtime_dangling_hits,
        }

    def _append_tracking_slot(self):
        self.uncomp_ref.append(0)
        self.comp_ref.append(0)
        self.node_mode.append(MODE_DEAD)
        self.node_tomb.append(0)
        self.tomb_raw.append(0)
        self.comp_deps.append(())
        self.live_children.append(0)

    def _pop_tracking_slot(self):
        self.uncomp_ref.pop()
        self.comp_ref.pop()
        self.node_mode.pop()
        self.node_tomb.pop()
        self.tomb_raw.pop()
        self.comp_deps.pop()
        self.live_children.pop()

    def _init_primitives(self):
        for sym in ("K", "S"):
            ok, rsn, ca, raw_pair, cb, _ps, _ms, _ea, _cal = eval_demand(
                sym, need_raw=(self.rules is not None), **self.limits
            )
            assert ok, f"Primitive {sym} failed: {rsn}"
            key = (ca, cb)
            eid = len(self.bank)
            dl = description_length(ca, cb)
            is_prop = is_proper_canon(cb)
            fl = structural_flags(ca, cb)
            e = Entry(
                eid=eid, left=-1, right=-1, key=key, arity=ca,
                dl=dl, prim_leaves=1, dag_depth=0, window=0, admit_exec_alloc=0,
                is_proper=is_prop, is_relevant=is_relevant_entry(ca, cb),
                is_u_hard=False, is_u5_a4=False, is_u5_a4_dl_ge12=False,
                is_beyond_sk7=False, is_rel_ge6=False, is_rel_ge8=False,
                sig=sig_code(fl),
            )
            if self.rules is not None:
                self.rules.append(raw_pair)
                e.compiled = True
            self.bank.append(e)
            self.seen[key] = eid
            self.first_admit_eid[key] = eid
            self.id_to_canon.append(eid)
            self._append_tracking_slot()
            self.admitted += 1
            self._record_gen_hit(key, is_prop, ca, cb)
            self._record_adm_hit(key, is_prop, ca, cb)
            self.sched.add(eid, dl if self.sched_key_mode == "dl" else 1)

    def _record_gen_hit(self, key, is_prop, ca, cb):
        p = self.panels
        if key not in self.all_generated_keys:
            self.all_generated_keys.add(key)
            self.discovered_sig_counts[sig_code(structural_flags(ca, cb))] += 1
        elif len(self.bank) <= 2:
            self.discovered_sig_counts[sig_code(structural_flags(ca, cb))] += 1
        if key in p["u_core"]:
            self.gen_u_core.add(key)
        if key in p["u_ext"]:
            self.gen_u_ext.add(key)
        if key in p["u_hard"]:
            self.gen_u_hard.add(key)
        if key in p["u5_a3"]:
            self.gen_u5_a3.add(key)
        if key in p["u5_a4"]:
            self.gen_u5_a4.add(key)
            if key in p["u5_a4_dl_ge12"]:
                self.gen_u5_a4_dl_ge12.add(key)
        if is_prop:
            self.gen_proper.add(key)
            if key not in p["raw_sk_7"]:
                self.gen_bsk7.add(key)
            if is_relevant_proper(ca, cb):
                lv = proper_leaves(cb)
                if lv >= 6:
                    self.gen_rel_ge6.add(key)
                if lv >= 8:
                    self.gen_rel_ge8.add(key)

    def _record_adm_hit(self, key, is_prop, ca, cb):
        p = self.panels
        if key in p["u_core"]:
            self.adm_u_core.add(key)
        if key in p["u_ext"]:
            self.adm_u_ext.add(key)
        if key in p["u_hard"]:
            self.adm_u_hard.add(key)
        if key in p["u5_a3"]:
            self.adm_u5_a3.add(key)
        if key in p["u5_a4"]:
            self.adm_u5_a4.add(key)
            if key in p["u5_a4_dl_ge12"]:
                self.adm_u5_a4_dl_ge12.add(key)
        if is_prop:
            if key not in p["raw_sk_7"]:
                self.adm_bsk7.add(key)
            if is_relevant_proper(ca, cb):
                lv = proper_leaves(cb)
                if lv >= 6:
                    self.adm_rel_ge6.add(key)
                if lv >= 8:
                    self.adm_rel_ge8.add(key)

    def _exec_expr(self, eid, memo):
        v = memo.get(eid)
        if v is not None:
            return v
        if eid == 0:
            res = "K"
        elif eid == 1:
            res = "S"
        elif self.rules is not None and self.rules[eid] is not None:
            res = ("D", eid)
        else:
            e = self.bank[eid]
            res = (self._exec_expr(e.left, memo), self._exec_expr(e.right, memo))
        memo[eid] = res
        return res

    def pure_sk_expr(self, eid, memo):
        """Unfold eid strictly to pure {K, S} binary tree (independent of rules table)."""
        v = memo.get(eid)
        if v is not None:
            return v
        if eid == 0:
            res = "K"
        elif eid == 1:
            res = "S"
        else:
            e = self.bank[eid]
            res = (self.pure_sk_expr(e.left, memo), self.pure_sk_expr(e.right, memo))
        memo[eid] = res
        return res

    def _maybe_lazy_compile(self, eid, target_budget):
        if eid < 2 or self.rules is None or self.rules[eid] is not None:
            return True
        e = self.bank[eid]
        e.use_count += 1
        if e.use_count < self.lazy_compile_at:
            return True
        if target_budget is not None and self.exec_allocs + self.max_allocs > target_budget:
            return False
        self.lazy_compile_attempts += 1
        memo = {}
        ta = self._exec_expr(e.left, memo)
        tb = self._exec_expr(e.right, memo)
        self.runtime_dangling_hits += count_dangling_in_term((ta, tb), self.rules)
        ok, _rsn, _ca, raw_pair, _cb, ps, ms, ea, cal = eval_demand(
            (ta, tb), rules=self.rules, need_raw=True, **self.limits
        )
        cost = ea + cal
        self.compile_allocs += cost
        self.exec_allocs += cost
        self.prim_steps += ps
        self.macro_steps += ms
        if ok and raw_pair is not None:
            self.rules[eid] = raw_pair
            rb_nodes = tree_node_count(raw_pair[1])
            self.comp_deps[eid] = extract_comp_deps(raw_pair[1])
            e.compiled = True
            e.raw_nodes = rb_nodes
            self.active_retention_nodes += rb_nodes
            self.compiled_derived_count += 1
            if self.k_cap is not None:
                self._sync_node(eid)
            self._update_peak_retention()
        else:
            self.lazy_compile_failures += 1
        return True

    def _peek_heap_max_dl(self, heap, member_set):
        while heap:
            neg_dl, _npl, _neid, eid = heap[0]
            if eid in member_set:
                return (-neg_dl, eid)
            heapq.heappop(heap)
        return None

    def _pop_heap_max_dl(self, heap, member_set):
        while heap:
            neg_dl, _npl, _neid, eid = heapq.heappop(heap)
            if eid in member_set:
                return (-neg_dl, eid)
        raise RuntimeError("Empty max-dl heap while member_set non-empty")

    def _finalize_eviction(self, victim):
        ev = self.bank[victim]
        self.active_ids.remove(victim)
        self.active_all.remove(victim)
        if self.seen.get(ev.key) == victim:
            del self.seen[ev.key]
        self._eval_evicted_ever.add(ev.key)
        self.evictions += 1

        self.active_retention_nodes -= (2 + ev.raw_nodes)
        # Keep compiled rules alive while comp_ref[victim] > 0; _sync_node releases or converts to tombstone.
        self._sync_node(victim)

        if self.evict_policy == "backbone_tenured":
            self.matured_ids.discard(victim)
            parents = (ev.left,) if ev.left == ev.right else (ev.left, ev.right)
            for p in parents:
                if p >= 2:
                    self.live_children[p] -= 1
                    if p in self.matured_ids and p in self.active_ids:
                        ep = self.bank[p]
                        heapq.heappush(self.bb_heap, (self.live_children[p], -ep.prim_leaves, -p, p))

    def _pop_oldest_from_deque(self, dq, member_set):
        while dq:
            cand = dq.popleft()
            if cand in member_set:
                return cand
        raise RuntimeError("Empty deque while member_set non-empty")

    def _mature_tenured(self):
        pq = self.pending_q
        next_seq = self.admit_seq + 1
        g = self.tenure_grace
        act = self.active_ids
        mat = self.matured_ids
        h = self.bb_heap
        lc = self.live_children
        bank = self.bank
        while pq and (next_seq - pq[0][1]) >= g:
            eid, _sq = pq.popleft()
            if eid in act and eid not in mat:
                mat.add(eid)
                e = bank[eid]
                heapq.heappush(h, (lc[eid], -e.prim_leaves, -eid, eid))

    def _admit_bounded(self, eid, dl, prim_l, a, b):
        pol = self.evict_policy
        full = len(self.active_ids) >= self.k_cap

        if pol == "static_small":
            if full:
                self.rejected_by_cap += 1
                return False
            self.active_ids.add(eid)
            self.active_all.add(eid)
            return True

        if pol == "dl_compact":
            if full:
                top = self._peek_heap_max_dl(self.dl_heap, self.active_ids)
                if top is not None and dl > top[0]:
                    self.rejected_by_cap += 1
                    return False
                _vdl, victim = self._pop_heap_max_dl(self.dl_heap, self.active_ids)
                self._finalize_eviction(victim)
            self.active_ids.add(eid)
            self.active_all.add(eid)
            heapq.heappush(self.dl_heap, (-dl, -prim_l, -eid, eid))
            if len(self.active_ids) == self.k_cap:
                cur_max = self._peek_heap_max_dl(self.dl_heap, self.active_ids)[0]
                if self.prev_cap_dl_max is not None and cur_max > self.prev_cap_dl_max:
                    self.dl_max_monotone_violations += 1
                self.prev_cap_dl_max = cur_max
            return True

        if pol == "dual_tier":
            if len(self.core_ids) < self.core_cap:
                self.core_ids.add(eid)
                heapq.heappush(self.core_heap, (-dl, -prim_l, -eid, eid))
                self.active_ids.add(eid)
                self.active_all.add(eid)
                return True
            top = self._peek_heap_max_dl(self.core_heap, self.core_ids)
            if top is not None and dl <= top[0]:
                _vdl, displaced = self._pop_heap_max_dl(self.core_heap, self.core_ids)
                self.core_ids.remove(displaced)
                self.core_ids.add(eid)
                heapq.heappush(self.core_heap, (-dl, -prim_l, -eid, eid))
                if len(self.res_ids) >= self.res_cap:
                    victim = self._pop_oldest_from_deque(self.res_q, self.res_ids)
                    self.res_ids.remove(victim)
                    self._finalize_eviction(victim)
                self.res_ids.add(displaced)
                self.res_q.append(displaced)
            else:
                if len(self.res_ids) >= self.res_cap:
                    victim = self._pop_oldest_from_deque(self.res_q, self.res_ids)
                    self.res_ids.remove(victim)
                    self._finalize_eviction(victim)
                self.res_ids.add(eid)
                self.res_q.append(eid)
            self.active_ids.add(eid)
            self.active_all.add(eid)
            return True

        if pol == "backbone_tenured":
            self._mature_tenured()
            if full:
                victim = None
                while self.bb_heap:
                    lc_snap, _npl, _neid, cand = heapq.heappop(self.bb_heap)
                    if cand not in self.matured_ids or cand not in self.active_ids:
                        continue
                    if lc_snap != self.live_children[cand]:
                        continue
                    victim = cand
                    break
                if victim is None:
                    self.bb_fallback_evictions += 1
                    while self.pending_q:
                        cand, _sq = self.pending_q.popleft()
                        if cand in self.active_ids:
                            victim = cand
                            break
                assert victim is not None
                vlc = self.live_children[victim]
                self.bb_victim_lc_sum += vlc
                if vlc > 0:
                    self.bb_victim_nonzero_lc += 1
                v_age = (self.admit_seq + 1) - (victim - 1)
                self.bb_victim_age_sum += v_age
                if self.bb_victim_min_age is None or v_age < self.bb_victim_min_age:
                    self.bb_victim_min_age = v_age
                self._finalize_eviction(victim)
            self.admit_seq += 1
            self.active_ids.add(eid)
            self.active_all.add(eid)
            self.pending_q.append((eid, self.admit_seq))
            parents = (a,) if a == b else (a, b)
            for p in parents:
                if p >= 2:
                    self.live_children[p] += 1
            return True

        if pol == "fifo_recent":
            if full:
                victim = self._pop_oldest_from_deque(self.fifo_q, self.active_ids)
                self._finalize_eviction(victim)
            self.active_ids.add(eid)
            self.active_all.add(eid)
            self.fifo_q.append(eid)
            return True

        if pol == "random_evict":
            if full:
                idx = self.evict_rng.randrange(len(self.rand_list))
                victim = self.rand_list[idx]
                last = self.rand_list.pop()
                if idx < len(self.rand_list):
                    self.rand_list[idx] = last
                    self.rand_pos[last] = idx
                del self.rand_pos[victim]
                self._finalize_eviction(victim)
            self.active_ids.add(eid)
            self.active_all.add(eid)
            self.rand_pos[eid] = len(self.rand_list)
            self.rand_list.append(eid)
            return True

        raise ValueError(f"Unknown evict_policy: {pol}")

    def _step_one_pair(self, window_idx, target_budget, need_raw_on_admit):
        if target_budget is not None and self.exec_allocs + self.max_allocs > target_budget:
            return False
        pair = self.sched.next_pair(active_all=self.active_all)
        if pair is None:
            return False
        a, b = pair

        # Optional online law-shortcutting (E3c)
        if self.skip_theory is not None:
            ca_id = self.id_to_canon[a]
            cb_id = self.id_to_canon[b]
            rew, rsteps = self.skip_theory.rewrite((ca_id, cb_id), max_steps=6, allow_unfold=True)
            self.online_rewrite_steps_total += rsteps
            if self.charge_rewrite_steps and rsteps > 0:
                self.rewrite_allocs += rsteps
                self.exec_allocs += rsteps
                if target_budget is not None and self.exec_allocs + self.max_allocs > target_budget:
                    return False
            if rsteps > 0 and isinstance(rew, int) and rew < len(self.bank):
                pred_key = self.bank[rew].key
                if pred_key in self.seen:
                    if self.verify_skips:
                        vm = {}
                        ok_v, _r, cv_a, _rp, cv_b, *_ = eval_demand(
                            (self._exec_expr(a, vm), self._exec_expr(b, vm)),
                            rules=self.rules, need_raw=False, **self.limits,
                        )
                        if not ok_v or (cv_a, cv_b) != pred_key:
                            self.online_skip_wrong += 1
                    self.tried.add((a << PAIR_SHIFT) | b)
                    self.attempts += 1
                    self.duplicates += 1
                    self.online_skips += 1
                    return True

        if self.lazy_compile_at is not None:
            if not self._maybe_lazy_compile(a, target_budget):
                return False
            if b != a and not self._maybe_lazy_compile(b, target_budget):
                return False
            if target_budget is not None and self.exec_allocs + self.max_allocs > target_budget:
                return False

        self.tried.add((a << PAIR_SHIFT) | b)
        memo = {}
        ta = self._exec_expr(a, memo)
        tb = self._exec_expr(b, memo)
        self.runtime_dangling_hits += count_dangling_in_term((ta, tb), self.rules)
        ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
            (ta, tb), rules=self.rules, need_raw=need_raw_on_admit, **self.limits
        )
        cost = ea + cal
        self.attempts += 1
        self.bank[a].attempts += 1
        if b != a:
            self.bank[b].attempts += 1
        self.prim_steps += ps
        self.macro_steps += ms
        self.eval_allocs += ea
        self.canon_allocs += cal
        self.exec_allocs += cost

        if not ok:
            self.abstains += 1
            self.abstain_reasons[rsn] = self.abstain_reasons.get(rsn, 0) + 1
        else:
            key = (ca, cb)
            cid = self.seen.get(key)
            if cid is not None:
                self.duplicates += 1
                if self.record_stream:
                    self.dups_by_window.setdefault(window_idx, []).append(
                        (self.id_to_canon[a], self.id_to_canon[b], self.id_to_canon[cid])
                    )
            else:
                is_prop = is_proper_canon(cb)
                dl = description_length(ca, cb)
                self._record_gen_hit(key, is_prop, ca, cb)
                ea_obj = self.bank[a]
                eb_obj = self.bank[b]
                prim_l = ea_obj.prim_leaves + eb_obj.prim_leaves
                if self.record_stream:
                    self.novs_by_window.setdefault(window_idx, []).append(
                        (self.id_to_canon[a], self.id_to_canon[b], key, prim_l)
                    )

                if self.max_admit_dl is not None and dl > self.max_admit_dl:
                    self.filtered_count += 1
                else:
                    eid = len(self.bank)
                    raw_deps = (
                        extract_comp_deps(raw_pair[1])
                        if (self.k_cap is not None and self.rules is not None and need_raw_on_admit and raw_pair is not None)
                        else ()
                    )
                    can_admit = True
                    if self.k_cap is not None:
                        # Pin eager raw_pair dependencies before eviction so victim cannot dangle at birth.
                        for v in raw_deps:
                            self.comp_ref[v] += 1
                        self._append_tracking_slot()
                        if not self._admit_bounded(eid, dl, prim_l, a, b):
                            self._pop_tracking_slot()
                            can_admit = False

                    if can_admit:
                        p = self.panels
                        is_rel_p = is_prop and is_relevant_proper(ca, cb)
                        lv_p = proper_leaves(cb) if is_rel_p else 0
                        e = Entry(
                            eid=eid, left=a, right=b, key=key, arity=ca,
                            dl=dl, prim_leaves=prim_l,
                            dag_depth=1 + max(ea_obj.dag_depth, eb_obj.dag_depth),
                            window=window_idx, admit_exec_alloc=self.exec_allocs,
                            is_proper=is_prop, is_relevant=is_relevant_entry(ca, cb),
                            is_u_hard=(key in p["u_hard"]),
                            is_u5_a4=(key in p["u5_a4"]),
                            is_u5_a4_dl_ge12=(key in p["u5_a4_dl_ge12"]),
                            is_beyond_sk7=(is_prop and key not in p["raw_sk_7"]),
                            is_rel_ge6=(lv_p >= 6),
                            is_rel_ge8=(lv_p >= 8),
                            sig=sig_code(structural_flags(ca, cb)),
                        )
                        self.bank.append(e)
                        if self.k_cap is None:
                            self._append_tracking_slot()
                        if self.rules is not None:
                            if need_raw_on_admit and raw_pair is not None:
                                self.rules.append(raw_pair)
                                rb_nodes = tree_node_count(raw_pair[1])
                                self.comp_deps[eid] = raw_deps if raw_deps else extract_comp_deps(raw_pair[1])
                                e.compiled = True
                                e.raw_nodes = rb_nodes
                                self.compiled_derived_count += 1
                            else:
                                self.rules.append(None)
                        self.active_retention_nodes += (2 + e.raw_nodes)
                        self.seen[key] = eid
                        if key in self._eval_evicted_ever:
                            self.reconstructions += 1
                        canon_id = self.first_admit_eid.get(key)
                        if canon_id is None:
                            self.first_admit_eid[key] = eid
                            canon_id = eid
                        self.id_to_canon.append(canon_id)
                        if self.record_stream:
                            self.admits_by_window.setdefault(window_idx, []).append(
                                (canon_id, self.id_to_canon[a], self.id_to_canon[b], key, prim_l)
                            )
                        self.admitted += 1
                        self._record_adm_hit(key, is_prop, ca, cb)
                        if self.k_cap is not None:
                            self._sync_node(eid)
                        self._update_peak_retention()
                        self.sched.add(eid, dl if self.sched_key_mode == "dl" else prim_l)

                    if raw_deps:
                        for v in raw_deps:
                            self.comp_ref[v] -= 1
                        self._sync_node(list(raw_deps))
                        self._update_peak_retention()

        if self.check_integrity_every_step:
            rep = self.verify_executable_integrity()
            assert rep["ok"], f"Step integrity failure at attempt={self.attempts}: {rep}"
        return True

    def run_window(self, window_idx, target_budget):
        t0 = time.perf_counter()
        c0 = time.process_time()
        need_raw = self.compiled_exec and (self.lazy_compile_at is None)
        if self.record_stream:
            self.dups_by_window.setdefault(window_idx, [])
            self.novs_by_window.setdefault(window_idx, [])
            self.admits_by_window.setdefault(window_idx, [])
        while self._step_one_pair(window_idx, target_budget, need_raw):
            pass
        self.wall_sec += time.perf_counter() - t0
        self.cpu_sec += time.process_time() - c0
        integ = self.verify_executable_integrity()
        self.integrity_reports.append({"window": window_idx, **integ})
        if not integ["ok"]:
            self.integrity_all_windows_ok = False
        snap = self.make_snapshot_dict(window_idx, target_budget, integ)
        self.windows.append(snap)
        return snap

    def clone_state(self):
        """Exact shallow-value / deep-container clone for paired branch continuation (E3c)."""
        c = object.__new__(SKLearner)
        for attr in (
            "name", "panels", "max_allocs", "total_budget", "seed",
            "compiled_exec", "lazy_compile_at", "sched_key_mode", "max_admit_dl",
            "k_cap", "evict_policy", "core_cap", "res_cap", "tenure_grace",
            "record_stream", "check_integrity_every_step",
            "attempts", "admitted", "duplicates", "abstains",
            "prim_steps", "macro_steps", "eval_allocs", "canon_allocs",
            "compile_allocs", "exec_allocs", "rewrite_allocs",
            "lazy_compile_attempts", "lazy_compile_failures",
            "compiled_derived_count", "filtered_count", "runtime_dangling_hits",
            "wall_sec", "cpu_sec",
            "active_retention_nodes", "peak_effective_retention_nodes",
            "peak_tombstone_comp_count", "peak_tombstone_comp_raw_nodes",
            "tombstone_uncomp_count", "tombstone_comp_count", "tombstone_comp_raw_nodes",
            "evictions", "rejected_by_cap", "reconstructions",
            "prev_cap_dl_max", "dl_max_monotone_violations",
            "admit_seq", "bb_victim_lc_sum", "bb_victim_nonzero_lc",
            "bb_victim_age_sum", "bb_victim_min_age", "bb_fallback_evictions",
            "integrity_all_windows_ok",
        ):
            setattr(c, attr, getattr(self, attr))
        c.limits = dict(self.limits)
        c.skip_theory = None
        c.charge_rewrite_steps = False
        c.verify_skips = False
        c.online_skips = 0
        c.online_skip_wrong = 0
        c.online_rewrite_steps_total = 0

        c.bank = [
            Entry(
                eid=e.eid, left=e.left, right=e.right, key=e.key, arity=e.arity,
                dl=e.dl, prim_leaves=e.prim_leaves, dag_depth=e.dag_depth,
                window=e.window, admit_exec_alloc=e.admit_exec_alloc,
                is_proper=e.is_proper, is_relevant=e.is_relevant,
                is_u_hard=e.is_u_hard, is_u5_a4=e.is_u5_a4,
                is_u5_a4_dl_ge12=e.is_u5_a4_dl_ge12, is_beyond_sk7=e.is_beyond_sk7,
                is_rel_ge6=e.is_rel_ge6, is_rel_ge8=e.is_rel_ge8, sig=e.sig,
                compiled=e.compiled, raw_nodes=e.raw_nodes,
                use_count=e.use_count, attempts=e.attempts,
            )
            for e in self.bank
        ]
        c.rules = list(self.rules) if self.rules is not None else None
        c.seen = dict(self.seen)
        c.tried = set(self.tried)
        c.first_admit_eid = dict(self.first_admit_eid)
        c.id_to_canon = list(self.id_to_canon)
        c.abstain_reasons = dict(self.abstain_reasons)

        c.uncomp_ref = list(self.uncomp_ref)
        c.comp_ref = list(self.comp_ref)
        c.node_mode = list(self.node_mode)
        c.node_tomb = list(self.node_tomb)
        c.tomb_raw = list(self.tomb_raw)
        c.comp_deps = list(self.comp_deps)
        c.live_children = list(self.live_children)

        c.sched = self.sched.clone()
        c.active_ids = set(self.active_ids) if self.active_ids is not None else None
        c.active_all = set(self.active_all) if self.active_all is not None else None
        c._eval_evicted_ever = set(self._eval_evicted_ever)

        c.dl_heap = list(self.dl_heap)
        c.core_ids = set(self.core_ids) if self.core_ids is not None else None
        c.core_heap = list(self.core_heap)
        c.res_ids = set(self.res_ids) if self.res_ids is not None else None
        c.res_q = deque(self.res_q)
        c.fifo_q = deque(self.fifo_q)
        c.rand_list = list(self.rand_list)
        c.rand_pos = dict(self.rand_pos)
        if self.evict_rng is not None:
            c.evict_rng = Random()
            c.evict_rng.setstate(self.evict_rng.getstate())
        else:
            c.evict_rng = None
        c.bb_heap = list(self.bb_heap)
        c.matured_ids = set(self.matured_ids) if self.matured_ids is not None else None
        c.pending_q = deque(self.pending_q)

        c.dups_by_window = {k: list(v) for k, v in self.dups_by_window.items()}
        c.novs_by_window = {k: list(v) for k, v in self.novs_by_window.items()}
        c.admits_by_window = {k: list(v) for k, v in self.admits_by_window.items()}

        for sattr in (
            "all_generated_keys", "gen_proper", "gen_u_core", "gen_u_ext",
            "gen_u_hard", "gen_u5_a3", "gen_u5_a4", "gen_u5_a4_dl_ge12",
            "gen_bsk7", "gen_rel_ge6", "gen_rel_ge8",
            "adm_u_core", "adm_u_ext", "adm_u_hard", "adm_u5_a3", "adm_u5_a4",
            "adm_u5_a4_dl_ge12", "adm_bsk7", "adm_rel_ge6", "adm_rel_ge8",
        ):
            setattr(c, sattr, set(getattr(self, sattr)))
        c.discovered_sig_counts = Counter(self.discovered_sig_counts)
        c.windows = list(self.windows)
        c.integrity_reports = list(self.integrity_reports)
        return c

    def _active_derived_iter(self):
        if self.active_ids is not None:
            return self.active_ids
        return range(2, len(self.bank))

    def _retained_counts(self):
        uh = u5 = u5_12 = bsk7 = r6 = r8 = 0
        dls = []
        bank = self.bank
        for u in self._active_derived_iter():
            e = bank[u]
            dls.append(e.dl)
            if e.is_u_hard:
                uh += 1
            if e.is_u5_a4:
                u5 += 1
            if e.is_u5_a4_dl_ge12:
                u5_12 += 1
            if e.is_beyond_sk7:
                bsk7 += 1
            if e.is_rel_ge6:
                r6 += 1
            if e.is_rel_ge8:
                r8 += 1
        dl_max = max(dls) if dls else None
        dl_med = round(float(statistics.median(dls)), 2) if dls else None
        return uh, u5, u5_12, bsk7, r6, r8, dl_max, dl_med

    def make_snapshot_dict(self, window_idx, target_budget, integ):
        uh_r, u5_r, u5_12_r, bsk7_r, r6_r, r8_r, dl_max, dl_med = self._retained_counts()
        att = self.attempts
        act_der = len(self.active_ids) if self.active_ids is not None else max(0, len(self.bank) - 2)
        return {
            "window": window_idx,
            "target_budget": target_budget,
            "exec_allocs": self.exec_allocs,
            "eval_allocs": self.eval_allocs,
            "canon_allocs": self.canon_allocs,
            "compile_allocs": self.compile_allocs,
            "rewrite_allocs": self.rewrite_allocs,
            "attempts": att,
            "admitted": self.admitted,
            "total_bank_len": len(self.bank),
            "active_derived_size": act_der,
            "active_seen_size": len(self.seen),
            "duplicates": self.duplicates,
            "duplicate_rate": round(self.duplicates / att, 6) if att else 0.0,
            "abstains": self.abstains,
            "abstain_rate": round(self.abstains / att, 6) if att else 0.0,
            "abstain_reasons": dict(self.abstain_reasons),
            "prim_steps": self.prim_steps,
            "macro_steps": self.macro_steps,
            "lazy_compile_attempts": self.lazy_compile_attempts,
            "lazy_compile_failures": self.lazy_compile_failures,
            "compiled_derived_count": self.compiled_derived_count,
            "filtered_count": self.filtered_count,
            "evictions": self.evictions,
            "rejected_by_cap": self.rejected_by_cap,
            "reconstructions": self.reconstructions,
            "active_retention_nodes": self.active_retention_nodes,
            "tombstone_uncomp_count": self.tombstone_uncomp_count,
            "tombstone_comp_count": self.tombstone_comp_count,
            "tombstone_comp_raw_nodes": self.tombstone_comp_raw_nodes,
            "effective_retention_nodes": self._effective_retention(),
            "peak_effective_retention_nodes": self.peak_effective_retention_nodes,
            "peak_tombstone_comp_count": self.peak_tombstone_comp_count,
            "peak_tombstone_comp_raw_nodes": self.peak_tombstone_comp_raw_nodes,
            "integrity": integ,
            "active_dl_max": dl_max,
            "active_dl_med": dl_med,
            "dl_max_monotone_violations": self.dl_max_monotone_violations,
            "distinct_discovered_gen": len(self.all_generated_keys),
            "distinct_proper_gen": len(self.gen_proper),
            "u_core_gen": len(self.gen_u_core),
            "u_core_adm": len(self.adm_u_core),
            "u_ext_gen": len(self.gen_u_ext),
            "u_ext_adm": len(self.adm_u_ext),
            "u_hard_gen": len(self.gen_u_hard),
            "u_hard_adm": len(self.adm_u_hard),
            "u_hard_ret": uh_r,
            "u5_a3_gen": len(self.gen_u5_a3),
            "u5_a3_adm": len(self.adm_u5_a3),
            "u5_a4_gen": len(self.gen_u5_a4),
            "u5_a4_adm": len(self.adm_u5_a4),
            "u5_a4_ret": u5_r,
            "u5_a4_dl_ge12_gen": len(self.gen_u5_a4_dl_ge12),
            "u5_a4_dl_ge12_adm": len(self.adm_u5_a4_dl_ge12),
            "u5_a4_dl_ge12_ret": u5_12_r,
            "proper_beyond_sk7_gen": len(self.gen_bsk7),
            "proper_beyond_sk7_adm": len(self.adm_bsk7),
            "proper_beyond_sk7_ret": bsk7_r,
            "rel_proper_ge6_gen": len(self.gen_rel_ge6),
            "rel_proper_ge6_adm": len(self.adm_rel_ge6),
            "rel_proper_ge6_ret": r6_r,
            "rel_proper_ge8_gen": len(self.gen_rel_ge8),
            "rel_proper_ge8_adm": len(self.adm_rel_ge8),
            "rel_proper_ge8_ret": r8_r,
            "online_skips": self.online_skips,
            "online_skip_wrong": self.online_skip_wrong,
            "online_rewrite_steps_total": self.online_rewrite_steps_total,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
        }

    def export_u_hard_proof_dag(self):
        targets = sorted(self.first_admit_eid[k] for k in self.adm_u_hard)
        needed = set()
        stack = list(targets)
        while stack:
            u = stack.pop()
            if u in needed or u < 0:
                continue
            needed.add(u)
            if u >= 2:
                e = self.bank[u]
                stack.append(e.left)
                stack.append(e.right)
        nodes = []
        for u in sorted(needed):
            e = self.bank[u]
            nodes.append({
                "eid": u,
                "left": e.left,
                "right": e.right,
                "key": [e.key[0], expr_to_json(e.key[1])],
            })
        return {"targets": targets, "nodes": nodes}

    def export_record(self, include_proof_dag=False):
        act_sigs = Counter(self.bank[u].sig for u in self._active_derived_iter())
        rec = {
            "arm": self.name,
            "seed": self.seed,
            "integrity_all_windows_ok": self.integrity_all_windows_ok,
            "runtime_dangling_hits": self.runtime_dangling_hits,
            "windows": self.windows,
            "final": self.windows[-1] if self.windows else {},
            "active_sig_summary": summarize_sig_counts(act_sigs),
            "discovered_sig_summary": summarize_sig_counts(self.discovered_sig_counts),
        }
        if self.evict_policy == "backbone_tenured":
            ev_n = self.evictions
            rec["bb_diagnostics"] = {
                "fallback_evictions": self.bb_fallback_evictions,
                "victim_min_age": self.bb_victim_min_age,
                "victim_mean_age": round(self.bb_victim_age_sum / ev_n, 2) if ev_n else None,
                "victim_nonzero_lc": self.bb_victim_nonzero_lc,
            }
        if include_proof_dag:
            rec["u_hard_proof_dag"] = self.export_u_hard_proof_dag()
        return rec


def run_strict_dd_probe(
    learner,
    excluded_seen,
    probe_budget,
    rng_seed,
    early_max_window=None,
    record_pairs=False,
    label="",
):
    """Uniform random sampling over untried strict derived x derived pairs (a >= 2, b >= 2)."""
    t0 = time.perf_counter()
    rng = Random(rng_seed)
    raw_act = (
        sorted(learner.active_ids)
        if learner.active_ids is not None
        else list(range(2, len(learner.bank)))
    )
    elig = []
    for u in raw_act:
        assert u >= 2, f"Primitive {u} leaked into strict dxd probe"
        if early_max_window is not None and learner.bank[u].window > early_max_window:
            continue
        elig.append(u)

    n = len(elig)
    tot_pairs = n * n
    base_tried = learner.tried
    probe_tried = set()
    new_seen = set()
    hits = {"u_hard": set(), "u5_a4": set(), "bsk7": set(), "rel_ge6": set(), "rel_ge8": set()}
    dups_out = []
    novs_out = []

    max_a = learner.max_allocs
    p = learner.panels
    rules = learner.rules
    lim = learner.limits

    exec_allocs = 0
    attempts = 0
    duplicates = 0
    abstains = 0
    dangling_hits = 0
    prim_leaks = 0
    fallback_iter = None

    while tot_pairs > 0 and exec_allocs + max_a <= probe_budget:
        if fallback_iter is not None:
            pair = next(fallback_iter, None)
            if pair is None:
                break
            a, b = pair
            packed = (a << PAIR_SHIFT) | b
        else:
            found = None
            for _ in range(256):
                a = elig[rng.randrange(n)]
                b = elig[rng.randrange(n)]
                packed = (a << PAIR_SHIFT) | b
                if packed not in base_tried and packed not in probe_tried:
                    found = (a, b, packed)
                    break
            if found is None:
                rem = [
                    (u, v) for u in elig for v in elig
                    if ((u << PAIR_SHIFT) | v) not in base_tried
                    and ((u << PAIR_SHIFT) | v) not in probe_tried
                ]
                rng.shuffle(rem)
                fallback_iter = iter(rem)
                continue
            a, b, packed = found

        if a < 2 or b < 2:
            prim_leaks += 1
        probe_tried.add(packed)
        memo = {}
        ta = learner._exec_expr(a, memo)
        tb = learner._exec_expr(b, memo)
        dangling_hits += count_dangling_in_term((ta, tb), rules)
        ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(
            (ta, tb), rules=rules, need_raw=False, **lim
        )
        cost = ea + cal
        assert cost > 0, "eval_demand returned zero cost in strict dxd probe"
        exec_allocs += cost
        attempts += 1
        if not ok:
            abstains += 1
            continue
        key = (ca, cb)
        if key in excluded_seen or key in new_seen:
            duplicates += 1
            if record_pairs:
                cid = learner.first_admit_eid.get(key)
                if cid is not None:
                    dups_out.append((learner.id_to_canon[a], learner.id_to_canon[b], cid))
        else:
            new_seen.add(key)
            if record_pairs:
                novs_out.append((learner.id_to_canon[a], learner.id_to_canon[b], key))
            if key in p["u_hard"]:
                hits["u_hard"].add(key)
            if key in p["u5_a4"]:
                hits["u5_a4"].add(key)
            if is_proper_canon(cb):
                if key not in p["raw_sk_7"]:
                    hits["bsk7"].add(key)
                if is_relevant_proper(ca, cb):
                    lv = proper_leaves(cb)
                    if lv >= 6:
                        hits["rel_ge6"].add(key)
                    if lv >= 8:
                        hits["rel_ge8"].add(key)

    rec = {
        "label": label,
        "elig_count": n,
        "attempts": attempts,
        "exec_allocs": exec_allocs,
        "target_budget": probe_budget,
        "duplicates": duplicates,
        "abstains": abstains,
        "new_distinct": len(new_seen),
        "new_u_hard": len(hits["u_hard"]),
        "new_u5_a4": len(hits["u5_a4"]),
        "new_bsk7": len(hits["bsk7"]),
        "new_rel_ge6": len(hits["rel_ge6"]),
        "new_rel_ge8": len(hits["rel_ge8"]),
        "bsk7_per_attempt": round(len(hits["bsk7"]) / attempts, 6) if attempts else 0.0,
        "prim_leaks": prim_leaks,
        "dangling_hits": dangling_hits,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
    return rec, dups_out, novs_out


def run_prim_bfs_windows(win_targets, limits, panels):
    """Exhaustive pure {K, S} primitive BFS split across exact pre-attempt window budgets."""
    t0 = time.perf_counter()
    max_a = limits["max_allocs"]
    trees_by_n = {1: [("K", 0), ("S", 1)]}
    bank_sk = ["K", "S"]
    bank_lr = [(-1, -1), (-1, -1)]
    bank_keys = []
    bank_dl = []
    bank_pl = [1, 1]
    bank_bsk7 = [False, False]
    seen = {}
    for i, sym in enumerate(("K", "S")):
        ok, _r, ca, _rp, cb, *_ = eval_demand(sym, **limits)
        assert ok
        k = (ca, cb)
        seen[k] = i
        bank_keys.append(k)
        bank_dl.append(description_length(ca, cb))

    dups_by_win = {w: [] for w in range(1, len(win_targets) + 1)}
    novs_by_win = {w: [] for w in range(1, len(win_targets) + 1)}
    admits_by_win = {w: [] for w in range(1, len(win_targets) + 1)}
    u_hard_hits = set()
    u5_a4_hits = set()
    bsk7_hits = set()

    allocs = 0
    attempts = 0
    duplicates = 0
    abstains = 0
    w_idx = 1
    win_stats = []

    def tree_gen():
        n = 2
        while True:
            cur_list = []
            for i in range(1, n):
                j = n - i
                for tl, idl in trees_by_n[i]:
                    for tr, idr in trees_by_n[j]:
                        yield n, (tl, tr), idl, idr, cur_list
            trees_by_n[n] = cur_list
            n += 1

    gen = tree_gen()
    max_n_seen = 1
    for w_idx, tb in enumerate(win_targets, 1):
        while allocs + max_a <= tb:
            n, term, idl, idr, cur_list = next(gen)
            max_n_seen = n
            ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(term, **limits)
            allocs += ea + cal
            attempts += 1
            if not ok:
                abstains += 1
                continue
            k = (ca, cb)
            cid = seen.get(k)
            if cid is not None:
                duplicates += 1
                dups_by_win[w_idx].append((idl, idr, cid))
                cur_list.append((term, cid))
            else:
                nid = len(bank_sk)
                is_prop = is_proper_canon(cb)
                is_b7 = is_prop and (k not in panels["raw_sk_7"])
                bank_sk.append(term)
                bank_lr.append((idl, idr))
                bank_keys.append(k)
                bank_dl.append(description_length(ca, cb))
                bank_pl.append(n)
                bank_bsk7.append(is_b7)
                seen[k] = nid
                cur_list.append((term, nid))
                novs_by_win[w_idx].append((idl, idr, k, n))
                admits_by_win[w_idx].append((nid, idl, idr, k, n))
                if k in panels["u_hard"]:
                    u_hard_hits.add(k)
                if k in panels["u5_a4"]:
                    u5_a4_hits.add(k)
                if is_b7:
                    bsk7_hits.add(k)
        win_stats.append({
            "window": w_idx,
            "target_budget": tb,
            "exec_allocs": allocs,
            "attempts": attempts,
            "distinct": len(seen),
            "duplicates": duplicates,
            "abstains": abstains,
            "max_leaves_reached": max_n_seen,
            "u_hard_gen": len(u_hard_hits),
            "u5_a4_gen": len(u5_a4_hits),
            "proper_beyond_sk7_gen": len(bsk7_hits),
        })

    return {
        "bank_sk": bank_sk,
        "bank_lr": bank_lr,
        "bank_keys": bank_keys,
        "bank_dl": bank_dl,
        "bank_pl": bank_pl,
        "bank_bsk7": bank_bsk7,
        "dups_by_win": dups_by_win,
        "novs_by_win": novs_by_win,
        "admits_by_win": admits_by_win,
        "windows": win_stats,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def replay_proof_dag(dag_dict, limits):
    """Independent normal-order pure-{K, S} proof DAG replay verifier."""
    from fkc031.sk_core import expr_from_json
    terms = {}
    ver_allocs = 0
    for nd in dag_dict["nodes"]:
        eid = nd["eid"]
        if eid == 0:
            terms[0] = "K"
        elif eid == 1:
            terms[1] = "S"
        else:
            t = (terms[nd["left"]], terms[nd["right"]])
            ok, rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(t, rules=None, **limits)
            ver_allocs += ea + cal
            exp = (nd["key"][0], expr_from_json(nd["key"][1]))
            if not ok or (ca, cb) != exp:
                return False, f"eid={eid} mismatch ok={ok} rsn={rsn}", ver_allocs
            terms[eid] = t
    return True, "ok", ver_allocs
