"""Cold-start learner, E1 class ablations & lineage knockouts, E2 unbiased uniform
frozen transfer probes, E3 bounded retention/replacement, and D1-D4 diagnostics
for FKC-032.

PROVENANCE BOUNDARIES:
- Autonomous learners in E2 and E3 use ONLY primitives {K, S}, beta-eta equality,
  syntactic prim_leaves, immediate dl (only in BOUNDED_DL_COMPACT), entry age
  (only in BOUNDED_FIFO_RECENT), live constructive child count (only in
  BOUNDED_BACKBONE), or RNG (only in BOUNDED_RANDOM_EVICT).
- Evaluator panels, structural_flags, E1 ablations/knockouts, and D4 classics
  are strictly EVALUATOR_ONLY.
"""

from bisect import bisect_right
from collections import Counter, deque
import heapq
import json
from random import Random
import time

from fkc032.sk_core import (
    ALL_SIG_CODES,
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eval_demand,
    expr_from_json,
    expr_to_json,
    is_proper_canon,
    is_relevant_entry,
    is_relevant_proper,
    proper_leaves,
    sig_code,
    structural_flags,
    summarize_sig_counts,
    tree_node_count,
)

PAIR_SHIFT = 24
ABSTAIN_KEYS = ("steps", "allocs", "visits", "arity", "lambda_depth", "tree_bound")

CLASSIC_COMBINATORS = [
    ("I (x0)", (1, 0)),
    ("K (x0 x1->x0)", (2, 0)),
    ("KI / c0 / false (x1)", (2, 1)),
    ("M / mock (x0 x0)", (1, (0, 0))),
    ("T / thrush (x1 x0)", (2, (1, 0))),
    ("W / warbler (x0 x1 x1)", (2, ((0, 1), 1))),
    ("B / compose (x0 (x1 x2))", (3, (0, (1, 2)))),
    ("C / flip (x0 x2 x1)", (3, ((0, 2), 1))),
    ("V / pair (x2 x0 x1)", (3, ((2, 0), 1))),
    ("S (x0 x2 (x1 x2))", (3, ((0, 2), (1, 2)))),
    ("c2 (x0 (x0 x1))", (2, (0, (0, 1)))),
    ("c3 (x0^3 x1)", (2, (0, (0, (0, 1))))),
    ("c4 (x0^4 x1)", (2, (0, (0, (0, (0, 1)))))),
    ("B1 / blackbird (x0 (x1 x2 x3))", (4, (0, ((1, 2), 3)))),
    ("Q / queer (x1 (x0 x2))", (3, (1, (0, 2)))),
    ("R / robin (x1 x2 x0)", (3, ((1, 2), 0))),
    ("F / finch (x2 x1 x0)", (3, ((2, 1), 0))),
    ("L / lark (x0 (x1 x1))", (2, (0, (1, 1)))),
    ("O / owl (x1 (x0 x1))", (2, (1, (0, 1)))),
    ("U / turing (x1 (x0 x0 x1))", (2, (1, ((0, 0), 1)))),
]


def build_panels(limits):
    """Build unbiased eta-normal relevant proper panels & complements (EVALUATOR_ONLY)."""
    u_core = enumerate_proper_universe(max_arity=3, max_leaves=4, min_leaves=1, relevant_only=True)
    u_ext = enumerate_proper_universe(max_arity=4, max_leaves=4, min_leaves=1, relevant_only=True)
    u5_a3 = enumerate_proper_universe(max_arity=3, max_leaves=5, min_leaves=5, relevant_only=True)
    u5_a4 = enumerate_proper_universe(max_arity=4, max_leaves=5, min_leaves=5, relevant_only=True)
    raw_sk_7, raw_meta = enumerate_raw_sk_catalog(max_leaves=7, **limits)
    u_hard = u_ext - raw_sk_7.keys()
    non_drop, non_dup, non_reord, non_rnest = set(), set(), set(), set()
    for k in u_hard:
        d, u, r, n = structural_flags(k[0], k[1])
        if not d:
            non_drop.add(k)
        if not u:
            non_dup.add(k)
        if not r:
            non_reord.add(k)
        if not n:
            non_rnest.add(k)
    return {
        "u_core": u_core,
        "u_ext": u_ext,
        "u_hard": u_hard,
        "u_hard_non_drop": non_drop,
        "u_hard_non_dup": non_dup,
        "u_hard_non_reord": non_reord,
        "u_hard_non_rnest": non_rnest,
        "u5_a3": u5_a3,
        "u5_a4": u5_a4,
        "raw_sk_7": raw_sk_7,
        "raw_sk_7_meta": raw_meta,
    }


class Entry:
    __slots__ = (
        "eid", "left", "right", "key", "arity", "dl", "prim_leaves",
        "dag_depth", "window", "admit_exec_alloc",
        "is_proper", "is_relevant", "is_u_hard", "is_u5_a4", "is_beyond_sk7",
        "sig", "anc_nonprim", "use_count", "attempts", "compiled", "raw_nodes",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.use_count = 0
        self.attempts = 0
        self.compiled = False
        self.raw_nodes = 0

    def clone(self):
        c = Entry.__new__(Entry)
        for s in Entry.__slots__:
            setattr(c, s, getattr(self, s))
        return c


class SparseBucketPairScheduler:
    """Exact minimum-sum pair scheduler with O(1) dead-row/col skip for bounded banks."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.buckets = {}
        self.active_keys = []
        self.sum_pairs = {}
        self.sum_cursor = {}
        self.sum_rotated = set()
        self.pair_cursor = {}
        self.heap = []
        self.in_heap = set()
        self.sched_ops = 0
        self.max_sum_touched = 0

    def add(self, eid, key):
        b = self.buckets.get(key)
        if b is None:
            self.buckets[key] = [eid]
            for ok in self.active_keys:
                self._register_pair(key, ok)
                self._register_pair(ok, key)
            self.active_keys.append(key)
            self._register_pair(key, key)
        else:
            b.append(eid)
            for ok in self.active_keys:
                s = key + ok
                if s not in self.in_heap:
                    heapq.heappush(self.heap, s)
                    self.in_heap.add(s)

    def _register_pair(self, ka, kb):
        pk = (ka, kb)
        s = ka + kb
        lst = self.sum_pairs.get(s)
        if lst is None:
            self.sum_pairs[s] = [pk]
            self.sum_cursor[s] = 0
        else:
            lst.append(pk)
        self.pair_cursor[pk] = [0, 0, 0, 0, 0]  # [la_done, lb_done, mode, i, j]
        if s not in self.in_heap:
            heapq.heappush(self.heap, s)
            self.in_heap.add(s)

    def _has_pending(self, pk):
        ka, kb = pk
        la = len(self.buckets[ka])
        lb = len(self.buckets[kb])
        la_d, lb_d, mode, _i, _j = self.pair_cursor[pk]
        if mode != 0:
            return True
        if la == 0 or lb == 0:
            return False
        return la_d < la or lb_d < lb

    def _pop_from_bucket_pair(self, pk, active_all=None):
        ka, kb = pk
        ba = self.buckets[ka]
        bb = self.buckets[kb]
        la = len(ba)
        lb = len(bb)
        cur = self.pair_cursor[pk]
        while True:
            la_d, lb_d, mode, i, j = cur
            if mode == 0:
                if la == 0 or lb == 0:
                    return None
                if la_d < la and lb_d == 0:
                    la_d = la
                    cur[0] = la_d
                if active_all is not None:
                    while la_d < la and ba[la_d] not in active_all:
                        la_d += 1
                    cur[0] = la_d
                if la_d < la:
                    mode, i, j = 1, la_d, 0
                    cur[2], cur[3], cur[4] = 1, i, 0
                else:
                    if active_all is not None:
                        while lb_d < lb and bb[lb_d] not in active_all:
                            lb_d += 1
                        cur[1] = lb_d
                    if lb_d < lb:
                        mode, i, j = 2, 0, lb_d
                        cur[2], cur[3], cur[4] = 2, 0, j
                    else:
                        return None
            if mode == 1:
                if active_all is not None:
                    if ba[i] not in active_all:
                        cur[0] = la_d + 1
                        cur[2] = cur[3] = cur[4] = 0
                        continue
                    while j < lb_d and bb[j] not in active_all:
                        j += 1
                    if j >= lb_d:
                        cur[0] = la_d + 1
                        cur[2] = cur[3] = cur[4] = 0
                        continue
                pair = (ba[i], bb[j])
                j += 1
                if j >= lb_d:
                    cur[0] = la_d + 1
                    cur[2] = cur[3] = cur[4] = 0
                else:
                    cur[4] = j
                return pair
            # mode == 2
            if active_all is not None:
                if bb[j] not in active_all:
                    cur[1] = lb_d + 1
                    cur[2] = cur[3] = cur[4] = 0
                    continue
                while i < la_d and ba[i] not in active_all:
                    i += 1
                if i >= la_d:
                    cur[1] = lb_d + 1
                    cur[2] = cur[3] = cur[4] = 0
                    continue
            pair = (ba[i], bb[j])
            i += 1
            if i >= la_d:
                cur[1] = lb_d + 1
                cur[2] = cur[3] = cur[4] = 0
            else:
                cur[3] = i
            return pair

    def next_pair(self, active_all=None):
        while self.heap:
            s = self.heap[0]
            pairs = self.sum_pairs[s]
            if s not in self.sum_rotated:
                pairs.sort()
                active_idx = [idx for idx, pk in enumerate(pairs) if self._has_pending(pk)]
                self.sum_cursor[s] = active_idx[self.rng.randrange(len(active_idx))] if active_idx else 0
                self.sum_rotated.add(s)
            n_pairs = len(pairs)
            c_idx = self.sum_cursor[s]
            checked = 0
            while checked < n_pairs:
                self.sched_ops += 1
                pk = pairs[c_idx]
                pair = self._pop_from_bucket_pair(pk, active_all=active_all)
                if pair is not None:
                    if s > self.max_sum_touched:
                        self.max_sum_touched = s
                    return pair
                c_idx = (c_idx + 1) % n_pairs
                self.sum_cursor[s] = c_idx
                checked += 1
            heapq.heappop(self.heap)
            self.in_heap.discard(s)
        return None

    def min_incomplete_sum(self):
        while self.heap:
            s = self.heap[0]
            if any(self._has_pending(pk) for pk in self.sum_pairs[s]):
                return s
            heapq.heappop(self.heap)
            self.in_heap.discard(s)
        return None

    def clone(self):
        c = SparseBucketPairScheduler.__new__(SparseBucketPairScheduler)
        c.rng = Random()
        c.rng.setstate(self.rng.getstate())
        c.buckets = {k: list(v) for k, v in self.buckets.items()}
        c.active_keys = list(self.active_keys)
        c.sum_pairs = {s: list(v) for s, v in self.sum_pairs.items()}
        c.sum_cursor = dict(self.sum_cursor)
        c.sum_rotated = set(self.sum_rotated)
        c.pair_cursor = {pk: list(v) for pk, v in self.pair_cursor.items()}
        c.heap = list(self.heap)
        c.in_heap = set(self.in_heap)
        c.sched_ops = self.sched_ops
        c.max_sum_touched = self.max_sum_touched
        return c


class SKLearner:
    """Pure {S, K} learner supporting literal, eager exec-only, lazy exec-only,
    E1 structural-class causal ablations, and E3 bounded working-bank policies.
    """

    def __init__(
        self,
        arm_name,
        panels,
        limits,
        total_budget,
        seed=32117,
        compiled_exec=False,
        lazy_compile_at=None,
        admit_filter=None,
        k_cap=None,
        evict_policy=None,
        track_anc=True,
    ):
        self.arm_name = arm_name
        self.panels = panels
        self.limits = dict(limits)
        self.max_allocs = limits["max_allocs"]
        self.max_visits = limits["max_visits"]
        self.total_budget = total_budget
        self.seed = seed
        self.compiled_exec = compiled_exec
        self.lazy_compile_at = lazy_compile_at
        self.admit_filter = admit_filter  # EVALUATOR_ONLY for E1 ablations
        self.k_cap = k_cap
        self.evict_policy = evict_policy
        self.track_anc = track_anc

        self.bank = []
        self.rules = [] if (compiled_exec or lazy_compile_at is not None) else None
        self.seen = {}  # active_seen: key -> eid (strictly <= k_cap + 2 when bounded!)
        self.tried = set()
        self.ban_ids = set()
        self.skipped_banned_pairs = 0

        self.filtered_count = 0
        self.filtered_keys = set()
        self.sched = SparseBucketPairScheduler(seed)

        # Bounded working-bank state (E3)
        self.active_ids = set() if k_cap is not None else None  # derived eids only
        self.active_all = {0, 1} if k_cap is not None else None
        self.live_children = []
        self.bb_heap = []
        self.dl_heap = []
        self.fifo_q = deque()
        self.rand_list = []
        self.rand_pos = {}
        self.evict_rng = Random(seed * 20011 + 31) if evict_policy == "random_evict" else None
        self.evictions = 0
        self.rejected_by_cap = 0

        # Exact incremental executable-DAG tombstone tracking (for bounded E3 arms)
        self.exec_ref = []
        self.uncomp_live = []
        self.tombstone_count = 0

        # Offline EVALUATOR_ONLY trackers (NEVER consulted by autonomous learner!)
        self._eval_all_seen = set()
        self._eval_evicted_ever = set()
        self.reconstructions = 0
        self._eval_sig_counts = {c: 0 for c in ALL_SIG_CODES}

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
        self.active_retention_nodes = 0
        self.peak_effective_retention_nodes = 0
        self.compiled_derived_count = 0
        self.lazy_compile_attempts = 0
        self.lazy_compile_failures = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0
        self.windows = []

        self.u_core_hits = set()
        self.u_ext_hits = set()
        self.u_hard_hits = set()
        self.u_hard_non_drop_hits = set()
        self.u_hard_non_dup_hits = set()
        self.u_hard_non_reord_hits = set()
        self.u_hard_non_rnest_hits = set()
        self.filtered_u_hard_hits = set()
        self.u5_a3_hits = set()
        self.u5_a4_hits = set()
        self.proper_hits = set()
        self.proper_beyond_sk7_hits = set()
        self.rel_ge6_hits = set()
        self.rel_ge8_hits = set()

        self._init_primitives()

    def _effective_retention(self):
        return self.active_retention_nodes + 2 * self.tombstone_count

    def _update_peak_retention(self):
        eff = self._effective_retention()
        if eff > self.peak_effective_retention_nodes:
            self.peak_effective_retention_nodes = eff

    def _sync_uncomp_live(self, start_eid):
        """Exact amortized O(1) update of uncomp_live and tombstone_count."""
        stack = [start_eid]
        while stack:
            u = stack.pop()
            if u < 2:
                continue
            is_act = u in self.active_ids
            exec_live = is_act or (self.exec_ref[u] > 0)
            want = exec_live and (self.rules is None or self.rules[u] is None)
            have = self.uncomp_live[u]
            if want == have:
                continue
            self.uncomp_live[u] = want
            eu = self.bank[u]
            parents = (eu.left,) if eu.left == eu.right else (eu.left, eu.right)
            delta = 1 if want else -1
            for p in parents:
                if p < 2:
                    continue
                old_r = self.exec_ref[p]
                new_r = old_r + delta
                self.exec_ref[p] = new_r
                if p not in self.active_ids:
                    if old_r == 0 and new_r > 0:
                        self.tombstone_count += 1
                    elif old_r > 0 and new_r == 0:
                        self.tombstone_count -= 1
                stack.append(p)

    def verify_tombstone_bfs(self):
        """Independent BFS check that tombstone_count equals reachable evicted uncompiled nodes."""
        if self.k_cap is None:
            return True
        visited = set()
        stack = [u for u in self.active_ids if self.rules is None or self.rules[u] is None]
        while stack:
            u = stack.pop()
            eu = self.bank[u]
            for p in (eu.left, eu.right):
                if p >= 2 and p not in visited:
                    visited.add(p)
                    if p not in self.active_ids and (self.rules is None or self.rules[p] is None):
                        stack.append(p)
        bfs_tombs = sum(1 for p in visited if p not in self.active_ids)
        return bfs_tombs == self.tombstone_count

    def _init_primitives(self):
        for sym in ("K", "S"):
            ok, rsn, ca, raw_pair, cb, _ps, _ms, _ea, _cal = eval_demand(
                sym, need_raw=(self.rules is not None), **self.limits
            )
            assert ok, f"Primitive {sym} failed: {rsn}"
            key = (ca, cb)
            eid = len(self.bank)
            is_prop = is_proper_canon(cb)
            is_rel = is_relevant_entry(ca, cb)
            fl = structural_flags(ca, cb)
            e = Entry(
                eid=eid, left=-1, right=-1, key=key, arity=ca,
                dl=description_length(ca, cb), prim_leaves=1,
                dag_depth=0, window=0, admit_exec_alloc=0,
                is_proper=is_prop, is_relevant=is_rel,
                is_u_hard=False, is_u5_a4=False, is_beyond_sk7=False,
                sig=sig_code(fl), anc_nonprim=frozenset(),
            )
            if self.rules is not None:
                self.rules.append(raw_pair)
                e.compiled = True
            self.bank.append(e)
            self.live_children.append(0)
            self.exec_ref.append(0)
            self.uncomp_live.append(False)
            self.seen[key] = eid
            self._eval_all_seen.add(key)
            self._record_panel_hit(key, is_prop, ca, cb)
            self.sched.add(eid, 1)

    def _record_panel_hit(self, key, is_prop, ca, cb):
        """EVALUATOR_ONLY metric accounting (never read by learner decisions)."""
        p = self.panels
        if key in p["u_core"]:
            self.u_core_hits.add(key)
        if key in p["u_ext"]:
            self.u_ext_hits.add(key)
        if key in p["u_hard"]:
            self.u_hard_hits.add(key)
            if key in p["u_hard_non_drop"]:
                self.u_hard_non_drop_hits.add(key)
            if key in p["u_hard_non_dup"]:
                self.u_hard_non_dup_hits.add(key)
            if key in p["u_hard_non_reord"]:
                self.u_hard_non_reord_hits.add(key)
            if key in p["u_hard_non_rnest"]:
                self.u_hard_non_rnest_hits.add(key)
        if key in p["u5_a3"]:
            self.u5_a3_hits.add(key)
        if key in p["u5_a4"]:
            self.u5_a4_hits.add(key)
        if is_prop:
            self.proper_hits.add(key)
            if key not in p["raw_sk_7"]:
                self.proper_beyond_sk7_hits.add(key)
            if is_relevant_proper(ca, cb):
                pl = proper_leaves(cb)
                if pl >= 6:
                    self.rel_ge6_hits.add(key)
                if pl >= 8:
                    self.rel_ge8_hits.add(key)

    def _exec_expr(self, eid, memo=None):
        if self.rules is not None and self.rules[eid] is not None:
            return ("D", eid)
        if eid == 0:
            return "K"
        if eid == 1:
            return "S"
        if memo is None:
            memo = {}
        stack = [(0, eid)]
        while stack:
            mode, cur = stack.pop()
            if cur in memo:
                continue
            if self.rules is not None and self.rules[cur] is not None:
                memo[cur] = ("D", cur)
                continue
            if cur == 0:
                memo[cur] = "K"
                continue
            if cur == 1:
                memo[cur] = "S"
                continue
            ec = self.bank[cur]
            if mode == 0:
                stack.append((1, cur))
                if ec.right not in memo:
                    stack.append((0, ec.right))
                if ec.left not in memo:
                    stack.append((0, ec.left))
            else:
                memo[cur] = (memo[ec.left], memo[ec.right])
        return memo[eid]

    def _maybe_lazy_compile(self, eid, target):
        if self.lazy_compile_at is None or eid < 2:
            return True
        e = self.bank[eid]
        e.use_count += 1
        if self.rules[eid] is not None or e.use_count < self.lazy_compile_at:
            return True
        if self.exec_allocs + self.max_allocs > target:
            return False
        self.lazy_compile_attempts += 1
        term = self._exec_expr(eid)
        ok, _rsn, _ca, raw_pair, _cb, ps, ms, ea, cal = eval_demand(
            term, rules=self.rules, need_raw=True, **self.limits
        )
        cost = ea + cal
        self.prim_steps += ps
        self.macro_steps += ms
        self.compile_allocs += cost
        self.exec_allocs += cost
        if ok and raw_pair is not None:
            rb_nodes = tree_node_count(raw_pair[1], limit=self.max_visits)
            if rb_nodes is None:
                self.lazy_compile_failures += 1
                return True
            self.rules[eid] = raw_pair
            e.compiled = True
            e.raw_nodes = rb_nodes
            self.active_retention_nodes += rb_nodes
            self.compiled_derived_count += 1
            if self.k_cap is not None:
                self._sync_uncomp_live(eid)
            self._update_peak_retention()
        else:
            self.lazy_compile_failures += 1
        return True

    def _peek_dl_worst(self):
        h = self.dl_heap
        act = self.active_ids
        while h:
            neg_dl, neg_pl, neg_eid, eid = h[0]
            if eid in act:
                return (-neg_dl, eid)
            heapq.heappop(h)
        return None

    def _evict_one(self, incoming_dl):
        """Evict one derived entry according to purely domain-free evict_policy.
        Returns True if a slot was freed, False if incoming entry should be declined.
        """
        pol = self.evict_policy
        if pol == "static_small":
            return False
        if pol == "dl_compact":
            top = self._peek_dl_worst()
            if top is not None and incoming_dl > top[0]:
                return False
            _, _, _, victim = heapq.heappop(self.dl_heap)
        elif pol == "backbone":
            h = self.bb_heap
            act = self.active_ids
            lc_arr = self.live_children
            victim = None
            while h:
                lc, _npl, _neid, eid = heapq.heappop(h)
                if eid in act and lc == lc_arr[eid]:
                    victim = eid
                    break
            assert victim is not None
        elif pol == "fifo_recent":
            victim = None
            while self.fifo_q:
                cand = self.fifo_q.popleft()
                if cand in self.active_ids:
                    victim = cand
                    break
            assert victim is not None
        elif pol == "random_evict":
            idx = self.evict_rng.randrange(len(self.rand_list))
            victim = self.rand_list[idx]
            last = self.rand_list.pop()
            if idx < len(self.rand_list):
                self.rand_list[idx] = last
                self.rand_pos[last] = idx
            del self.rand_pos[victim]
        else:
            raise ValueError(f"Unknown evict_policy: {pol}")

        ev = self.bank[victim]
        self.active_ids.remove(victim)
        self.active_all.remove(victim)
        if self.seen.get(ev.key) == victim:
            del self.seen[ev.key]
        self._eval_evicted_ever.add(ev.key)
        self.evictions += 1

        # Free compiled raw_body immediately on eviction
        self.active_retention_nodes -= (2 + ev.raw_nodes)
        if self.rules is not None and self.rules[victim] is not None:
            self.rules[victim] = None
            ev.compiled = False
            ev.raw_nodes = 0

        if self.exec_ref[victim] > 0:
            self.tombstone_count += 1
        self._sync_uncomp_live(victim)

        # Update live_children for victim's parents
        if pol == "backbone":
            parents = (ev.left,) if ev.left == ev.right else (ev.left, ev.right)
            for p in parents:
                if p >= 2:
                    self.live_children[p] -= 1
                    if p in self.active_ids:
                        ep = self.bank[p]
                        heapq.heappush(self.bb_heap, (self.live_children[p], -ep.prim_leaves, -p, p))
        return True

    def run_window(self, window_idx, target_budget):
        t0 = time.perf_counter()
        c0 = time.process_time()
        need_raw_on_admit = self.compiled_exec and (self.lazy_compile_at is None)
        ban = self.ban_ids
        p = self.panels
        max_a = self.max_allocs
        bounded = self.k_cap is not None
        act_all = self.active_all

        while self.exec_allocs + max_a <= target_budget:
            pair = self.sched.next_pair(active_all=act_all)
            if pair is None:
                break
            a, b = pair
            if ban and (a in ban or b in ban):
                self.skipped_banned_pairs += 1
                continue

            if self.lazy_compile_at is not None:
                if not self._maybe_lazy_compile(a, target_budget):
                    break
                if b != a and not self._maybe_lazy_compile(b, target_budget):
                    break
                if self.exec_allocs + max_a > target_budget:
                    break

            if not bounded:
                self.tried.add((a << PAIR_SHIFT) | b)
            memo = {}
            ta = self._exec_expr(a, memo)
            tb = self._exec_expr(b, memo)
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
                (ta, tb), rules=self.rules, need_raw=need_raw_on_admit, **self.limits
            )
            cost = ea + cal
            self.attempts += 1
            self.prim_steps += ps
            self.macro_steps += ms
            self.eval_allocs += ea
            self.canon_allocs += cal
            self.exec_allocs += cost

            ea_obj = self.bank[a]
            eb_obj = self.bank[b]
            ea_obj.attempts += 1
            if b != a:
                eb_obj.attempts += 1

            if not ok:
                self.abstains += 1
                self.abstain_reasons[rsn] += 1
                continue

            key = (ca, cb)
            if key in self.seen:
                self.duplicates += 1
                continue

            # Offline EVALUATOR_ONLY tracking of distinct discovered signatures & panel hits
            is_prop = is_proper_canon(cb)
            fl = structural_flags(ca, cb)
            sc = sig_code(fl)
            if key not in self._eval_all_seen:
                self._eval_all_seen.add(key)
                self._eval_sig_counts[sc] += 1

            # E1a structural-class causal ablation (EVALUATOR_ONLY intervention)
            if self.admit_filter is not None:
                reject = (
                    (self.admit_filter == "no_drop" and fl[0])
                    or (self.admit_filter == "no_dup" and fl[1])
                    or (self.admit_filter == "no_reord" and fl[2])
                    or (self.admit_filter == "no_rnest" and fl[3])
                )
                if reject:
                    self.filtered_count += 1
                    self.filtered_keys.add(key)
                    # Non-circular crediting: generated target counted before bank rejection
                    self._record_panel_hit(key, is_prop, ca, cb)
                    if key in p["u_hard"]:
                        self.filtered_u_hard_hits.add(key)
                    continue

            dl = description_length(ca, cb)
            if bounded:
                self._record_panel_hit(key, is_prop, ca, cb)
                if len(self.active_ids) >= self.k_cap:
                    if not self._evict_one(dl):
                        self.rejected_by_cap += 1
                        continue
                if key in self._eval_evicted_ever:
                    self.reconstructions += 1

            rb_nodes = 0
            if need_raw_on_admit:
                rb_nodes = tree_node_count(raw_pair[1], limit=self.max_visits)
                if rb_nodes is None:
                    self.abstains += 1
                    self.abstain_reasons["tree_bound"] += 1
                    continue

            eid = len(self.bank)
            is_uh = key in p["u_hard"]
            is_u54 = key in p["u5_a4"]
            is_bsk7 = is_prop and (key not in p["raw_sk_7"])
            prim_l = ea_obj.prim_leaves + eb_obj.prim_leaves
            dag_d = 1 + max(ea_obj.dag_depth, eb_obj.dag_depth)
            anc_np = (ea_obj.anc_nonprim | eb_obj.anc_nonprim | frozenset((eid,))) if self.track_anc else frozenset()

            e = Entry(
                eid=eid, left=a, right=b, key=key, arity=ca, dl=dl,
                prim_leaves=prim_l, dag_depth=dag_d, window=window_idx,
                admit_exec_alloc=self.exec_allocs,
                is_proper=is_prop, is_relevant=(not fl[0]),
                is_u_hard=is_uh, is_u5_a4=is_u54, is_beyond_sk7=is_bsk7,
                sig=sc, anc_nonprim=anc_np,
            )
            self.bank.append(e)
            self.live_children.append(0)
            self.exec_ref.append(0)
            self.uncomp_live.append(False)

            if self.rules is not None:
                if need_raw_on_admit:
                    self.rules.append(raw_pair)
                    e.compiled = True
                    e.raw_nodes = rb_nodes
                    self.compiled_derived_count += 1
                else:
                    self.rules.append(None)

            self.active_retention_nodes += 2 + rb_nodes
            self.seen[key] = eid
            self.admitted += 1

            if bounded:
                self.active_ids.add(eid)
                self.active_all.add(eid)
                self._sync_uncomp_live(eid)
                if self.evict_policy == "backbone":
                    parents = (a,) if a == b else (a, b)
                    for par in parents:
                        if par >= 2:
                            self.live_children[par] += 1
                            if par in self.active_ids:
                                ep = self.bank[par]
                                heapq.heappush(self.bb_heap, (self.live_children[par], -ep.prim_leaves, -par, par))
                    heapq.heappush(self.bb_heap, (0, -prim_l, -eid, eid))
                elif self.evict_policy == "dl_compact":
                    heapq.heappush(self.dl_heap, (-dl, -prim_l, -eid, eid))
                elif self.evict_policy == "fifo_recent":
                    self.fifo_q.append(eid)
                elif self.evict_policy == "random_evict":
                    self.rand_pos[eid] = len(self.rand_list)
                    self.rand_list.append(eid)
            else:
                self._record_panel_hit(key, is_prop, ca, cb)

            self._update_peak_retention()
            self.sched.add(eid, prim_l)

        self.wall_sec += time.perf_counter() - t0
        self.cpu_sec += time.process_time() - c0
        snap = self.window_summary(window_idx, target_budget)
        self.windows.append(snap)
        return snap

    def run_all_windows(self, window_targets, capture_w1_snapshot=False):
        w1_snap = None
        for idx, tgt in enumerate(window_targets, start=1):
            self.run_window(idx, tgt)
            if idx == 1 and capture_w1_snapshot:
                w1_snap = self.clone_snapshot()
        return w1_snap

    def window_summary(self, window_idx, target_budget):
        att = self.attempts
        act_sz = (len(self.active_ids) + 2) if self.k_cap is not None else len(self.bank)
        tomb_nodes = 2 * self.tombstone_count
        eff_ret = self.active_retention_nodes + tomb_nodes
        tomb_ok = self.verify_tombstone_bfs() if self.k_cap is not None else True
        return {
            "window": window_idx,
            "target_budget": target_budget,
            "attempts": att,
            "admitted": self.admitted,
            "duplicates": self.duplicates,
            "duplicate_rate": round(self.duplicates / att, 6) if att else 0.0,
            "filtered_count": self.filtered_count,
            "filtered_distinct": len(self.filtered_keys),
            "abstains": self.abstains,
            "abstain_rate": round(self.abstains / att, 6) if att else 0.0,
            "abstain_reasons": dict(self.abstain_reasons),
            "prim_steps": self.prim_steps,
            "macro_steps": self.macro_steps,
            "steps": self.prim_steps + self.macro_steps,
            "eval_allocs": self.eval_allocs,
            "canon_allocs": self.canon_allocs,
            "compile_allocs": self.compile_allocs,
            "exec_allocs": self.exec_allocs,
            "budget_used": self.exec_allocs,
            "active_bank_size": act_sz,
            "active_seen_size": len(self.seen),
            "active_retention_nodes": self.active_retention_nodes,
            "tombstone_pointer_nodes": tomb_nodes,
            "effective_retention_nodes": eff_ret,
            "peak_effective_retention_nodes": self.peak_effective_retention_nodes,
            "tombstone_bfs_verified": tomb_ok,
            "evictions": self.evictions,
            "rejected_by_cap": self.rejected_by_cap,
            "reconstructions": self.reconstructions,
            "compiled_derived_count": self.compiled_derived_count,
            "lazy_compile_attempts": self.lazy_compile_attempts,
            "lazy_compile_failures": self.lazy_compile_failures,
            "skipped_banned_pairs": self.skipped_banned_pairs,
            "sched_ops": self.sched.sched_ops,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
            "distinct_discovered": len(self._eval_all_seen),
            "distinct_proper": len(self.proper_hits),
            "proper_beyond_sk7": len(self.proper_beyond_sk7_hits),
            "rel_proper_ge6": len(self.rel_ge6_hits),
            "rel_proper_ge8": len(self.rel_ge8_hits),
            "u_core": len(self.u_core_hits),
            "u_ext": len(self.u_ext_hits),
            "u_hard": len(self.u_hard_hits),
            "u_hard_non_drop": len(self.u_hard_non_drop_hits),
            "u_hard_non_dup": len(self.u_hard_non_dup_hits),
            "u_hard_non_reord": len(self.u_hard_non_reord_hits),
            "u_hard_non_rnest": len(self.u_hard_non_rnest_hits),
            "filtered_u_hard": len(self.filtered_u_hard_hits),
            "admitted_u_hard": len(self.u_hard_hits) - len(self.filtered_u_hard_hits),
            "u5_a3": len(self.u5_a3_hits),
            "u5_a4": len(self.u5_a4_hits),
            "max_sum_touched": self.sched.max_sum_touched,
            "min_incomplete_sum": self.sched.min_incomplete_sum(),
            "max_prim_leaves": max((e.prim_leaves for e in self.bank), default=1),
        }

    def active_sig_summary(self):
        counts = {c: 0 for c in ALL_SIG_CODES}
        if self.k_cap is not None:
            for eid in self.active_ids:
                counts[self.bank[eid].sig] += 1
        else:
            for e in self.bank[2:]:
                counts[e.sig] += 1
        return summarize_sig_counts(counts)

    def discovered_sig_summary(self):
        return summarize_sig_counts(self._eval_sig_counts)

    def export_u_hard_keys(self):
        out = [[k[0], expr_to_json(k[1])] for k in self.u_hard_hits]
        out.sort(key=lambda x: (x[0], json.dumps(x[1], separators=(",", ":"))))
        return out

    def export_u_hard_proof_dag(self):
        needed = {0, 1}
        for e in self.bank:
            if e.is_u_hard:
                needed.add(e.eid)
                needed.update(e.anc_nonprim)
        nodes = []
        for eid in sorted(needed):
            e = self.bank[eid]
            nodes.append({
                "id": e.eid,
                "left": e.left,
                "right": e.right,
                "arity": e.arity,
                "canon_body": expr_to_json(e.key[1]),
                "prim_leaves": e.prim_leaves,
                "dl": e.dl,
                "window": e.window,
                "sig": e.sig,
                "is_u_hard": e.is_u_hard,
            })
        return nodes

    def clone_snapshot(self):
        assert self.k_cap is None, "Snapshot cloning only supported for unbounded E1 arms"
        c = SKLearner.__new__(SKLearner)
        c.arm_name = self.arm_name
        c.panels = self.panels
        c.limits = dict(self.limits)
        c.max_allocs = self.max_allocs
        c.max_visits = self.max_visits
        c.total_budget = self.total_budget
        c.seed = self.seed
        c.compiled_exec = self.compiled_exec
        c.lazy_compile_at = self.lazy_compile_at
        c.admit_filter = self.admit_filter
        c.k_cap = None
        c.evict_policy = None
        c.track_anc = self.track_anc
        c.bank = [e.clone() for e in self.bank]
        c.rules = list(self.rules) if self.rules is not None else None
        c.seen = dict(self.seen)
        c.tried = set(self.tried)
        c.ban_ids = set(self.ban_ids)
        c.skipped_banned_pairs = self.skipped_banned_pairs
        c.filtered_count = self.filtered_count
        c.filtered_keys = set(self.filtered_keys)
        c.sched = self.sched.clone()
        c.active_ids = None
        c.active_all = None
        c.live_children = list(self.live_children)
        c.bb_heap = []
        c.dl_heap = []
        c.fifo_q = deque()
        c.rand_list = []
        c.rand_pos = {}
        c.evict_rng = None
        c.evictions = 0
        c.rejected_by_cap = 0
        c.exec_ref = list(self.exec_ref)
        c.uncomp_live = list(self.uncomp_live)
        c.tombstone_count = 0
        c._eval_all_seen = set(self._eval_all_seen)
        c._eval_evicted_ever = set()
        c.reconstructions = 0
        c._eval_sig_counts = dict(self._eval_sig_counts)
        c.attempts = self.attempts
        c.admitted = self.admitted
        c.duplicates = self.duplicates
        c.abstains = self.abstains
        c.abstain_reasons = dict(self.abstain_reasons)
        c.prim_steps = self.prim_steps
        c.macro_steps = self.macro_steps
        c.eval_allocs = self.eval_allocs
        c.canon_allocs = self.canon_allocs
        c.compile_allocs = self.compile_allocs
        c.exec_allocs = self.exec_allocs
        c.active_retention_nodes = self.active_retention_nodes
        c.peak_effective_retention_nodes = self.peak_effective_retention_nodes
        c.compiled_derived_count = self.compiled_derived_count
        c.lazy_compile_attempts = self.lazy_compile_attempts
        c.lazy_compile_failures = self.lazy_compile_failures
        c.wall_sec = self.wall_sec
        c.cpu_sec = self.cpu_sec
        c.windows = [dict(w) for w in self.windows]
        c.u_core_hits = set(self.u_core_hits)
        c.u_ext_hits = set(self.u_ext_hits)
        c.u_hard_hits = set(self.u_hard_hits)
        c.u_hard_non_drop_hits = set(self.u_hard_non_drop_hits)
        c.u_hard_non_dup_hits = set(self.u_hard_non_dup_hits)
        c.u_hard_non_reord_hits = set(self.u_hard_non_reord_hits)
        c.u_hard_non_rnest_hits = set(self.u_hard_non_rnest_hits)
        c.filtered_u_hard_hits = set(self.filtered_u_hard_hits)
        c.u5_a3_hits = set(self.u5_a3_hits)
        c.u5_a4_hits = set(self.u5_a4_hits)
        c.proper_hits = set(self.proper_hits)
        c.proper_beyond_sk7_hits = set(self.proper_beyond_sk7_hits)
        c.rel_ge6_hits = set(self.rel_ge6_hits)
        c.rel_ge8_hits = set(self.rel_ge8_hits)
        return c

    def to_record(self, include_dag=False):
        rec = {
            "arm": self.arm_name,
            "seed": self.seed,
            "compiled_exec": self.compiled_exec,
            "lazy_compile_at": self.lazy_compile_at,
            "admit_filter": self.admit_filter,
            "k_cap": self.k_cap,
            "evict_policy": self.evict_policy,
            "windows": self.windows,
            "final": self.windows[-1],
            "discovered_sig_summary": self.discovered_sig_summary(),
            "active_sig_summary": self.active_sig_summary(),
        }
        if include_dag:
            rec["u_hard_proof_dag"] = self.export_u_hard_proof_dag()
            rec["u_hard_keys"] = self.export_u_hard_keys()
        return rec


# --- E1b: Strictly W1-observable lineage roots & knockouts (EVALUATOR_ONLY) ---

def select_w1_roots(w1_snap):
    """Select R3 (pl=3) and R4 (pl=4) strictly from W1 snapshot (zero future peeking)."""
    w1_derived = [e for e in w1_snap.bank if e.eid >= 2]
    sub_map = {}
    for pl_t in (3, 4):
        cands = [e for e in w1_derived if e.prim_leaves == pl_t]
        for c in cands:
            sub_map[c.eid] = [x.eid for x in w1_derived if c.eid in x.anc_nonprim]
    out = {}
    for tag, pl_t in (("R3", 3), ("R4", 4)):
        cands = [e for e in w1_derived if e.prim_leaves == pl_t]
        pick = min(cands, key=lambda e: (-len(sub_map[e.eid]), e.eid))
        sub_ids = sorted(sub_map[pick.eid])
        out[tag] = {
            "root": pick,
            "subtree_ids": sub_ids,
            "w1_derived_total": len(w1_derived),
            "meta": {
                "tag": tag,
                "eid": pick.eid,
                "prim_leaves": pick.prim_leaves,
                "dl": pick.dl,
                "arity": pick.arity,
                "sig": pick.sig,
                "is_relevant": pick.is_relevant,
                "w1_subtree_size": len(sub_ids),
                "w1_subtree_frac": round(len(sub_ids) / len(w1_derived), 6) if w1_derived else 0.0,
                "canon_key": [pick.key[0], expr_to_json(pick.key[1])],
            },
        }
    return out


def sample_hist_matched_ctrl(w1_snap, subtree_ids, root_eid, rng_seed):
    """Sample W1 derived entries (excl. root_eid) with exact prim_leaves histogram of subtree_ids."""
    rng = Random(rng_seed)
    need_hist = Counter(w1_snap.bank[eid].prim_leaves for eid in subtree_ids)
    by_pl = {}
    for e in w1_snap.bank:
        if e.eid >= 2 and e.eid != root_eid:
            by_pl.setdefault(e.prim_leaves, []).append(e.eid)
    picked = []
    for pl, cnt in sorted(need_hist.items()):
        pool = by_pl.get(pl, [])
        assert len(pool) >= cnt, f"Insufficient pool at pl={pl}: {len(pool)} < {cnt}"
        picked.extend(rng.sample(pool, cnt))
    picked.sort()
    return picked, {str(k): v for k, v in sorted(need_hist.items())}


def compute_late_and_direct_u_hard_deps(full_learner, root_eid, banned_set):
    """Return:
    - root_attr: baseline W2-W6 U_hard keys whose anc_nonprim contains root_eid.
    - banned_direct: baseline W2-W6 U_hard keys with a W2-W6 derivation edge hitting banned_set
      (strict P2-2 direct-dependent set: ignores indirect reliance through surviving W1 nodes).
    """
    bank = full_learner.bank
    root_attr = set()
    memo_dir = {}

    def uses_banned_in_w2_w6(eid):
        if eid in memo_dir:
            return memo_dir[eid]
        e = bank[eid]
        if e.window <= 1:
            res = eid in banned_set
            memo_dir[eid] = res
            return res
        # Iterative walk over W2-W6 nodes
        stack = [(0, eid)]
        while stack:
            mode, cur = stack.pop()
            if cur in memo_dir:
                continue
            ec = bank[cur]
            if ec.window <= 1:
                memo_dir[cur] = cur in banned_set
                continue
            if mode == 0:
                stack.append((1, cur))
                if ec.left not in memo_dir:
                    stack.append((0, ec.left))
                if ec.right not in memo_dir:
                    stack.append((0, ec.right))
            else:
                memo_dir[cur] = memo_dir[ec.left] or memo_dir[ec.right]
        return memo_dir[eid]

    banned_direct = set()
    for e in bank:
        if e.window >= 2 and e.is_u_hard:
            if root_eid in e.anc_nonprim:
                root_attr.add(e.key)
            if uses_banned_in_w2_w6(e.eid):
                banned_direct.add(e.key)
    return root_attr, banned_direct


def run_knockout_from_snapshot(w1_snap, ban_ids, w2_to_w6_targets):
    """Resume Windows 2..6 under hard_ban (keys remain in seen)."""
    ko = w1_snap.clone_snapshot()
    ko.ban_ids = set(ban_ids)
    for w_idx, tgt in enumerate(w2_to_w6_targets, start=2):
        ko.run_window(w_idx, tgt)
    return ko


# --- E2: Unbiased uniform frozen transfer probes ---

def _init_stage_stats():
    return {
        k: {"attempts": 0, "allocs": 0, "new_distinct": 0, "new_bsk7": 0, "new_u_hard": 0}
        for k in ("ee", "el", "le", "ll")
    }


def _finalize_stage_stats(st):
    out = {}
    for k, v in st.items():
        att = v["attempts"]
        out[k] = {
            **v,
            "bsk7_per_attempt": round(v["new_bsk7"] / att, 6) if att else 0.0,
            "distinct_per_attempt": round(v["new_distinct"] / att, 6) if att else 0.0,
        }
    return out


def _eval_probe_pair(learner, a, b, base_seen, new_seen, p, hits, stage_stats):
    memo = {}
    ta = learner._exec_expr(a, memo)
    tb = learner._exec_expr(b, memo)
    ok, _rsn, ca, _rp, cb, ps, ms, ea, cal = eval_demand(
        (ta, tb), rules=learner.rules, need_raw=False, **learner.limits
    )
    cost = ea + cal
    la_late = learner.bank[a].window >= 4
    lb_late = learner.bank[b].window >= 4
    sk = ("l" if la_late else "e") + ("l" if lb_late else "e")
    ss = stage_stats[sk]
    ss["attempts"] += 1
    ss["allocs"] += cost
    if not ok:
        return False, False, ps, ms, cost, la_late or lb_late
    key = (ca, cb)
    if key in base_seen or key in new_seen:
        return True, True, ps, ms, cost, la_late or lb_late
    new_seen.add(key)
    ss["new_distinct"] += 1
    if key in p["u_hard"]:
        hits["u_hard"].add(key)
        ss["new_u_hard"] += 1
    if key in p["u5_a4"]:
        hits["u5_a4"].add(key)
    if is_proper_canon(cb):
        if key not in p["raw_sk_7"]:
            hits["bsk7"].add(key)
            ss["new_bsk7"] += 1
        if is_relevant_proper(ca, cb):
            pl = proper_leaves(cb)
            if pl >= 6:
                hits["rel_ge6"].add(key)
            if pl >= 8:
                hits["rel_ge8"].add(key)
    return True, False, ps, ms, cost, la_late or lb_late


def run_uniform_frontier_probe(learner, frontier_s, probe_budget, rng_seed, early_max_window=None):
    """Exact uniform random sampling over untried ordered pairs (a, b) with pl(a)+pl(b)==frontier_s."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = Random(rng_seed)

    by_pl = {}
    elig_total = 0
    elig_late = 0
    for e in learner.bank:
        if early_max_window is not None and e.window > early_max_window:
            continue
        elig_total += 1
        if e.window >= 4:
            elig_late += 1
        by_pl.setdefault(e.prim_leaves, []).append(e.eid)

    bp_list = []
    cum_w = []
    tot_pairs = 0
    late_pairs = 0
    for ka in range(1, frontier_s):
        kb = frontier_s - ka
        ba = by_pl.get(ka)
        bb = by_pl.get(kb)
        if not ba or not bb:
            continue
        w = len(ba) * len(bb)
        tot_pairs += w
        ea_cnt = sum(1 for x in ba if learner.bank[x].window <= 3)
        eb_cnt = sum(1 for x in bb if learner.bank[x].window <= 3)
        late_pairs += w - ea_cnt * eb_cnt
        bp_list.append((ba, bb))
        cum_w.append(tot_pairs)

    base_seen = learner.seen
    base_tried = learner.tried
    probe_tried = set()
    new_seen = set()
    hits = {"u_hard": set(), "u5_a4": set(), "bsk7": set(), "rel_ge6": set(), "rel_ge8": set()}
    stage_stats = _init_stage_stats()

    max_a = learner.max_allocs
    p = learner.panels
    exec_allocs = 0
    prim_steps = 0
    macro_steps = 0
    attempts = 0
    duplicates = 0
    abstains = 0
    late_attempts = 0
    rejections = 0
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
                r = rng.randrange(tot_pairs)
                idx = bisect_right(cum_w, r)
                ba, bb = bp_list[idx]
                a = ba[rng.randrange(len(ba))]
                b = bb[rng.randrange(len(bb))]
                packed = (a << PAIR_SHIFT) | b
                if packed not in base_tried and packed not in probe_tried:
                    found = (a, b, packed)
                    break
                rejections += 1
            if found is None:
                rem = []
                for ba, bb in bp_list:
                    for a_i in ba:
                        sh = a_i << PAIR_SHIFT
                        for b_i in bb:
                            pk = sh | b_i
                            if pk not in base_tried and pk not in probe_tried:
                                rem.append((a_i, b_i))
                rng.shuffle(rem)
                fallback_iter = iter(rem)
                continue
            a, b, packed = found

        probe_tried.add(packed)
        ok, is_dup, ps, ms, cost, uses_late = _eval_probe_pair(
            learner, a, b, base_seen, new_seen, p, hits, stage_stats
        )
        attempts += 1
        prim_steps += ps
        macro_steps += ms
        exec_allocs += cost
        if uses_late:
            late_attempts += 1
        if not ok:
            abstains += 1
        elif is_dup:
            duplicates += 1

    rec = {
        "mode": "early_w0_w3" if early_max_window is not None else "full_w0_w6",
        "frontier_s": frontier_s,
        "probe_budget": probe_budget,
        "eligible_bank_size": elig_total,
        "eligible_late_count": elig_late,
        "availability_frac": round(elig_late / elig_total, 6) if elig_total else 0.0,
        "total_candidate_pairs": tot_pairs,
        "late_candidate_pairs": late_pairs,
        "accessibility_frac": round(late_pairs / tot_pairs, 6) if tot_pairs else 0.0,
        "attempts": attempts,
        "late_attempts": late_attempts,
        "actual_utilization_frac": round(late_attempts / attempts, 6) if attempts else 0.0,
        "rejections": rejections,
        "duplicates": duplicates,
        "abstains": abstains,
        "prim_steps": prim_steps,
        "macro_steps": macro_steps,
        "exec_allocs": exec_allocs,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "new_distinct": len(new_seen),
        "new_u_hard": len(hits["u_hard"]),
        "new_u5_a4": len(hits["u5_a4"]),
        "new_proper_beyond_sk7": len(hits["bsk7"]),
        "new_rel_proper_ge6": len(hits["rel_ge6"]),
        "new_rel_proper_ge8": len(hits["rel_ge8"]),
        "stage_pairs": _finalize_stage_stats(stage_stats),
    }
    return rec, hits["bsk7"], hits["u_hard"]


def run_uniform_bank_probe(learner, probe_budget, rng_seed, early_max_window=None):
    """Exact uniform random sampling over untried ordered pairs (a, b) across the eligible bank."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = Random(rng_seed)

    pool = [e.eid for e in learner.bank if early_max_window is None or e.window <= early_max_window]
    n = len(pool)
    n_late = sum(1 for eid in pool if learner.bank[eid].window >= 4)
    n_early = n - n_late
    tot_pairs = n * n
    late_pairs = tot_pairs - n_early * n_early

    base_seen = learner.seen
    base_tried = learner.tried
    probe_tried = set()
    new_seen = set()
    hits = {"u_hard": set(), "u5_a4": set(), "bsk7": set(), "rel_ge6": set(), "rel_ge8": set()}
    stage_stats = _init_stage_stats()

    max_a = learner.max_allocs
    p = learner.panels
    exec_allocs = 0
    prim_steps = 0
    macro_steps = 0
    attempts = 0
    duplicates = 0
    abstains = 0
    late_attempts = 0
    rejections = 0

    while n > 0 and exec_allocs + max_a <= probe_budget:
        found = None
        for _ in range(512):
            a = pool[rng.randrange(n)]
            b = pool[rng.randrange(n)]
            packed = (a << PAIR_SHIFT) | b
            if packed not in base_tried and packed not in probe_tried:
                found = (a, b, packed)
                break
            rejections += 1
        if found is None:
            break
        a, b, packed = found
        probe_tried.add(packed)
        ok, is_dup, ps, ms, cost, uses_late = _eval_probe_pair(
            learner, a, b, base_seen, new_seen, p, hits, stage_stats
        )
        attempts += 1
        prim_steps += ps
        macro_steps += ms
        exec_allocs += cost
        if uses_late:
            late_attempts += 1
        if not ok:
            abstains += 1
        elif is_dup:
            duplicates += 1

    rec = {
        "mode": "early_w0_w3" if early_max_window is not None else "full_w0_w6",
        "frontier_s": "full_bank",
        "probe_budget": probe_budget,
        "eligible_bank_size": n,
        "eligible_late_count": n_late,
        "availability_frac": round(n_late / n, 6) if n else 0.0,
        "total_candidate_pairs": tot_pairs,
        "late_candidate_pairs": late_pairs,
        "accessibility_frac": round(late_pairs / tot_pairs, 6) if tot_pairs else 0.0,
        "attempts": attempts,
        "late_attempts": late_attempts,
        "actual_utilization_frac": round(late_attempts / attempts, 6) if attempts else 0.0,
        "rejections": rejections,
        "duplicates": duplicates,
        "abstains": abstains,
        "prim_steps": prim_steps,
        "macro_steps": macro_steps,
        "exec_allocs": exec_allocs,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "new_distinct": len(new_seen),
        "new_u_hard": len(hits["u_hard"]),
        "new_u5_a4": len(hits["u5_a4"]),
        "new_proper_beyond_sk7": len(hits["bsk7"]),
        "new_rel_proper_ge6": len(hits["rel_ge6"]),
        "new_rel_proper_ge8": len(hits["rel_ge8"]),
        "stage_pairs": _finalize_stage_stats(stage_stats),
    }
    return rec, hits["bsk7"], hits["u_hard"]


def run_pl9_matched_diag(learner, probe_budget, rng_seed):
    """Exploratory quality check at exact prim_leaves=9 (K,S x early pl=9 vs matched late pl=9)."""
    rng = Random(rng_seed)
    early_9 = [e.eid for e in learner.bank if e.prim_leaves == 9 and e.window <= 3]
    late_9 = [e.eid for e in learner.bank if e.prim_leaves == 9 and e.window >= 4]
    m = min(len(early_9), len(late_9))
    if m == 0:
        return {"matched_n": 0, "early": None, "late": None}
    early_pick = rng.sample(early_9, m) if len(early_9) > m else list(early_9)
    late_pick = rng.sample(late_9, m) if len(late_9) > m else list(late_9)

    def probe_subset(sub, label, s_off):
        prng = Random(rng_seed + s_off)
        pairs = []
        for eid in sub:
            for pr in (0, 1):
                for a, b in ((pr, eid), (eid, pr)):
                    if ((a << PAIR_SHIFT) | b) not in learner.tried:
                        pairs.append((a, b))
        prng.shuffle(pairs)
        new_seen = set()
        hits = {"u_hard": set(), "u5_a4": set(), "bsk7": set(), "rel_ge6": set(), "rel_ge8": set()}
        st = _init_stage_stats()
        ea_tot = att = dup = ab = 0
        max_a = learner.max_allocs
        for a, b in pairs:
            if ea_tot + max_a > probe_budget:
                break
            ok, is_dup, _ps, _ms, cost, _ul = _eval_probe_pair(
                learner, a, b, learner.seen, new_seen, learner.panels, hits, st
            )
            att += 1
            ea_tot += cost
            if not ok:
                ab += 1
            elif is_dup:
                dup += 1
        return {
            "label": label,
            "subset_size": len(sub),
            "untried_pairs": len(pairs),
            "attempts": att,
            "duplicates": dup,
            "abstains": ab,
            "exec_allocs": ea_tot,
            "new_distinct": len(new_seen),
            "new_u_hard": len(hits["u_hard"]),
            "new_u5_a4": len(hits["u5_a4"]),
            "new_proper_beyond_sk7": len(hits["bsk7"]),
            "new_rel_proper_ge6": len(hits["rel_ge6"]),
        }, hits["bsk7"]

    re_, e_set = probe_subset(early_pick, "early_w2_w3_pl9", 11)
    rl_, l_set = probe_subset(late_pick, "late_w4_w6_pl9", 29)
    return {
        "matched_n": m,
        "early_total_pl9": len(early_9),
        "late_total_pl9": len(late_9),
        "early": re_,
        "late": rl_,
        "overlap_bsk7": len(e_set & l_set),
        "unique_early_bsk7": len(e_set - l_set),
        "unique_late_bsk7": len(l_set - e_set),
    }


# --- PRIM_BFS (includes sched_ops in ledger, fixing FKC-031 P3-9) ---

def run_prim_bfs(panels, limits, window_targets, ext_target):
    """Exhaustive raw {S, K} BFS ordered by leaf count with strict hard-cap snapshots."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    max_a = limits["max_allocs"]
    by_leaves = {1: ["K", "S"]}
    seen = {}
    u_core_h, u_ext_h, u_hard_h = set(), set(), set()
    u5_a3_h, u5_a4_h, prop_h, bsk7_h, r6_h, r8_h = set(), set(), set(), set(), set(), set()
    abstain_reasons = {k: 0 for k in ABSTAIN_KEYS}
    attempts = abstains = duplicates = 0
    prim_steps = eval_allocs = canon_allocs = exec_allocs = 0
    sched_ops = 0
    windows = []
    w_idx = 0
    ext_snap = None

    def make_snap(label, tgt):
        return {
            "window": label,
            "target_budget": tgt,
            "attempts": attempts,
            "admitted": len(seen),
            "duplicates": duplicates,
            "duplicate_rate": round(duplicates / attempts, 6) if attempts else 0.0,
            "abstains": abstains,
            "abstain_rate": round(abstains / attempts, 6) if attempts else 0.0,
            "abstain_reasons": dict(abstain_reasons),
            "prim_steps": prim_steps,
            "macro_steps": 0,
            "steps": prim_steps,
            "eval_allocs": eval_allocs,
            "canon_allocs": canon_allocs,
            "compile_allocs": 0,
            "exec_allocs": exec_allocs,
            "budget_used": exec_allocs,
            "active_retention_nodes": 0,
            "tombstone_pointer_nodes": 0,
            "effective_retention_nodes": 0,
            "peak_effective_retention_nodes": 0,
            "sched_ops": sched_ops,
            "wall_sec": round(time.perf_counter() - t0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_discovered": len(seen),
            "proper_beyond_sk7": len(bsk7_h),
            "rel_proper_ge6": len(r6_h),
            "rel_proper_ge8": len(r8_h),
            "u_core": len(u_core_h),
            "u_ext": len(u_ext_h),
            "u_hard": len(u_hard_h),
            "u5_a3": len(u5_a3_h),
            "u5_a4": len(u5_a4_h),
        }

    def tree_stream():
        nonlocal sched_ops
        for sym in ("K", "S"):
            sched_ops += 1
            yield 1, sym
        n = 2
        while True:
            cur_list = []
            for ln in range(1, n):
                rn = n - ln
                for lt in by_leaves[ln]:
                    for rt in by_leaves[rn]:
                        sched_ops += 1
                        node = (lt, rt)
                        cur_list.append(node)
                        yield n, node
            by_leaves[n] = cur_list
            n += 1

    u_hard_at_final = None
    seen_at_final = None
    for leaves, term in tree_stream():
        while w_idx < len(window_targets) and exec_allocs + max_a > window_targets[w_idx]:
            windows.append(make_snap(w_idx + 1, window_targets[w_idx]))
            if w_idx == len(window_targets) - 1:
                u_hard_at_final = set(u_hard_h)
                seen_at_final = dict(seen)
            w_idx += 1
        if w_idx >= len(window_targets) and exec_allocs + max_a > ext_target:
            ext_snap = make_snap("extended", ext_target)
            break

        ok, rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(term, need_raw=False, **limits)
        attempts += 1
        prim_steps += ps
        eval_allocs += ea
        canon_allocs += cal
        exec_allocs += ea + cal
        if not ok:
            abstains += 1
            abstain_reasons[rsn] += 1
            continue
        key = (ca, cb)
        if key in seen:
            duplicates += 1
            continue
        seen[key] = leaves
        if key in panels["u_core"]:
            u_core_h.add(key)
        if key in panels["u_ext"]:
            u_ext_h.add(key)
        if key in panels["u_hard"]:
            u_hard_h.add(key)
        if key in panels["u5_a3"]:
            u5_a3_h.add(key)
        if key in panels["u5_a4"]:
            u5_a4_h.add(key)
        if is_proper_canon(cb):
            prop_h.add(key)
            if key not in panels["raw_sk_7"]:
                bsk7_h.add(key)
            if is_relevant_proper(ca, cb):
                pl = proper_leaves(cb)
                if pl >= 6:
                    r6_h.add(key)
                if pl >= 8:
                    r8_h.add(key)

    uh_keys = [[k[0], expr_to_json(k[1])] for k in (u_hard_at_final or u_hard_h)]
    uh_keys.sort(key=lambda x: (x[0], json.dumps(x[1], separators=(",", ":"))))
    rec = {
        "arm": "PRIM_BFS",
        "seed": None,
        "windows": windows,
        "final": windows[-1],
        "extended": ext_snap,
        "u_hard_keys": uh_keys,
    }
    return rec, (seen_at_final or seen)


# --- D4 classics & proof DAG replay ---

def compute_d4_classics(learners_by_name, prim_bfs_seen, raw_sk_7):
    """Strictly read-only EVALUATOR_ONLY classic combinator inventory."""
    totals = {name: 0 for name in learners_by_name}
    totals["PRIM_BFS"] = 0
    rows = []
    for label, key in CLASSIC_COMBINATORS:
        found = []
        if key in prim_bfs_seen:
            totals["PRIM_BFS"] += 1
        for name, lr in learners_by_name.items():
            if key in lr._eval_all_seen:
                totals[name] += 1
                found.append(name)
        rows.append({
            "label": label,
            "raw_sk_7_leaves": raw_sk_7.get(key) if isinstance(raw_sk_7, dict) else (key in raw_sk_7),
            "prim_bfs_leaves": prim_bfs_seen.get(key),
            "found_by": found,
        })
    return {"total_classics": len(CLASSIC_COMBINATORS), "counts": totals, "rows": rows}


def replay_proof_dag(nodes, limits):
    """Independently replay exported proof DAG from {K, S} verifying exact canonical keys."""
    id_map = {}
    replay_rules = []
    verify_steps = 0
    verify_allocs = 0
    for node in nodes:
        old_id = node["id"]
        exp_key = (node["arity"], expr_from_json(node["canon_body"]))
        if node["left"] < 0:
            sym = "K" if old_id == 0 else "S"
            ok, rsn, ca, raw_pair, cb, _ps, _ms, _ea, _cal = eval_demand(sym, need_raw=True, **limits)
            if not ok:
                return False, f"primitive {sym} failed: {rsn}", 0, 0
        else:
            li = id_map[node["left"]]
            ri = id_map[node["right"]]
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
                (("D", li), ("D", ri)), rules=replay_rules, need_raw=True, **limits
            )
            if not ok:
                return False, f"node {old_id} failed: {rsn}", 0, 0
            verify_steps += ps + ms
            verify_allocs += ea + cal
        if (ca, cb) != exp_key:
            return False, f"node {old_id} canonical mismatch", 0, 0
        id_map[old_id] = len(replay_rules)
        replay_rules.append(raw_pair)
    return True, "ok", verify_steps, verify_allocs
