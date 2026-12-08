"""Pure {S, K} learner, bounded organization policies, lineage audit, & strict d×d probes for FKC-033.

PROVENANCE DISCIPLINE:
- Evaluator panels (u_core, u_ext, u_hard, u5_a3, u5_a4, u5_a4_dl_ge12, raw_sk_7),
  structural flags (sig), and CLASSIC_20 are strictly EVALUATOR_ONLY and NEVER
  read by scheduling, admission, compilation, or eviction decisions.
- E2b disjoint lineage knockouts are explicitly classified EVALUATOR_ONLY offline
  causal interventions driven strictly by Window-1 observable properties.
"""

from collections import Counter, deque
import heapq
from random import Random
import statistics
import time

from .sk_core import (
    ALL_SIG_CODES,
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eval_demand,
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

PAIR_SHIFT = 22  # supports bank sizes up to 4,194,303

ABSTAIN_KEYS = ("steps", "allocs", "visits", "arity", "lambda_depth", "tree_bound")

# Strictly read-only EVALUATOR_ONLY classic combinator inventory (de Bruijn levels)
CLASSIC_20 = [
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
    """Build unbiased eta-normal relevant proper panels (EVALUATOR_ONLY)."""
    u_core = enumerate_proper_universe(max_arity=3, max_leaves=4, min_leaves=1, relevant_only=True)
    u_ext = enumerate_proper_universe(max_arity=4, max_leaves=4, min_leaves=1, relevant_only=True)
    u5_a3 = enumerate_proper_universe(max_arity=3, max_leaves=5, min_leaves=5, relevant_only=True)
    u5_a4 = enumerate_proper_universe(max_arity=4, max_leaves=5, min_leaves=5, relevant_only=True)
    raw_sk_7, raw_meta = enumerate_raw_sk_catalog(max_leaves=7, **limits)
    u_hard = u_ext - raw_sk_7.keys()
    u5_a4_dl_ge12 = {k for k in u5_a4 if description_length(k[0], k[1]) >= 12}
    return {
        "u_core": u_core,
        "u_ext": u_ext,
        "u_hard": u_hard,
        "u5_a3": u5_a3,
        "u5_a4": u5_a4,
        "u5_a4_dl_ge12": u5_a4_dl_ge12,
        "raw_sk_7": raw_sk_7,
        "raw_sk_7_meta": raw_meta,
    }


class Entry:
    __slots__ = (
        "eid", "left", "right", "key", "arity", "dl", "prim_leaves",
        "dag_depth", "window", "admit_exec_alloc",
        "is_proper", "is_relevant", "is_u_hard", "is_u5_a4", "is_u5_a4_dl_ge12",
        "is_beyond_sk7", "is_rel_ge6", "is_rel_ge8",
        "sig", "anc_nonprim", "use_count", "attempts", "compiled", "raw_nodes",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.use_count = 0
        self.attempts = 0
        self.compiled = False
        self.raw_nodes = 0


class SparseBucketPairScheduler:
    """Exact minimum-sum pair scheduler using a growing-rectangle frontier.

    Visits every (a, b) in ba x bb exactly once even as buckets grow lazily,
    with O(1) dead-row/col skip when active_all is provided (bounded banks).
    """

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

    def add(self, eid, key_val):
        self.sched_ops += 1
        b = self.buckets.get(key_val)
        if b is None:
            self.buckets[key_val] = [eid]
            for ok in self.active_keys:
                self._register_pair(key_val, ok)
                self._register_pair(ok, key_val)
            self.active_keys.append(key_val)
            self._register_pair(key_val, key_val)
        else:
            b.append(eid)
            for ok in self.active_keys:
                s = key_val + ok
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
                        self.sched_ops += 1
                    cur[0] = la_d
                if la_d < la:
                    mode, i, j = 1, la_d, 0
                    cur[2], cur[3], cur[4] = 1, i, 0
                else:
                    if active_all is not None:
                        while lb_d < lb and bb[lb_d] not in active_all:
                            lb_d += 1
                            self.sched_ops += 1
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
                        self.sched_ops += 1
                        continue
                    while j < lb_d and bb[j] not in active_all:
                        j += 1
                        self.sched_ops += 1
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
                    self.sched_ops += 1
                    continue
                while i < la_d and ba[i] not in active_all:
                    i += 1
                    self.sched_ops += 1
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
    """Autonomous pure {S, K} discovery learner with domain-free retention policies."""

    def __init__(
        self,
        name,
        panels,
        limits,
        total_budget,
        seed=33107,
        compiled_exec=True,
        lazy_compile_at=None,
        sched_key_mode="prim_leaves",
        max_admit_dl=None,
        k_cap=None,
        evict_policy=None,
        core_frac=0.75,
        tenure_grace=500,
        track_anc=False,
        attempt_snap_target=None,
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
        self.core_cap = max(1, int(round(k_cap * core_frac))) if (k_cap is not None and evict_policy == "dual_tier") else None
        self.res_cap = (k_cap - self.core_cap) if self.core_cap is not None else None
        self.tenure_grace = tenure_grace
        self.track_anc = track_anc
        self.attempt_snap_target = attempt_snap_target
        self.attempt_snapshot = None

        self.bank = []
        self.rules = [] if compiled_exec else None
        self.seen = {}  # canonical key -> active eid (strictly <= k_cap + 2 when bounded)
        self.tried = set()  # offline probe audit only: packed (a << PAIR_SHIFT) | b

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
        self.lazy_compile_attempts = 0
        self.lazy_compile_failures = 0
        self.compiled_derived_count = 0
        self.filtered_count = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0

        # Active & tombstone storage accounting (in AST / raw_body node slots)
        self.active_retention_nodes = 0
        self.peak_effective_retention_nodes = 0
        self.exec_ref = []
        self.uncomp_live = []
        self.tombstone_count = 0

        # Knockout bans (EVALUATOR_ONLY offline E2b audit)
        self.ban_ids = set()
        self.skipped_banned_pairs = 0

        self.sched = SparseBucketPairScheduler(seed)

        # Bounded working-bank state
        self.active_ids = set() if k_cap is not None else None
        self.active_all = {0, 1} if k_cap is not None else None
        self.evictions = 0
        self.rejected_by_cap = 0
        self.reconstructions = 0
        self._eval_evicted_ever = set()

        # Policy-specific data structures
        self.dl_heap = []           # (-dl, -pl, -eid, eid)
        self.prev_cap_dl_max = None
        self.dl_max_monotone_violations = 0

        self.core_ids = set() if evict_policy == "dual_tier" else None
        self.core_heap = []         # (-dl, -pl, -eid, eid)
        self.res_ids = set() if evict_policy == "dual_tier" else None
        self.res_q = deque()

        self.fifo_q = deque()
        self.rand_list = []
        self.rand_pos = {}
        self.evict_rng = Random(seed * 20011 + 31) if evict_policy == "random_evict" else None

        self.live_children = []
        self.bb_heap = []           # (live_children, -pl, -eid, eid)
        self.matured_ids = set() if evict_policy == "backbone_tenured" else None
        self.pending_q = deque()    # (eid, admit_seq)
        self.admit_seq = 0
        self.bb_victim_lc_sum = 0
        self.bb_victim_nonzero_lc = 0
        self.bb_victim_age_sum = 0
        self.bb_victim_min_age = None
        self.bb_fallback_evictions = 0

        # Strictly EVALUATOR_ONLY 3-tier hit sets (never read by learner!)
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
        self.first_admit_eid = {}   # key -> first admitted Entry eid (offline DAG provenance)

        self.discovered_sig_counts = Counter()
        self.windows = []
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
            dl = description_length(ca, cb)
            is_prop = is_proper_canon(cb)
            fl = structural_flags(ca, cb)
            e = Entry(
                eid=eid, left=-1, right=-1, key=key, arity=ca,
                dl=dl, prim_leaves=1, dag_depth=0, window=0, admit_exec_alloc=0,
                is_proper=is_prop, is_relevant=is_relevant_entry(ca, cb),
                is_u_hard=False, is_u5_a4=False, is_u5_a4_dl_ge12=False,
                is_beyond_sk7=False, is_rel_ge6=False, is_rel_ge8=False,
                sig=sig_code(fl), anc_nonprim=frozenset(),
            )
            if self.rules is not None:
                self.rules.append(raw_pair)
                e.compiled = True
            self.bank.append(e)
            self.seen[key] = eid
            self.all_generated_keys.add(key)
            self.first_admit_eid[key] = eid
            self.exec_ref.append(0)
            self.uncomp_live.append(False)
            self.live_children.append(0)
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
        if self.rules is not None and self.rules[victim] is not None:
            self.rules[victim] = None
            ev.compiled = False
            ev.raw_nodes = 0

        if self.exec_ref[victim] > 0:
            self.tombstone_count += 1
        self._sync_uncomp_live(victim)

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
        """Manage bounded working-bank membership, returning True if admitted else False."""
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
            if self.res_cap == 0:
                if full:
                    top = self._peek_heap_max_dl(self.core_heap, self.core_ids)
                    if top is not None and dl > top[0]:
                        self.rejected_by_cap += 1
                        return False
                    _, victim = self._pop_heap_max_dl(self.core_heap, self.core_ids)
                    self.core_ids.remove(victim)
                    self._finalize_eviction(victim)
                self.core_ids.add(eid)
                self.active_ids.add(eid)
                self.active_all.add(eid)
                heapq.heappush(self.core_heap, (-dl, -prim_l, -eid, eid))
                return True

            if len(self.core_ids) < self.core_cap:
                self.core_ids.add(eid)
                self.active_ids.add(eid)
                self.active_all.add(eid)
                heapq.heappush(self.core_heap, (-dl, -prim_l, -eid, eid))
                return True

            if len(self.res_ids) >= self.res_cap:
                victim = self._pop_oldest_from_deque(self.res_q, self.res_ids)
                self.res_ids.remove(victim)
                self._finalize_eviction(victim)

            top = self._peek_heap_max_dl(self.core_heap, self.core_ids)
            if top is not None and dl <= top[0]:
                _, displaced = self._pop_heap_max_dl(self.core_heap, self.core_ids)
                self.core_ids.remove(displaced)
                self.res_ids.add(displaced)
                self.res_q.append(displaced)
                self.core_ids.add(eid)
                heapq.heappush(self.core_heap, (-dl, -prim_l, -eid, eid))
            else:
                self.res_ids.add(eid)
                self.res_q.append(eid)
            self.active_ids.add(eid)
            self.active_all.add(eid)
            return True

        if pol == "backbone_tenured":
            self._mature_tenured()
            if full:
                victim = None
                h = self.bb_heap
                act = self.active_ids
                mat = self.matured_ids
                lc_arr = self.live_children
                while h:
                    lc_v, _npl, _neid, cand = heapq.heappop(h)
                    if cand in act and cand in mat and lc_v == lc_arr[cand]:
                        victim = cand
                        break
                if victim is None:
                    self.bb_fallback_evictions += 1
                    victim = self._pop_oldest_from_deque(self.fifo_q, act)
                vlc = lc_arr[victim]
                age = eid - victim
                self.bb_victim_lc_sum += vlc
                if vlc > 0:
                    self.bb_victim_nonzero_lc += 1
                self.bb_victim_age_sum += age
                if self.bb_victim_min_age is None or age < self.bb_victim_min_age:
                    self.bb_victim_min_age = age
                self._finalize_eviction(victim)

            self.active_ids.add(eid)
            self.active_all.add(eid)
            self.fifo_q.append(eid)
            self.admit_seq += 1
            self.pending_q.append((eid, self.admit_seq))
            parents = (a,) if a == b else (a, b)
            for par in parents:
                if par >= 2:
                    self.live_children[par] += 1
                    if par in self.matured_ids and par in self.active_ids:
                        ep = self.bank[par]
                        heapq.heappush(self.bb_heap, (self.live_children[par], -ep.prim_leaves, -par, par))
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
        """Execute a single candidate pair. Returns False if window must stop."""
        if target_budget is not None and self.exec_allocs + self.max_allocs > target_budget:
            return False
        act_all = self.active_all
        ban = self.ban_ids
        while True:
            pair = self.sched.next_pair(active_all=act_all)
            if pair is None:
                return False
            a, b = pair
            if ban and (a in ban or b in ban):
                self.skipped_banned_pairs += 1
                continue
            break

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
            if key in self.seen:
                self.duplicates += 1
            else:
                is_prop = is_proper_canon(cb)
                dl = description_length(ca, cb)
                self._record_gen_hit(key, is_prop, ca, cb)

                if self.max_admit_dl is not None and dl > self.max_admit_dl:
                    self.filtered_count += 1
                else:
                    ea_obj = self.bank[a]
                    eb_obj = self.bank[b]
                    prim_l = ea_obj.prim_leaves + eb_obj.prim_leaves
                    eid = len(self.bank)

                    can_admit = True
                    if self.k_cap is not None:
                        # Append tombstone arrays before _admit_bounded calls _finalize_eviction
                        self.exec_ref.append(0)
                        self.uncomp_live.append(False)
                        self.live_children.append(0)
                        if not self._admit_bounded(eid, dl, prim_l, a, b):
                            self.exec_ref.pop()
                            self.uncomp_live.pop()
                            self.live_children.pop()
                            can_admit = False

                    if can_admit:
                        p = self.panels
                        is_rel_p = is_prop and is_relevant_proper(ca, cb)
                        lv_p = proper_leaves(cb) if is_rel_p else 0
                        anc = frozenset()
                        if self.track_anc:
                            s_anc = set(ea_obj.anc_nonprim) | set(eb_obj.anc_nonprim)
                            if a >= 2:
                                s_anc.add(a)
                            if b >= 2:
                                s_anc.add(b)
                            anc = frozenset(s_anc)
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
                            anc_nonprim=anc,
                        )
                        self.bank.append(e)
                        if self.k_cap is None:
                            self.exec_ref.append(0)
                            self.uncomp_live.append(False)
                            self.live_children.append(0)
                        if self.rules is not None:
                            if need_raw_on_admit and raw_pair is not None:
                                self.rules.append(raw_pair)
                                rb_nodes = tree_node_count(raw_pair[1])
                                e.compiled = True
                                e.raw_nodes = rb_nodes
                                self.compiled_derived_count += 1
                            else:
                                self.rules.append(None)
                        self.active_retention_nodes += (2 + e.raw_nodes)
                        self.seen[key] = eid
                        if key in self._eval_evicted_ever:
                            self.reconstructions += 1
                        if key not in self.first_admit_eid:
                            self.first_admit_eid[key] = eid
                        self.admitted += 1
                        self._record_adm_hit(key, is_prop, ca, cb)
                        if self.k_cap is not None:
                            self._sync_uncomp_live(eid)
                        self._update_peak_retention()
                        self.sched.add(eid, dl if self.sched_key_mode == "dl" else prim_l)

        if self.attempt_snap_target is not None and self.attempt_snapshot is None:
            if self.attempts == self.attempt_snap_target:
                self.attempt_snapshot = self.make_snapshot_dict("attempt_matched", target_budget)
        return True

    def run_window(self, window_idx, target_budget):
        t0 = time.perf_counter()
        c0 = time.process_time()
        need_raw = self.compiled_exec and (self.lazy_compile_at is None)
        while self._step_one_pair(window_idx, target_budget, need_raw):
            pass
        self.wall_sec += time.perf_counter() - t0
        self.cpu_sec += time.process_time() - c0
        snap = self.make_snapshot_dict(window_idx, target_budget)
        self.windows.append(snap)
        return snap

    def run_wall_slice(self, slice_sec, window_idx=1):
        """Run pairs for up to slice_sec elapsed time (no alloc cap)."""
        need_raw = self.compiled_exec and (self.lazy_compile_at is None)
        t0 = time.perf_counter()
        c0 = time.process_time()
        deadline = t0 + slice_sec
        while time.perf_counter() < deadline:
            if not self._step_one_pair(window_idx, None, need_raw):
                break
        self.wall_sec += time.perf_counter() - t0
        self.cpu_sec += time.process_time() - c0

    def run_all_windows(self, win_targets, capture_w1_snapshot=False):
        w1_snap = None
        for idx, tb in enumerate(win_targets, 1):
            self.run_window(idx, tb)
            if capture_w1_snapshot and idx == 1:
                w1_snap = self.clone_state()
        return w1_snap

    def _active_derived_iter(self):
        if self.active_ids is not None:
            return self.active_ids
        return range(2, len(self.bank))

    def _retained_counts(self):
        uh = u5 = u5_12 = bsk7 = r6 = r8 = 0
        dls = []
        w46 = 0
        bank = self.bank
        for u in self._active_derived_iter():
            e = bank[u]
            dls.append(e.dl)
            if e.window >= 4:
                w46 += 1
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
        dl_med = float(statistics.median(dls)) if dls else None
        return uh, u5, u5_12, bsk7, r6, r8, dl_max, dl_med, w46

    def make_snapshot_dict(self, window_label, target_budget):
        uh_ret, u5_ret, u5_12_ret, bsk7_ret, r6_ret, r8_ret, dl_max, dl_med, w46 = self._retained_counts()
        att = self.attempts
        act_derived = len(self.active_ids) if self.active_ids is not None else max(0, len(self.bank) - 2)
        d = {
            "window": window_label,
            "target_budget": target_budget,
            "attempts": att,
            "admitted": self.admitted,
            "total_bank_len": len(self.bank),
            "active_bank_size": act_derived + 2,
            "active_derived_size": act_derived,
            "active_seen_size": len(self.seen),
            "active_w4_w6_count": w46,
            "active_dl_max": dl_max,
            "active_dl_med": dl_med,
            "dl_max_monotone_violations": self.dl_max_monotone_violations,
            "duplicates": self.duplicates,
            "duplicate_rate": round(self.duplicates / att, 6) if att else 0.0,
            "abstains": self.abstains,
            "abstain_rate": round(self.abstains / att, 6) if att else 0.0,
            "abstain_reasons": dict(self.abstain_reasons),
            "filtered_count": self.filtered_count,
            "evictions": self.evictions,
            "rejected_by_cap": self.rejected_by_cap,
            "reconstructions": self.reconstructions,
            "skipped_banned_pairs": self.skipped_banned_pairs,
            "prim_steps": self.prim_steps,
            "macro_steps": self.macro_steps,
            "steps": self.prim_steps + self.macro_steps,
            "eval_allocs": self.eval_allocs,
            "canon_allocs": self.canon_allocs,
            "compile_allocs": self.compile_allocs,
            "exec_allocs": self.exec_allocs,
            "budget_used": self.exec_allocs,
            "lazy_compile_attempts": self.lazy_compile_attempts,
            "lazy_compile_failures": self.lazy_compile_failures,
            "compiled_derived_count": self.compiled_derived_count,
            "active_retention_nodes": self.active_retention_nodes,
            "tombstone_pointer_nodes": 2 * self.tombstone_count,
            "effective_retention_nodes": self._effective_retention(),
            "peak_effective_retention_nodes": self.peak_effective_retention_nodes,
            "tombstone_bfs_verified": self.verify_tombstone_bfs(),
            "sched_ops": self.sched.sched_ops,
            "min_incomplete_sum": self.sched.min_incomplete_sum(),
            "max_sum_touched": self.sched.max_sum_touched,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
            "distinct_discovered_gen": len(self.all_generated_keys),
            "distinct_proper_gen": len(self.gen_proper),
            # Three-tier metrics: gen / adm / ret
            "u_core_gen": len(self.gen_u_core),
            "u_core_adm": len(self.adm_u_core),
            "u_ext_gen": len(self.gen_u_ext),
            "u_ext_adm": len(self.adm_u_ext),
            "u_hard_gen": len(self.gen_u_hard),
            "u_hard_adm": len(self.adm_u_hard),
            "u_hard_ret": uh_ret,
            "u5_a3_gen": len(self.gen_u5_a3),
            "u5_a3_adm": len(self.adm_u5_a3),
            "u5_a4_gen": len(self.gen_u5_a4),
            "u5_a4_adm": len(self.adm_u5_a4),
            "u5_a4_ret": u5_ret,
            "u5_a4_dl_ge12_gen": len(self.gen_u5_a4_dl_ge12),
            "u5_a4_dl_ge12_adm": len(self.adm_u5_a4_dl_ge12),
            "u5_a4_dl_ge12_ret": u5_12_ret,
            "proper_beyond_sk7_gen": len(self.gen_bsk7),
            "proper_beyond_sk7_adm": len(self.adm_bsk7),
            "proper_beyond_sk7_ret": bsk7_ret,
            "rel_proper_ge6_gen": len(self.gen_rel_ge6),
            "rel_proper_ge6_adm": len(self.adm_rel_ge6),
            "rel_proper_ge6_ret": r6_ret,
            "rel_proper_ge8_gen": len(self.gen_rel_ge8),
            "rel_proper_ge8_adm": len(self.adm_rel_ge8),
            "rel_proper_ge8_ret": r8_ret,
        }
        if self.evict_policy == "dual_tier":
            d["core_size"] = len(self.core_ids)
            d["reserve_size"] = len(self.res_ids)
            top = self._peek_heap_max_dl(self.core_heap, self.core_ids)
            d["core_dl_max"] = top[0] if top is not None else None
        if self.evict_policy == "backbone_tenured":
            ev_n = self.evictions
            d["bb_matured_count"] = len(self.matured_ids)
            d["bb_victim_nonzero_lc"] = self.bb_victim_nonzero_lc
            d["bb_victim_mean_lc"] = round(self.bb_victim_lc_sum / ev_n, 4) if ev_n else 0.0
            d["bb_victim_mean_age"] = round(self.bb_victim_age_sum / ev_n, 2) if ev_n else 0.0
            d["bb_victim_min_age"] = self.bb_victim_min_age
            d["bb_fallback_evictions"] = self.bb_fallback_evictions
        return d

    def active_sig_summary(self):
        c = Counter()
        for u in self._active_derived_iter():
            c[self.bank[u].sig] += 1
        return summarize_sig_counts(c)

    def discovered_sig_summary(self):
        return summarize_sig_counts(self.discovered_sig_counts)

    def export_u_hard_proof_dag(self):
        """Export self-contained bottom-up proof DAG for all admitted U_hard entries."""
        need = set()
        stack = []
        for k in sorted(self.adm_u_hard, key=lambda x: self.first_admit_eid[x]):
            stack.append(self.first_admit_eid[k])
        while stack:
            u = stack.pop()
            if u in need:
                continue
            need.add(u)
            if u >= 2:
                eu = self.bank[u]
                stack.append(eu.left)
                stack.append(eu.right)
        dag = []
        for u in sorted(need):
            eu = self.bank[u]
            dag.append({
                "eid": eu.eid,
                "left": eu.left,
                "right": eu.right,
                "arity": eu.arity,
                "dl": eu.dl,
                "prim_leaves": eu.prim_leaves,
                "is_u_hard": eu.is_u_hard,
                "canon_body": expr_to_json(eu.key[1]),
            })
        return dag

    def to_record(self, include_dag=False):
        rec = {
            "arm": self.name,
            "seed": self.seed,
            "windows": self.windows,
            "final": self.windows[-1] if self.windows else self.make_snapshot_dict("final", None),
            "active_sig_summary": self.active_sig_summary(),
            "discovered_sig_summary": self.discovered_sig_summary(),
            "u_hard_adm_keys": [[k[0], expr_to_json(k[1])] for k in sorted(self.adm_u_hard, key=lambda x: self.first_admit_eid[x])],
        }
        if self.attempt_snapshot is not None:
            rec["attempt_snapshot"] = self.attempt_snapshot
        if include_dag:
            rec["u_hard_proof_dag"] = self.export_u_hard_proof_dag()
        return rec

    def clone_state(self):
        """Deep-copy learner state for exact isolated knockouts or W7 continuations."""
        c = SKLearner.__new__(SKLearner)
        for attr in (
            "name", "panels", "max_allocs", "total_budget", "seed", "compiled_exec",
            "lazy_compile_at", "sched_key_mode", "max_admit_dl", "k_cap",
            "evict_policy", "core_cap", "res_cap", "tenure_grace", "track_anc",
            "attempt_snap_target", "attempts", "admitted", "duplicates", "abstains",
            "prim_steps", "macro_steps", "eval_allocs", "canon_allocs",
            "compile_allocs", "exec_allocs", "lazy_compile_attempts",
            "lazy_compile_failures", "compiled_derived_count", "filtered_count",
            "wall_sec", "cpu_sec", "active_retention_nodes",
            "peak_effective_retention_nodes", "tombstone_count",
            "skipped_banned_pairs", "evictions", "rejected_by_cap",
            "reconstructions", "prev_cap_dl_max", "dl_max_monotone_violations",
            "admit_seq", "bb_victim_lc_sum", "bb_victim_nonzero_lc",
            "bb_victim_age_sum", "bb_victim_min_age", "bb_fallback_evictions",
        ):
            setattr(c, attr, getattr(self, attr))
        c.limits = dict(self.limits)
        c.attempt_snapshot = dict(self.attempt_snapshot) if self.attempt_snapshot is not None else None
        c.bank = []
        for e in self.bank:
            ne = Entry.__new__(Entry)
            for sl in Entry.__slots__:
                setattr(ne, sl, getattr(e, sl))
            c.bank.append(ne)
        c.rules = list(self.rules) if self.rules is not None else None
        c.seen = dict(self.seen)
        c.tried = set(self.tried)
        c.abstain_reasons = dict(self.abstain_reasons)
        c.exec_ref = list(self.exec_ref)
        c.uncomp_live = list(self.uncomp_live)
        c.ban_ids = set(self.ban_ids)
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
        c.live_children = list(self.live_children)
        c.bb_heap = list(self.bb_heap)
        c.matured_ids = set(self.matured_ids) if self.matured_ids is not None else None
        c.pending_q = deque(self.pending_q)
        for s_attr in (
            "all_generated_keys", "gen_proper", "gen_u_core", "gen_u_ext",
            "gen_u_hard", "gen_u5_a3", "gen_u5_a4", "gen_u5_a4_dl_ge12",
            "gen_bsk7", "gen_rel_ge6", "gen_rel_ge8",
            "adm_u_core", "adm_u_ext", "adm_u_hard", "adm_u5_a3",
            "adm_u5_a4", "adm_u5_a4_dl_ge12", "adm_bsk7", "adm_rel_ge6", "adm_rel_ge8",
        ):
            setattr(c, s_attr, set(getattr(self, s_attr)))
        c.first_admit_eid = dict(self.first_admit_eid)
        c.discovered_sig_counts = Counter(self.discovered_sig_counts)
        c.windows = [dict(w) for w in self.windows]
        return c


# --- E1b interleaved wall-clock matching ---

def run_wall_interleaved(arm_specs, panels, lim, seed, total_sec=2.0, slice_sec=0.25, rot_idx=0):
    """Exact Latin-rotated round-robin interleaved wall-clock run."""
    n_slices = max(1, int(round(total_sec / slice_sec)))
    learners = []
    for name, kw in arm_specs:
        learners.append(SKLearner(name, panels, lim, 10**12, seed=seed, track_anc=False, **kw))
    m = len(learners)
    for sl in range(n_slices):
        start = (rot_idx + sl) % m
        for j in range(m):
            learners[(start + j) % m].run_wall_slice(slice_sec, window_idx=sl + 1)
    out = {}
    for lr in learners:
        snap = lr.make_snapshot_dict("wall_final", None)
        out[lr.name] = {
            "seed": seed,
            "wall_sec": snap["wall_sec"],
            "cpu_sec": snap["cpu_sec"],
            "attempts": snap["attempts"],
            "exec_allocs": snap["exec_allocs"],
            "active_bank_size": snap["active_bank_size"],
            "peak_effective_retention_nodes": snap["peak_effective_retention_nodes"],
            "u_hard_gen": snap["u_hard_gen"],
            "u_hard_adm": snap["u_hard_adm"],
            "u_hard_ret": snap["u_hard_ret"],
            "u5_a4_gen": snap["u5_a4_gen"],
            "u5_a4_adm": snap["u5_a4_adm"],
            "proper_beyond_sk7_gen": snap["proper_beyond_sk7_gen"],
            "proper_beyond_sk7_adm": snap["proper_beyond_sk7_adm"],
            "rel_proper_ge6_gen": snap["rel_proper_ge6_gen"],
            "rel_proper_ge8_gen": snap["rel_proper_ge8_gen"],
        }
    return out


# --- E2a evicted stepping-stone provenance ---

def _proper_derived_ancestors(bank, root_eid):
    anc = set()
    eu0 = bank[root_eid]
    stack = [eu0.left, eu0.right]
    while stack:
        u = stack.pop()
        if u < 2 or u in anc:
            continue
        anc.add(u)
        eu = bank[u]
        stack.append(eu.left)
        stack.append(eu.right)
    return anc


def compute_stepping_stone_provenance(lr):
    """Exact offline construction-DAG provenance of admitted U_hard & U5_a4 entries."""
    act = lr.active_ids if lr.active_ids is not None else set(range(2, len(lr.bank)))
    act_dls = [lr.bank[u].dl for u in act]
    final_dl_max = max(act_dls) if act_dls else 0

    def _audit(key_set):
        total = len(key_set)
        any_ev = 0
        high_dl_ev = 0
        dir_ev = 0
        dir_high_ev = 0
        ss_all = set()
        ss_high = set()
        for k in key_set:
            eid = lr.first_admit_eid[k]
            eu = lr.bank[eid]
            ps = [p for p in (eu.left, eu.right) if p >= 2]
            if any(p not in act for p in ps):
                dir_ev += 1
            if any((p not in act) and lr.bank[p].dl > final_dl_max for p in ps):
                dir_high_ev += 1
            anc = _proper_derived_ancestors(lr.bank, eid)
            ev_anc = [u for u in anc if u not in act]
            if ev_anc:
                any_ev += 1
                ss_all.update(ev_anc)
            hi_anc = [u for u in ev_anc if lr.bank[u].dl > final_dl_max]
            if hi_anc:
                high_dl_ev += 1
                ss_high.update(hi_anc)
        hi_hist = Counter(lr.bank[u].dl for u in ss_high)
        return {
            "total_adm": total,
            "any_evicted_anc_count": any_ev,
            "any_evicted_anc_frac": round(any_ev / total, 6) if total else 0.0,
            "evicted_high_dl_anc_count": high_dl_ev,
            "evicted_high_dl_anc_frac": round(high_dl_ev / total, 6) if total else 0.0,
            "direct_evicted_parent_count": dir_ev,
            "direct_evicted_high_dl_parent_count": dir_high_ev,
            "distinct_evicted_ancestors": len(ss_all),
            "distinct_evicted_high_dl_ancestors": len(ss_high),
            "evicted_high_dl_hist": {str(k): hi_hist[k] for k in sorted(hi_hist)},
        }

    return {
        "seed": lr.seed,
        "arm": lr.name,
        "final_w6_dl_max": final_dl_max,
        "total_evictions": lr.evictions,
        "u_hard": _audit(lr.adm_u_hard),
        "u5_a4": _audit(lr.adm_u5_a4),
    }


# --- E2b strictly W1-observable disjoint lineage knockouts (EVALUATOR_ONLY) ---

def select_w1_contrast_roots(w1_snap, min_subtree=400):
    """Select R_BLOAT and R_COMPACT strictly from Window-1 observable data."""
    pl3 = [e for e in w1_snap.bank if e.eid >= 2 and e.prim_leaves == 3]
    cands = []
    for e in pl3:
        sub_ids = [x.eid for x in w1_snap.bank if x.eid >= 2 and (x.eid == e.eid or e.eid in x.anc_nonprim)]
        med_dl = float(statistics.median(w1_snap.bank[u].dl for u in sub_ids))
        cands.append((e, sub_ids, len(sub_ids), med_dl))

    qual = [c for c in cands if c[2] >= min_subtree]
    used_fallback = False
    if len(qual) < 2:
        used_fallback = True
        cands_sorted = sorted(cands, key=lambda c: (-c[2], c[0].eid))
        qual = cands_sorted[:max(2, len(cands_sorted) // 2)]

    r_bloat = max(qual, key=lambda c: (c[3], c[2], -c[0].eid))
    rem = [c for c in qual if c[0].eid != r_bloat[0].eid]
    r_compact = min(rem, key=lambda c: (c[3], -c[2], c[0].eid))

    def _pack(c):
        e, sub_ids, sz, med_dl = c
        return {
            "root": e,
            "subtree_ids": sub_ids,
            "meta": {
                "eid": e.eid,
                "dl": e.dl,
                "sig": e.sig,
                "prim_leaves": e.prim_leaves,
                "w1_subtree_size": sz,
                "median_w1_subtree_dl": med_dl,
                "used_fallback_threshold": used_fallback,
                "qualifying_pl3_count": len(qual),
                "total_pl3_count": len(pl3),
                "canon_body": expr_to_json(e.key[1]),
                "arity": e.arity,
            },
        }

    return {"R_BLOAT": _pack(r_bloat), "R_COMPACT": _pack(r_compact)}


def sample_disjoint_hist_ctrl(w1_snap, subtree_ids, rng_seed):
    """Sample W1 derived entries STRICTLY DISJOINT from subtree_ids with exact prim_leaves histogram."""
    rng = Random(rng_seed)
    sub_set = set(subtree_ids)
    need_hist = Counter(w1_snap.bank[u].prim_leaves for u in subtree_ids)
    disjoint_by_pl = {}
    in_sub_by_pl = {}
    for e in w1_snap.bank:
        if e.eid < 2:
            continue
        if e.eid in sub_set:
            in_sub_by_pl.setdefault(e.prim_leaves, []).append(e.eid)
        else:
            disjoint_by_pl.setdefault(e.prim_leaves, []).append(e.eid)

    picked = []
    overlap = 0
    for pl in sorted(need_hist):
        k = need_hist[pl]
        pool = disjoint_by_pl.get(pl, [])
        if len(pool) >= k:
            picked.extend(rng.sample(pool, k))
        else:
            picked.extend(pool)
            short = k - len(pool)
            fb_pool = in_sub_by_pl.get(pl, [])
            assert len(fb_pool) >= short, f"Insufficient total pool at pl={pl}"
            picked.extend(rng.sample(fb_pool, short))
            overlap += short

    hist_str = {str(pl): need_hist[pl] for pl in sorted(need_hist)}
    return picked, hist_str, overlap


def compute_late_and_direct_u_hard_deps(baseline_lr, root_eid, ban_set):
    """Identify W2-W6 baseline U_hard descendants (total root-attributed vs direct W2-W6 ban-dependent)."""
    root_attr = set()
    direct_dep = set()
    bank = baseline_lr.bank
    # Iterative memo: does eid rely on any ban_set node via W2-W6 construction edges?
    uses_ban = {}

    def _has_w26_ban_edge(eid):
        if eid < 2:
            return False
        v = uses_ban.get(eid)
        if v is not None:
            return v
        e = bank[eid]
        if e.window <= 1:
            res = eid in ban_set
        else:
            res = (e.left in ban_set) or (e.right in ban_set) or _has_w26_ban_edge(e.left) or _has_w26_ban_edge(e.right)
        uses_ban[eid] = res
        return res

    for e in bank:
        if e.window >= 2 and e.is_u_hard:
            if root_eid in e.anc_nonprim:
                root_attr.add(e.key)
            if _has_w26_ban_edge(e.eid):
                direct_dep.add(e.key)
    return root_attr, direct_dep


def run_knockout_from_snapshot(w1_snap, ban_ids, w2_to_w6_targets, baseline_attempts=None):
    ko = w1_snap.clone_state()
    ko.ban_ids = set(ban_ids)
    ko.attempt_snap_target = baseline_attempts
    for offset, tb in enumerate(w2_to_w6_targets, 2):
        ko.run_window(offset, tb)
    return ko


# --- E3 strict derived x derived frozen probes (ZERO K/S wrapping) ---

def _init_stage_pairs():
    return {
        tag: {"attempts": 0, "allocs": 0, "new_distinct": 0, "new_bsk7": 0, "new_u_hard": 0}
        for tag in ("ee", "el", "le", "ll")
    }


def run_strict_dd_probe(
    learner,
    excluded_seen,
    probe_budget,
    rng_seed,
    early_max_window=None,
    matched_attempts=800,
    label="",
):
    """Exact uniform random sampling over untried STRICT derived x derived pairs (a>=2, b>=2).

    Primitives K (eid=0) and S (eid=1) are NEVER sampled.
    """
    t0 = time.perf_counter()
    c0 = time.process_time()
    rng = Random(rng_seed)

    raw_act = sorted(learner.active_ids) if learner.active_ids is not None else list(range(2, len(learner.bank)))
    elig = []
    late_set = set()
    for u in raw_act:
        assert u >= 2, f"Primitive eid {u} leaked into strict d×d probe!"
        w = learner.bank[u].window
        if early_max_window is not None and w > early_max_window:
            continue
        elig.append(u)
        if w >= 4:
            late_set.add(u)

    n = len(elig)
    n_late = len(late_set)
    tot_pairs = n * n
    n_early = n - n_late
    late_pairs = tot_pairs - n_early * n_early

    avail_frac = (n_late / n) if n > 0 else 0.0
    access_frac = (late_pairs / tot_pairs) if tot_pairs > 0 else 0.0

    base_tried = learner.tried
    probe_tried = set()
    new_seen = set()
    hits = {"u_hard": set(), "u5_a4": set(), "bsk7": set(), "rel_ge6": set(), "rel_ge8": set()}
    stage_pairs = _init_stage_pairs()

    max_a = learner.max_allocs
    p = learner.panels
    rules = learner.rules
    lim = learner.limits

    exec_allocs = 0
    eval_allocs = 0
    canon_allocs = 0
    prim_steps = 0
    macro_steps = 0
    attempts = 0
    duplicates = 0
    abstains = 0
    late_attempts = 0
    rejections = 0
    prim_leak_count = 0
    fallback_iter = None
    matched_slice = None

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
                rejections += 1
            if found is None:
                rem = []
                for a_i in elig:
                    sh = a_i << PAIR_SHIFT
                    for b_i in elig:
                        pk = sh | b_i
                        if pk not in base_tried and pk not in probe_tried:
                            rem.append((a_i, b_i))
                rng.shuffle(rem)
                fallback_iter = iter(rem)
                continue
            a, b, packed = found

        if a < 2 or b < 2:
            prim_leak_count += 1
        probe_tried.add(packed)

        memo = {}
        ta = learner._exec_expr(a, memo)
        tb = learner._exec_expr(b, memo)
        ok, _rsn, ca, _rp, cb, ps, ms, ea, cal = eval_demand(
            (ta, tb), rules=rules, need_raw=False, **lim
        )
        cost = ea + cal
        assert cost > 0, "Zero-cost eval_demand inside probe (check rules table!)"
        attempts += 1
        prim_steps += ps
        macro_steps += ms
        eval_allocs += ea
        canon_allocs += cal
        exec_allocs += cost

        a_late = a in late_set
        b_late = b in late_set
        if a_late or b_late:
            late_attempts += 1
        st_tag = ("l" if a_late else "e") + ("l" if b_late else "e")
        ss = stage_pairs[st_tag]
        ss["attempts"] += 1
        ss["allocs"] += cost

        if not ok:
            abstains += 1
        else:
            key = (ca, cb)
            if key in excluded_seen or key in new_seen:
                duplicates += 1
            else:
                new_seen.add(key)
                ss["new_distinct"] += 1
                if key in p["u_hard"]:
                    hits["u_hard"].add(key)
                    ss["new_u_hard"] += 1
                if key in p["u5_a4"]:
                    hits["u5_a4"].add(key)
                if is_proper_canon(cb) and key not in p["raw_sk_7"]:
                    hits["bsk7"].add(key)
                    ss["new_bsk7"] += 1
                    if is_relevant_proper(ca, cb):
                        lv = proper_leaves(cb)
                        if lv >= 6:
                            hits["rel_ge6"].add(key)
                        if lv >= 8:
                            hits["rel_ge8"].add(key)

        if matched_attempts and matched_slice is None and attempts == matched_attempts:
            matched_slice = {
                "attempts": attempts,
                "exec_allocs": exec_allocs,
                "new_distinct": len(new_seen),
                "new_proper_beyond_sk7": len(hits["bsk7"]),
                "new_u_hard": len(hits["u_hard"]),
                "new_u5_a4": len(hits["u5_a4"]),
                "new_rel_proper_ge6": len(hits["rel_ge6"]),
                "new_rel_proper_ge8": len(hits["rel_ge8"]),
            }

    assert prim_leak_count == 0
    for sv in stage_pairs.values():
        at = sv["attempts"]
        sv["bsk7_per_attempt"] = round(sv["new_bsk7"] / at, 6) if at else 0.0
        sv["distinct_per_attempt"] = round(sv["new_distinct"] / at, 6) if at else 0.0

    rec = {
        "label": label,
        "seed": learner.seed,
        "probe_budget": probe_budget,
        "early_max_window": early_max_window,
        "primitive_pairs_excluded": True,
        "prim_leak_count": prim_leak_count,
        "eligible_derived_size": n,
        "eligible_late_count": n_late,
        "total_candidate_pairs": tot_pairs,
        "late_candidate_pairs": late_pairs,
        "availability_frac": round(avail_frac, 6),
        "accessibility_frac": round(access_frac, 6),
        "actual_utilization_frac": round(late_attempts / attempts, 6) if attempts else 0.0,
        "attempts": attempts,
        "late_attempts": late_attempts,
        "duplicates": duplicates,
        "abstains": abstains,
        "rejections": rejections,
        "prim_steps": prim_steps,
        "macro_steps": macro_steps,
        "eval_allocs": eval_allocs,
        "canon_allocs": canon_allocs,
        "exec_allocs": exec_allocs,
        "new_distinct": len(new_seen),
        "new_proper_beyond_sk7": len(hits["bsk7"]),
        "new_u_hard": len(hits["u_hard"]),
        "new_u5_a4": len(hits["u5_a4"]),
        "new_rel_proper_ge6": len(hits["rel_ge6"]),
        "new_rel_proper_ge8": len(hits["rel_ge8"]),
        "bsk7_per_attempt": round(len(hits["bsk7"]) / attempts, 8) if attempts else 0.0,
        "distinct_per_attempt": round(len(new_seen) / attempts, 8) if attempts else 0.0,
        "stage_pairs": stage_pairs,
        "matched_slice": matched_slice,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
    }
    return rec, hits["bsk7"], hits["u_hard"]


# --- Primitive BFS baselines (alloc-bounded & wall-bounded) ---

def _iter_raw_sk_trees(max_leaves=16):
    by_n = {1: ["K", "S"]}
    for t in by_n[1]:
        yield 1, t
    for n in range(2, max_leaves + 1):
        cur = []
        for la in range(1, n):
            lb = n - la
            for a in by_n[la]:
                for b in by_n[lb]:
                    t = (a, b)
                    cur.append(t)
                    yield n, t
        by_n[n] = cur


def run_prim_bfs(panels, lim, win_targets, ext_target):
    t0 = time.perf_counter()
    c0 = time.process_time()
    max_a = lim["max_allocs"]
    seen = {}
    u_core_h, u_ext_h, u_hard_h = set(), set(), set()
    u5_a3_h, u5_a4_h, u5_12_h = set(), set(), set()
    prop_h, bsk7_h, r6_h, r8_h = set(), set(), set(), set()
    abstain_reasons = {k: 0 for k in ABSTAIN_KEYS}

    attempts = duplicates = abstains = sched_ops = 0
    prim_steps = eval_allocs = canon_allocs = exec_allocs = 0
    windows = []
    w_idx = 0
    all_targets = list(win_targets) + [ext_target]
    tree_iter = _iter_raw_sk_trees(14)
    ext_snap = None

    def _snap(lbl, tb):
        return {
            "window": lbl,
            "target_budget": tb,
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
            "distinct_discovered_gen": len(seen),
            "u_core_gen": len(u_core_h),
            "u_ext_gen": len(u_ext_h),
            "u_hard_gen": len(u_hard_h),
            "u_hard_adm": len(u_hard_h),
            "u_hard_ret": len(u_hard_h),
            "u5_a3_gen": len(u5_a3_h),
            "u5_a4_gen": len(u5_a4_h),
            "u5_a4_adm": len(u5_a4_h),
            "u5_a4_dl_ge12_gen": len(u5_12_h),
            "proper_beyond_sk7_gen": len(bsk7_h),
            "rel_proper_ge6_gen": len(r6_h),
            "rel_proper_ge8_gen": len(r8_h),
        }

    while w_idx < len(all_targets):
        tb = all_targets[w_idx]
        while exec_allocs + max_a <= tb:
            nxt = next(tree_iter, None)
            sched_ops += 1
            if nxt is None:
                break
            n_lv, tree = nxt
            ok, rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(tree, need_raw=False, **lim)
            attempts += 1
            prim_steps += ps
            eval_allocs += ea
            canon_allocs += cal
            exec_allocs += ea + cal
            if not ok:
                abstains += 1
                abstain_reasons[rsn] = abstain_reasons.get(rsn, 0) + 1
                continue
            key = (ca, cb)
            if key in seen:
                duplicates += 1
                continue
            seen[key] = n_lv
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
                if key in panels["u5_a4_dl_ge12"]:
                    u5_12_h.add(key)
            if is_proper_canon(cb):
                prop_h.add(key)
                if key not in panels["raw_sk_7"]:
                    bsk7_h.add(key)
                if is_relevant_proper(ca, cb):
                    lv = proper_leaves(cb)
                    if lv >= 6:
                        r6_h.add(key)
                    if lv >= 8:
                        r8_h.add(key)
        if w_idx < len(win_targets):
            windows.append(_snap(w_idx + 1, tb))
        else:
            ext_snap = _snap("extended", tb)
        w_idx += 1

    rec = {
        "arm": "PRIM_BFS",
        "seed": 0,
        "windows": windows,
        "final": windows[-1],
        "extended": ext_snap,
        "u_hard_keys": [[k[0], expr_to_json(k[1])] for k in sorted(u_hard_h, key=lambda x: (seen[x], x[0]))],
    }
    return rec, seen


def run_prim_bfs_wall(panels, lim, total_sec=2.0):
    t0 = time.perf_counter()
    c0 = time.process_time()
    deadline = t0 + total_sec
    seen = set()
    uh, u5, bsk7, r6, r8 = set(), set(), set(), set(), set()
    attempts = exec_allocs = 0
    for _n, tree in _iter_raw_sk_trees(14):
        if time.perf_counter() >= deadline:
            break
        ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(tree, need_raw=False, **lim)
        attempts += 1
        exec_allocs += ea + cal
        if not ok:
            continue
        key = (ca, cb)
        if key in seen:
            continue
        seen.add(key)
        if key in panels["u_hard"]:
            uh.add(key)
        if key in panels["u5_a4"]:
            u5.add(key)
        if is_proper_canon(cb) and key not in panels["raw_sk_7"]:
            bsk7.add(key)
            if is_relevant_proper(ca, cb):
                lv = proper_leaves(cb)
                if lv >= 6:
                    r6.add(key)
                if lv >= 8:
                    r8.add(key)
    return {
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "attempts": attempts,
        "exec_allocs": exec_allocs,
        "distinct_discovered_gen": len(seen),
        "u_hard_gen": len(uh),
        "u_hard_adm": len(uh),
        "u5_a4_gen": len(u5),
        "proper_beyond_sk7_gen": len(bsk7),
        "rel_proper_ge6_gen": len(r6),
        "rel_proper_ge8_gen": len(r8),
    }


# --- D4 classics (3-tier gen / adm / ret) & proof DAG replay ---

def compute_d4_classics(learners_by_name, prim_bfs_seen, raw_sk_7):
    counts_gen = {nm: 0 for nm in learners_by_name}
    counts_adm = {nm: 0 for nm in learners_by_name}
    counts_ret = {nm: 0 for nm in learners_by_name}
    counts_gen["PRIM_BFS"] = 0
    ret_sets = {}
    for nm, lr in learners_by_name.items():
        if lr.active_ids is not None:
            ret_sets[nm] = {lr.bank[u].key for u in lr.active_ids} | {lr.bank[0].key, lr.bank[1].key}
        else:
            ret_sets[nm] = set(lr.seen.keys())
    rows = []
    for label, key in CLASSIC_20:
        f_gen, f_adm, f_ret = [], [], []
        for nm, lr in learners_by_name.items():
            if key in lr.all_generated_keys:
                counts_gen[nm] += 1
                f_gen.append(nm)
            if key in lr.first_admit_eid:
                counts_adm[nm] += 1
                f_adm.append(nm)
            if key in ret_sets[nm]:
                counts_ret[nm] += 1
                f_ret.append(nm)
        if key in prim_bfs_seen:
            counts_gen["PRIM_BFS"] += 1
        rows.append({
            "label": label,
            "dl": description_length(key[0], key[1]),
            "raw_sk_7_leaves": raw_sk_7.get(key),
            "prim_bfs_leaves": prim_bfs_seen.get(key),
            "found_gen": f_gen,
            "found_adm": f_adm,
            "found_ret": f_ret,
        })
    return {
        "provenance": "EVALUATOR_ONLY",
        "counts_gen": counts_gen,
        "counts_adm": counts_adm,
        "counts_ret": counts_ret,
        "rows": rows,
    }


def replay_proof_dag(dag, lim):
    """Independent bottom-up verification of an exported U_hard proof DAG."""
    from .sk_core import expr_from_json
    by_eid = {}
    rules = {}
    v_steps = 0
    v_allocs = 0
    for node in dag:
        eid = node["eid"]
        if eid == 0:
            ok, rsn, ca, rp, cb, ps, ms, ea, cal = eval_demand("K", need_raw=True, **lim)
        elif eid == 1:
            ok, rsn, ca, rp, cb, ps, ms, ea, cal = eval_demand("S", need_raw=True, **lim)
        else:
            l_id, r_id = node["left"], node["right"]
            if l_id not in by_eid or r_id not in by_eid:
                return False, f"Missing parent for eid {eid}", v_steps, v_allocs
            ok, rsn, ca, rp, cb, ps, ms, ea, cal = eval_demand(
                (("D", l_id), ("D", r_id)), rules=rules, need_raw=True, **lim
            )
            v_steps += ps + ms
            v_allocs += ea + cal
        if not ok:
            return False, f"Eval failed on eid {eid}: {rsn}", v_steps, v_allocs
        exp_cb = expr_from_json(node["canon_body"])
        if ca != node["arity"] or cb != exp_cb:
            return False, f"Canonical mismatch on eid {eid}", v_steps, v_allocs
        by_eid[eid] = (ca, cb)
        rules[eid] = rp
    return True, "ok", v_steps, v_allocs
