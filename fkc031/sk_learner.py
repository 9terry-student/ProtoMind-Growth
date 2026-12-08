"""Cold-start pure {S, K} learner, causal knockout engine, and diagnostics for FKC-031.

PROVENANCE:
- Learners, schedulers, admission filters, lazy compilation, novelty-yield rule:
  HUMAN_SPECIFIED_PRIOR (strictly domain-free, zero target combinators or panels).
- Evaluation panels (U_core, U_ext, U_hard, U5_a3, U5_a4), D4 classics inventory,
  and offline E1 counterfactual hub selection (TOP10_HUBS / MATCHED10_CTRL):
  EVALUATOR_ONLY (never exposed to online autonomous learners).
"""

import heapq
import json
import math
import statistics
import time
from random import Random

from fkc031.sk_core import (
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
    tree_node_count,
)

ABSTAIN_KEYS = ("steps", "allocs", "visits", "arity", "lambda_depth", "tree_bound")
GEOM_STAGE_FRACS = (15 / 1800, 45 / 1800, 105 / 1800, 225 / 1800, 465 / 1800, 945 / 1800, 1.0)
PAIR_SHIFT = 20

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
    """Build unbiased eta-normal relevant proper combinator panels (EVALUATOR_ONLY)."""
    u_core = enumerate_proper_universe(max_arity=3, max_leaves=4, min_leaves=1, relevant_only=True)
    u_ext = enumerate_proper_universe(max_arity=4, max_leaves=4, min_leaves=1, relevant_only=True)
    u5_a3 = enumerate_proper_universe(max_arity=3, max_leaves=5, min_leaves=5, relevant_only=True)
    u5_a4 = enumerate_proper_universe(max_arity=4, max_leaves=5, min_leaves=5, relevant_only=True)
    raw_sk_7, raw_meta = enumerate_raw_sk_catalog(max_leaves=7, **limits)
    u_hard = u_ext - set(raw_sk_7.keys())
    return {
        "u_core": u_core,
        "u_ext": u_ext,
        "u_hard": u_hard,
        "u5_a3": u5_a3,
        "u5_a4": u5_a4,
        "raw_sk_7": raw_sk_7,
        "raw_sk_7_meta": raw_meta,
    }


def _geom_stage(alloc_val, total_budget):
    if total_budget <= 0:
        return 1
    for idx, frac in enumerate(GEOM_STAGE_FRACS, start=1):
        if alloc_val <= int(round(total_budget * frac)):
            return idx
    return len(GEOM_STAGE_FRACS)


class Entry:
    __slots__ = (
        "eid", "left", "right", "key", "arity", "dl", "prim_leaves",
        "dag_depth", "dag_size", "cw_chain_depth", "geom_stage",
        "geom_cw_chain_depth", "beyond_sk7_chain_depth", "u_hard_chain_depth",
        "bsk7_path_nodes", "uh_path_nodes",
        "beyond_sk7_direct_depth", "u_hard_direct_depth",
        "window", "admit_exec_alloc", "is_proper", "is_relevant",
        "is_u_hard", "is_u5_a4", "is_beyond_sk7", "is_rel_ge6", "is_rel_ge8",
        "init_eval_allocs", "internal_reuse_ratio", "anc_nonprim",
        "attempts", "novel", "left_att", "left_nov", "right_att", "right_nov",
        "pair_allocs", "use_count", "compiled",
        "early_stats",
    )

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.attempts = 0
        self.novel = 0
        self.left_att = 0
        self.left_nov = 0
        self.right_att = 0
        self.right_nov = 0
        self.pair_allocs = 0
        self.use_count = 0
        self.compiled = False
        self.early_stats = None

    def clone(self):
        c = Entry.__new__(Entry)
        for s in Entry.__slots__:
            setattr(c, s, getattr(self, s))
        return c


class SparseBucketPairScheduler:
    """Exact minimum-sum ordered-pair scheduler with sparse integer keys (no cap).

    Tie-breaking selects the starting rotation offset uniformly over ONLY currently
    active (ka, kb) pairs when a sum s is first visited. Every ordered pair (a, b)
    is emitted once and never missed.
    """

    def __init__(self, seed):
        self.rng = Random(seed)
        self.buckets = {}        # key -> list[eid]
        self.active_keys = []    # sorted unique keys present
        self.key_set = set()
        self.sum_pairs = {}      # s -> list[(ka, kb)]
        self.sum_pair_set = set()
        self.sum_rotated = set()
        self.sum_cursor = {}     # s -> int index into sum_pairs[s]
        self.pair_cursor = {}    # (ka, kb) -> [i, j]
        self.heap = []
        self.in_heap = set()
        self.max_sum_touched = 0
        self.sched_ops = 0

    def add(self, eid, key):
        b = self.buckets.get(key)
        if b is None:
            self.buckets[key] = [eid]
            self.key_set.add(key)
            self.active_keys.append(key)
            self.active_keys.sort()
            for other in self.active_keys:
                self._register_bucket_pair(key, other)
                if other != key:
                    self._register_bucket_pair(other, key)
        else:
            b.append(eid)
            # Re-activate sums involving this key
            for other in self.active_keys:
                s = key + other
                if s not in self.in_heap:
                    heapq.heappush(self.heap, s)
                    self.in_heap.add(s)

    def _register_bucket_pair(self, ka, kb):
        pk = (ka, kb)
        if pk in self.sum_pair_set:
            return
        self.sum_pair_set.add(pk)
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

    def _pop_from_bucket_pair(self, pk):
        ka, kb = pk
        ba = self.buckets[ka]
        bb = self.buckets[kb]
        la = len(ba)
        lb = len(bb)
        cur = self.pair_cursor[pk]
        la_d, lb_d, mode, i, j = cur
        if mode == 0:
            if la == 0 or lb == 0:
                return None
            if la_d < la and lb_d == 0:
                la_d = la
                cur[0] = la_d
            if la_d < la:
                mode, i, j = 1, la_d, 0
            elif lb_d < lb:
                mode, i, j = 2, 0, lb_d
            else:
                return None
        if mode == 1:
            pair = (ba[i], bb[j])
            j += 1
            if j >= lb_d:
                cur[0] = la_d + 1
                cur[2] = 0
                cur[3] = 0
                cur[4] = 0
            else:
                cur[2] = 1
                cur[3] = i
                cur[4] = j
            return pair
        pair = (ba[i], bb[j])
        i += 1
        if i >= la_d:
            cur[1] = lb_d + 1
            cur[2] = 0
            cur[3] = 0
            cur[4] = 0
        else:
            cur[2] = 2
            cur[3] = i
            cur[4] = j
        return pair

    def next_pair(self):
        while self.heap:
            s = self.heap[0]
            pairs = self.sum_pairs[s]
            if s not in self.sum_rotated:
                pairs.sort()
                active_idx = [idx for idx, pk in enumerate(pairs) if self._has_pending(pk)]
                if active_idx:
                    pick = active_idx[self.rng.randrange(len(active_idx))]
                    self.sum_cursor[s] = pick
                else:
                    self.sum_cursor[s] = 0
                self.sum_rotated.add(s)
            n_pairs = len(pairs)
            c_idx = self.sum_cursor[s]
            checked = 0
            while checked < n_pairs:
                self.sched_ops += 1
                pk = pairs[c_idx]
                pair = self._pop_from_bucket_pair(pk)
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
        c.key_set = set(self.key_set)
        c.sum_pairs = {s: list(v) for s, v in self.sum_pairs.items()}
        c.sum_pair_set = set(self.sum_pair_set)
        c.sum_rotated = set(self.sum_rotated)
        c.sum_cursor = dict(self.sum_cursor)
        c.pair_cursor = {pk: list(v) for pk, v in self.pair_cursor.items()}
        c.heap = list(self.heap)
        c.in_heap = set(self.in_heap)
        c.max_sum_touched = self.max_sum_touched
        c.sched_ops = self.sched_ops
        return c


class DiagonalFifoScheduler:
    """Deterministic ordered-pair diagonal FIFO schedule ordered by max(a, b)."""

    def __init__(self):
        self.n = 0
        self.k = 0
        self.phase = 0  # 0: (i, k) for i=0..k-1; 1: (k, j) for j=0..k
        self.idx = 0
        self.sched_ops = 0
        self.max_sum_touched = 0

    def add(self, eid, _key):
        if eid + 1 > self.n:
            self.n = eid + 1

    def next_pair(self):
        while self.k < self.n:
            self.sched_ops += 1
            k = self.k
            if self.phase == 0:
                if self.idx < k:
                    pair = (self.idx, k)
                    self.idx += 1
                    self.max_sum_touched = k
                    return pair
                self.phase = 1
                self.idx = 0
            if self.idx <= k:
                pair = (k, self.idx)
                self.idx += 1
                self.max_sum_touched = k
                return pair
            self.k += 1
            self.phase = 0
            self.idx = 0
        return None

    def min_incomplete_sum(self):
        return self.k if self.k < self.n else None

    def clone(self):
        c = DiagonalFifoScheduler()
        c.n = self.n
        c.k = self.k
        c.phase = self.phase
        c.idx = self.idx
        c.sched_ops = self.sched_ops
        c.max_sum_touched = self.max_sum_touched
        return c


class SKLearner:
    """Pure {S, K} cold-start learner with exact hard-cap budget enforcement."""

    def __init__(
        self,
        arm_name,
        panels,
        limits,
        total_budget,
        seed=31121,
        compiled_exec=True,
        lazy_compile_at=None,
        charge_retention=False,
        policy="primsize",
        admit_filter=None,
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
        self.charge_retention = charge_retention
        self.policy = policy
        self.admit_filter = admit_filter

        self.bank = []
        self.rules = [] if (compiled_exec or lazy_compile_at is not None) else None
        self.seen = {}
        self.tried = set()
        self.ban_ids = set()
        self.filtered_keys = set()
        self.filtered_count = 0

        if policy == "uniform":
            self.sched = DiagonalFifoScheduler()
        else:
            self.sched = SparseBucketPairScheduler(seed)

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
        self.retention_nodes = 0
        self.compiled_derived_count = 0
        self.lazy_compile_attempts = 0
        self.lazy_compile_failures = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0
        self.current_window = 0
        self.windows = []
        self.reconstructed_events = []
        self._soft_drop_targets = {}  # key -> old_eid

        self.u_core_hits = set()
        self.u_ext_hits = set()
        self.u_hard_hits = set()
        self.u_hard_dl_le10_hits = set()
        self.filtered_u_hard_hits = set()
        self.u5_a3_hits = set()
        self.u5_a4_hits = set()
        self.proper_hits = set()
        self.proper_beyond_sk7_hits = set()
        self.rel_ge6_hits = set()
        self.rel_ge8_hits = set()
        self.irrelevant_admitted = 0

        self._init_primitives()

    def budget_used(self):
        return self.exec_allocs + (self.retention_nodes if self.charge_retention else 0)

    def _entry_key_for_policy(self, e):
        if self.policy in ("primsize", "novelty_value", "novelty_shuffled"):
            return e.prim_leaves
        if self.policy == "out_dl":
            return e.dl
        if self.policy == "uniform":
            return e.eid
        raise ValueError(f"Unknown policy: {self.policy}")

    def _init_primitives(self):
        for sym in ("K", "S"):
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
                sym, need_raw=(self.rules is not None), **self.limits
            )
            assert ok, f"Primitive {sym} failed: {rsn}"
            key = (ca, cb)
            eid = len(self.bank)
            is_prop = is_proper_canon(cb)
            is_rel = is_relevant_entry(ca, cb)
            e = Entry(
                eid=eid, left=-1, right=-1, key=key, arity=ca,
                dl=description_length(ca, cb), prim_leaves=1,
                dag_depth=0, dag_size=1, cw_chain_depth=0,
                geom_stage=0, geom_cw_chain_depth=0,
                beyond_sk7_chain_depth=0, u_hard_chain_depth=0,
                bsk7_path_nodes=0, uh_path_nodes=0,
                beyond_sk7_direct_depth=0, u_hard_direct_depth=0,
                window=0, admit_exec_alloc=0,
                is_proper=is_prop, is_relevant=is_rel,
                is_u_hard=False, is_u5_a4=False, is_beyond_sk7=False,
                is_rel_ge6=False, is_rel_ge8=False,
                init_eval_allocs=ea + cal, internal_reuse_ratio=1.0,
                anc_nonprim=frozenset(),
            )
            if self.rules is not None:
                self.rules.append(raw_pair)
                e.compiled = True
            self.bank.append(e)
            self.seen[key] = eid
            self._record_panel_hit(key, is_prop, ca, cb)
            self.sched.add(eid, self._entry_key_for_policy(e))

    def _record_panel_hit(self, key, is_prop, ca, cb):
        p = self.panels
        if key in p["u_core"]:
            self.u_core_hits.add(key)
        if key in p["u_ext"]:
            self.u_ext_hits.add(key)
        if key in p["u_hard"]:
            self.u_hard_hits.add(key)
            if description_length(ca, cb) <= 10:
                self.u_hard_dl_le10_hits.add(key)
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
        """Return executable term for eid with DAG tuple sharing (zero blowup)."""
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
            e = self.bank[cur]
            if mode == 0:
                stack.append((1, cur))
                if e.right not in memo:
                    stack.append((0, e.right))
                if e.left not in memo:
                    stack.append((0, e.left))
            else:
                memo[cur] = (memo[e.left], memo[e.right])
        return memo[eid]

    def _maybe_lazy_compile(self, eid, target):
        """Compile eid on reaching lazy_compile_at uses. Returns True to continue, False if cap hit."""
        if self.lazy_compile_at is None or eid < 2:
            return True
        e = self.bank[eid]
        e.use_count += 1
        if self.rules[eid] is not None or e.use_count < self.lazy_compile_at:
            return True
        if self.budget_used() + self.max_allocs > target:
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
            if self.charge_retention and self.exec_allocs + self.retention_nodes + rb_nodes > target:
                return False
            self.rules[eid] = raw_pair
            self.retention_nodes += rb_nodes
            self.compiled_derived_count += 1
            e.compiled = True
        else:
            self.lazy_compile_failures += 1
        return True

    def _rerank_novelty(self, completed_window):
        """Window-boundary re-ranking for novelty_value and novelty_shuffled."""
        p_novs = []
        for e in self.bank:
            p_novs.append((e.novel + 1.0) / (e.attempts + 2.0))
        if self.policy == "novelty_shuffled" and len(self.bank) > 2:
            srng = Random(self.seed * 10007 + completed_window * 97 + 13)
            derived = p_novs[2:]
            srng.shuffle(derived)
            p_novs = p_novs[:2] + derived
        new_sched = SparseBucketPairScheduler(self.seed * 1009 + completed_window + 1)
        new_sched.sched_ops = self.sched.sched_ops
        for e, pn in zip(self.bank, p_novs):
            k = max(1, int(round(e.prim_leaves / max(0.1, pn))))
            new_sched.add(e.eid, k)
        self.sched = new_sched

    def snapshot_early_w3(self):
        for e in self.bank:
            e.early_stats = (
                e.attempts, e.novel, e.left_att, e.left_nov,
                e.right_att, e.right_nov, e.pair_allocs,
            )

    def run_window(self, window_idx, target_budget, wall_deadline=None):
        """Advance learner strictly within target_budget (zero overshoot)."""
        self.current_window = window_idx
        t0 = time.perf_counter()
        c0 = time.process_time()
        need_raw_on_admit = self.compiled_exec and (self.lazy_compile_at is None)
        use_tried_skip = self.policy in ("novelty_value", "novelty_shuffled")
        ban = self.ban_ids
        p = self.panels
        max_a = self.max_allocs
        check_wall = wall_deadline is not None
        wall_ctr = 0

        while True:
            if check_wall:
                wall_ctr += 1
                if (wall_ctr & 15) == 0 and time.perf_counter() >= wall_deadline:
                    break
            elif self.budget_used() + max_a > target_budget:
                break

            pair = self.sched.next_pair()
            if pair is None:
                break
            a, b = pair
            if ban and (a in ban or b in ban):
                continue
            packed = (a << PAIR_SHIFT) | b
            if use_tried_skip and packed in self.tried:
                continue

            if self.lazy_compile_at is not None and not check_wall:
                if not self._maybe_lazy_compile(a, target_budget):
                    break
                if b != a and not self._maybe_lazy_compile(b, target_budget):
                    break
                if self.budget_used() + max_a > target_budget:
                    break
            elif self.lazy_compile_at is not None and check_wall:
                # Wall-clock mode: compile without allocation cap stop
                self._maybe_lazy_compile(a, 10**12)
                if b != a:
                    self._maybe_lazy_compile(b, 10**12)
                if time.perf_counter() >= wall_deadline:
                    break

            self.tried.add(packed)
            memo = {}
            ta = self._exec_expr(a, memo)
            tb = self._exec_expr(b, memo)
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
                (ta, tb),
                rules=self.rules,
                need_raw=need_raw_on_admit,
                **self.limits,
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
            ea_obj.left_att += 1
            eb_obj.right_att += 1
            if a == b:
                ea_obj.attempts += 1
                ea_obj.pair_allocs += cost
            else:
                ea_obj.attempts += 1
                eb_obj.attempts += 1
                ea_obj.pair_allocs += cost
                eb_obj.pair_allocs += cost

            if not ok:
                self.abstains += 1
                self.abstain_reasons[rsn] += 1
                continue

            key = (ca, cb)
            if key in self.seen:
                self.duplicates += 1
                continue

            is_rel = is_relevant_entry(ca, cb)
            dl = description_length(ca, cb)
            if self.admit_filter == "relevant_only" and not is_rel:
                self.filtered_count += 1
                self.filtered_keys.add(key)
                self._record_panel_hit(key, is_proper_canon(cb), ca, cb)
                if key in p["u_hard"]:
                    self.filtered_u_hard_hits.add(key)
                continue
            if self.admit_filter == "dl_cap10" and dl > 10:
                self.filtered_count += 1
                self.filtered_keys.add(key)
                # Credit generated U_hard targets (107/350 have dl=11) even when rejected from pairing bank
                self._record_panel_hit(key, is_proper_canon(cb), ca, cb)
                if key in p["u_hard"]:
                    self.filtered_u_hard_hits.add(key)
                continue

            # Compute retention nodes for new derived entry
            add_ret = 2
            if need_raw_on_admit:
                rb_nodes = tree_node_count(raw_pair[1], limit=self.max_visits)
                if rb_nodes is None:
                    self.abstains += 1
                    self.abstain_reasons["tree_bound"] += 1
                    continue
                add_ret += rb_nodes
            if self.charge_retention and (not check_wall):
                if self.exec_allocs + self.retention_nodes + add_ret > target_budget:
                    # Honest accounting: exec_allocs already charged; decline admission and close window
                    break

            eid = len(self.bank)
            is_prop = is_proper_canon(cb)
            is_uh = key in p["u_hard"]
            is_u54 = key in p["u5_a4"]
            is_bsk7 = is_prop and (key not in p["raw_sk_7"])
            is_r6 = False
            is_r8 = False
            if is_prop and is_relevant_proper(ca, cb):
                pl_c = proper_leaves(cb)
                is_r6 = pl_c >= 6
                is_r8 = pl_c >= 8

            anc_np = ea_obj.anc_nonprim | eb_obj.anc_nonprim | frozenset((eid,))
            prim_l = ea_obj.prim_leaves + eb_obj.prim_leaves
            # dag_size = distinct vertices in constructive ancestry DAG incl. primitives
            has_k = (a == 0 or b == 0 or any(self.bank[u].left == 0 or self.bank[u].right == 0 for u in anc_np if u != eid))
            has_s = (a == 1 or b == 1 or any(self.bank[u].left == 1 or self.bank[u].right == 1 for u in anc_np if u != eid))
            dag_sz = len(anc_np) + (1 if has_k else 0) + (1 if has_s else 0)
            dag_d = 1 + max(ea_obj.dag_depth, eb_obj.dag_depth)
            cw_c = max(
                ea_obj.cw_chain_depth + (1 if 0 < ea_obj.window < window_idx else 0),
                eb_obj.cw_chain_depth + (1 if 0 < eb_obj.window < window_idx else 0),
            )
            gs = _geom_stage(self.exec_allocs, self.total_budget)
            gcw_c = max(
                ea_obj.geom_cw_chain_depth + (1 if 0 < ea_obj.geom_stage < gs else 0),
                eb_obj.geom_cw_chain_depth + (1 if 0 < eb_obj.geom_stage < gs else 0),
            )
            bsk7_nodes = (1 if is_bsk7 else 0) + max(ea_obj.bsk7_path_nodes, eb_obj.bsk7_path_nodes)
            uh_nodes = (1 if is_uh else 0) + max(ea_obj.uh_path_nodes, eb_obj.uh_path_nodes)
            bsk7_c = max(0, bsk7_nodes - 1)
            uh_c = max(0, uh_nodes - 1)
            bsk7_dir = max(
                ea_obj.beyond_sk7_direct_depth + (1 if (is_bsk7 and ea_obj.is_beyond_sk7) else 0),
                eb_obj.beyond_sk7_direct_depth + (1 if (is_bsk7 and eb_obj.is_beyond_sk7) else 0),
            )
            uh_dir = max(
                ea_obj.u_hard_direct_depth + (1 if (is_uh and ea_obj.is_u_hard) else 0),
                eb_obj.u_hard_direct_depth + (1 if (is_uh and eb_obj.is_u_hard) else 0),
            )
            reuse_r = (prim_l - 1) / len(anc_np)

            e = Entry(
                eid=eid, left=a, right=b, key=key, arity=ca, dl=dl,
                prim_leaves=prim_l, dag_depth=dag_d, dag_size=dag_sz,
                cw_chain_depth=cw_c, geom_stage=gs, geom_cw_chain_depth=gcw_c,
                beyond_sk7_chain_depth=bsk7_c, u_hard_chain_depth=uh_c,
                bsk7_path_nodes=bsk7_nodes, uh_path_nodes=uh_nodes,
                beyond_sk7_direct_depth=bsk7_dir, u_hard_direct_depth=uh_dir,
                window=window_idx, admit_exec_alloc=self.exec_allocs,
                is_proper=is_prop, is_relevant=is_rel,
                is_u_hard=is_uh, is_u5_a4=is_u54, is_beyond_sk7=is_bsk7,
                is_rel_ge6=is_r6, is_rel_ge8=is_r8,
                init_eval_allocs=cost, internal_reuse_ratio=reuse_r,
                anc_nonprim=anc_np,
            )
            self.bank.append(e)
            if self.rules is not None:
                if need_raw_on_admit:
                    self.rules.append(raw_pair)
                    e.compiled = True
                    self.compiled_derived_count += 1
                else:
                    self.rules.append(None)
            self.retention_nodes += add_ret
            self.seen[key] = eid
            self.admitted += 1
            if not is_rel:
                self.irrelevant_admitted += 1
            if key in self._soft_drop_targets:
                self.reconstructed_events.append({
                    "old_eid": self._soft_drop_targets[key],
                    "new_eid": eid,
                    "window": window_idx,
                    "exec_allocs": self.exec_allocs,
                    "left": a,
                    "right": b,
                })

            ea_obj.left_nov += 1
            eb_obj.right_nov += 1
            if a == b:
                ea_obj.novel += 1
            else:
                ea_obj.novel += 1
                eb_obj.novel += 1

            self._record_panel_hit(key, is_prop, ca, cb)
            if self.policy in ("novelty_value", "novelty_shuffled") and window_idx > 1:
                init_k = max(1, int(round(prim_l / 0.5)))  # cold-start Laplace prior (0+1)/(0+2)=0.5
                self.sched.add(eid, init_k)
            else:
                self.sched.add(eid, self._entry_key_for_policy(e))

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
            if idx == 3:
                self.snapshot_early_w3()
            if idx < len(window_targets) and self.policy in ("novelty_value", "novelty_shuffled"):
                self._rerank_novelty(idx)
        return w1_snap

    def window_summary(self, window_idx, target_budget=None):
        derived = self.bank[2:]
        hard_entries = [e for e in derived if e.is_u_hard]
        max_cw_h = max((e.cw_chain_depth for e in hard_entries), default=0)
        max_gcw_h = max((e.geom_cw_chain_depth for e in hard_entries), default=0)
        max_dd_h = max((e.dag_depth for e in hard_entries), default=0)
        max_cw_all = max((e.cw_chain_depth for e in derived), default=0)
        max_gcw_all = max((e.geom_cw_chain_depth for e in derived), default=0)
        max_bsk7_c = max((e.beyond_sk7_chain_depth for e in derived if e.is_beyond_sk7), default=0)
        max_uh_c = max((e.u_hard_chain_depth for e in hard_entries), default=0)
        max_pl = max((e.prim_leaves for e in self.bank), default=1)
        max_dl = max((e.dl for e in self.bank), default=0)
        att = self.attempts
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
            "retention_nodes": self.retention_nodes,
            "total_allocs_incl_retention": self.exec_allocs + self.retention_nodes,
            "budget_used": self.budget_used(),
            "compiled_derived_count": self.compiled_derived_count,
            "lazy_compile_attempts": self.lazy_compile_attempts,
            "lazy_compile_failures": self.lazy_compile_failures,
            "sched_ops": self.sched.sched_ops,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
            "distinct_total": len(self.bank),
            "distinct_proper": len(self.proper_hits),
            "proper_beyond_sk7": len(self.proper_beyond_sk7_hits),
            "rel_proper_ge6": len(self.rel_ge6_hits),
            "rel_proper_ge8": len(self.rel_ge8_hits),
            "irrelevant_admitted_fraction": round(self.irrelevant_admitted / len(derived), 6) if derived else 0.0,
            "u_core": len(self.u_core_hits),
            "u_ext": len(self.u_ext_hits),
            "u_hard": len(self.u_hard_hits),
            "u_hard_dl_le10": len(self.u_hard_dl_le10_hits),
            "filtered_u_hard": len(self.filtered_u_hard_hits),
            "admitted_u_hard": len(self.u_hard_hits) - len(self.filtered_u_hard_hits),
            "u5_a3": len(self.u5_a3_hits),
            "u5_a4": len(self.u5_a4_hits),
            "max_dag_depth": max((e.dag_depth for e in self.bank), default=0),
            "max_dag_size": max((e.dag_size for e in self.bank), default=1),
            "max_cw_chain_depth": max_cw_all,
            "max_geom_cw_chain_depth": max_gcw_all,
            "max_hard_dag_depth": max_dd_h,
            "max_hard_cw_chain_depth": max_cw_h,
            "max_hard_geom_cw_chain_depth": max_gcw_h,
            "max_beyond_sk7_chain_depth": max_bsk7_c,
            "max_u_hard_chain_depth": max_uh_c,
            "max_prim_leaves": max_pl,
            "max_dl": max_dl,
            "max_sum_touched": self.sched.max_sum_touched,
            "min_incomplete_sum": self.sched.min_incomplete_sum(),
        }

    def serialized_library_bytes(self):
        payload = []
        for e in self.bank:
            rec = [e.left, e.right]
            if self.rules is not None and self.rules[e.eid] is not None:
                ra, rb = self.rules[e.eid]
                rec.append([ra, expr_to_json(rb)])
            payload.append(rec)
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def export_u_hard_proof_dag(self):
        needed = {0, 1}
        for e in self.bank:
            if e.is_u_hard:
                needed.update(e.anc_nonprim)
        nodes = []
        for eid in sorted(needed):
            e = self.bank[eid]
            node = {
                "id": e.eid,
                "left": e.left,
                "right": e.right,
                "window": e.window,
                "prim_leaves": e.prim_leaves,
                "dag_depth": e.dag_depth,
                "dag_size": e.dag_size,
                "cw_chain_depth": e.cw_chain_depth,
                "is_relevant": e.is_relevant,
                "is_u_hard": e.is_u_hard,
                "arity": e.arity,
                "dl": e.dl,
                "canon_body": expr_to_json(e.key[1]),
            }
            nodes.append(node)
        return nodes

    def export_u_hard_keys(self):
        items = [[ca, expr_to_json(cb)] for (ca, cb) in self.u_hard_hits]
        items.sort(key=lambda x: json.dumps(x, separators=(",", ":")))
        return items

    def clone_snapshot(self):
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
        c.charge_retention = self.charge_retention
        c.policy = self.policy
        c.admit_filter = self.admit_filter
        c.bank = [e.clone() for e in self.bank]
        c.rules = list(self.rules) if self.rules is not None else None
        c.seen = dict(self.seen)
        c.tried = set(self.tried)
        c.ban_ids = set(self.ban_ids)
        c.filtered_keys = set(self.filtered_keys)
        c.filtered_count = self.filtered_count
        c.sched = self.sched.clone()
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
        c.retention_nodes = self.retention_nodes
        c.compiled_derived_count = self.compiled_derived_count
        c.lazy_compile_attempts = self.lazy_compile_attempts
        c.lazy_compile_failures = self.lazy_compile_failures
        c.wall_sec = self.wall_sec
        c.cpu_sec = self.cpu_sec
        c.current_window = self.current_window
        c.windows = [dict(w) for w in self.windows]
        c.reconstructed_events = list(self.reconstructed_events)
        c._soft_drop_targets = dict(self._soft_drop_targets)
        c.u_core_hits = set(self.u_core_hits)
        c.u_ext_hits = set(self.u_ext_hits)
        c.u_hard_hits = set(self.u_hard_hits)
        c.u_hard_dl_le10_hits = set(self.u_hard_dl_le10_hits)
        c.filtered_u_hard_hits = set(self.filtered_u_hard_hits)
        c.u5_a3_hits = set(self.u5_a3_hits)
        c.u5_a4_hits = set(self.u5_a4_hits)
        c.proper_hits = set(self.proper_hits)
        c.proper_beyond_sk7_hits = set(self.proper_beyond_sk7_hits)
        c.rel_ge6_hits = set(self.rel_ge6_hits)
        c.rel_ge8_hits = set(self.rel_ge8_hits)
        c.irrelevant_admitted = self.irrelevant_admitted
        return c

    def to_record(self, include_dag=False):
        rec = {
            "arm": self.arm_name,
            "seed": self.seed,
            "compiled_exec": self.compiled_exec,
            "lazy_compile_at": self.lazy_compile_at,
            "charge_retention": self.charge_retention,
            "policy": self.policy,
            "admit_filter": self.admit_filter,
            "windows": self.windows,
            "final": self.windows[-1],
            "library_bytes": self.serialized_library_bytes(),
        }
        if include_dag:
            rec["u_hard_proof_dag"] = self.export_u_hard_proof_dag()
            rec["u_hard_keys"] = self.export_u_hard_keys()
        return rec


def select_w1_hubs_and_controls(full_learner, k=10):
    """EVALUATOR_ONLY offline selection of TOP10_HUBS and MATCHED10_CTRL from Window 1."""
    w1_derived = [e for e in full_learner.bank if e.window == 1 and e.eid >= 2]
    late_uh = {e.eid: set() for e in w1_derived}
    late_u5 = {e.eid: 0 for e in w1_derived}
    late_all = {e.eid: 0 for e in w1_derived}
    w1_id_set = set(late_uh.keys())
    for e in full_learner.bank:
        if e.window >= 2:
            for anc in e.anc_nonprim:
                if anc in w1_id_set and anc != e.eid:
                    late_all[anc] += 1
                    if e.is_u_hard:
                        late_uh[anc].add(e.key)
                    if e.is_u5_a4:
                        late_u5[anc] += 1

    ranked = sorted(
        w1_derived,
        key=lambda e: (-len(late_uh[e.eid]), -late_u5[e.eid], -late_all[e.eid], e.eid),
    )
    hubs = ranked[:k]
    hub_ids = {e.eid for e in hubs}
    zero_candidates = [e for e in w1_derived if e.eid not in hub_ids and len(late_uh[e.eid]) == 0]
    used_ctrl = set()
    ctrls = []
    for h in hubs:
        avail = [c for c in zero_candidates if c.eid not in used_ctrl]
        if not avail:
            avail = [c for c in w1_derived if c.eid not in hub_ids and c.eid not in used_ctrl]
        pick = min(avail, key=lambda c: (abs(c.prim_leaves - h.prim_leaves), abs(c.eid - h.eid), c.eid))
        used_ctrl.add(pick.eid)
        ctrls.append(pick)

    def meta(e):
        return {
            "eid": e.eid,
            "prim_leaves": e.prim_leaves,
            "dag_size": e.dag_size,
            "dl": e.dl,
            "arity": e.arity,
            "is_relevant": e.is_relevant,
            "is_proper": e.is_proper,
            "is_u_hard": e.is_u_hard,
            "late_u_hard_desc": len(late_uh[e.eid]),
            "late_u5_a4_desc": late_u5[e.eid],
            "late_all_desc": late_all[e.eid],
            "canon_key": [e.key[0], expr_to_json(e.key[1])],
        }

    return hubs, ctrls, late_uh, [meta(h) for h in hubs], [meta(c) for c in ctrls]


def run_knockout_from_snapshot(w1_snap, ban_ids, regime, w2_to_w6_targets):
    """Resume Windows 2..6 from exact W1 snapshot under hard_ban or soft_drop."""
    ko = w1_snap.clone_snapshot()
    ko.ban_ids = set(ban_ids)
    if regime == "soft_drop":
        for bid in ban_ids:
            k = ko.bank[bid].key
            if ko.seen.get(k) == bid:
                del ko.seen[k]
                ko._soft_drop_targets[k] = bid
    elif regime != "hard_ban":
        raise ValueError(f"Unknown knockout regime: {regime}")
    for offset, tgt in enumerate(w2_to_w6_targets, start=2):
        ko.run_window(offset, tgt)
    return ko


def run_frozen_stage2_probe(learner, probe_budget, early_max_window=None):
    """Isolated frozen Window-7 probe with identical W6 seen and excluded tried pairs."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    sched = SparseBucketPairScheduler(learner.seed * 313 + 7)
    for e in learner.bank:
        if early_max_window is not None and e.window > early_max_window:
            continue
        sched.add(e.eid, e.prim_leaves)

    base_seen = learner.seen
    base_tried = learner.tried
    rules = learner.rules
    limits = learner.limits
    max_a = limits["max_allocs"]
    p = learner.panels

    new_seen = set()
    new_u_hard = set()
    new_u5_a3 = set()
    new_u5_a4 = set()
    new_bsk7 = set()
    new_bsk7_uses_late_parent = set()
    new_u_hard_uses_late_parent = set()
    new_rel_ge6 = set()
    new_rel_ge8 = set()

    attempts = 0
    duplicates = 0
    abstains = 0
    exec_allocs = 0
    prim_steps = 0
    macro_steps = 0
    skipped_tried = 0

    while exec_allocs + max_a <= probe_budget:
        pair = sched.next_pair()
        if pair is None:
            break
        a, b = pair
        if ((a << PAIR_SHIFT) | b) in base_tried:
            skipped_tried += 1
            continue
        memo = {}
        ta = learner._exec_expr(a, memo)
        tb = learner._exec_expr(b, memo)
        ok, _rsn, ca, _rp, cb, ps, ms, ea, cal = eval_demand(
            (ta, tb), rules=rules, need_raw=False, **limits
        )
        attempts += 1
        prim_steps += ps
        macro_steps += ms
        exec_allocs += ea + cal
        if not ok:
            abstains += 1
            continue
        key = (ca, cb)
        if key in base_seen or key in new_seen:
            duplicates += 1
            continue
        new_seen.add(key)
        uses_late = (learner.bank[a].window >= 4) or (learner.bank[b].window >= 4)
        if key in p["u_hard"]:
            new_u_hard.add(key)
            if uses_late:
                new_u_hard_uses_late_parent.add(key)
        if key in p["u5_a3"]:
            new_u5_a3.add(key)
        if key in p["u5_a4"]:
            new_u5_a4.add(key)
        if is_proper_canon(cb):
            if key not in p["raw_sk_7"]:
                new_bsk7.add(key)
                if uses_late:
                    new_bsk7_uses_late_parent.add(key)
            if is_relevant_proper(ca, cb):
                pl = proper_leaves(cb)
                if pl >= 6:
                    new_rel_ge6.add(key)
                if pl >= 8:
                    new_rel_ge8.add(key)

    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    n_bsk7 = len(new_bsk7)
    n_late = len(new_bsk7_uses_late_parent)
    return {
        "mode": "early_w0_w3" if early_max_window is not None else "full_w0_w6",
        "probe_budget": probe_budget,
        "eligible_bank_size": sum(1 for e in learner.bank if early_max_window is None or e.window <= early_max_window),
        "attempts": attempts,
        "skipped_already_tried": skipped_tried,
        "duplicates": duplicates,
        "abstains": abstains,
        "prim_steps": prim_steps,
        "macro_steps": macro_steps,
        "exec_allocs": exec_allocs,
        "sched_ops": sched.sched_ops,
        "wall_sec": round(wall, 4),
        "cpu_sec": round(cpu, 4),
        "new_distinct": len(new_seen),
        "new_u_hard": len(new_u_hard),
        "new_u_hard_uses_late_parent": len(new_u_hard_uses_late_parent),
        "new_u5_a3": len(new_u5_a3),
        "new_u5_a4": len(new_u5_a4),
        "new_proper_beyond_sk7": n_bsk7,
        "new_proper_beyond_sk7_uses_late_parent": n_late,
        "late_parent_fraction_bsk7": round(n_late / n_bsk7, 6) if n_bsk7 else 0.0,
        "new_rel_proper_ge6": len(new_rel_ge6),
        "new_rel_proper_ge8": len(new_rel_ge8),
        "union_u_hard": len(learner.u_hard_hits | new_u_hard),
        "union_u5_a4": len(learner.u5_a4_hits | new_u5_a4),
        "union_proper_beyond_sk7": len(learner.proper_beyond_sk7_hits | new_bsk7),
    }


def run_prim_bfs(panels, limits, window_targets, ext_target):
    """Exhaustive raw {S, K} BFS ordered by leaf count with exact hard-cap snapshots."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    max_a = limits["max_allocs"]
    by_leaves = {1: ["K", "S"]}
    seen = {}
    proper_hits = set()
    bsk7_hits = set()
    rel_ge6 = set()
    rel_ge8 = set()
    u_core_h = set()
    u_ext_h = set()
    u_hard_h = set()
    u5_a3_h = set()
    u5_a4_h = set()

    attempts = 0
    duplicates = 0
    abstains = 0
    abstain_reasons = {k: 0 for k in ABSTAIN_KEYS}
    prim_steps = 0
    eval_allocs = 0
    canon_allocs = 0
    exec_allocs = 0
    max_leaf = 1

    for sym in ("K", "S"):
        ok, _rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(sym, **limits)
        assert ok
        key = (ca, cb)
        seen[key] = 1
        proper_hits.add(key)
        if key in panels["u_core"]:
            u_core_h.add(key)
        if key in panels["u_ext"]:
            u_ext_h.add(key)

    def make_snap(w_idx, tgt):
        return {
            "window": w_idx,
            "target_budget": tgt,
            "max_leaf_reached": max_leaf,
            "attempts": attempts,
            "admitted": len(seen) - 2,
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
            "retention_nodes": 0,
            "total_allocs_incl_retention": exec_allocs,
            "budget_used": exec_allocs,
            "wall_sec": round(time.perf_counter() - t0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_total": len(seen),
            "distinct_proper": len(proper_hits),
            "proper_beyond_sk7": len(bsk7_hits),
            "rel_proper_ge6": len(rel_ge6),
            "rel_proper_ge8": len(rel_ge8),
            "u_core": len(u_core_h),
            "u_ext": len(u_ext_h),
            "u_hard": len(u_hard_h),
            "u5_a3": len(u5_a3_h),
            "u5_a4": len(u5_a4_h),
        }

    all_targets = list(window_targets) + [ext_target]
    snaps = []
    main_seen_snapshot = None
    main_u_hard_keys = None
    next_t_idx = 0
    n = 2

    while next_t_idx < len(all_targets):
        cur = []
        max_leaf = n
        for l in range(1, n):
            r = n - l
            for lt in by_leaves[l]:
                for rt in by_leaves[r]:
                    while next_t_idx < len(all_targets) and exec_allocs + max_a > all_targets[next_t_idx]:
                        snaps.append(make_snap(next_t_idx + 1, all_targets[next_t_idx]))
                        if next_t_idx == len(window_targets) - 1:
                            main_seen_snapshot = dict(seen)
                            items = [[ca, expr_to_json(cb)] for (ca, cb) in u_hard_h]
                            items.sort(key=lambda x: json.dumps(x, separators=(",", ":")))
                            main_u_hard_keys = items
                        next_t_idx += 1
                    if next_t_idx >= len(all_targets):
                        break
                    t = (lt, rt)
                    cur.append(t)
                    ok, rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(t, **limits)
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
                    seen[key] = n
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
                        proper_hits.add(key)
                        if key not in panels["raw_sk_7"]:
                            bsk7_hits.add(key)
                        if is_relevant_proper(ca, cb):
                            pl = proper_leaves(cb)
                            if pl >= 6:
                                rel_ge6.add(key)
                            if pl >= 8:
                                rel_ge8.add(key)
                if next_t_idx >= len(all_targets):
                    break
            if next_t_idx >= len(all_targets):
                break
        by_leaves[n] = cur
        n += 1

    rec = {
        "arm": "PRIM_BFS",
        "windows": snaps[:len(window_targets)],
        "final": snaps[len(window_targets) - 1],
        "extended": snaps[-1],
        "u_hard_keys": main_u_hard_keys,
        "library_bytes": 0,
    }
    return rec, main_seen_snapshot


def _run_prim_bfs_wall(panels, limits, wall_sec, seed_slot):
    t0 = time.perf_counter()
    c0 = time.process_time()
    deadline = t0 + wall_sec
    by_leaves = {1: ["K", "S"]}
    seen = {}
    u_hard_h = set()
    u5_a4_h = set()
    for sym in ("K", "S"):
        ok, _r, ca, _rp, cb, *_ = eval_demand(sym, **limits)
        seen[(ca, cb)] = 1
    attempts = 0
    abstains = 0
    exec_allocs = 0
    n = 2
    done = False
    while not done:
        cur = []
        for l in range(1, n):
            for lt in by_leaves[l]:
                for rt in by_leaves[n - l]:
                    if (attempts & 31) == 0 and time.perf_counter() >= deadline:
                        done = True
                        break
                    t = (lt, rt)
                    cur.append(t)
                    ok, _r, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(t, **limits)
                    attempts += 1
                    exec_allocs += ea + cal
                    if not ok:
                        abstains += 1
                        continue
                    key = (ca, cb)
                    if key in seen:
                        continue
                    seen[key] = n
                    if key in panels["u_hard"]:
                        u_hard_h.add(key)
                    if key in panels["u5_a4"]:
                        u5_a4_h.add(key)
                if done:
                    break
            if done:
                break
        by_leaves[n] = cur
        if not done:
            n += 1
    return {
        "arm": "PRIM_BFS",
        "seed_slot": seed_slot,
        "attempts": attempts,
        "abstains": abstains,
        "exec_allocs": exec_allocs,
        "wall_sec": round(time.perf_counter() - t0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "distinct_total": len(seen),
        "u_hard": len(u_hard_h),
        "u5_a4": len(u5_a4_h),
        "max_leaf_reached": n,
    }


def run_e2b_wall_matched(panels, limits, seeds, wall_sec=2.0):
    """Interleaved balanced cyclic rotation wall-clock benchmark."""
    arm_names = ["PRIM_BFS", "LITERAL_PRIMSIZE", "EXEC_PRIMSIZE", "LAZY_EXEC_PRIMSIZE"]
    results = {a: [] for a in arm_names}
    orders = []
    for idx, seed in enumerate(seeds):
        rot = idx % len(arm_names)
        order = arm_names[rot:] + arm_names[:rot]
        orders.append({"seed": seed, "order": order})
        for arm in order:
            if arm == "PRIM_BFS":
                results[arm].append(_run_prim_bfs_wall(panels, limits, wall_sec, seed))
            else:
                if arm == "LITERAL_PRIMSIZE":
                    lr = SKLearner(arm, panels, limits, 10**12, seed=seed, compiled_exec=False)
                elif arm == "EXEC_PRIMSIZE":
                    lr = SKLearner(arm, panels, limits, 10**12, seed=seed, compiled_exec=True)
                else:
                    lr = SKLearner(arm, panels, limits, 10**12, seed=seed, compiled_exec=False, lazy_compile_at=2)
                t0 = time.perf_counter()
                lr.run_window(1, 10**12, wall_deadline=t0 + wall_sec)
                f = lr.windows[-1]
                results[arm].append({
                    "arm": arm,
                    "seed": seed,
                    "attempts": f["attempts"],
                    "abstains": f["abstains"],
                    "exec_allocs": f["exec_allocs"],
                    "compile_allocs": f["compile_allocs"],
                    "retention_nodes": f["retention_nodes"],
                    "compiled_derived_count": f["compiled_derived_count"],
                    "wall_sec": f["wall_sec"],
                    "cpu_sec": f["cpu_sec"],
                    "distinct_total": f["distinct_total"],
                    "u_hard": f["u_hard"],
                    "u5_a4": f["u5_a4"],
                })
    return {
        "wall_budget_sec": wall_sec,
        "skipped": False,
        "orders": orders,
        "arms": results,
    }


def _avg_ranks(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v = values[order[i]]
        while j + 1 < n and values[order[j + 1]] == v:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rho(xs, ys):
    """Exact Spearman rank correlation using average ranks for ties."""
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / math.sqrt(dx * dy), 6)


def compute_d2_predictor_matrix(learner):
    """Complete 10-predictor x 5-target out-of-time Spearman matrix (zero omitted pairs)."""
    early_entries = [e for e in learner.bank if e.eid >= 2 and 1 <= e.window <= 3]
    early_ids = {e.eid for e in early_entries}
    desc_all = {eid: 0 for eid in early_ids}
    desc_uh = {eid: 0 for eid in early_ids}
    desc_u5 = {eid: 0 for eid in early_ids}
    desc_r6 = {eid: 0 for eid in early_ids}
    late_count = 0
    for e in learner.bank:
        if e.window >= 4:
            late_count += 1
            for anc in e.anc_nonprim:
                if anc in early_ids and anc != e.eid:
                    desc_all[anc] += 1
                    if e.is_u_hard:
                        desc_uh[anc] += 1
                    if e.is_u5_a4:
                        desc_u5[anc] += 1
                    if e.is_rel_ge6:
                        desc_r6[anc] += 1

    pred_names = [
        "dl", "prim_leaves", "dag_size", "arity", "is_relevant", "init_eval_allocs",
        "early_novelty_yield", "early_left_yield", "early_right_yield", "early_novel_per_alloc",
    ]
    target_names = [
        "desc_late_all", "desc_late_u_hard", "desc_late_u5_a4", "desc_late_rel_ge6",
        "late_novelty_rate",
    ]

    def get_pred(e, name):
        es = e.early_stats or (0, 0, 0, 0, 0, 0, 0)
        e_att, e_nov, e_la, e_ln, e_ra, e_rn, e_alloc = es
        if name == "dl":
            return e.dl
        if name == "prim_leaves":
            return e.prim_leaves
        if name == "dag_size":
            return e.dag_size
        if name == "arity":
            return e.arity
        if name == "is_relevant":
            return 1 if e.is_relevant else 0
        if name == "init_eval_allocs":
            return e.init_eval_allocs
        if name == "early_novelty_yield":
            return (e_nov / e_att) if e_att > 0 else None
        if name == "early_left_yield":
            return (e_ln / e_la) if e_la > 0 else None
        if name == "early_right_yield":
            return (e_rn / e_ra) if e_ra > 0 else None
        if name == "early_novel_per_alloc":
            return (e_nov / e_alloc) if e_alloc > 0 else None
        raise KeyError(name)

    def get_target(e, name):
        if name == "desc_late_all":
            return desc_all[e.eid]
        if name == "desc_late_u_hard":
            return desc_uh[e.eid]
        if name == "desc_late_u5_a4":
            return desc_u5[e.eid]
        if name == "desc_late_rel_ge6":
            return desc_r6[e.eid]
        if name == "late_novelty_rate":
            es = e.early_stats or (0, 0, 0, 0, 0, 0, 0)
            l_att = e.attempts - es[0]
            l_nov = e.novel - es[1]
            return (l_nov / l_att) if l_att > 0 else None
        raise KeyError(name)

    matrix = {}
    counts = {}
    for pn in pred_names:
        matrix[pn] = {}
        counts[pn] = {}
        for tn in target_names:
            xs = []
            ys = []
            for e in early_entries:
                xv = get_pred(e, pn)
                yv = get_target(e, tn)
                if xv is not None and yv is not None:
                    xs.append(xv)
                    ys.append(yv)
            matrix[pn][tn] = spearman_rho(xs, ys)
            counts[pn][tn] = len(xs)

    # Also compute H3a exact cohort (early_att >= 1 AND late_att >= 1)
    both_active = []
    for e in early_entries:
        es = e.early_stats or (0, 0, 0, 0, 0, 0, 0)
        if es[0] >= 1 and (e.attempts - es[0]) >= 1:
            both_active.append(e)
    h3a_cohort = {
        "n": len(both_active),
        "rho_early_novelty_yield_vs_late_rate": spearman_rho(
            [e.early_stats[1] / e.early_stats[0] for e in both_active],
            [(e.novel - e.early_stats[1]) / (e.attempts - e.early_stats[0]) for e in both_active],
        ),
        "rho_dl_vs_late_rate": spearman_rho(
            [e.dl for e in both_active],
            [(e.novel - e.early_stats[1]) / (e.attempts - e.early_stats[0]) for e in both_active],
        ),
        "rho_prim_leaves_vs_late_rate": spearman_rho(
            [e.prim_leaves for e in both_active],
            [(e.novel - e.early_stats[1]) / (e.attempts - e.early_stats[0]) for e in both_active],
        ),
        "rho_is_relevant_vs_late_rate": spearman_rho(
            [1 if e.is_relevant else 0 for e in both_active],
            [(e.novel - e.early_stats[1]) / (e.attempts - e.early_stats[0]) for e in both_active],
        ),
    }

    derived_all = learner.bank[2:]
    return {
        "arm": learner.arm_name,
        "seed": learner.seed,
        "early_w1_w3_count": len(early_entries),
        "late_w4_w6_count": late_count,
        "early_irrelevant_fraction": round(sum(1 for e in early_entries if not e.is_relevant) / len(early_entries), 6) if early_entries else 0.0,
        "all_irrelevant_fraction": round(sum(1 for e in derived_all if not e.is_relevant) / len(derived_all), 6) if derived_all else 0.0,
        "predictors": pred_names,
        "targets": target_names,
        "spearman": matrix,
        "pair_n": counts,
        "both_active_cohort": h3a_cohort,
    }


def compute_d3_depth_profile(learner):
    """Window-invariant recursive depth & geometric-stage comparison."""
    derived = learner.bank[2:]
    hard = [e for e in derived if e.is_u_hard]
    bsk7 = [e for e in derived if e.is_beyond_sk7]
    hard_ids = {e.eid for e in hard}
    hard_parents = set()
    hard_edges = 0
    for e in hard:
        for anc in e.anc_nonprim:
            if anc in hard_ids and anc != e.eid:
                hard_parents.add(anc)
                hard_edges += 1

    def reuse_summary(items):
        if not items:
            return {"count": 0, "gt_1_count": 0, "gt_1_fraction": 0.0, "median": None, "mean": None, "max": None}
        rs = [e.internal_reuse_ratio for e in items]
        gt1 = sum(1 for x in rs if x > 1.0)
        return {
            "count": len(rs),
            "gt_1_count": gt1,
            "gt_1_fraction": round(gt1 / len(rs), 6),
            "median": round(statistics.median(rs), 4),
            "mean": round(sum(rs) / len(rs), 4),
            "max": round(max(rs), 4),
        }

    def dist(vals):
        out = {}
        for v in vals:
            k = str(v)
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: int(kv[0])))

    return {
        "arm": learner.arm_name,
        "seed": learner.seed,
        "derived_count": len(derived),
        "u_hard_count": len(hard),
        "beyond_sk7_count": len(bsk7),
        "max_prim_leaves_all": max((e.prim_leaves for e in derived), default=1),
        "max_prim_leaves_u_hard": max((e.prim_leaves for e in hard), default=0),
        "max_dag_depth_all": max((e.dag_depth for e in derived), default=0),
        "max_dag_depth_u_hard": max((e.dag_depth for e in hard), default=0),
        "max_cw_chain_depth_all": max((e.cw_chain_depth for e in derived), default=0),
        "max_cw_chain_depth_u_hard": max((e.cw_chain_depth for e in hard), default=0),
        "cw_chain_dist_u_hard": dist([e.cw_chain_depth for e in hard]),
        "max_geom_cw_chain_depth_all": max((e.geom_cw_chain_depth for e in derived), default=0),
        "max_geom_cw_chain_depth_u_hard": max((e.geom_cw_chain_depth for e in hard), default=0),
        "geom_cw_chain_dist_u_hard": dist([e.geom_cw_chain_depth for e in hard]),
        "max_beyond_sk7_chain_depth": max((e.beyond_sk7_chain_depth for e in bsk7), default=0),
        "beyond_sk7_chain_dist": dist([e.beyond_sk7_chain_depth for e in bsk7]),
        "max_beyond_sk7_direct_depth": max((e.beyond_sk7_direct_depth for e in bsk7), default=0),
        "max_u_hard_chain_depth": max((e.u_hard_chain_depth for e in hard), default=0),
        "u_hard_chain_dist": dist([e.u_hard_chain_depth for e in hard]),
        "max_u_hard_direct_depth": max((e.u_hard_direct_depth for e in hard), default=0),
        "u_hard_parent_count": len(hard_parents),
        "u_hard_directed_edges": hard_edges,
        "internal_reuse_all": reuse_summary(derived),
        "internal_reuse_u_hard": reuse_summary(hard),
    }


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
            if key in lr.seen:
                totals[name] += 1
                found.append(name)
        rows.append({
            "label": label,
            "raw_sk_7_leaves": raw_sk_7.get(key),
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
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(sym, need_raw=True, **limits)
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
