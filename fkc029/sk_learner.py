"""E2 & D1: Fixed cold-start learner, matched controls, and diagnostics on pure {S, K}."""
from dataclasses import dataclass
import json
from random import Random
import time

from .sk_core import (
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eval_demand,
    expr_to_json,
    is_proper_canon,
    is_relevant_proper,
    proper_leaves,
)

PRIM_LEAF_CAP = 10 ** 18


@dataclass
class Entry:
    eid: int
    left_id: int  # -1 for primitive K, S
    right_id: int
    window: int
    dag_depth: int
    cross_window_edges: int
    prim_leaves: int
    arity: int
    raw_arity: int
    raw_body: object
    canon_body: object
    dl: int
    unfolded_term: object  # shared tuple DAG of raw K/S (no ("D", i))


class FifoPairScheduler:
    """Diagonal FIFO schedule enumerating all ordered pairs (i, j) by max(i, j)."""

    def __init__(self):
        self.n = 0
        self.m = 0
        self.phase = 0  # 0: (i, m) for i<m; 1: (m, j) for j<=m
        self.k = 0

    def add(self, eid, key=None):
        self.n += 1

    def next_pair(self):
        while self.m < self.n:
            if self.phase == 0:
                if self.k < self.m:
                    p = (self.k, self.m)
                    self.k += 1
                    return p
                self.phase = 1
                self.k = 0
            if self.k <= self.m:
                p = (self.m, self.k)
                self.k += 1
                return p
            self.m += 1
            self.phase = 0
            self.k = 0
        return None


class BucketPairScheduler:
    """Exact lazy minimum-(key_a + key_b) pair scheduler with optional seeded tie-break.

    When a new compact item enters bucket b, pairs (b, c) with small b + c become
    immediately eligible without O(N^2) heap pushes or arbitrary active-pool caps.
    """

    def __init__(self, seed=None):
        self.rng = Random(seed) if seed is not None else None
        self.buckets = {}  # key -> list[eid]
        self.sorted_keys = []
        # cursor[(ka, kb)] = (ia, ib) next untried index pair in (buckets[ka], buckets[kb])
        # Track active (ka, kb) pairs grouped by sum s = ka + kb.
        self.cursors = {}
        self.by_sum = {}  # s -> list[(ka, kb)]
        self.sorted_sums = []

    def _register_pair(self, ka, kb):
        pk = (ka, kb)
        if pk in self.cursors:
            return
        self.cursors[pk] = [0, 0, -1, 0]  # [ia_done, ib_done, mode(-1/0=row/1=col), pos]
        s = ka + kb
        if s not in self.by_sum:
            self.by_sum[s] = []
            # insert sorted
            lo, hi = 0, len(self.sorted_sums)
            while lo < hi:
                mid = (lo + hi) // 2
                if self.sorted_sums[mid] < s:
                    lo = mid + 1
                else:
                    hi = mid
            self.sorted_sums.insert(lo, s)
        self.by_sum[s].append(pk)

    def add(self, eid, key):
        lst = self.buckets.get(key)
        if lst is None:
            lst = [eid]
            self.buckets[key] = lst
            # insert sorted key
            lo, hi = 0, len(self.sorted_keys)
            while lo < hi:
                mid = (lo + hi) // 2
                if self.sorted_keys[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            self.sorted_keys.insert(lo, key)
            for other in self.sorted_keys:
                self._register_pair(key, other)
                if other != key:
                    self._register_pair(other, key)
            if self.rng is not None:
                # Shuffle order of newly added key-pairs at same sum only on creation
                pass
        else:
            if self.rng is not None and len(lst) > 0:
                # Insert at a deterministic random position ONLY among unconsumed tail indices?
                # Wait: inserting before existing cursors would skip/repeat pairs!
                # Safe seeded tie-breaking: assign each entry a fixed appended slot,
                # and when shuffling within a bucket, shuffle ONLY newly added batch or
                # swap with a random unvisited index in all cursors — simpler & 100% exact:
                # maintain per-(ka, kb) exact diagonal/row cursors and randomize (ka, kb) order per sum
                # AND swap-append into a jittered micro-bucket key (key * 16 + rng.randrange(16))?
                # No: to preserve STRICT dl(i)+dl(j) ordering, keep bucket key = key,
                # and pick random active (ka, kb) within the MINIMUM sum s!
                lst.append(eid)
            else:
                lst.append(eid)

    def _next_in_bucket_pair(self, ka, kb):
        ba = self.buckets[ka]
        bb = self.buckets[kb]
        na, nb = len(ba), len(bb)
        if na == 0 or nb == 0:
            return None
        cur = self.cursors[(ka, kb)]
        # Invariant: exactly [0, ia_done) x [0, ib_done) has been emitted when mode == -1.
        ia, ib, mode, pos = cur
        if mode == -1:
            if ia == 0 and ib == 0:
                cur[0], cur[1] = 1, 1
                return (ba[0], bb[0])
            can_row = ia < na
            can_col = ib < nb
            if not can_row and not can_col:
                return None
            if can_row and (not can_col or ia <= ib):
                mode = 0
                pos = 0
            else:
                mode = 1
                pos = 0
        if mode == 0:
            p = (ba[ia], bb[pos])
            pos += 1
            if pos >= ib:
                ia += 1
                mode = -1
                pos = 0
        else:
            p = (ba[pos], bb[ib])
            pos += 1
            if pos >= ia:
                ib += 1
                mode = -1
                pos = 0
        cur[0], cur[1], cur[2], cur[3] = ia, ib, mode, pos
        return p

    def next_pair(self):
        for s in self.sorted_sums:
            pairs = self.by_sum[s]
            if self.rng is not None and len(pairs) > 1:
                start = self.rng.randrange(len(pairs))
                for off in range(len(pairs)):
                    ka, kb = pairs[(start + off) % len(pairs)]
                    p = self._next_in_bucket_pair(ka, kb)
                    if p is not None:
                        return p
            else:
                for ka, kb in pairs:
                    p = self._next_in_bucket_pair(ka, kb)
                    if p is not None:
                        return p
        return None


def _bucket_order_with_tiebreak(seed):
    return BucketPairScheduler(seed=seed)


class SKLearner:
    """Single fixed cold-start learner over pure {S, K} combinatory logic."""

    def __init__(self, compiled, policy, limits, seed=None, rand_key_max=40):
        self.compiled = compiled
        self.policy = policy  # "uniform" | "mdl" | "primsize" | "random"
        self.limits = limits
        self.seed = seed
        self.rng = Random(seed) if seed is not None else None
        self.rand_key_max = rand_key_max

        self.bank = []
        self.rules = []       # (raw_arity, raw_body)
        self.canon_rules = [] # (arity, canon_body)
        self.seen = {}        # (arity, canon_body) -> eid

        if policy == "uniform":
            self.sched = FifoPairScheduler()
        elif policy in ("mdl", "primsize", "random"):
            self.sched = BucketPairScheduler(seed=seed)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        self.attempts = 0
        self.admitted = 0
        self.duplicates = 0
        self.abstains = 0
        self.steps = 0
        self.eval_allocs = 0
        self.canon_allocs = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0
        self.proper_keys = set()
        self._init_primitives()

    def _entry_key(self, entry):
        if self.policy == "mdl":
            return entry.dl
        if self.policy == "primsize":
            return min(entry.prim_leaves, 1000)
        if self.policy == "random":
            return self.rng.randint(2, self.rand_key_max)
        return None

    def _init_primitives(self):
        for sym in ("K", "S"):
            ok, ca, (ra, rb), cb, st, ea, cal = eval_demand(sym, **self.limits)
            assert ok
            eid = len(self.bank)
            dl = description_length(ca, cb)
            e = Entry(
                eid=eid, left_id=-1, right_id=-1, window=0,
                dag_depth=0, cross_window_edges=0, prim_leaves=1,
                arity=ca, raw_arity=ra, raw_body=rb, canon_body=cb,
                dl=dl, unfolded_term=sym,
            )
            self.bank.append(e)
            self.rules.append((ra, rb))
            self.canon_rules.append((ca, cb))
            self.seen[(ca, cb)] = eid
            if is_proper_canon(cb):
                self.proper_keys.add((ca, cb))
            self.sched.add(eid, self._entry_key(e))

    @property
    def total_allocs(self):
        return self.eval_allocs + self.canon_allocs

    def run_until_allocs(self, target_allocs, window_idx, admit_new=True):
        """Advance the fixed loop until total_allocs >= target_allocs."""
        w0 = time.perf_counter()
        c0 = time.process_time()
        rules = self.rules if self.compiled else None
        crules = self.canon_rules if self.compiled else None
        newly_seen_in_phase = set()
        while self.total_allocs < target_allocs:
            pair = self.sched.next_pair()
            if pair is None:
                break
            li, ri = pair
            le = self.bank[li]
            re = self.bank[ri]
            self.attempts += 1
            if self.compiled:
                term = (("D", li), ("D", ri))
            else:
                term = (le.unfolded_term, re.unfolded_term)
            # Charge 1 allocation for forming the proposed application pair (a, b).
            self.eval_allocs += 1
            ok, ca, raw_pair, cb, st, ea, cal = eval_demand(
                term, rules=rules, canon_rules=crules, **self.limits
            )
            self.steps += st
            self.eval_allocs += ea
            self.canon_allocs += cal
            if not ok:
                self.abstains += 1
                continue
            key = (ca, cb)
            if key in self.seen:
                self.duplicates += 1
                continue
            if not admit_new:
                newly_seen_in_phase.add(key)
                continue
            ra, rb = raw_pair
            eid = len(self.bank)
            cw = max(
                le.cross_window_edges + (1 if 0 < le.window < window_idx else 0),
                re.cross_window_edges + (1 if 0 < re.window < window_idx else 0),
            )
            pl = le.prim_leaves + re.prim_leaves
            if pl > PRIM_LEAF_CAP:
                pl = PRIM_LEAF_CAP
            dl = description_length(ca, cb)
            e = Entry(
                eid=eid, left_id=li, right_id=ri, window=window_idx,
                dag_depth=1 + max(le.dag_depth, re.dag_depth),
                cross_window_edges=cw,
                prim_leaves=pl,
                arity=ca, raw_arity=ra, raw_body=rb, canon_body=cb,
                dl=dl,
                unfolded_term=(le.unfolded_term, re.unfolded_term),
            )
            self.bank.append(e)
            self.rules.append((ra, rb))
            self.canon_rules.append((ca, cb))
            self.seen[key] = eid
            self.admitted += 1
            if is_proper_canon(cb):
                self.proper_keys.add(key)
            self.sched.add(eid, self._entry_key(e))
        self.wall_sec += time.perf_counter() - w0
        self.cpu_sec += time.process_time() - c0
        return newly_seen_in_phase

    def snapshot(self, window_idx, panels):
        keys = self.seen
        u_core = sum(1 for k in panels["u_core"] if k in keys)
        u_ext = sum(1 for k in panels["u_ext"] if k in keys)
        u_hard = sum(1 for k in panels["u_hard"] if k in keys)
        u5_a3 = sum(1 for k in panels["u5_a3"] if k in keys)
        u5_a4 = sum(1 for k in panels["u5_a4"] if k in keys)
        proper_beyond_7 = sum(1 for k in self.proper_keys if k not in panels["raw_sk_7"])
        hard_entries = [self.bank[keys[k]] for k in panels["u_hard"] if k in keys]
        max_cw_hard = max((e.cross_window_edges for e in hard_entries), default=0)
        max_cw_dag_hard = max((self._ancestry_cross_window_edges(e.eid) for e in hard_entries), default=0)
        max_depth_hard = max((e.dag_depth for e in hard_entries), default=0)
        return {
            "window": window_idx,
            "attempts": self.attempts,
            "admitted": self.admitted,
            "duplicates": self.duplicates,
            "abstains": self.abstains,
            "abstain_rate": round(self.abstains / self.attempts, 4) if self.attempts else 0.0,
            "steps": self.steps,
            "eval_allocs": self.eval_allocs,
            "canon_allocs": self.canon_allocs,
            "total_allocs": self.total_allocs,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
            "distinct_total": len(keys),
            "distinct_proper": len(self.proper_keys),
            "proper_beyond_sk7": proper_beyond_7,
            "u_core": u_core,
            "u_ext": u_ext,
            "u_hard": u_hard,
            "u5_a3": u5_a3,
            "u5_a4": u5_a4,
            "max_dag_depth": max(e.dag_depth for e in self.bank),
            "max_cross_window_edges": max(e.cross_window_edges for e in self.bank),
            "max_hard_dag_depth": max_depth_hard,
            "max_hard_cross_window_edges": max_cw_hard,
            "max_hard_cross_window_dag_edges": max_cw_dag_hard,
            "max_prim_leaves": max(e.prim_leaves for e in self.bank),
        }

    def _ancestry_cross_window_edges(self, root_eid):
        """Count distinct directed edges (p -> c) in root_eid's ancestry DAG with 0 < window(p) < window(c)."""
        visited = set()
        stack = [root_eid]
        edges = set()
        while stack:
            cid = stack.pop()
            if cid in visited:
                continue
            visited.add(cid)
            ce = self.bank[cid]
            if ce.left_id < 0:
                continue
            for pid in (ce.left_id, ce.right_id):
                pe = self.bank[pid]
                if 0 < pe.window < ce.window:
                    edges.add((pid, cid))
                stack.append(pid)
        return len(edges)

    def serialized_bytes(self):
        """Measure compact JSON bytes of the retained library (excluding provenance logs)."""
        if self.compiled:
            payload = [[e.raw_arity, expr_to_json(e.raw_body)] for e in self.bank]
        else:
            payload = [[e.left_id, e.right_id] for e in self.bank]
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def export_proof_dag(self, target_keys):
        """Export the exact minimal dependency sub-DAG needed to verify target_keys."""
        need = set()
        stack = [self.seen[k] for k in target_keys if k in self.seen]
        while stack:
            eid = stack.pop()
            if eid in need:
                continue
            need.add(eid)
            e = self.bank[eid]
            if e.left_id >= 0:
                stack.append(e.left_id)
                stack.append(e.right_id)
        out = []
        for eid in sorted(need):
            e = self.bank[eid]
            out.append({
                "id": e.eid,
                "left": e.left_id,
                "right": e.right_id,
                "window": e.window,
                "dag_depth": e.dag_depth,
                "cross_window_edges": e.cross_window_edges,
                "prim_leaves": e.prim_leaves,
                "arity": e.arity,
                "raw_arity": e.raw_arity,
                "raw_body": expr_to_json(e.raw_body),
                "canon_body": expr_to_json(e.canon_body),
                "dl": e.dl,
            })
        return out


def run_prim_bfs(window_allocs, windows, limits, panels, extra_allocs=0):
    """Exhaustive raw {S, K} tree enumeration matched by total AST allocations."""
    w0 = time.perf_counter()
    c0 = time.process_time()
    by_leaves = {1: ["K", "S"]}
    seen = {}
    proper_keys = set()
    attempts = 0
    abstains = 0
    steps = 0
    eval_allocs = 0
    canon_allocs = 0
    snaps = []

    for sym in ("K", "S"):
        ok, ca, _rp, cb, st, ea, cal = eval_demand(sym, **limits)
        assert ok
        seen[(ca, cb)] = 1
        if is_proper_canon(cb):
            proper_keys.add((ca, cb))

    def make_snap(w_idx, max_leaf):
        return {
            "window": w_idx,
            "max_leaf_reached": max_leaf,
            "attempts": attempts,
            "admitted": len(seen) - 2,
            "duplicates": attempts - abstains - (len(seen) - 2),
            "abstains": abstains,
            "abstain_rate": round(abstains / attempts, 4) if attempts else 0.0,
            "steps": steps,
            "eval_allocs": eval_allocs,
            "canon_allocs": canon_allocs,
            "total_allocs": eval_allocs + canon_allocs,
            "wall_sec": round(time.perf_counter() - w0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_total": len(seen),
            "distinct_proper": len(proper_keys),
            "proper_beyond_sk7": sum(1 for k in proper_keys if k not in panels["raw_sk_7"]),
            "u_core": sum(1 for k in panels["u_core"] if k in seen),
            "u_ext": sum(1 for k in panels["u_ext"] if k in seen),
            "u_hard": sum(1 for k in panels["u_hard"] if k in seen),
            "u5_a3": sum(1 for k in panels["u5_a3"] if k in seen),
            "u5_a4": sum(1 for k in panels["u5_a4"] if k in seen),
        }

    total_target = window_allocs * windows + extra_allocs
    main_seen = None
    next_win = 1
    next_snap_alloc = window_allocs
    n = 2
    done = False
    while not done:
        cur = []
        for l in range(1, n):
            r = n - l
            for lt in by_leaves[l]:
                for rt in by_leaves[r]:
                    t = (lt, rt)
                    cur.append(t)
                    attempts += 1
                    eval_allocs += 1
                    ok, ca, _rp, cb, st, ea, cal = eval_demand(t, **limits)
                    steps += st
                    eval_allocs += ea
                    canon_allocs += cal
                    if not ok:
                        abstains += 1
                    else:
                        key = (ca, cb)
                        if key not in seen:
                            seen[key] = n
                            if is_proper_canon(cb):
                                proper_keys.add(key)
                    tot = eval_allocs + canon_allocs
                    while next_win <= windows and tot >= next_snap_alloc:
                        snaps.append(make_snap(next_win, n))
                        if next_win == windows and main_seen is None:
                            main_seen = dict(seen)
                        next_win += 1
                        next_snap_alloc = next_win * window_allocs
                    if tot >= total_target:
                        done = True
                        break
                if done:
                    break
            if done:
                break
        by_leaves[n] = cur
        n += 1

    if main_seen is None:
        main_seen = dict(seen)
    ext_snap = make_snap(windows + 1, n - 1) if extra_allocs > 0 else snaps[-1]
    return {
        "arm": "PRIM_BFS",
        "windows": snaps,
        "final": snaps[-1],
        "extended": ext_snap,
        "u_hard_keys": sorted(
            (expr_to_json((k[0], k[1])) for k in panels["u_hard"] if k in main_seen),
            key=lambda x: json.dumps(x, separators=(",", ":")),
        ),
    }, main_seen


def _random_sk_tree(rng, leaves):
    if leaves == 1:
        return "K" if rng.random() < 0.5 else "S"
    l = rng.randint(1, leaves - 1)
    return (_random_sk_tree(rng, l), _random_sk_tree(rng, leaves - l))


def run_prim_sample(seed, window_allocs, windows, limits, panels, min_l=2, max_l=14):
    """Stochastic raw {S, K} tree sampler matched by total AST allocations."""
    rng = Random(seed)
    w0 = time.perf_counter()
    c0 = time.process_time()
    seen = {}
    proper_keys = set()
    for sym in ("K", "S"):
        ok, ca, _rp, cb, _st, _ea, _cal = eval_demand(sym, **limits)
        assert ok
        seen[(ca, cb)] = 1
        if is_proper_canon(cb):
            proper_keys.add((ca, cb))
    attempts = 0
    abstains = 0
    steps = 0
    eval_allocs = 0
    canon_allocs = 0
    snaps = []
    for w in range(1, windows + 1):
        target = w * window_allocs
        while eval_allocs + canon_allocs < target:
            sz = rng.randint(min_l, max_l)
            t = _random_sk_tree(rng, sz)
            attempts += 1
            eval_allocs += sz - 1
            ok, ca, _rp, cb, st, ea, cal = eval_demand(t, **limits)
            steps += st
            eval_allocs += ea
            canon_allocs += cal
            if not ok:
                abstains += 1
            else:
                key = (ca, cb)
                if key not in seen:
                    seen[key] = sz
                    if is_proper_canon(cb):
                        proper_keys.add(key)
        snaps.append({
            "window": w,
            "attempts": attempts,
            "admitted": len(seen) - 2,
            "abstains": abstains,
            "abstain_rate": round(abstains / attempts, 4) if attempts else 0.0,
            "steps": steps,
            "eval_allocs": eval_allocs,
            "canon_allocs": canon_allocs,
            "total_allocs": eval_allocs + canon_allocs,
            "wall_sec": round(time.perf_counter() - w0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_total": len(seen),
            "distinct_proper": len(proper_keys),
            "proper_beyond_sk7": sum(1 for k in proper_keys if k not in panels["raw_sk_7"]),
            "u_core": sum(1 for k in panels["u_core"] if k in seen),
            "u_ext": sum(1 for k in panels["u_ext"] if k in seen),
            "u_hard": sum(1 for k in panels["u_hard"] if k in seen),
            "u5_a3": sum(1 for k in panels["u5_a3"] if k in seen),
            "u5_a4": sum(1 for k in panels["u5_a4"] if k in seen),
        })
    return {
        "arm": "PRIM_SAMPLE",
        "seed": seed,
        "windows": snaps,
        "final": snaps[-1],
    }


def run_reset_arm(seed, window_allocs, windows, limits, panels):
    """COMPILED_MDL reset to {K, S} at every window boundary; credited with union."""
    union_seen = set()
    union_proper = set()
    total_attempts = 0
    total_abstains = 0
    total_steps = 0
    total_eval = 0
    total_canon = 0
    total_wall = 0.0
    total_cpu = 0.0
    snaps = []
    for w in range(1, windows + 1):
        sub_seed = seed * 1009 + w
        lr = SKLearner(compiled=True, policy="mdl", limits=limits, seed=sub_seed)
        lr.run_until_allocs(window_allocs, window_idx=1)
        union_seen.update(lr.seen.keys())
        union_proper.update(lr.proper_keys)
        total_attempts += lr.attempts
        total_abstains += lr.abstains
        total_steps += lr.steps
        total_eval += lr.eval_allocs
        total_canon += lr.canon_allocs
        total_wall += lr.wall_sec
        total_cpu += lr.cpu_sec
        snaps.append({
            "window": w,
            "attempts": total_attempts,
            "abstains": total_abstains,
            "steps": total_steps,
            "eval_allocs": total_eval,
            "canon_allocs": total_canon,
            "total_allocs": total_eval + total_canon,
            "wall_sec": round(total_wall, 4),
            "cpu_sec": round(total_cpu, 4),
            "distinct_total": len(union_seen),
            "distinct_proper": len(union_proper),
            "proper_beyond_sk7": sum(1 for k in union_proper if k not in panels["raw_sk_7"]),
            "u_core": sum(1 for k in panels["u_core"] if k in union_seen),
            "u_ext": sum(1 for k in panels["u_ext"] if k in union_seen),
            "u_hard": sum(1 for k in panels["u_hard"] if k in union_seen),
            "u5_a3": sum(1 for k in panels["u5_a3"] if k in union_seen),
            "u5_a4": sum(1 for k in panels["u5_a4"] if k in union_seen),
        })
    return {
        "arm": "COMPILED_MDL_RESET",
        "seed": seed,
        "windows": snaps,
        "final": snaps[-1],
    }


def build_panels(limits):
    """Build all unbiased mathematical evaluation sets (never exposed to learners)."""
    raw_sk_7, cat_meta = enumerate_raw_sk_catalog(max_leaves=7, **limits)
    u_core = enumerate_proper_universe(max_arity=3, max_leaves=4, min_leaves=1, relevant_only=True)
    u_ext = enumerate_proper_universe(max_arity=4, max_leaves=4, min_leaves=1, relevant_only=True)
    u_hard = u_ext - set(raw_sk_7.keys())
    u5_a3 = enumerate_proper_universe(max_arity=3, max_leaves=5, min_leaves=5, relevant_only=True)
    u5_a4 = enumerate_proper_universe(max_arity=4, max_leaves=5, min_leaves=5, relevant_only=True)
    return {
        "raw_sk_7": raw_sk_7,
        "raw_sk_7_meta": cat_meta,
        "u_core": u_core,
        "u_ext": u_ext,
        "u_hard": u_hard,
        "u5_a3": u5_a3,
        "u5_a4": u5_a4,
    }


def run_learner_arm(name, compiled, policy, window_allocs, windows, limits, panels, seed=None, extra_allocs=0, export_hard_dag=False):
    lr = SKLearner(compiled=compiled, policy=policy, limits=limits, seed=seed)
    snaps = []
    for w in range(1, windows + 1):
        lr.run_until_allocs(w * window_allocs, window_idx=w)
        snaps.append(lr.snapshot(w, panels))
    lib_bytes = lr.serialized_bytes()
    rec = {
        "arm": name,
        "compiled": compiled,
        "policy": policy,
        "seed": seed,
        "windows": snaps,
        "final": snaps[-1],
        "library_bytes": lib_bytes,
    }
    if export_hard_dag:
        rec["u_hard_proof_dag"] = lr.export_proof_dag(panels["u_hard"])
        rec["u_hard_keys"] = sorted(
            (expr_to_json((k[0], k[1])) for k in panels["u_hard"] if k in lr.seen),
            key=lambda x: json.dumps(x, separators=(",", ":")),
        )
    if extra_allocs > 0:
        lr.run_until_allocs(windows * window_allocs + extra_allocs, window_idx=windows + 1, admit_new=True)
        rec["extended"] = lr.snapshot(windows + 1, panels)
    return rec, lr


def _ground_reduce_closed(term, max_steps=120, max_allocs=400):
    """Concrete ground SK reduction (no free symbolic variables x_i)."""
    from .sk_core import _check_tree_bound

    steps = 0
    allocs = 0
    visits = 0
    max_visits = max_allocs * 4

    def whnf(t):
        nonlocal steps, allocs, visits
        spine = []
        h = t
        while isinstance(h, tuple):
            visits += 1
            if visits > max_visits:
                return None, False
            spine.append(h[1])
            h = h[0]
        n = len(spine)
        if h == "K" and n >= 2:
            steps += 1
            res = spine[-1]
            for a in reversed(spine[:-2]):
                allocs += 1
                res = (res, a)
            return res, True
        if h == "S" and n >= 3:
            steps += 1
            x, y, z = spine[-1], spine[-2], spine[-3]
            allocs += 3
            res = ((x, z), (y, z))
            for a in reversed(spine[:-3]):
                allocs += 1
                res = (res, a)
            return res, True
        return t, False

    def norm(t):
        nonlocal visits
        visits += 1
        if visits > max_visits:
            return None
        while True:
            if steps >= max_steps or allocs >= max_allocs or visits > max_visits:
                return None
            t2, r = whnf(t)
            if t2 is None:
                return None
            if not r:
                break
            t = t2
        if isinstance(t, tuple):
            f = norm(t[0])
            if f is None:
                return None
            a = norm(t[1])
            if a is None:
                return None
            return (f, a)
        return t

    res = norm(term)
    if res is None or not _check_tree_bound(res, max_allocs):
        return None
    return res


def run_d1_diagnostics(mdl_learner, prim_bfs_seen, panels, limits, rep_timing=3):
    """Run D1b (reconstruction/verification asymmetry), D1c (ground probe aliasing),
    and D1d (strictly read-only evaluator-only classic combinator inventory).
    """
    u_hard_found = [k for k in panels["u_hard"] if k in mdl_learner.seen]
    # D1b: Replay exact proof sub-DAG from {K, S}
    sub_dag = mdl_learner.export_proof_dag(u_hard_found)
    id_map = {}
    replay_rules = []
    replay_crules = []
    verify_allocs = 0
    verify_steps = 0
    for node in sub_dag:
        old_id = node["id"]
        if node["left"] < 0:
            sym = "K" if old_id == 0 else "S"
            ok, ca, (ra, rb), cb, st, ea, cal = eval_demand(sym, **limits)
            assert ok
        else:
            li = id_map[node["left"]]
            ri = id_map[node["right"]]
            ok, ca, (ra, rb), cb, st, ea, cal = eval_demand(
                (("D", li), ("D", ri)),
                rules=replay_rules,
                canon_rules=replay_crules,
                **limits,
            )
            assert ok
            verify_allocs += 1 + ea + cal
            verify_steps += st
        new_id = len(replay_rules)
        id_map[old_id] = new_id
        replay_rules.append((ra, rb))
        replay_crules.append((ca, cb))

    recovered_by_bfs = sum(1 for k in u_hard_found if k in prim_bfs_seen)

    # Compare compiled execution vs raw unfolded execution on all discovered U_hard entries
    raw_ok = 0
    raw_timeout = 0
    raw_allocs_sum = 0
    raw_steps_sum = 0
    comp_allocs_sum = 0
    comp_steps_sum = 0
    hard_eids = [mdl_learner.seen[k] for k in u_hard_found]
    raw_limits = dict(limits, max_steps=10000, max_allocs=40000)

    def bench_compiled():
        sa = ss = 0
        for eid in hard_eids:
            e = mdl_learner.bank[eid]
            ok, _ca, _rp, _cb, st, ea, cal = eval_demand(
                (("D", e.left_id), ("D", e.right_id)),
                rules=mdl_learner.rules,
                canon_rules=mdl_learner.canon_rules,
                **limits,
            )
            assert ok
            sa += 1 + ea + cal
            ss += st
        return sa, ss

    def bench_unfolded():
        sa = ss = nok = nto = 0
        for eid in hard_eids:
            e = mdl_learner.bank[eid]
            ok, _ca, _rp, _cb, st, ea, cal = eval_demand(e.unfolded_term, **raw_limits)
            if ok:
                nok += 1
                sa += ea + cal
                ss += st
            else:
                nto += 1
        return sa, ss, nok, nto

    comp_times = []
    raw_times = []
    for rep in range(rep_timing):
        if rep % 2 == 0:
            t0 = time.perf_counter()
            comp_allocs_sum, comp_steps_sum = bench_compiled()
            comp_times.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            raw_allocs_sum, raw_steps_sum, raw_ok, raw_timeout = bench_unfolded()
            raw_times.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            raw_allocs_sum, raw_steps_sum, raw_ok, raw_timeout = bench_unfolded()
            raw_times.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            comp_allocs_sum, comp_steps_sum = bench_compiled()
            comp_times.append((time.perf_counter() - t0) * 1000.0)

    # D1c: Concrete ground-probe aliasing on small closed SK terms
    probes = ["K", "S", ("K", "K"), ("K", "S"), ("S", "K"), ("S", "S"),
              (("S", "K"), "K"), (("K", "K"), "S"),
              (("S", "K"), "S"), (("S", "S"), "K"), (("K", "S"), "K"),
              (("S", ("K", "K")), "K"), (("S", ("K", "S")), "K"),
              (("S", "S"), ("S", "K")), ("K", ("K", "K")), ("K", ("S", "K"))]
    # Build deterministic sample of 1-arg concrete responses across distinct proper combinators in RawSK<=5
    raw_proper = []
    seen_p = set()
    by_l = {1: ["K", "S"]}
    for n in range(2, 6):
        cur = []
        for l in range(1, n):
            for lt in by_l[l]:
                for rt in by_l[n - l]:
                    t = (lt, rt)
                    cur.append(t)
                    ok, ca, _rp, cb, *_ = eval_demand(t, **limits)
                    if ok and is_proper_canon(cb) and (ca, cb) not in seen_p:
                        seen_p.add((ca, cb))
                        raw_proper.append(((ca, cb), t))
        by_l[n] = cur
    alias_reports = []
    for k_probes in (4, 8, 16):
        sigs = {}
        for key, term in raw_proper:
            # Apply single concrete probe argument (and binary pair for k>=2)
            sig = tuple(_ground_reduce_closed((term, p)) for p in probes[:k_probes])
            sigs.setdefault(sig, []).append(key)
        colliding_buckets = sum(1 for v in sigs.values() if len(v) > 1)
        collapsed_items = sum(len(v) - 1 for v in sigs.values() if len(v) > 1)
        alias_reports.append({
            "probe_count": k_probes,
            "distinct_proper_tested": len(raw_proper),
            "distinct_ground_signatures": len(sigs),
            "colliding_buckets": colliding_buckets,
            "false_collisions": collapsed_items,
        })

    # D1d: EVALUATOR-ONLY post-hoc classic combinator inventory (NEVER exposed to learner)
    classics = {
        "I (x0)": (1, 0),
        "K (x0 x1->x0)": (2, 0),
        "KI / c0 / false (x1)": (2, 1),
        "M / mock (x0 x0)": (1, (0, 0)),
        "T / thrush (x1 x0)": (2, (1, 0)),
        "W / warbler (x0 x1 x1)": (2, ((0, 1), 1)),
        "B / compose (x0 (x1 x2))": (3, (0, (1, 2))),
        "C / flip (x0 x2 x1)": (3, ((0, 2), 1)),
        "V / pair (x2 x0 x1)": (3, ((2, 0), 1)),
        "S (x0 x2 (x1 x2))": (3, ((0, 2), (1, 2))),
        "c2 (x0 (x0 x1))": (2, (0, (0, 1))),
        "c3 (x0 (x0 (x0 x1)))": (2, (0, (0, (0, 1)))),
        "c4 (x0^4 x1)": (2, (0, (0, (0, (0, 1))))),
        "B1 / blackbird (x0 (x1 x2 x3))": (4, (0, ((1, 2), 3))),
        "Q / queer (x1 (x0 x2))": (3, (1, (0, 2))),
        "R / robin (x1 x2 x0)": (3, ((1, 2), 0)),
        "F / finch (x2 x1 x0)": (3, ((2, 1), 0)),
        "L / lark (x0 (x1 x1))": (2, (0, (1, 1))),
        "O / owl (x1 (x0 x1))": (2, (1, (0, 1))),
        "U / turing (x1 (x0 x0 x1))": (2, (1, ((0, 0), 1))),
    }
    classic_rows = []
    for label, key in classics.items():
        in_raw7 = panels["raw_sk_7"].get(key)
        in_bfs = prim_bfs_seen.get(key)
        eid = mdl_learner.seen.get(key)
        if eid is not None:
            e = mdl_learner.bank[eid]
            classic_rows.append({
                "label": label,
                "found_by_compiled_mdl": True,
                "window": e.window,
                "dag_depth": e.dag_depth,
                "cross_window_edges": e.cross_window_edges,
                "unfolded_prim_leaves": e.prim_leaves,
                "min_raw_sk_le7": in_raw7,
                "found_by_prim_bfs": in_bfs,
            })
        else:
            classic_rows.append({
                "label": label,
                "found_by_compiled_mdl": False,
                "min_raw_sk_le7": in_raw7,
                "found_by_prim_bfs": in_bfs,
            })

    return {
        "D1b_asymmetry": {
            "u_hard_found_by_mdl_seed0": len(u_hard_found),
            "proof_dag_nodes": len(sub_dag),
            "verify_steps": verify_steps,
            "verify_allocs": verify_allocs,
            "verify_alloc_fraction_of_1500k": round(verify_allocs / 1500000.0, 5),
            "recovered_by_cold_prim_bfs": recovered_by_bfs,
            "bfs_recovery_fraction": round(recovered_by_bfs / len(u_hard_found), 4) if u_hard_found else 0.0,
            "compiled_step_eval_allocs": comp_allocs_sum,
            "compiled_step_eval_steps": comp_steps_sum,
            "compiled_eval_ms": [round(x, 3) for x in comp_times],
            "unfolded_raw_ok": raw_ok,
            "unfolded_raw_timeout_40k": raw_timeout,
            "unfolded_raw_allocs_on_ok": raw_allocs_sum,
            "unfolded_raw_steps_on_ok": raw_steps_sum,
            "unfolded_raw_ms": [round(x, 3) for x in raw_times],
            "alloc_speedup_on_ok": round(raw_allocs_sum / comp_allocs_sum, 2) if comp_allocs_sum else None,
        },
        "D1c_ground_probe_aliasing": alias_reports,
        "D1d_evaluator_only_classics": classic_rows,
    }
