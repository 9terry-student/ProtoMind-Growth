"""FKC-030: Fixed cold-start learner, schedulers, matched controls, and diagnostics on pure {S, K}."""
from dataclasses import dataclass
import json
from random import Random
import statistics
import time

from .sk_core import (
    _check_tree_bound,
    canon_size,
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eval_demand,
    expr_to_json,
    is_proper_canon,
    is_relevant_entry,
    is_relevant_proper,
    lambda_depth,
    proper_leaves,
    tree_node_count,
)

PRIM_LEAF_CAP = 10 ** 18
ABSTAIN_REASONS = ("steps", "allocs", "visits", "arity", "lambda_depth", "tree_bound")


@dataclass
class Entry:
    eid: int
    left_id: int
    right_id: int
    window: int
    dag_depth: int
    cw_chain_depth: int
    prim_leaves: int
    dag_size: int
    anc_mask: int
    arity: int
    raw_arity: int
    raw_body: object
    canon_body: object
    canon_ldepth: int
    dl: int
    is_proper: bool
    is_relevant: bool
    unfolded_term: object


class FifoPairScheduler:
    """Diagonal FIFO schedule enumerating all ordered pairs (i, j) by max(i, j)."""

    def __init__(self):
        self.n = 0
        self.m = 0
        self.phase = 0
        self.k = 0
        self.sched_ops = 0

    def add(self, eid, key=None):
        self.n += 1

    def next_pair(self):
        while self.m < self.n:
            self.sched_ops += 1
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
    """Exact lazy minimum-(key_a + key_b) pair scheduler with seeded tie-break across same-sum pairs."""

    def __init__(self, seed=None):
        self.rng = Random(seed) if seed is not None else None
        self.buckets = {}
        self.sorted_keys = []
        self.cursors = {}
        self.by_sum = {}
        self.sorted_sums = []
        self.sched_ops = 0
        self.max_sum_touched = 0
        self.sum_attempts = {}

    def _register_pair(self, ka, kb):
        pk = (ka, kb)
        if pk in self.cursors:
            return
        self.cursors[pk] = [0, 0, -1, 0]
        s = ka + kb
        if s not in self.by_sum:
            self.by_sum[s] = []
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
            self.buckets[key] = [eid]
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
        else:
            lst.append(eid)

    def _next_in_bucket_pair(self, ka, kb):
        ba = self.buckets[ka]
        bb = self.buckets[kb]
        na, nb = len(ba), len(bb)
        if na == 0 or nb == 0:
            return None
        cur = self.cursors[(ka, kb)]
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

    def _emit_from_sum(self, s):
        pairs = self.by_sum[s]
        if self.rng is not None and len(pairs) > 1:
            start = self.rng.randrange(len(pairs))
            for off in range(len(pairs)):
                self.sched_ops += 1
                ka, kb = pairs[(start + off) % len(pairs)]
                p = self._next_in_bucket_pair(ka, kb)
                if p is not None:
                    if s > self.max_sum_touched:
                        self.max_sum_touched = s
                    self.sum_attempts[s] = self.sum_attempts.get(s, 0) + 1
                    return p
        else:
            for ka, kb in pairs:
                self.sched_ops += 1
                p = self._next_in_bucket_pair(ka, kb)
                if p is not None:
                    if s > self.max_sum_touched:
                        self.max_sum_touched = s
                    self.sum_attempts[s] = self.sum_attempts.get(s, 0) + 1
                    return p
        return None

    def next_pair(self):
        for s in self.sorted_sums:
            p = self._emit_from_sum(s)
            if p is not None:
                return p
        return None

    def min_incomplete_sum(self):
        for s in self.sorted_sums:
            for ka, kb in self.by_sum[s]:
                ia, ib, mode, _ = self.cursors[(ka, kb)]
                if mode != -1 or ia < len(self.buckets[ka]) or ib < len(self.buckets[kb]):
                    return s
        return None


class InterleavedBucketPairScheduler(BucketPairScheduler):
    """Strict 1:1 alternation between greedy minimum sum s and cyclic round-robin over active sums."""

    def __init__(self, seed=None):
        super().__init__(seed=seed)
        self._turn = 0
        self._rr_idx = 0

    def next_pair(self):
        n_sums = len(self.sorted_sums)
        if n_sums == 0:
            return None
        turn = self._turn
        self._turn ^= 1
        if turn == 0:
            return super().next_pair()
        start = self._rr_idx % n_sums
        for off in range(n_sums):
            idx = (start + off) % n_sums
            s = self.sorted_sums[idx]
            p = self._emit_from_sum(s)
            if p is not None:
                self._rr_idx = (idx + 1) % len(self.sorted_sums)
                return p
        return None


class SKLearner:
    """Single fixed cold-start learner over pure {S, K} combinatory logic."""

    def __init__(
        self,
        compiled_exec,
        compiled_canon,
        policy,
        limits,
        seed=None,
        rand_key_min=2,
        rand_key_max=40,
        charge_retention=False,
    ):
        self.compiled_exec = compiled_exec
        self.compiled_canon = compiled_canon
        self.policy = policy
        self.limits = limits
        self.seed = seed
        self.rng = Random(seed) if seed is not None else None
        self.rand_key_min = rand_key_min
        self.rand_key_max = rand_key_max
        self.charge_retention = charge_retention

        self.bank = []
        self.rules = []
        self.canon_rules = []
        self.canon_ldepths = []
        self.seen = {}

        if policy == "uniform":
            self.sched = FifoPairScheduler()
        elif policy in ("primsize", "dagsize", "out_dl", "random"):
            self.sched = BucketPairScheduler(seed=seed)
        elif policy == "out_dl_interleaved":
            self.sched = InterleavedBucketPairScheduler(seed=seed)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        self.attempts = 0
        self.admitted = 0
        self.duplicates = 0
        self.abstains = 0
        self.abstain_reasons = {r: 0 for r in ABSTAIN_REASONS}
        self.prim_steps = 0
        self.macro_steps = 0
        self.eval_allocs = 0
        self.canon_allocs = 0
        self.retention_nodes = 0
        self.wall_sec = 0.0
        self.cpu_sec = 0.0
        self.proper_keys = set()
        self.rel_proper_ge6 = set()
        self.irrelevant_admitted = 0
        self._init_primitives()

    def _entry_key(self, entry):
        if self.policy in ("out_dl", "out_dl_interleaved"):
            return entry.dl
        if self.policy == "primsize":
            return min(entry.prim_leaves, 1000)
        if self.policy == "dagsize":
            return min(entry.dag_size, 1000)
        if self.policy == "random":
            return self.rng.randint(self.rand_key_min, self.rand_key_max)
        return None

    def _init_primitives(self):
        for sym in ("K", "S"):
            ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
                sym, need_raw=self.compiled_exec, **self.limits
            )
            assert ok, f"Primitive {sym} failed: {rsn}"
            ra, rb = raw_pair if raw_pair is not None else (ca, None)
            eid = len(self.bank)
            ld = lambda_depth(cb)
            dl = description_length(ca, cb)
            prop = is_proper_canon(cb)
            rel = is_relevant_entry(ca, cb)
            e = Entry(
                eid=eid, left_id=-1, right_id=-1, window=0,
                dag_depth=0, cw_chain_depth=0, prim_leaves=1, dag_size=1,
                anc_mask=1 << eid,
                arity=ca, raw_arity=ra, raw_body=rb, canon_body=cb, canon_ldepth=ld,
                dl=dl, is_proper=prop, is_relevant=rel, unfolded_term=sym,
            )
            self.bank.append(e)
            self.rules.append((ra, rb))
            self.canon_rules.append((ca, cb))
            self.canon_ldepths.append(ld)
            self.seen[(ca, cb)] = eid
            if prop:
                self.proper_keys.add((ca, cb))
            self.sched.add(eid, self._entry_key(e))

    @property
    def exec_allocs(self):
        return self.eval_allocs + self.canon_allocs

    @property
    def budget_used(self):
        if self.charge_retention:
            return self.eval_allocs + self.canon_allocs + self.retention_nodes
        return self.eval_allocs + self.canon_allocs

    def _step_one(self, window_idx, admit_new, frozen_new=None):
        pair = self.sched.next_pair()
        if pair is None:
            return False
        li, ri = pair
        le = self.bank[li]
        re = self.bank[ri]
        self.attempts += 1
        if self.compiled_exec:
            term = (("D", li), ("D", ri))
            rules = self.rules
        else:
            term = (le.unfolded_term, re.unfolded_term)
            rules = None
        crules = self.canon_rules if self.compiled_canon else None
        cldepths = self.canon_ldepths if self.compiled_canon else None

        self.eval_allocs += 1
        ok, rsn, ca, raw_pair, cb, ps, ms, ea, cal = eval_demand(
            term,
            rules=rules,
            canon_rules=crules,
            canon_ldepths=cldepths,
            need_raw=(self.compiled_exec and admit_new),
            **self.limits,
        )
        self.prim_steps += ps
        self.macro_steps += ms
        self.eval_allocs += ea
        self.canon_allocs += cal
        if not ok:
            self.abstains += 1
            self.abstain_reasons[rsn] = self.abstain_reasons.get(rsn, 0) + 1
            return True
        key = (ca, cb)
        if key in self.seen:
            self.duplicates += 1
            return True
        if not admit_new:
            if frozen_new is not None:
                if key in frozen_new:
                    self.duplicates += 1
                else:
                    frozen_new.add(key)
            return True
        ra, rb = raw_pair if raw_pair is not None else (ca, None)
        eid = len(self.bank)
        cw = max(
            le.cw_chain_depth + (1 if 0 < le.window < window_idx else 0),
            re.cw_chain_depth + (1 if 0 < re.window < window_idx else 0),
        )
        pl = le.prim_leaves + re.prim_leaves
        if pl > PRIM_LEAF_CAP:
            pl = PRIM_LEAF_CAP
        amask = (le.anc_mask | re.anc_mask) | (1 << eid)
        dsize = amask.bit_count()
        ld = lambda_depth(cb)
        dl = description_length(ca, cb)
        prop = is_proper_canon(cb)
        rel = is_relevant_entry(ca, cb)
        e = Entry(
            eid=eid, left_id=li, right_id=ri, window=window_idx,
            dag_depth=1 + max(le.dag_depth, re.dag_depth),
            cw_chain_depth=cw,
            prim_leaves=pl,
            dag_size=dsize,
            anc_mask=amask,
            arity=ca, raw_arity=ra, raw_body=rb, canon_body=cb, canon_ldepth=ld,
            dl=dl, is_proper=prop, is_relevant=rel,
            unfolded_term=(le.unfolded_term, re.unfolded_term),
        )
        self.bank.append(e)
        self.rules.append((ra, rb))
        self.canon_rules.append((ca, cb))
        self.canon_ldepths.append(ld)
        self.seen[key] = eid
        self.admitted += 1
        if not rel:
            self.irrelevant_admitted += 1
        if self.compiled_exec and self.compiled_canon:
            self.retention_nodes += tree_node_count(rb) + canon_size(cb)
        elif self.compiled_exec:
            self.retention_nodes += tree_node_count(rb)
        else:
            self.retention_nodes += 2
        if prop:
            self.proper_keys.add(key)
            if rel and proper_leaves(cb) >= 6:
                self.rel_proper_ge6.add(key)
        self.sched.add(eid, self._entry_key(e))
        return True

    def run_until_budget(self, target_budget, window_idx):
        w0 = time.perf_counter()
        c0 = time.process_time()
        while self.budget_used < target_budget:
            if not self._step_one(window_idx, admit_new=True):
                break
        self.wall_sec += time.perf_counter() - w0
        self.cpu_sec += time.process_time() - c0

    def run_for_wall(self, wall_limit_sec, window_idx=1, chunk=64):
        w0 = time.perf_counter()
        c0 = time.process_time()
        while (time.perf_counter() - w0) < wall_limit_sec:
            cont = True
            for _ in range(chunk):
                if not self._step_one(window_idx, admit_new=True):
                    cont = False
                    break
            if not cont:
                break
        self.wall_sec += time.perf_counter() - w0
        self.cpu_sec += time.process_time() - c0

    def run_frozen_transfer(self, extra_allocs, panels):
        """Strictly frozen Window-6 probing window (admit_new=False; bank unmodified)."""
        bank_before = len(self.bank)
        att_before = self.attempts
        dup_before = self.duplicates
        abs_before = self.abstains
        exec_before = self.exec_allocs
        ps_before = self.prim_steps
        ms_before = self.macro_steps
        frozen_new = set()
        w0 = time.perf_counter()
        c0 = time.process_time()
        target = exec_before + extra_allocs
        while self.exec_allocs < target:
            if not self._step_one(window_idx=0, admit_new=False, frozen_new=frozen_new):
                break
        dw = time.perf_counter() - w0
        dc = time.process_time() - c0
        assert len(self.bank) == bank_before, "Frozen transfer mutated bank"
        new_u_hard = sum(1 for k in frozen_new if k in panels["u_hard"])
        new_u5_a3 = sum(1 for k in frozen_new if k in panels["u5_a3"])
        new_u5_a4 = sum(1 for k in frozen_new if k in panels["u5_a4"])
        new_proper_gt7 = sum(
            1 for k in frozen_new if is_proper_canon(k[1]) and k not in panels["raw_sk_7"]
        )
        new_rel_ge6 = sum(
            1 for k in frozen_new if is_relevant_proper(k[0], k[1]) and proper_leaves(k[1]) >= 6
        )
        base_u_hard = sum(1 for k in panels["u_hard"] if k in self.seen)
        base_u5_a3 = sum(1 for k in panels["u5_a3"] if k in self.seen)
        base_u5_a4 = sum(1 for k in panels["u5_a4"] if k in self.seen)
        base_proper_gt7 = sum(1 for k in self.proper_keys if k not in panels["raw_sk_7"])
        return {
            "bank_size_frozen": bank_before,
            "frozen_attempts": self.attempts - att_before,
            "frozen_duplicates": self.duplicates - dup_before,
            "frozen_abstains": self.abstains - abs_before,
            "frozen_exec_allocs": self.exec_allocs - exec_before,
            "frozen_prim_steps": self.prim_steps - ps_before,
            "frozen_macro_steps": self.macro_steps - ms_before,
            "frozen_wall_sec": round(dw, 4),
            "frozen_cpu_sec": round(dc, 4),
            "frozen_new_distinct": len(frozen_new),
            "frozen_new_u_hard": new_u_hard,
            "frozen_new_u5_a3": new_u5_a3,
            "frozen_new_u5_a4": new_u5_a4,
            "frozen_new_proper_beyond_sk7": new_proper_gt7,
            "frozen_new_rel_proper_ge6": new_rel_ge6,
            "union_distinct": len(self.seen) + len(frozen_new),
            "union_u_hard": base_u_hard + new_u_hard,
            "union_u5_a3": base_u5_a3 + new_u5_a3,
            "union_u5_a4": base_u5_a4 + new_u5_a4,
            "union_proper_beyond_sk7": base_proper_gt7 + new_proper_gt7,
            "union_rel_proper_ge6": len(self.rel_proper_ge6) + new_rel_ge6,
            "total_exec_allocs_after_frozen": self.exec_allocs,
        }

    def _ancestry_cw_metrics(self, root_eid):
        """Return (cw_dag_edges, cw_distinct_windows) for root_eid's constructive ancestry DAG."""
        visited = set()
        stack = [root_eid]
        edges = set()
        wins = set()
        while stack:
            cid = stack.pop()
            if cid in visited:
                continue
            visited.add(cid)
            ce = self.bank[cid]
            if ce.window > 0:
                wins.add(ce.window)
            if ce.left_id < 0:
                continue
            for pid in (ce.left_id, ce.right_id):
                pe = self.bank[pid]
                if 0 < pe.window < ce.window:
                    edges.add((pid, cid))
                stack.append(pid)
        return len(edges), len(wins)

    def snapshot(self, window_idx, panels):
        keys = self.seen
        u_core = sum(1 for k in panels["u_core"] if k in keys)
        u_ext = sum(1 for k in panels["u_ext"] if k in keys)
        u_hard = sum(1 for k in panels["u_hard"] if k in keys)
        u5_a3 = sum(1 for k in panels["u5_a3"] if k in keys)
        u5_a4 = sum(1 for k in panels["u5_a4"] if k in keys)
        proper_beyond_7 = sum(1 for k in self.proper_keys if k not in panels["raw_sk_7"])
        hard_entries = [self.bank[keys[k]] for k in panels["u_hard"] if k in keys]
        max_cw_chain_hard = max((e.cw_chain_depth for e in hard_entries), default=0)
        cw_pairs = [self._ancestry_cw_metrics(e.eid) for e in hard_entries]
        max_cw_dag_hard = max((p[0] for p in cw_pairs), default=0)
        max_cw_wins_hard = max((p[1] for p in cw_pairs), default=0)
        max_depth_hard = max((e.dag_depth for e in hard_entries), default=0)
        dup_rate = round(self.duplicates / self.attempts, 4) if self.attempts else 0.0
        abs_rate = round(self.abstains / self.attempts, 4) if self.attempts else 0.0
        out = {
            "window": window_idx,
            "attempts": self.attempts,
            "admitted": self.admitted,
            "duplicates": self.duplicates,
            "duplicate_rate": dup_rate,
            "abstains": self.abstains,
            "abstain_rate": abs_rate,
            "abstain_reasons": dict(self.abstain_reasons),
            "prim_steps": self.prim_steps,
            "macro_steps": self.macro_steps,
            "steps": self.prim_steps + self.macro_steps,
            "eval_allocs": self.eval_allocs,
            "canon_allocs": self.canon_allocs,
            "exec_allocs": self.exec_allocs,
            "retention_nodes": self.retention_nodes,
            "total_allocs_incl_retention": self.exec_allocs + self.retention_nodes,
            "budget_used": self.budget_used,
            "sched_ops": self.sched.sched_ops,
            "wall_sec": round(self.wall_sec, 4),
            "cpu_sec": round(self.cpu_sec, 4),
            "distinct_total": len(keys),
            "distinct_proper": len(self.proper_keys),
            "proper_beyond_sk7": proper_beyond_7,
            "rel_proper_ge6": len(self.rel_proper_ge6),
            "irrelevant_admitted_fraction": (
                round(self.irrelevant_admitted / self.admitted, 4) if self.admitted else 0.0
            ),
            "u_core": u_core,
            "u_ext": u_ext,
            "u_hard": u_hard,
            "u5_a3": u5_a3,
            "u5_a4": u5_a4,
            "max_dag_depth": max(e.dag_depth for e in self.bank),
            "max_dag_size": max(e.dag_size for e in self.bank),
            "max_cw_chain_depth": max(e.cw_chain_depth for e in self.bank),
            "max_hard_dag_depth": max_depth_hard,
            "max_hard_cw_chain_depth": max_cw_chain_hard,
            "max_hard_cw_dag_edges": max_cw_dag_hard,
            "max_hard_cw_distinct_windows": max_cw_wins_hard,
            "max_prim_leaves": max(e.prim_leaves for e in self.bank),
            "max_dl": max(e.dl for e in self.bank),
        }
        if isinstance(self.sched, BucketPairScheduler):
            out["max_sum_touched"] = self.sched.max_sum_touched
            out["min_incomplete_sum"] = self.sched.min_incomplete_sum()
        return out

    def serialized_bytes(self):
        if self.compiled_exec and self.compiled_canon:
            payload = [[e.raw_arity, expr_to_json(e.raw_body), e.arity, expr_to_json(e.canon_body)] for e in self.bank]
        elif self.compiled_exec:
            payload = [[e.raw_arity, expr_to_json(e.raw_body)] for e in self.bank]
        else:
            payload = [[e.left_id, e.right_id] for e in self.bank]
        return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    def export_proof_dag(self, target_keys):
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
            nonprim = (e.anc_mask & ~3).bit_count()
            reuse_ratio = round((e.prim_leaves - 1) / nonprim, 4) if nonprim > 0 else 1.0
            out.append({
                "id": e.eid,
                "left": e.left_id,
                "right": e.right_id,
                "window": e.window,
                "dag_depth": e.dag_depth,
                "dag_size": e.dag_size,
                "cw_chain_depth": e.cw_chain_depth,
                "prim_leaves": e.prim_leaves,
                "internal_reuse_ratio": reuse_ratio,
                "arity": e.arity,
                "raw_arity": e.raw_arity,
                "raw_body": expr_to_json(e.raw_body) if e.raw_body is not None else None,
                "canon_body": expr_to_json(e.canon_body),
                "dl": e.dl,
            })
        return out


def _sorted_keys_json(keys):
    return sorted(
        (expr_to_json((k[0], k[1])) for k in keys),
        key=lambda x: json.dumps(x, separators=(",", ":")),
    )


def run_prim_bfs(window_allocs, windows, limits, panels, extra_allocs=0):
    w0 = time.perf_counter()
    c0 = time.process_time()
    by_leaves = {1: ["K", "S"]}
    seen = {}
    proper_keys = set()
    rel_proper_ge6 = set()
    attempts = 0
    abstains = 0
    abstain_reasons = {r: 0 for r in ABSTAIN_REASONS}
    prim_steps = 0
    eval_allocs = 0
    canon_allocs = 0
    snaps = []

    for sym in ("K", "S"):
        ok, _rsn, ca, _rp, cb, _ps, _ms, _ea, _cal = eval_demand(sym, **limits)
        assert ok
        seen[(ca, cb)] = 1
        if is_proper_canon(cb):
            proper_keys.add((ca, cb))

    def make_snap(w_idx, max_leaf):
        adm = len(seen) - 2
        dup = attempts - abstains - adm
        return {
            "window": w_idx,
            "max_leaf_reached": max_leaf,
            "attempts": attempts,
            "admitted": adm,
            "duplicates": dup,
            "duplicate_rate": round(dup / attempts, 4) if attempts else 0.0,
            "abstains": abstains,
            "abstain_rate": round(abstains / attempts, 4) if attempts else 0.0,
            "abstain_reasons": dict(abstain_reasons),
            "prim_steps": prim_steps,
            "macro_steps": 0,
            "steps": prim_steps,
            "eval_allocs": eval_allocs,
            "canon_allocs": canon_allocs,
            "exec_allocs": eval_allocs + canon_allocs,
            "retention_nodes": 0,
            "wall_sec": round(time.perf_counter() - w0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_total": len(seen),
            "distinct_proper": len(proper_keys),
            "proper_beyond_sk7": sum(1 for k in proper_keys if k not in panels["raw_sk_7"]),
            "rel_proper_ge6": len(rel_proper_ge6),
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
                    ok, rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(t, **limits)
                    prim_steps += ps
                    eval_allocs += ea
                    canon_allocs += cal
                    if not ok:
                        abstains += 1
                        abstain_reasons[rsn] = abstain_reasons.get(rsn, 0) + 1
                    else:
                        key = (ca, cb)
                        if key not in seen:
                            seen[key] = n
                            if is_proper_canon(cb):
                                proper_keys.add(key)
                                if is_relevant_entry(ca, cb) and proper_leaves(cb) >= 6:
                                    rel_proper_ge6.add(key)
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
        "u_hard_keys": _sorted_keys_json(k for k in panels["u_hard"] if k in main_seen),
    }, main_seen


def run_prim_bfs_wall(wall_limit_sec, limits, panels, chunk=64):
    w0 = time.perf_counter()
    c0 = time.process_time()
    by_leaves = {1: ["K", "S"]}
    seen = {}
    for sym in ("K", "S"):
        ok, _rsn, ca, _rp, cb, *_ = eval_demand(sym, **limits)
        assert ok
        seen[(ca, cb)] = 1
    attempts = 0
    abstains = 0
    eval_allocs = 0
    canon_allocs = 0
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
                    ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(t, **limits)
                    eval_allocs += ea
                    canon_allocs += cal
                    if not ok:
                        abstains += 1
                    else:
                        seen.setdefault((ca, cb), n)
                    if (attempts & (chunk - 1)) == 0 and (time.perf_counter() - w0) >= wall_limit_sec:
                        done = True
                        break
                if done:
                    break
            if done:
                break
        by_leaves[n] = cur
        n += 1
    return {
        "arm": "PRIM_BFS",
        "attempts": attempts,
        "abstains": abstains,
        "exec_allocs": eval_allocs + canon_allocs,
        "wall_sec": round(time.perf_counter() - w0, 4),
        "cpu_sec": round(time.process_time() - c0, 4),
        "distinct_total": len(seen),
        "u_hard": sum(1 for k in panels["u_hard"] if k in seen),
        "u5_a4": sum(1 for k in panels["u5_a4"] if k in seen),
        "max_leaf_reached": n - 1,
    }


def _random_sk_tree(rng, leaves):
    if leaves == 1:
        return "K" if rng.random() < 0.5 else "S"
    l = rng.randint(1, leaves - 1)
    return (_random_sk_tree(rng, l), _random_sk_tree(rng, leaves - l))


def run_prim_sample(seed, window_allocs, windows, limits, panels, min_l=2, max_l=16):
    rng = Random(seed)
    w0 = time.perf_counter()
    c0 = time.process_time()
    seen = {}
    proper_keys = set()
    rel_proper_ge6 = set()
    for sym in ("K", "S"):
        ok, _rsn, ca, _rp, cb, *_ = eval_demand(sym, **limits)
        assert ok
        seen[(ca, cb)] = 1
        if is_proper_canon(cb):
            proper_keys.add((ca, cb))
    attempts = 0
    abstains = 0
    abstain_reasons = {r: 0 for r in ABSTAIN_REASONS}
    prim_steps = 0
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
            ok, rsn, ca, _rp, cb, ps, _ms, ea, cal = eval_demand(t, **limits)
            prim_steps += ps
            eval_allocs += ea
            canon_allocs += cal
            if not ok:
                abstains += 1
                abstain_reasons[rsn] = abstain_reasons.get(rsn, 0) + 1
            else:
                key = (ca, cb)
                if key not in seen:
                    seen[key] = sz
                    if is_proper_canon(cb):
                        proper_keys.add(key)
                        if is_relevant_entry(ca, cb) and proper_leaves(cb) >= 6:
                            rel_proper_ge6.add(key)
        adm = len(seen) - 2
        dup = attempts - abstains - adm
        snaps.append({
            "window": w,
            "attempts": attempts,
            "admitted": adm,
            "duplicates": dup,
            "duplicate_rate": round(dup / attempts, 4) if attempts else 0.0,
            "abstains": abstains,
            "abstain_rate": round(abstains / attempts, 4) if attempts else 0.0,
            "abstain_reasons": dict(abstain_reasons),
            "prim_steps": prim_steps,
            "macro_steps": 0,
            "steps": prim_steps,
            "eval_allocs": eval_allocs,
            "canon_allocs": canon_allocs,
            "exec_allocs": eval_allocs + canon_allocs,
            "retention_nodes": 0,
            "wall_sec": round(time.perf_counter() - w0, 4),
            "cpu_sec": round(time.process_time() - c0, 4),
            "distinct_total": len(seen),
            "distinct_proper": len(proper_keys),
            "proper_beyond_sk7": sum(1 for k in proper_keys if k not in panels["raw_sk_7"]),
            "rel_proper_ge6": len(rel_proper_ge6),
            "u_core": sum(1 for k in panels["u_core"] if k in seen),
            "u_ext": sum(1 for k in panels["u_ext"] if k in seen),
            "u_hard": sum(1 for k in panels["u_hard"] if k in seen),
            "u5_a3": sum(1 for k in panels["u5_a3"] if k in seen),
            "u5_a4": sum(1 for k in panels["u5_a4"] if k in seen),
        })
    return {"arm": "PRIM_SAMPLE", "seed": seed, "windows": snaps, "final": snaps[-1]}


def run_learner_arm(
    name,
    compiled_exec,
    compiled_canon,
    policy,
    window_allocs,
    windows,
    limits,
    panels,
    seed=None,
    frozen_extra_allocs=0,
    export_hard_dag=False,
    rand_key_min=2,
    rand_key_max=40,
    charge_retention=False,
    keep_learner=False,
):
    lr = SKLearner(
        compiled_exec=compiled_exec,
        compiled_canon=compiled_canon,
        policy=policy,
        limits=limits,
        seed=seed,
        rand_key_min=rand_key_min,
        rand_key_max=rand_key_max,
        charge_retention=charge_retention,
    )
    snaps = []
    for w in range(1, windows + 1):
        lr.run_until_budget(w * window_allocs, window_idx=w)
        snaps.append(lr.snapshot(w, panels))
    lib_bytes = lr.serialized_bytes()
    rec = {
        "arm": name,
        "compiled_exec": compiled_exec,
        "compiled_canon": compiled_canon,
        "charge_retention": charge_retention,
        "policy": policy,
        "seed": seed,
        "windows": snaps,
        "final": snaps[-1],
        "library_bytes": lib_bytes,
    }
    if export_hard_dag:
        rec["u_hard_proof_dag"] = lr.export_proof_dag(panels["u_hard"])
        rec["u_hard_keys"] = _sorted_keys_json(k for k in panels["u_hard"] if k in lr.seen)
    if frozen_extra_allocs > 0:
        rec["frozen_transfer"] = lr.run_frozen_transfer(frozen_extra_allocs, panels)
    return rec, (lr if keep_learner else None)


def run_reset_arm(name, policy, seed, window_allocs, windows, limits, panels):
    union_seen = set()
    union_proper = set()
    union_rel_ge6 = set()
    total_attempts = 0
    total_duplicates = 0
    total_abstains = 0
    total_ps = 0
    total_ms = 0
    total_eval = 0
    total_canon = 0
    total_ret = 0
    total_wall = 0.0
    total_cpu = 0.0
    snaps = []
    for w in range(1, windows + 1):
        sub_seed = seed * 1009 + w
        lr = SKLearner(
            compiled_exec=True, compiled_canon=True, policy=policy, limits=limits, seed=sub_seed
        )
        lr.run_until_budget(window_allocs, window_idx=1)
        union_seen.update(lr.seen.keys())
        union_proper.update(lr.proper_keys)
        union_rel_ge6.update(lr.rel_proper_ge6)
        total_attempts += lr.attempts
        total_duplicates += lr.duplicates
        total_abstains += lr.abstains
        total_ps += lr.prim_steps
        total_ms += lr.macro_steps
        total_eval += lr.eval_allocs
        total_canon += lr.canon_allocs
        total_ret += lr.retention_nodes
        total_wall += lr.wall_sec
        total_cpu += lr.cpu_sec
        snaps.append({
            "window": w,
            "attempts": total_attempts,
            "duplicates": total_duplicates,
            "abstains": total_abstains,
            "prim_steps": total_ps,
            "macro_steps": total_ms,
            "steps": total_ps + total_ms,
            "eval_allocs": total_eval,
            "canon_allocs": total_canon,
            "exec_allocs": total_eval + total_canon,
            "retention_nodes": total_ret,
            "wall_sec": round(total_wall, 4),
            "cpu_sec": round(total_cpu, 4),
            "distinct_total": len(union_seen),
            "distinct_proper": len(union_proper),
            "proper_beyond_sk7": sum(1 for k in union_proper if k not in panels["raw_sk_7"]),
            "rel_proper_ge6": len(union_rel_ge6),
            "u_core": sum(1 for k in panels["u_core"] if k in union_seen),
            "u_ext": sum(1 for k in panels["u_ext"] if k in union_seen),
            "u_hard": sum(1 for k in panels["u_hard"] if k in union_seen),
            "u5_a3": sum(1 for k in panels["u5_a3"] if k in union_seen),
            "u5_a4": sum(1 for k in panels["u5_a4"] if k in union_seen),
        })
    return {"arm": name, "policy": policy, "seed": seed, "windows": snaps, "final": snaps[-1]}


def run_wall_matched_benchmark(seeds, wall_sec, limits, panels):
    """Balanced cyclic-order interleaved fixed perf_counter benchmark."""
    specs = [
        ("PRIM_BFS", None, None, None),
        ("LITERAL_PRIMSIZE", False, False, "primsize"),
        ("COMPILED_PRIMSIZE", True, True, "primsize"),
        ("LITERAL_DAGSIZE", False, False, "dagsize"),
        ("COMPILED_DAGSIZE", True, True, "dagsize"),
    ]
    by_arm = {s[0]: [] for s in specs}
    order_log = []
    for idx, seed in enumerate(seeds):
        rot = specs[idx % len(specs):] + specs[:idx % len(specs)]
        order_log.append({"seed": seed, "order": [s[0] for s in rot]})
        for name, ce, cc, pol in rot:
            if name == "PRIM_BFS":
                r = run_prim_bfs_wall(wall_sec, limits, panels)
                r["seed_slot"] = seed
                by_arm[name].append(r)
            else:
                lr = SKLearner(ce, cc, pol, limits, seed=seed)
                lr.run_for_wall(wall_sec, window_idx=1)
                by_arm[name].append({
                    "arm": name,
                    "seed": seed,
                    "attempts": lr.attempts,
                    "admitted": lr.admitted,
                    "abstains": lr.abstains,
                    "exec_allocs": lr.exec_allocs,
                    "wall_sec": round(lr.wall_sec, 4),
                    "cpu_sec": round(lr.cpu_sec, 4),
                    "distinct_total": len(lr.seen),
                    "u_hard": sum(1 for k in panels["u_hard"] if k in lr.seen),
                    "u5_a4": sum(1 for k in panels["u5_a4"] if k in lr.seen),
                    "max_prim_leaves": max(e.prim_leaves for e in lr.bank),
                    "max_dag_size": max(e.dag_size for e in lr.bank),
                })
    return {"wall_budget_sec": wall_sec, "orders": order_log, "arms": by_arm}


def build_panels(limits):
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


def _avg_ranks(vals):
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg
        i = j
    return ranks


def spearman_rho(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def compute_stepping_stone_profile(learner, panels):
    hard_entries = [learner.bank[learner.seen[k]] for k in panels["u_hard"] if k in learner.seen]
    if not hard_entries:
        return {"u_hard_count": 0, "with_strict_dl_barrier": 0, "fraction_with_dl_barrier": 0.0}
    with_barrier = 0
    above_s = 0
    humps = []
    peak_pair_dls = []
    for h in hard_entries:
        m = h.anc_mask & ~3
        max_anc_dl = 0
        max_pair_dl = 0
        while m:
            lsb = m & -m
            aid = lsb.bit_length() - 1
            m ^= lsb
            ae = learner.bank[aid]
            if aid != h.eid and ae.dl > max_anc_dl:
                max_anc_dl = ae.dl
            if ae.left_id >= 0:
                pdl = learner.bank[ae.left_id].dl + learner.bank[ae.right_id].dl
                if pdl > max_pair_dl:
                    max_pair_dl = pdl
        hump = max_anc_dl - h.dl
        humps.append(hump)
        peak_pair_dls.append(max_pair_dl)
        if max_anc_dl > h.dl:
            with_barrier += 1
        if max_anc_dl > 10:
            above_s += 1
    return {
        "u_hard_count": len(hard_entries),
        "with_strict_dl_barrier": with_barrier,
        "fraction_with_dl_barrier": round(with_barrier / len(hard_entries), 4),
        "with_ancestor_dl_gt_S_10": above_s,
        "fraction_ancestor_dl_gt_S_10": round(above_s / len(hard_entries), 4),
        "hump_min": min(humps),
        "hump_median": statistics.median(humps),
        "hump_max": max(humps),
        "peak_pair_dl_min": min(peak_pair_dls),
        "peak_pair_dl_median": statistics.median(peak_pair_dls),
        "peak_pair_dl_max": max(peak_pair_dls),
    }


def compute_future_utility_diagnostic(learner, panels):
    """D2: Immediate costs vs actual Windows 4..6 downstream descendant counts for Windows 1..3 entries."""
    early = [e for e in learner.bank if 1 <= e.window <= 3]
    late = [e for e in learner.bank if 4 <= e.window <= 6]
    early_ids = {e.eid for e in early}
    desc_all = {eid: 0 for eid in early_ids}
    desc_hard = {eid: 0 for eid in early_ids}
    desc_u5 = {eid: 0 for eid in early_ids}
    for d in late:
        dk = (d.arity, d.canon_body)
        is_h = dk in panels["u_hard"]
        is_5 = dk in panels["u5_a4"]
        m = d.anc_mask & ~3
        while m:
            lsb = m & -m
            pid = lsb.bit_length() - 1
            m ^= lsb
            if pid in early_ids:
                desc_all[pid] += 1
                if is_h:
                    desc_hard[pid] += 1
                if is_5:
                    desc_u5[pid] += 1
    dls = [e.dl for e in early]
    pls = [e.prim_leaves for e in early]
    dss = [e.dag_size for e in early]
    y_all = [desc_all[e.eid] for e in early]
    y_hard = [desc_hard[e.eid] for e in early]
    y_u5 = [desc_u5[e.eid] for e in early]
    top_hard = sorted(early, key=lambda e: (-desc_hard[e.eid], -desc_all[e.eid], e.eid))[:10]
    nonprim = [e for e in learner.bank if e.window > 0]
    return {
        "early_w1_w3_count": len(early),
        "late_w4_w6_count": len(late),
        "early_irrelevant_fraction": (
            round(sum(1 for e in early if not e.is_relevant) / len(early), 4) if early else 0.0
        ),
        "all_irrelevant_fraction": (
            round(sum(1 for e in nonprim if not e.is_relevant) / len(nonprim), 4) if nonprim else 0.0
        ),
        "early_with_any_late_desc": sum(1 for v in y_all if v > 0),
        "early_with_late_u_hard_desc": sum(1 for v in y_hard if v > 0),
        "spearman_dl_vs_desc_all": spearman_rho(dls, y_all),
        "spearman_dl_vs_desc_u_hard": spearman_rho(dls, y_hard),
        "spearman_dl_vs_desc_u5": spearman_rho(dls, y_u5),
        "spearman_prim_leaves_vs_desc_all": spearman_rho(pls, y_all),
        "spearman_prim_leaves_vs_desc_u_hard": spearman_rho(pls, y_hard),
        "spearman_dag_size_vs_desc_all": spearman_rho(dss, y_all),
        "spearman_dag_size_vs_desc_u_hard": spearman_rho(dss, y_hard),
        "top_early_by_late_u_hard": [
            {
                "eid": e.eid,
                "window": e.window,
                "dl": e.dl,
                "prim_leaves": e.prim_leaves,
                "dag_size": e.dag_size,
                "arity": e.arity,
                "is_proper": e.is_proper,
                "is_relevant": e.is_relevant,
                "desc_late_all": desc_all[e.eid],
                "desc_late_u_hard": desc_hard[e.eid],
                "desc_late_u5": desc_u5[e.eid],
            }
            for e in top_hard
        ],
    }


def compute_ancestry_independence(learner, panels):
    """D5: Structural independence and internal DAG sharing profile."""
    hard = [learner.bank[learner.seen[k]] for k in panels["u_hard"] if k in learner.seen]
    n = len(hard)
    parent_set = set()
    dir_edges = 0
    for i in range(n):
        hi = hard[i]
        for j in range(n):
            if i == j:
                continue
            if (hard[j].anc_mask >> hi.eid) & 1:
                parent_set.add(hi.eid)
                dir_edges += 1
    parent_uf = list(range(n))

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    jaccards = []
    for i in range(n):
        ai = hard[i].anc_mask & ~3
        for j in range(i + 1, n):
            aj = hard[j].anc_mask & ~3
            inter = (ai & aj).bit_count()
            uni = (ai | aj).bit_count()
            jaccards.append(inter / uni if uni else 0.0)
            if inter > 0:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent_uf[ri] = rj
    comps = len({find(i) for i in range(n)}) if n else 0

    def reuse_summary(entries):
        ratios = []
        for e in entries:
            np_cnt = (e.anc_mask & ~3).bit_count()
            if np_cnt > 0:
                ratios.append((e.prim_leaves - 1) / np_cnt)
        if not ratios:
            return {"count": 0, "gt_1_count": 0}
        return {
            "count": len(ratios),
            "gt_1_count": sum(1 for r in ratios if r > 1.0),
            "gt_1_fraction": round(sum(1 for r in ratios if r > 1.0) / len(ratios), 4),
            "min": round(min(ratios), 4),
            "median": round(statistics.median(ratios), 4),
            "mean": round(sum(ratios) / len(ratios), 4),
            "max": round(max(ratios), 4),
        }

    cw_chains = [e.cw_chain_depth for e in hard]
    cw_dag_list = []
    cw_win_list = []
    for e in hard:
        ed, wi = learner._ancestry_cw_metrics(e.eid)
        cw_dag_list.append(ed)
        cw_win_list.append(wi)
    return {
        "u_hard_count": n,
        "u_hard_parent_count": len(parent_set),
        "u_hard_directed_edges": dir_edges,
        "connected_components_excl_ks": comps,
        "mean_pairwise_jaccard_excl_ks": round(sum(jaccards) / len(jaccards), 4) if jaccards else None,
        "cw_chain_depth_dist": {str(k): cw_chains.count(k) for k in sorted(set(cw_chains))},
        "cw_dag_edges_max": max(cw_dag_list, default=0),
        "cw_distinct_windows_max": max(cw_win_list, default=0),
        "internal_reuse_u_hard": reuse_summary(hard),
        "internal_reuse_all_nonprim": reuse_summary([e for e in learner.bank if e.window > 0]),
    }


def _ground_reduce_closed(term, max_steps=200, max_allocs=600, max_visits=2400):
    """Concrete ground SK reduction (no symbolic variables). Returns (ok, steps, norm_term)."""
    steps = 0
    allocs = 0
    visits = 0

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
            if steps >= max_steps:
                return None, False
            steps += 1
            res = spine[-1]
            for a in reversed(spine[:-2]):
                allocs += 1
                if allocs > max_allocs:
                    return None, False
                res = (res, a)
            return res, True
        if h == "S" and n >= 3:
            if steps >= max_steps:
                return None, False
            steps += 1
            x, y, z = spine[-1], spine[-2], spine[-3]
            allocs += 3
            if allocs > max_allocs:
                return None, False
            res = ((x, z), (y, z))
            for a in reversed(spine[:-3]):
                allocs += 1
                if allocs > max_allocs:
                    return None, False
                res = (res, a)
            return res, True
        return t, False

    def norm(t):
        nonlocal visits
        visits += 1
        if visits > max_visits:
            return None
        while True:
            if allocs > max_allocs or visits > max_visits:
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
        return False, steps, None
    return True, steps, res


def run_d3_saturated_aliasing(learner, panels, limits):
    """D3: Arity-saturating concrete closed-term ground probing (fixes FKC-029 Deviation 8)."""
    by_l = {1: ["K", "S"]}
    probe_pool = []
    probe_seen = set()
    raw_proper = {}
    for sym in ("K", "S"):
        ok, _r, ca, _rp, cb, *_ = eval_demand(sym, **limits)
        if ok:
            probe_seen.add((ca, cb))
            probe_pool.append(sym)
            if is_proper_canon(cb):
                raw_proper[(ca, cb)] = sym
    for n in range(2, 7):
        cur = []
        for l in range(1, n):
            for lt in by_l[l]:
                for rt in by_l[n - l]:
                    t = (lt, rt)
                    cur.append(t)
                    ok, _r, ca, _rp, cb, *_ = eval_demand(t, **limits)
                    if not ok:
                        continue
                    key = (ca, cb)
                    if n <= 4 and key not in probe_seen:
                        probe_seen.add(key)
                        probe_pool.append(t)
                    if is_proper_canon(cb) and key not in raw_proper:
                        raw_proper[key] = t
        by_l[n] = cur

    # Take first 16 distinct canonical closed SK terms from RawSK_{<=4} (pure syntactic order)
    pool16 = probe_pool[:16]
    rng = Random(30999)
    max_tuples = 32
    tuples = [tuple(pool16[rng.randrange(len(pool16))] for _ in range(6)) for _ in range(max_tuples)]

    def eval_set(items, label):
        rows = []
        # Precompute all 32 saturated probe outcomes once per item
        outcomes = []
        for key, term in items:
            arity = key[0]
            outs = []
            for tup in tuples:
                app = term
                for j in range(arity):
                    app = (app, tup[j])
                ok, st, nf = _ground_reduce_closed(app, max_steps=200, max_allocs=600, max_visits=2400)
                outs.append((ok, st, nf if ok else "TIMEOUT"))
            outcomes.append((key, outs))
        for k_bank in (4, 8, 16, 32):
            sigs = {}
            total_cells = 0
            timeout_cells = 0
            reduced_cells = 0
            stuck_cells = 0
            for key, outs in outcomes:
                sl = outs[:k_bank]
                for ok, st, _val in sl:
                    total_cells += 1
                    if not ok:
                        timeout_cells += 1
                    elif st > 0:
                        reduced_cells += 1
                    else:
                        stuck_cells += 1
                sig = tuple(val for _ok, _st, val in sl)
                sigs.setdefault(sig, []).append(key)
            coll_buckets = [v for v in sigs.values() if len(v) > 1]
            examples = []
            for b in coll_buckets[:3]:
                examples.append([expr_to_json((k[0], k[1])) for k in b[:2]])
            rows.append({
                "probe_tuples": k_bank,
                "distinct_proper_tested": len(items),
                "distinct_signatures": len(sigs),
                "colliding_buckets": len(coll_buckets),
                "false_collisions": sum(len(b) - 1 for b in coll_buckets),
                "total_cells": total_cells,
                "reduced_cells": reduced_cells,
                "stuck_cells": stuck_cells,
                "timeout_cells": timeout_cells,
                "example_collisions": examples,
            })
        return {"set": label, "items": len(items), "probe_pool_size": len(pool16), "banks": rows}

    raw6_items = sorted(raw_proper.items(), key=lambda kv: json.dumps(expr_to_json(kv[0]), separators=(",", ":")))
    union_map = dict(raw_proper)
    for k in panels["u_hard"]:
        if k in learner.seen and k not in union_map:
            union_map[k] = learner.bank[learner.seen[k]].unfolded_term
    union_items = sorted(union_map.items(), key=lambda kv: json.dumps(expr_to_json(kv[0]), separators=(",", ":")))
    return {
        "raw_sk_le6_proper": eval_set(raw6_items, "RawSK_le6_proper"),
        "raw_sk_le6_plus_u_hard": eval_set(union_items, "RawSK_le6_plus_COMPILED_PRIMSIZE_u_hard"),
    }


def run_d4_asymmetry_and_scaling(learner, prim_bfs_seen, panels, limits, total_budget, rep_timing=5):
    """D4 + H6 proof DAG replay, cold BFS recovery, symmetric compiled vs raw unfolded eval, and self-comp."""
    u_hard_found = sorted(
        (k for k in panels["u_hard"] if k in learner.seen),
        key=lambda k: json.dumps(expr_to_json(k), separators=(",", ":")),
    )
    sub_dag = learner.export_proof_dag(u_hard_found)
    id_map = {}
    replay_rules = []
    replay_crules = []
    replay_cldepths = []
    verify_allocs = 0
    verify_steps = 0
    for node in sub_dag:
        old_id = node["id"]
        if node["left"] < 0:
            sym = "K" if old_id == 0 else "S"
            ok, _r, ca, (ra, rb), cb, ps, ms, ea, cal = eval_demand(sym, need_raw=True, **limits)
            assert ok
        else:
            li = id_map[node["left"]]
            ri = id_map[node["right"]]
            ok, _r, ca, (ra, rb), cb, ps, ms, ea, cal = eval_demand(
                (("D", li), ("D", ri)),
                rules=replay_rules,
                canon_rules=replay_crules,
                canon_ldepths=replay_cldepths,
                need_raw=True,
                **limits,
            )
            assert ok
            verify_allocs += 1 + ea + cal
            verify_steps += ps + ms
        id_map[old_id] = len(replay_rules)
        replay_rules.append((ra, rb))
        replay_crules.append((ca, cb))
        replay_cldepths.append(lambda_depth(cb))

    recovered_by_bfs = sum(1 for k in u_hard_found if k in prim_bfs_seen)
    hard_eids = [learner.seen[k] for k in u_hard_found]
    raw_limits = dict(limits, max_steps=10000, max_allocs=40000, max_visits=160000)

    def bench_pair_list(pairs_compiled, pairs_raw):
        def run_c():
            sa = ss = nok = nto = 0
            for t in pairs_compiled:
                ok, _r, _ca, _rp, _cb, ps, ms, ea, cal = eval_demand(
                    t,
                    rules=learner.rules,
                    canon_rules=learner.canon_rules,
                    canon_ldepths=learner.canon_ldepths,
                    **limits,
                )
                if ok:
                    nok += 1
                    sa += 1 + ea + cal
                    ss += ps + ms
                else:
                    nto += 1
            return sa, ss, nok, nto

        def run_r():
            sa = ss = nok = nto = 0
            for t in pairs_raw:
                ok, _r, _ca, _rp, _cb, ps, ms, ea, cal = eval_demand(t, **raw_limits)
                if ok:
                    nok += 1
                    sa += 1 + ea + cal
                    ss += ps + ms
                else:
                    nto += 1
            return sa, ss, nok, nto

        ct, rt = [], []
        cs = rs = (0, 0, 0, 0)
        for rep in range(rep_timing):
            if rep % 2 == 0:
                t0 = time.perf_counter()
                cs = run_c()
                ct.append(round((time.perf_counter() - t0) * 1000.0, 3))
                t0 = time.perf_counter()
                rs = run_r()
                rt.append(round((time.perf_counter() - t0) * 1000.0, 3))
            else:
                t0 = time.perf_counter()
                rs = run_r()
                rt.append(round((time.perf_counter() - t0) * 1000.0, 3))
                t0 = time.perf_counter()
                cs = run_c()
                ct.append(round((time.perf_counter() - t0) * 1000.0, 3))

        # Matched-ok comparison (only entries where BOTH compiled and raw terminated)
        m_ca = m_cs = m_ra = m_rs = m_cnt = 0
        for tc, tr in zip(pairs_compiled, pairs_raw):
            okc, _r1, _a1, _p1, _b1, psc, msc, eac, calc = eval_demand(
                tc, rules=learner.rules, canon_rules=learner.canon_rules,
                canon_ldepths=learner.canon_ldepths, **limits,
            )
            okr, _r2, _a2, _p2, _b2, psr, msr, ear, calr = eval_demand(tr, **raw_limits)
            if okc and okr:
                m_cnt += 1
                m_ca += 1 + eac + calc
                m_cs += psc + msc
                m_ra += 1 + ear + calr
                m_rs += psr + msr
        return {
            "count_tested": len(pairs_compiled),
            "compiled_ok": cs[2],
            "compiled_abstain": cs[3],
            "compiled_allocs": cs[0],
            "compiled_steps": cs[1],
            "compiled_ms": ct,
            "compiled_median_ms": round(statistics.median(ct), 3),
            "raw_ok": rs[2],
            "raw_timeout_40k": rs[3],
            "raw_allocs": rs[0],
            "raw_steps": rs[1],
            "raw_ms": rt,
            "raw_median_ms": round(statistics.median(rt), 3),
            "both_ok_count": m_cnt,
            "both_ok_compiled_allocs": m_ca,
            "both_ok_raw_allocs": m_ra,
            "both_ok_alloc_speedup": round(m_ra / m_ca, 2) if m_ca else None,
            "both_ok_step_speedup": round(m_rs / m_cs, 2) if m_cs else None,
            "symmetric_pair_alloc_note": "Both compiled and raw include +1 allocation for outer pair formation.",
        }

    direct_c = [(("D", learner.bank[eid].left_id), ("D", learner.bank[eid].right_id)) for eid in hard_eids]
    direct_r = [
        (learner.bank[learner.bank[eid].left_id].unfolded_term,
         learner.bank[learner.bank[eid].right_id].unfolded_term)
        for eid in hard_eids
    ]
    self_c = [(("D", eid), ("D", eid)) for eid in hard_eids]
    self_r = [(learner.bank[eid].unfolded_term, learner.bank[eid].unfolded_term) for eid in hard_eids]

    return {
        "u_hard_found": len(u_hard_found),
        "proof_dag_nodes": len(sub_dag),
        "verify_steps": verify_steps,
        "verify_allocs": verify_allocs,
        "verify_alloc_fraction": round(verify_allocs / float(total_budget), 6),
        "recovered_by_cold_prim_bfs": recovered_by_bfs,
        "bfs_recovery_fraction": round(recovered_by_bfs / len(u_hard_found), 4) if u_hard_found else 0.0,
        "direct_eval": bench_pair_list(direct_c, direct_r),
        "self_application_eval": bench_pair_list(self_c, self_r),
    }


def run_d6_classics_eval_only(learners_by_name, prim_bfs_seen, panels):
    """D6: Strictly read-only EVALUATOR-ONLY post-hoc classic combinator inventory."""
    classics = [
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
    rows = []
    totals = {name: 0 for name in learners_by_name}
    totals["PRIM_BFS"] = 0
    for label, key in classics:
        in_bfs = prim_bfs_seen.get(key)
        if in_bfs is not None:
            totals["PRIM_BFS"] += 1
        row = {
            "label": label,
            "min_raw_sk_le7": panels["raw_sk_7"].get(key),
            "prim_bfs_leaf": in_bfs,
            "arms": {},
        }
        for name, lr in learners_by_name.items():
            eid = lr.seen.get(key)
            if eid is not None:
                totals[name] += 1
                e = lr.bank[eid]
                row["arms"][name] = {
                    "found": True,
                    "window": e.window,
                    "dag_depth": e.dag_depth,
                    "dag_size": e.dag_size,
                    "cw_chain_depth": e.cw_chain_depth,
                    "prim_leaves": e.prim_leaves,
                }
            else:
                row["arms"][name] = {"found": False}
        rows.append(row)
    return {"total_classics": len(classics), "counts": totals, "rows": rows}
