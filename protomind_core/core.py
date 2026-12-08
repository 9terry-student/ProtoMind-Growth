"""ProtoMindCore v1.1.0 — Standalone autonomous knowledge expansion Core.

Operates strictly inside pure {S, K} combinatory logic with ZERO imports from
any fkc* research phase and ZERO exposure to evaluator panels or target sets.

Upgrades in v1.1.0:
- Hardened 4-valued verification (`PROVED`, `REFUTED`, `INVALID_EVIDENCE`, `UNRESOLVED`).
- Three first-class exploration policies under strict allocation parity:
  - `survival` (v1.1.0 default): goal-free normalization-survival reinforcement
    (`c_marg + w_stk * c_stk`, zero goal sampling or goal tables).
  - `uniform` (v1.0.0 baseline): fixed uniform legal-action sampling.
  - `hindsight`: goal-conditioned backoff table sampling.
- Cross-period policy retention (`policy_retain=True`, `policy_retain_decay=0.5`,
  sparse pruning `< policy_prune_threshold`) with lossless JSON checkpointing and
  explicit end-of-period partial-batch flush (`flush_final_batch=True`).
- Optional online verified-law feedback (`online_law_feedback=True`, with optional
  `charge_theory_to_budget=True` for strict total-allocation parity) emitting
  independently verifiable contextual `RewriteTrace` records.
- Structured multi-category `cost_ledger` (exec allocs, policy updates/ops/wall,
  verification calls/wall, theory allocs/wall, rewrite attempts/wall, compilation).
"""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import random
import time

from .sk_engine import (
    DEFAULT_LIMITS,
    K_KEY,
    S_KEY,
    check_dag_integrity,
    count_dangling_in_term,
    description_length,
    eval_demand,
    expr_from_json,
    expr_to_json,
    is_intrinsic_relevant_tool,
    key_from_json,
    key_to_json,
)
from .verifier import (
    VerifyStatus,
    classify_law_weak_vs_ext,
    dumps_strict_json,
    expand_dag_to_sk,
    pat_has_primitive_ks,
    pat_vars,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)


def _tuple_to_json(obj):
    if isinstance(obj, tuple):
        return [_tuple_to_json(x) for x in obj]
    return obj


def _json_to_tuple(obj):
    if isinstance(obj, list):
        return tuple(_json_to_tuple(x) for x in obj)
    return obj


@dataclass
class CoreConfig:
    seed: int = 1
    periods: int = 8
    allocs_per_period: int = 75000
    max_consec_cached_eps: int = 20000
    horizon: int = 9
    policy_mode: str = "survival"  # "uniform" | "survival" | "hindsight"
    policy_retain: bool = True
    policy_retain_decay: float = 0.5
    policy_prune_threshold: float = 1e-5
    flush_final_batch: bool = True
    expand: bool = True
    extract_mode: str = "compact_rel"  # "compact_rel" | "random_any" | "none"
    tool_add_schedule: list = field(default_factory=lambda: [8, 6, 4, 4, 2, 2, 2, 0])
    limits: dict = field(default_factory=lambda: dict(DEFAULT_LIMITS))
    hindsight_update_every_eps: int = 128
    hindsight_iter_decay: float = 0.6
    hindsight_epsilon_explore: float = 0.15
    hindsight_backoff_weights: dict = field(
        default_factory=lambda: {
            "marginal": 1.0,
            "stack_sig": 2.0,
            "goal_sig": 3.0,
            "stack_x_goal_sig": 10.0,
            "stack_x_exact_goal": 50.0,
        }
    )
    online_law_feedback: bool = False
    charge_theory_to_budget: bool = False
    law_refresh_periods: list = field(default_factory=lambda: [2, 4, 6])
    online_law_max_tools_2var: int = 12
    online_law_max_tools_3var: int = 8
    online_rewrite_max_steps: int = 3

    def to_dict(self):
        return {
            "seed": int(self.seed),
            "periods": int(self.periods),
            "allocs_per_period": int(self.allocs_per_period),
            "max_consec_cached_eps": int(self.max_consec_cached_eps),
            "horizon": int(self.horizon),
            "policy_mode": str(self.policy_mode),
            "policy_retain": bool(self.policy_retain),
            "policy_retain_decay": float(self.policy_retain_decay),
            "policy_prune_threshold": float(self.policy_prune_threshold),
            "flush_final_batch": bool(self.flush_final_batch),
            "expand": bool(self.expand),
            "extract_mode": str(self.extract_mode),
            "tool_add_schedule": [int(x) for x in self.tool_add_schedule],
            "limits": {k: int(v) for k, v in self.limits.items()},
            "hindsight_update_every_eps": int(self.hindsight_update_every_eps),
            "hindsight_iter_decay": float(self.hindsight_iter_decay),
            "hindsight_epsilon_explore": float(self.hindsight_epsilon_explore),
            "hindsight_backoff_weights": {
                k: float(v) for k, v in self.hindsight_backoff_weights.items()
            },
            "online_law_feedback": bool(self.online_law_feedback),
            "charge_theory_to_budget": bool(self.charge_theory_to_budget),
            "law_refresh_periods": [int(x) for x in self.law_refresh_periods],
            "online_law_max_tools_2var": int(self.online_law_max_tools_2var),
            "online_law_max_tools_3var": int(self.online_law_max_tools_3var),
            "online_rewrite_max_steps": int(self.online_rewrite_max_steps),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _canon_sig(key):
    a, b = key
    top = 0 if isinstance(b, int) else (1 if b[0] == "L" else 2)
    dl_bin = min(7, description_length(a, b) // 3)
    return (min(6, a), top, dl_bin)


def _stack_sig(stk, id_key, rem):
    n = len(stk)
    t0 = _canon_sig(id_key[stk[-1]]) if n >= 1 else None
    t1 = _canon_sig(id_key[stk[-2]]) if n >= 2 else None
    return (min(4, n), t0, t1, min(4, rem))


def _rng_state_to_json(state):
    version, internal, gauss = state
    return [version, list(internal), gauss]


def _rng_state_from_json(obj):
    return (int(obj[0]), tuple(int(x) for x in obj[1]), obj[2])


def _psize(p):
    if isinstance(p, int):
        return 1
    if isinstance(p, list) and p[0] == "V":
        return 1
    return 1 + _psize(p[0]) + _psize(p[1])


def _stable_pat_key(p):
    if isinstance(p, int):
        return (0, p)
    if isinstance(p, list) and p[0] == "V":
        return (1, p[1])
    return (2, _stable_pat_key(p[0]), _stable_pat_key(p[1]))


def _norm_law(lhs, rhs):
    mapping = {}
    nxt = [0]

    def ren(t):
        if isinstance(t, int):
            return t
        if isinstance(t, list) and t[0] == "V":
            v = mapping.get(t[1])
            if v is None:
                v = nxt[0]
                nxt[0] = v + 1
                mapping[t[1]] = v
            return ["V", v]
        return [ren(t[0]), ren(t[1])]

    return ren(lhs), ren(rhs), nxt[0]


def _orient_law(lhs, rhs):
    if lhs == rhs:
        return None
    sl, sr = _psize(lhs), _psize(rhs)
    vl, vr = pat_vars(lhs), pat_vars(rhs)
    if sl > sr and vr.issubset(vl):
        return _norm_law(lhs, rhs)
    if sr > sl and vl.issubset(vr):
        return _norm_law(rhs, lhs)
    if sl == sr and vl == vr:
        kl, kr = _stable_pat_key(lhs), _stable_pat_key(rhs)
        if kl > kr:
            return _norm_law(lhs, rhs)
        if kr > kl:
            return _norm_law(rhs, lhs)
    return None


def _match_pat(pat, term, env):
    if isinstance(pat, int):
        return isinstance(term, int) and pat == term
    if isinstance(pat, list) and pat[0] == "V":
        v = pat[1]
        if v in env:
            return env[v] == term
        env[v] = term
        return True
    if isinstance(term, list) and term[0] != "V":
        return _match_pat(pat[0], term[0], env) and _match_pat(pat[1], term[1], env)
    return False


def _subst_pat_int(pat, env):
    if isinstance(pat, int):
        return pat
    if isinstance(pat, list) and pat[0] == "V":
        return env[pat[1]]
    return [_subst_pat_int(pat[0], env), _subst_pat_int(pat[1], env)]


def _rewrite_once_with_step(term, rules, skip_idx=-1, path=None):
    if path is None:
        path = []
    for i, (lhs, rhs) in enumerate(rules):
        if i == skip_idx:
            continue
        env = {}
        if _match_pat(lhs, term, env):
            new_sub = _subst_pat_int(rhs, env)
            step = {
                "law_idx": i,
                "path": list(path),
                "subst": {str(k): v for k, v in env.items()},
                "direction": "fwd",
            }
            return new_sub, step
    if isinstance(term, list) and term[0] != "V":
        nl, st = _rewrite_once_with_step(term[0], rules, skip_idx, path + [0])
        if st is not None:
            return [nl, term[1]], st
        nr, st = _rewrite_once_with_step(term[1], rules, skip_idx, path + [1])
        if st is not None:
            return [term[0], nr], st
    return term, None


def rewrite_with_trace(term, rules, max_steps=6, skip_idx=-1):
    cur = term
    trace = []
    for _ in range(max_steps):
        nxt, step = _rewrite_once_with_step(cur, rules, skip_idx=skip_idx)
        if step is None:
            break
        cur = nxt
        trace.append(step)
    return cur, trace


def lossless_backward_subsumption(laws, max_steps=6):
    """Prune law i only if remaining laws rewrite lhs_i -> rhs_i within max_steps."""
    active = list(range(len(laws)))
    changed = True
    while changed:
        changed = False
        pairs = [(laws[i]["lhs"], laws[i]["rhs"]) for i in active]
        for pos in range(len(active) - 1, -1, -1):
            lhs_i, rhs_i = pairs[pos]
            out, _ = rewrite_with_trace(lhs_i, pairs, max_steps=max_steps, skip_idx=pos)
            if out == rhs_i:
                active.pop(pos)
                changed = True
                break
    return [laws[i] for i in active]


def _expand_dag_sk_bounded(eid, id_pair, memo, max_leaves=4096):
    if eid in memo:
        return memo[eid]
    if eid == 0:
        memo[0] = ("K", 1)
        return memo[0]
    if eid == 1:
        memo[1] = ("S", 1)
        return memo[1]
    lf, rg = id_pair[eid]
    tl, cl = _expand_dag_sk_bounded(lf, id_pair, memo, max_leaves)
    if tl is None:
        memo[eid] = (None, max_leaves + 1)
        return memo[eid]
    tr, cr = _expand_dag_sk_bounded(rg, id_pair, memo, max_leaves)
    if tr is None or cl + cr > max_leaves:
        memo[eid] = (None, max_leaves + 1)
        return memo[eid]
    memo[eid] = ((tl, tr), cl + cr)
    return memo[eid]


def _random_binary_tree(leaves, rng):
    nodes = list(leaves)
    while len(nodes) > 1:
        i = rng.randrange(len(nodes) - 1)
        nodes[i : i + 2] = [[nodes[i], nodes[i + 1]]]
    return nodes[0]


def _tree_leaf_positions(expr, prefix=None):
    if prefix is None:
        prefix = []
    if isinstance(expr, int):
        return [(prefix, expr)]
    if isinstance(expr, list) and expr[0] != "V":
        return _tree_leaf_positions(expr[0], prefix + [0]) + _tree_leaf_positions(expr[1], prefix + [1])
    return []


def _replace_at(expr, path, val):
    if not path:
        return val
    if path[0] == 0:
        return [_replace_at(expr[0], path[1:], val), expr[1]]
    return [expr[0], _replace_at(expr[1], path[1:], val)]


class ProtoMindCore:
    """Versioned standalone autonomous knowledge expansion Core (v1.1.0)."""

    VERSION = "1.1.0"

    def __init__(self, config=None):
        self.cfg = CoreConfig() if config is None else config
        if self.cfg.policy_mode not in ("uniform", "survival", "hindsight"):
            raise ValueError(f"Unknown policy_mode: {self.cfg.policy_mode!r}")
        self.rng = random.Random(self.cfg.seed)
        self.completed_periods = 0

        # Canonical permanent compiled DAG bank (0=K, 1=S)
        self.id_key = [K_KEY, S_KEY]
        self.id_dl = [description_length(*K_KEY), description_length(*S_KEY)]
        self.id_rel = [False, True]
        self.id_rules = [None, None]
        self.id_pair = [None, None]
        self.id_leaves = [1, 1]
        self.id_depth = [0, 0]
        self.id_period = [0, 0]
        self.id_derived_mediated = [False, False]
        self.key_id = {K_KEY: 0, S_KEY: 1}

        self.observed_tool_trees = []
        self._observed_tree_keys = set()

        # Execution cache & counters
        self.app_cache = {}
        self.exec_allocs = 0
        self.theory_allocs = 0
        self.unique_eval_calls = 0
        self.cache_hits = 0
        self.alternative_constructions = 0
        self.abstains = 0
        self.abstain_reasons = Counter()
        self.dangling_or_cyclic_errors = 0
        self.total_episodes = 0
        self.total_steps = 0
        self.wall_sec = 0.0

        # Structured cost ledger
        self.policy_table_updates = 0
        self.policy_weight_ops = 0
        self.policy_wall_sec = 0.0
        self.verify_dag_calls = 0
        self.verify_wall_sec = 0.0
        self.theory_wall_sec = 0.0
        self.rewrite_attempts = 0
        self.rewrite_wall_sec = 0.0

        # Persistent learned policy tables (retained across periods if policy_retain=True)
        self._pol_na = 0
        self._pol_marg = None
        self._pol_stk = {}
        self._pol_goal = {}
        self._pol_full = {}
        self._pol_exact = {}

        # Online verified-law feedback state
        self.online_law_snapshots = []  # [{"period", "tool_eids", "laws"}]
        self.online_trace_records = []  # [{"snapshot_idx", "period", "fi", "ai", "resolved_eid", "orig", "rewritten", "trace"}]
        self.online_law_hits = 0
        self.online_law_evals_saved = 0

        # Promoted action space (starts with K=0, S=1)
        self.actions = [0, 1]
        self.action_depth = [0, 0]
        self.action_push_counts = [0, 0]
        self.promoted_meta = []
        self.discovered = [0, 1]
        self.discovered_set = {0, 1}
        self.period_logs = []

    def _budget_used(self):
        return (self.exec_allocs + self.theory_allocs) if self.cfg.charge_theory_to_budget else self.exec_allocs

    def cost_ledger(self):
        return {
            "exec_allocs": int(self.exec_allocs),
            "theory_allocs": int(self.theory_allocs),
            "total_allocs": int(self.exec_allocs + self.theory_allocs),
            "unique_eval_calls": int(self.unique_eval_calls),
            "cache_hits": int(self.cache_hits),
            "policy_table_updates": int(self.policy_table_updates),
            "policy_weight_ops": int(self.policy_weight_ops),
            "policy_wall_sec": round(self.policy_wall_sec, 4),
            "verify_dag_calls": int(self.verify_dag_calls),
            "verify_wall_sec": round(self.verify_wall_sec, 4),
            "theory_wall_sec": round(self.theory_wall_sec, 4),
            "rewrite_attempts": int(self.rewrite_attempts),
            "rewrite_wall_sec": round(self.rewrite_wall_sec, 4),
            "online_law_hits": int(self.online_law_hits),
            "online_law_evals_saved": int(self.online_law_evals_saved),
            "compilation_nodes": int(len(self.id_key) - 2),
            "policy_table_entries": {
                "stk": len(self._pol_stk),
                "goal": len(self._pol_goal),
                "full": len(self._pol_full),
                "exact": len(self._pol_exact),
            },
            "total_wall_sec": round(self.wall_sec, 4),
        }

    def _serialize_policy_state(self):
        def ser_tbl(tbl):
            items = [[_tuple_to_json(k), list(v)] for k, v in tbl.items()]
            items.sort(key=lambda pair: dumps_strict_json(pair[0]))
            return items

        return {
            "na": int(self._pol_na),
            "marg": None if self._pol_marg is None else list(self._pol_marg),
            "stk": ser_tbl(self._pol_stk),
            "goal": ser_tbl(self._pol_goal),
            "full": ser_tbl(self._pol_full),
            "exact": ser_tbl(self._pol_exact),
        }

    def _restore_policy_state(self, ps):
        self._pol_na = int(ps["na"])
        self._pol_marg = None if ps["marg"] is None else [float(x) for x in ps["marg"]]
        self._pol_stk = {_json_to_tuple(k): [float(x) for x in v] for k, v in ps["stk"]}
        self._pol_goal = {_json_to_tuple(k): [float(x) for x in v] for k, v in ps["goal"]}
        self._pol_full = {_json_to_tuple(k): [float(x) for x in v] for k, v in ps["full"]}
        self._pol_exact = {_json_to_tuple(k): [float(x) for x in v] for k, v in ps["exact"]}

    def policy_state_digest(self):
        raw = dumps_strict_json(self._serialize_policy_state(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _prepare_policy_tables(self, na):
        retain = bool(self.cfg.policy_retain)
        rdec = float(self.cfg.policy_retain_decay)
        prune = float(self.cfg.policy_prune_threshold)
        if self._pol_marg is None or not retain:
            self._pol_stk = {}
            self._pol_goal = {}
            self._pol_full = {}
            self._pol_exact = {}
            self._pol_marg = [0.5] * na
            self._pol_na = na
            return
        ext = max(0, na - self._pol_na)
        self._pol_marg = [0.5 + rdec * (v - 0.5) for v in self._pol_marg] + ([0.5] * ext)
        for attr in ("_pol_stk", "_pol_goal", "_pol_full", "_pol_exact"):
            old = getattr(self, attr)
            nxt = {}
            for k, vec in old.items():
                nv = [rdec * v for v in vec]
                if max(nv) >= prune:
                    if ext:
                        nv.extend([0.0] * ext)
                    nxt[k] = nv
            setattr(self, attr, nxt)
        self._pol_na = na

    def _apply_policy_batch(self, batch_obs, na, decay, prune, use_goal):
        if not batch_obs:
            return
        t0 = time.perf_counter()
        self.policy_table_updates += 1
        c_marg = self._pol_marg
        for a in range(na):
            c_marg[a] = 0.5 + decay * (c_marg[a] - 0.5)
        tables = (self._pol_stk, self._pol_goal, self._pol_full, self._pol_exact) if use_goal else (self._pol_stk,)
        for tbl in tables:
            dead = []
            for k, vec in tbl.items():
                mx = 0.0
                for a in range(na):
                    v = vec[a] * decay
                    vec[a] = v
                    if v > mx:
                        mx = v
                if mx < prune:
                    dead.append(k)
            for k in dead:
                del tbl[k]
        c_stk = self._pol_stk
        c_goal = self._pol_goal
        c_full = self._pol_full
        c_exact = self._pol_exact
        for achieved, tr in batch_obs:
            asig = _canon_sig(self.id_key[achieved]) if use_goal else None
            for ssig, a in tr:
                c_marg[a] += 1.0
                vs = c_stk.get(ssig)
                if vs is None:
                    vs = [0.0] * na
                    c_stk[ssig] = vs
                vs[a] += 1.0
                if use_goal:
                    vg = c_goal.get(asig)
                    if vg is None:
                        vg = [0.0] * na
                        c_goal[asig] = vg
                    vg[a] += 1.0
                    vf = c_full.get((ssig, asig))
                    if vf is None:
                        vf = [0.0] * na
                        c_full[(ssig, asig)] = vf
                    vf[a] += 1.0
                    ve = c_exact.get((ssig, achieved))
                    if ve is None:
                        ve = [0.0] * na
                        c_exact[(ssig, achieved)] = ve
                    ve[a] += 1.0
        batch_obs.clear()
        self.policy_wall_sec += time.perf_counter() - t0

    def _tree_max_tool_idx(self, tree):
        if isinstance(tree, int):
            return tree
        return max(self._tree_max_tool_idx(tree[0]), self._tree_max_tool_idx(tree[1]))

    def _eval_tool_tree_cached(self, tree, teids):
        if isinstance(tree, int):
            return teids[tree]
        lf = self._eval_tool_tree_cached(tree[0], teids)
        if lf is None:
            return None
        rg = self._eval_tool_tree_cached(tree[1], teids)
        if rg is None:
            return None
        return self.app_cache.get((lf, rg))

    @property
    def promoted_tool_eids(self):
        return [eid for eid in self.actions if eid >= 2]

    def _atom(self, eid):
        if eid == 0:
            return "K"
        if eid == 1:
            return "S"
        return ("D", eid)

    def _apply_ids(self, fi, ai, df, da, used_derived, cap, period_num):
        pk = (fi, ai)
        if pk in self.app_cache:
            self.cache_hits += 1
            return self.app_cache[pk], True, False
        max_allocs = int(self.cfg.limits["max_allocs"])
        if self._budget_used() + max_allocs > cap:
            return None, False, False
        expr = (self._atom(fi), self._atom(ai))
        self.dangling_or_cyclic_errors += count_dangling_in_term(expr, self.id_rules)
        self.unique_eval_calls += 1
        ok, rsn, ca, raw_pair, cb, _ps, _ms, ea, cal = eval_demand(
            expr, rules=self.id_rules, need_raw=True, **self.cfg.limits
        )
        self.exec_allocs += ea + cal
        if not ok:
            self.abstains += 1
            self.abstain_reasons[rsn] += 1
            self.app_cache[pk] = None
            return None, True, True
        key = (ca, cb)
        eid = self.key_id.get(key)
        lf = self.id_leaves[fi] + self.id_leaves[ai]
        dp = max(df, da)
        if eid is None:
            eid = len(self.id_key)
            self.key_id[key] = eid
            self.id_key.append(key)
            self.id_dl.append(description_length(ca, cb))
            self.id_rel.append(is_intrinsic_relevant_tool(key))
            self.id_rules.append(raw_pair)
            self.id_pair.append((fi, ai))
            self.id_leaves.append(lf)
            self.id_depth.append(dp)
            self.id_period.append(period_num)
            self.id_derived_mediated.append(bool(used_derived))
        else:
            self.alternative_constructions += 1
            if lf < self.id_leaves[eid]:
                self.id_leaves[eid] = lf
        self.app_cache[pk] = eid
        return eid, True, True

    def export_minimal_dag(self, target_eids):
        visited = set()
        stack = [int(e) for e in target_eids if int(e) >= 2]
        while stack:
            u = stack.pop()
            if u in visited or u < 2:
                continue
            visited.add(u)
            lf, rg = self.id_pair[u]
            if lf >= 2:
                stack.append(lf)
            if rg >= 2:
                stack.append(rg)
        out = {}
        for u in sorted(visited):
            lf, rg = self.id_pair[u]
            out[str(u)] = {
                "left": int(lf),
                "right": int(rg),
                "key": key_to_json(self.id_key[u]),
            }
        return out

    def _record_observed_tree(self, tree):
        if tree is None or len(self.observed_tool_trees) >= 4000:
            return
        leaves = _tree_leaf_positions(tree)
        if 3 <= len(leaves) <= 7:
            tk = str(tree)
            if tk not in self._observed_tree_keys:
                self._observed_tree_keys.add(tk)
                self.observed_tool_trees.append(tree)

    def _promote_tools(self, period_num, k_add):
        if not self.cfg.expand or k_add <= 0 or self.cfg.extract_mode == "none":
            return []
        existing = set(self.actions)
        mode = self.cfg.extract_mode
        if mode == "compact_rel":
            cands = [
                eid for eid in self.discovered
                if eid >= 2 and eid not in existing and self.id_rel[eid]
            ]
            cands.sort(key=lambda e: (self.id_dl[e], e))
        elif mode == "random_any":
            cands = [eid for eid in self.discovered if eid >= 2 and eid not in existing]
            self.rng.shuffle(cands)
        else:
            raise ValueError(f"Unknown extract_mode: {mode!r}")

        promoted = []
        for eid in cands:
            if len(promoted) >= k_add:
                break
            ok_int, errs = check_dag_integrity(self.id_pair, self.id_rules, [eid])
            if not ok_int:
                self.dangling_or_cyclic_errors += len(errs)
                continue
            dag = self.export_minimal_dag([eid])
            tv0 = time.perf_counter()
            self.verify_dag_calls += 1
            db_map, ref, inv, unr = verify_sk_dag_nodes(dag, max_steps=8000)
            self.verify_wall_sec += time.perf_counter() - tv0
            if ref or inv or unr or eid not in db_map:
                continue
            tool_idx = len(self.actions) - 2
            new_depth = self.id_depth[eid] + 1
            self.actions.append(eid)
            self.action_depth.append(new_depth)
            self.action_push_counts.append(0)
            meta = {
                "tool_idx": tool_idx,
                "label": f"L{tool_idx}",
                "eid": int(eid),
                "period_added": int(period_num),
                "dl": int(self.id_dl[eid]),
                "relevant": bool(self.id_rel[eid]),
                "prim_leaves": int(self.id_leaves[eid]),
                "reuse_depth": int(new_depth - 1),
                "key": key_to_json(self.id_key[eid]),
                "verify_status": VerifyStatus.PROVED.value,
            }
            self.promoted_meta.append(meta)
            promoted.append(meta)
        return promoted

    def step_period(self):
        """Run the next developmental period with pure alloc cap + cache-stall rollover."""
        t0 = time.perf_counter()
        gi = self.completed_periods
        period_num = gi + 1
        cap = period_num * int(self.cfg.allocs_per_period)
        max_allocs = int(self.cfg.limits["max_allocs"])
        horizon = int(self.cfg.horizon)
        pmode = self.cfg.policy_mode
        use_policy = pmode in ("survival", "hindsight")
        use_goal = pmode == "hindsight"
        max_consec_cached = int(self.cfg.max_consec_cached_eps)
        use_law_fb = bool(self.cfg.online_law_feedback) and len(self.online_law_snapshots) > 0
        if use_law_fb:
            snap_idx = len(self.online_law_snapshots) - 1
            snap = self.online_law_snapshots[snap_idx]
            active_teids = snap["tool_eids"]
            active_n_tools = len(active_teids)
            active_rules = [(lw["lhs"], lw["rhs"]) for lw in snap["laws"]]
            rw_max = int(self.cfg.online_rewrite_max_steps)
        else:
            snap_idx = -1
            active_teids = []
            active_n_tools = 0
            active_rules = []
            rw_max = 0

        allocs_start = self.exec_allocs
        theory_start = self.theory_allocs
        evals_start = self.unique_eval_calls
        hits_start = self.cache_hits
        alt_start = self.alternative_constructions
        eps_start = self.total_episodes
        steps_start = self.total_steps
        disc_start = len(self.discovered)
        bank_start = len(self.id_key)
        law_hits_start = self.online_law_hits
        law_saved_start = self.online_law_evals_saved

        actions = self.actions
        action_depth = self.action_depth
        push_counts = self.action_push_counts
        n_act = len(actions)
        na = 1 + n_act
        rng = self.rng
        rng_rr = rng.randrange

        if use_policy:
            upd_every = int(self.cfg.hindsight_update_every_eps)
            decay = float(self.cfg.hindsight_iter_decay)
            prune = float(self.cfg.policy_prune_threshold)
            eps_exp = float(self.cfg.hindsight_epsilon_explore)
            bw = self.cfg.hindsight_backoff_weights
            w_stk = float(bw["stack_sig"])
            w_goal = float(bw["goal_sig"])
            w_sg = float(bw["stack_x_goal_sig"])
            w_exact = float(bw["stack_x_exact_goal"])
            self._prepare_policy_tables(na)
            c_marg = self._pol_marg
            c_stk = self._pol_stk
            c_goal = self._pol_goal
            c_full = self._pol_full
            c_exact = self._pol_exact
            batch_obs = []
            rng_rand = rng.random
            gen_hits = 0

        consec_cached_eps = 0
        gen_eps = 0
        stop_reason = "alloc_cap"
        new_derived_mediated = 0
        new_bank_total = 0

        while self._budget_used() + max_allocs <= cap:
            gen_eps += 1
            self.total_episodes += 1
            ep_had_uncached = False
            out_of_budget = False

            if use_goal:
                goal = self.discovered[rng_rr(len(self.discovered))]
                gsig = _canon_sig(self.id_key[goal])
                hit = False
            if use_policy:
                traj = []

            stk = []
            dstk = []
            mstk = []
            tstk = []

            for t in range(horizon):
                rem = horizon - t
                slen = len(stk)
                can_app = slen >= 2
                can_push = slen + 1 <= rem

                if not can_app and not can_push:
                    break

                if not use_policy:
                    if can_app and can_push:
                        act = rng_rr(na)
                    elif can_app:
                        act = 0
                    else:
                        act = 1 + rng_rr(n_act)
                else:
                    if can_app and can_push:
                        legal = range(na)
                    elif can_app:
                        legal = (0,)
                    else:
                        legal = range(1, na)
                    ssig = _stack_sig(stk, self.id_key, rem)
                    if rng_rand() < eps_exp or len(legal) == 1:
                        act = legal[rng_rr(len(legal))]
                    else:
                        tp0 = time.perf_counter()
                        sk = c_stk.get(ssig)
                        ex = c_exact.get((ssig, goal)) if use_goal else None
                        fl = c_full.get((ssig, gsig)) if use_goal else None
                        gl = c_goal.get(gsig) if use_goal else None
                        tot_w = 0.0
                        ws = []
                        for a in legal:
                            w = c_marg[a]
                            if sk is not None:
                                w += w_stk * sk[a]
                            if gl is not None:
                                w += w_goal * gl[a]
                            if fl is not None:
                                w += w_sg * fl[a]
                            if ex is not None:
                                w += w_exact * ex[a]
                            ws.append(w)
                            tot_w += w
                        self.policy_weight_ops += len(legal)
                        r = rng_rand() * tot_w
                        acc = 0.0
                        act = legal[-1]
                        for a, w in zip(legal, ws):
                            acc += w
                            if acc >= r:
                                act = a
                                break
                        self.policy_wall_sec += time.perf_counter() - tp0
                    traj.append((ssig, act))

                self.total_steps += 1
                if act == 0:
                    ai = stk.pop()
                    fi = stk.pop()
                    da = dstk.pop()
                    df = dstk.pop()
                    ma = mstk.pop()
                    mf = mstk.pop()
                    ta = tstk.pop()
                    tf = tstk.pop()
                    used_d = mf or ma
                    nt = [tf, ta] if (tf is not None and ta is not None) else None
                    prev_bank = len(self.id_key)
                    resolved_by_law = False
                    if (
                        use_law_fb
                        and active_rules
                        and nt is not None
                        and (fi, ai) not in self.app_cache
                        and self._tree_max_tool_idx(nt) < active_n_tools
                    ):
                        tr0 = time.perf_counter()
                        self.rewrite_attempts += 1
                        rw, trace = rewrite_with_trace(nt, active_rules, max_steps=rw_max)
                        self.rewrite_wall_sec += time.perf_counter() - tr0
                        if trace and _psize(rw) < _psize(nt):
                            self.online_law_hits += 1
                            ceid = self._eval_tool_tree_cached(rw, active_teids)
                            if ceid is not None:
                                self.app_cache[(fi, ai)] = ceid
                                self.alternative_constructions += 1
                                self.online_law_evals_saved += 1
                                self.online_trace_records.append({
                                    "snapshot_idx": snap_idx,
                                    "period": period_num,
                                    "fi": int(fi),
                                    "ai": int(ai),
                                    "resolved_eid": int(ceid),
                                    "orig": nt,
                                    "rewritten": rw,
                                    "trace": trace,
                                })
                                eid = ceid
                                ok_b = True
                                did_eval = False
                                resolved_by_law = True
                                nt = rw
                    if not resolved_by_law:
                        eid, ok_b, did_eval = self._apply_ids(fi, ai, df, da, used_d, cap, period_num)
                    if not ok_b:
                        out_of_budget = True
                        break
                    if did_eval:
                        ep_had_uncached = True
                    if eid is None:
                        break
                    if len(self.id_key) > prev_bank:
                        new_bank_total += 1
                        if used_d:
                            new_derived_mediated += 1
                    stk.append(eid)
                    dstk.append(max(df, da))
                    mstk.append(used_d)
                    tstk.append(nt)
                    if nt is not None and did_eval:
                        self._record_observed_tree(nt)
                    if len(stk) == 1:
                        if use_goal and eid == goal and not hit:
                            hit = True
                            gen_hits += 1
                        if eid not in self.discovered_set:
                            self.discovered_set.add(eid)
                            self.discovered.append(eid)
                        if use_policy and t >= 1:
                            batch_obs.append((eid, list(traj)))
                else:
                    idx = act - 1
                    push_counts[idx] += 1
                    eid = actions[idx]
                    stk.append(eid)
                    dstk.append(action_depth[idx])
                    mstk.append(idx >= 2)
                    tstk.append(idx - 2 if idx >= 2 else None)

            if out_of_budget:
                stop_reason = "alloc_cap"
                break

            if ep_had_uncached:
                consec_cached_eps = 0
            else:
                consec_cached_eps += 1
                if consec_cached_eps >= max_consec_cached:
                    stop_reason = "cache_saturated"
                    break

            if use_policy and (gen_eps % upd_every == 0):
                self._apply_policy_batch(batch_obs, na, decay, prune, use_goal)

        if use_policy and self.cfg.flush_final_batch and batch_obs:
            self._apply_policy_batch(batch_obs, na, decay, prune, use_goal)

        k_add = self.cfg.tool_add_schedule[gi] if gi < len(self.cfg.tool_add_schedule) else 0
        promoted = self._promote_tools(period_num, k_add)
        ok_all, errs_all = check_dag_integrity(self.id_pair, self.id_rules, self.promoted_tool_eids)
        if not ok_all:
            self.dangling_or_cyclic_errors += len(errs_all)

        # Optional autonomous online law refresh (independently verified PROVED, size-reducing only)
        laws_refreshed_count = 0
        if (
            self.cfg.online_law_feedback
            and period_num in self.cfg.law_refresh_periods
            and len(self.promoted_tool_eids) >= 4
        ):
            tt0 = time.perf_counter()
            lres = self.discover_laws(
                rng_seed=int(self.cfg.seed) * 100 + period_num,
                max_tools_2var=int(self.cfg.online_law_max_tools_2var),
                max_tools_3var=int(self.cfg.online_law_max_tools_3var),
                rewrite_max_steps=6,
                ground_sub_samples=0,
                run_shuffled_ctrl=False,
            )
            self.theory_wall_sec += time.perf_counter() - tt0
            sr_laws = [
                lw for lw in lres["t_min_laws"]
                if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
            ]
            self.online_law_snapshots.append({
                "period": int(period_num),
                "tool_eids": [int(e) for e in lres["tool_eids"]],
                "laws": sr_laws,
            })
            laws_refreshed_count = len(sr_laws)

        dt = time.perf_counter() - t0
        self.wall_sec += dt
        self.completed_periods += 1

        rec = {
            "period": period_num,
            "stop_reason": stop_reason,
            "period_target_cap": cap,
            "exec_allocs_cum": self.exec_allocs,
            "exec_allocs_delta": self.exec_allocs - allocs_start,
            "theory_allocs_cum": self.theory_allocs,
            "theory_allocs_delta": self.theory_allocs - theory_start,
            "total_allocs_cum": self.exec_allocs + self.theory_allocs,
            "unique_eval_calls_cum": self.unique_eval_calls,
            "unique_eval_calls_delta": self.unique_eval_calls - evals_start,
            "cache_hits_cum": self.cache_hits,
            "cache_hits_delta": self.cache_hits - hits_start,
            "alternative_constructions_cum": self.alternative_constructions,
            "alternative_constructions_delta": self.alternative_constructions - alt_start,
            "episodes_cum": self.total_episodes,
            "episodes_delta": self.total_episodes - eps_start,
            "stack_steps_cum": self.total_steps,
            "stack_steps_delta": self.total_steps - steps_start,
            "discovered_unique_cum": len(self.discovered),
            "discovered_unique_delta": len(self.discovered) - disc_start,
            "bank_size_cum": len(self.id_key),
            "bank_size_delta": len(self.id_key) - bank_start,
            "new_bank_derived_mediated": new_derived_mediated,
            "derived_mediated_frac": (
                round(new_derived_mediated / new_bank_total, 6) if new_bank_total > 0 else None
            ),
            "promoted_count_delta": len(promoted),
            "promoted_count_cum": len(self.promoted_tool_eids),
            "max_reuse_depth": max((m["reuse_depth"] for m in self.promoted_meta), default=0),
            "max_prim_leaves": max((m["prim_leaves"] for m in self.promoted_meta), default=1),
            "dangling_or_cyclic_errors_cum": self.dangling_or_cyclic_errors,
            "mean_reprov": round(gen_hits / gen_eps, 6) if (use_goal and gen_eps > 0) else None,
            "online_law_hits_delta": self.online_law_hits - law_hits_start,
            "online_law_evals_saved_delta": self.online_law_evals_saved - law_saved_start,
            "online_laws_active": laws_refreshed_count if laws_refreshed_count else (
                len(self.online_law_snapshots[-1]["laws"]) if self.online_law_snapshots else 0
            ),
            "wall_sec": round(dt, 4),
        }
        self.period_logs.append(rec)
        return rec

    def run_all_periods(self):
        while self.completed_periods < int(self.cfg.periods):
            self.step_period()
        return self.period_logs

    def discover_laws(
        self,
        rng_seed,
        max_tools_2var=18,
        max_tools_3var=12,
        rewrite_max_steps=6,
        ground_sub_samples=6,
        run_shuffled_ctrl=False,
    ):
        """Certify strict derived x derived laws (zero K/S atoms) over promoted tools."""
        t0 = time.perf_counter()
        rng = random.Random(rng_seed)
        tool_eids = self.promoted_tool_eids
        n_tools = len(tool_eids)
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(dag, max_steps=8000)
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096)

        lim = self.cfg.limits
        alloc_used = 0
        seen_keys = set()
        raw_laws = []

        def pat_to_exec(p):
            if isinstance(p, int):
                return ("D", tool_eids[p])
            if isinstance(p, list) and p[0] == "V":
                return int(p[1])
            return (pat_to_exec(p[0]), pat_to_exec(p[1]))

        def eval_open(pat, nv):
            nonlocal alloc_used
            ok, _rsn, ca, _rp, cb, _ps, _ms, ea, cal = eval_demand(
                pat_to_exec(pat), rules=self.id_rules, base_level=nv, need_raw=False, **lim
            )
            alloc_used += ea + cal
            return (ca, cb) if ok else None

        def add_eq(lhs, rhs, schema):
            oriented = _orient_law(lhs, rhs)
            if oriented is None:
                return
            ol, or_, nv = oriented
            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                return
            lk = (_stable_pat_key(ol), _stable_pat_key(or_))
            if lk in seen_keys:
                return
            seen_keys.add(lk)
            raw_laws.append((ol, or_, nv, schema))

        # 1-var unary composition: (a (b x0))
        u_map = {}
        u_ref_x0 = (0, 0)
        u_map[u_ref_x0] = ["V", 0]
        for c in range(n_tools):
            k = eval_open([c, ["V", 0]], 1)
            if k is not None and k not in u_map:
                u_map[k] = [c, ["V", 0]]
        for a in range(n_tools):
            for b in range(n_tools):
                pat = [a, [b, ["V", 0]]]
                k = eval_open(pat, 1)
                if k is None:
                    continue
                if k in u_map:
                    add_eq(pat, u_map[k], "1var")
                else:
                    u_map[k] = pat

        # 2-var binary patterns over first m2 tools
        m2 = min(n_tools, int(max_tools_2var))
        b_map = {(0, 0): ["V", 0], (0, 1): ["V", 1]}
        for c in range(m2):
            for v in (0, 1):
                p = [c, ["V", v]]
                k = eval_open(p, 2)
                if k is not None and k not in b_map:
                    b_map[k] = p
        for c in range(m2):
            for p in ([[c, ["V", 0]], ["V", 1]], [[c, ["V", 1]], ["V", 0]]):
                k = eval_open(p, 2)
                if k is not None and k not in b_map:
                    b_map[k] = p
        for a in range(m2):
            for b in range(m2):
                for pat in ([[a, ["V", 0]], [b, ["V", 1]]], [a, [[b, ["V", 0]], ["V", 1]]]):
                    k = eval_open(pat, 2)
                    if k is not None and k in b_map:
                        add_eq(pat, b_map[k], "2var")

        # 3-var higher-order schemas over first m3 tools
        m3 = min(n_tools, int(max_tools_3var))
        t_map = {}
        for c in range(m3):
            p = [[[c, ["V", 0]], ["V", 1]], ["V", 2]]
            k = eval_open(p, 3)
            if k is not None and k not in t_map:
                t_map[k] = p
        for a in range(m3):
            for b in range(m3):
                # Associativity-like schema: ((a ((b x0) x1)) x2) = ((a x0) ((b x1) x2))
                pl = [[a, [[b, ["V", 0]], ["V", 1]]], ["V", 2]]
                pr = [[a, ["V", 0]], [[b, ["V", 1]], ["V", 2]]]
                kl = eval_open(pl, 3)
                if kl is not None:
                    kr = eval_open(pr, 3)
                    if kr is not None and kl == kr:
                        add_eq(pl, pr, "3var")
                # Unary lift composition: (((a (b x0)) x1) x2) = (((c x0) x1) x2)
                p3 = [[[a, [b, ["V", 0]]], ["V", 1]], ["V", 2]]
                k3 = eval_open(p3, 3)
                if k3 is not None and k3 in t_map:
                    add_eq(p3, t_map[k3], "3var")

        # Independently verify every law with 4-valued de Bruijn verifier
        t_full = []
        law_refuted = 0
        law_invalid = 0
        law_unresolved = 0
        for ol, or_, nv, schema in raw_laws:
            st, _rsn = verify_open_equiv_db(ol, or_, lemma_db, max_steps=8000)
            if st == VerifyStatus.REFUTED:
                law_refuted += 1
                continue
            if st == VerifyStatus.INVALID_EVIDENCE:
                law_invalid += 1
                continue
            if st == VerifyStatus.UNRESOLVED:
                law_unresolved += 1
                continue
            # Independent weak vs extensional_beta_eta classification via verifier (m2 fix)
            wc = "weak_unresolved"
            if all(s is not None for s in lemma_sk):
                wc = classify_law_weak_vs_ext(ol, or_, lemma_sk)
            lvars = pat_vars(ol)
            rvars = pat_vars(or_)
            t_full.append({
                "lhs": ol,
                "rhs": or_,
                "nvars": int(nv),
                "schema": schema,
                "weak_class": wc,
                "all_vars_retained": bool(lvars == rvars),
                "lhs_size": int(_psize(ol)),
                "rhs_size": int(_psize(or_)),
                "status": VerifyStatus.PROVED.value,
            })

        t_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        t_min = lossless_backward_subsumption(t_full, max_steps=int(rewrite_max_steps))

        # True FULL-BANK ground substitution (includes ALL bank IDs including intermediates!)
        bank_n = len(self.id_key)
        gs_rng = random.Random(rng_seed + 17)
        gs_proved = 0
        gs_refuted = 0
        gs_unresolved = 0

        def pat_to_ground(p, veids):
            if isinstance(p, int):
                return self._atom(tool_eids[p])
            if isinstance(p, list) and p[0] == "V":
                return self._atom(veids[p[1]])
            return (pat_to_ground(p[0], veids), pat_to_ground(p[1], veids))

        for law in t_min:
            nv = law["nvars"]
            for _ in range(int(ground_sub_samples)):
                veids = [gs_rng.randrange(bank_n) for _ in range(nv)]
                ok_l, _, cal_a, _, cal_b, _, _, eal, ccl = eval_demand(
                    pat_to_ground(law["lhs"], veids), rules=self.id_rules, need_raw=False, **lim
                )
                alloc_used += eal + ccl
                if not ok_l:
                    gs_unresolved += 1
                    continue
                ok_r, _, car_a, _, car_b, _, _, ear, ccr = eval_demand(
                    pat_to_ground(law["rhs"], veids), rules=self.id_rules, need_raw=False, **lim
                )
                alloc_used += ear + ccr
                if not ok_r:
                    gs_unresolved += 1
                    continue
                if (cal_a, cal_b) == (car_a, car_b):
                    gs_proved += 1
                else:
                    gs_refuted += 1

        shuf_ctrl = None
        if run_shuffled_ctrl:
            srng = random.Random(rng_seed + 313)
            lhs_list = [d["lhs"] for d in t_full]
            rhs_list = [d["rhs"] for d in t_full]
            if len(rhs_list) > 1:
                perm = list(range(len(rhs_list)))
                srng.shuffle(perm)
                for i in range(len(perm)):
                    if perm[i] == i:
                        j = (i + 1) % len(perm)
                        perm[i], perm[j] = perm[j], perm[i]
                rhs_shuf = [rhs_list[p] for p in perm]
            else:
                rhs_shuf = []
            shuf_proved = []
            shuf_unres = 0
            for lp, rp in zip(lhs_list, rhs_shuf):
                if lp == rp or not pat_vars(rp).issubset(pat_vars(lp)):
                    continue
                st_s, _ = verify_open_equiv_db(lp, rp, lemma_db, max_steps=4000)
                if st_s == VerifyStatus.PROVED:
                    shuf_proved.append({
                        "lhs": lp,
                        "rhs": rp,
                        "status": VerifyStatus.PROVED.value,
                        "weak_class": "extensional_beta_eta",
                    })
                elif st_s == VerifyStatus.UNRESOLVED:
                    shuf_unres += 1
            shuf_ctrl = {
                "tried": len(rhs_shuf),
                "proved": len(shuf_proved),
                "unresolved": shuf_unres,
                "laws": shuf_proved,
            }

        self.theory_allocs += alloc_used
        n_min = len(t_min)
        n_ret = sum(1 for d in t_min if d["all_vars_retained"])
        n_drop = n_min - n_ret
        n_ge2 = sum(1 for d in t_min if d["nvars"] >= 2)
        n_ge2_ret = sum(1 for d in t_min if d["nvars"] >= 2 and d["all_vars_retained"])
        n_3v = sum(1 for d in t_min if d["nvars"] >= 3)
        n_3v_ret = sum(1 for d in t_min if d["nvars"] >= 3 and d["all_vars_retained"])
        n_weak = sum(1 for d in t_min if d["weak_class"] == "weak_beta")
        n_eta = sum(1 for d in t_min if d["weak_class"] == "extensional_beta_eta")

        return {
            "n_tools": n_tools,
            "tool_eids": [int(e) for e in tool_eids],
            "theory_allocs": int(alloc_used),
            "raw_candidates": len(raw_laws),
            "raw_refuted": int(law_refuted),
            "raw_invalid": int(law_invalid),
            "raw_unresolved": int(law_unresolved),
            "t_full_count": len(t_full),
            "t_min_count": n_min,
            "t_min_non_degen_count": n_ret,
            "t_min_var_dropping_count": n_drop,
            "t_min_non_degen_frac": round(n_ret / n_min, 6) if n_min > 0 else None,
            "t_min_ge2var": n_ge2,
            "t_min_ge2var_non_degen": n_ge2_ret,
            "t_min_3var": n_3v,
            "t_min_3var_non_degen": n_3v_ret,
            "t_min_weak_beta": n_weak,
            "t_min_ext_beta_eta": n_eta,
            "t_min_weak_unresolved": n_min - n_weak - n_eta,
            "full_bank_size": bank_n,
            "ground_sub_proved": gs_proved,
            "ground_sub_refuted": gs_refuted,
            "ground_sub_unresolved": gs_unresolved,
            "shuffled_rhs_control": shuf_ctrl,
            "t_full_laws": t_full,
            "t_min_laws": t_min,
            "wall_sec": round(time.perf_counter() - t0, 4),
        }

    def build_random_open_corpus(self, corpus_size, leaf_range, rng_seed):
        rng = random.Random(rng_seed)
        n_tools = len(self.promoted_tool_eids)
        lo, hi = int(leaf_range[0]), int(leaf_range[1])
        corpus = []
        if n_tools == 0:
            return corpus
        for _ in range(int(corpus_size)):
            n_lf = rng.randint(lo, hi)
            nv = rng.choice([1, 2])
            leaves = [rng.randrange(n_tools) for _ in range(n_lf - nv)]
            leaves.extend(["V", v] for v in range(nv))
            rng.shuffle(leaves)
            corpus.append(_random_binary_tree(leaves, rng))
        return corpus

    def build_observed_open_corpus(self, corpus_size, rng_seed):
        rng = random.Random(rng_seed + 503)
        pool = self.observed_tool_trees
        if not pool:
            return []
        corpus = []
        for _ in range(int(corpus_size)):
            base = pool[rng.randrange(len(pool))]
            lpos = _tree_leaf_positions(base)
            k = min(len(lpos) - 1, rng.choice([1, 2]))
            chosen = rng.sample(lpos, max(1, k))
            expr = base
            for vi, (path, _) in enumerate(chosen):
                expr = _replace_at(expr, path, ["V", vi])
            corpus.append(expr)
        return corpus

    def simplify_corpus_with_traces(self, corpus, t_min_laws, t_full_laws, shuf_laws, max_steps=6):
        """Simplify open expressions and emit verifiable contextual RewriteTraces."""
        tool_eids = self.promoted_tool_eids
        n_tools = len(tool_eids)
        dag = self.export_minimal_dag(tool_eids)
        db_map, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000)
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096)
        law_cache = {}
        weak_cache = {}

        min_pairs = [(d["lhs"], d["rhs"]) for d in t_min_laws]
        full_pairs = [(d["lhs"], d["rhs"]) for d in t_full_laws]
        shuf_pairs = [(d["lhs"], d["rhs"]) for d in shuf_laws]

        min_simp = 0
        full_simp = 0
        shuf_simp = 0
        nf_proved = 0
        nf_unresolved = 0
        nf_refuted = 0
        struct_proved = 0
        struct_refuted = 0
        records = []

        for expr in corpus:
            sz0 = _psize(expr)
            out_m, tr_m = rewrite_with_trace(expr, min_pairs, max_steps=max_steps)
            if tr_m and _psize(out_m) < sz0:
                min_simp += 1
                st_s, rsn_s, _ = verify_rewrite_trace(
                    expr, out_m, tr_m, t_min_laws, n_tools,
                    lemma_db=lemma_db, lemma_sk=lemma_sk,
                    _law_cache=law_cache, _weak_cache=weak_cache,
                )
                if st_s == VerifyStatus.PROVED:
                    struct_proved += 1
                else:
                    struct_refuted += 1
                st_n, rsn_n = verify_open_equiv_db(expr, out_m, lemma_db, max_steps=8000)
                if st_n == VerifyStatus.PROVED:
                    nf_proved += 1
                elif st_n == VerifyStatus.UNRESOLVED:
                    nf_unresolved += 1
                else:
                    nf_refuted += 1
                records.append({
                    "orig": expr,
                    "rewritten": out_m,
                    "nodes_saved": int(sz0 - _psize(out_m)),
                    "trace": tr_m,
                    "structural_status": st_s.value,
                    "structural_reason": rsn_s,
                    "nf_status": st_n.value,
                    "nf_reason": rsn_n,
                })
            out_f, tr_f = rewrite_with_trace(expr, full_pairs, max_steps=max_steps)
            if tr_f and _psize(out_f) < sz0:
                full_simp += 1
            if shuf_pairs:
                out_s, tr_s = rewrite_with_trace(expr, shuf_pairs, max_steps=max_steps)
                if tr_s and _psize(out_s) < sz0:
                    shuf_simp += 1

        retention = (round(min_simp / full_simp, 6) if full_simp > 0 else 1.0)
        return {
            "corpus_size": len(corpus),
            "t_min_simplified": min_simp,
            "t_full_simplified": full_simp,
            "shuffled_ctrl_simplified": shuf_simp,
            "retention_min_over_full": retention,
            "structural_proved": struct_proved,
            "structural_refuted": struct_refuted,
            "nf_proved": nf_proved,
            "nf_unresolved": nf_unresolved,
            "nf_refuted": nf_refuted,
            "records": records,
        }

    def checkpoint(self):
        """Serialize complete stateful Core (incl. retained policy & online laws) to strict JSON."""
        return {
            "core_version": self.VERSION,
            "config": self.cfg.to_dict(),
            "rng_state": _rng_state_to_json(self.rng.getstate()),
            "completed_periods": int(self.completed_periods),
            "id_key": [key_to_json(k) for k in self.id_key],
            "id_dl": [int(x) for x in self.id_dl],
            "id_rel": [bool(x) for x in self.id_rel],
            "id_rules": [
                None if r is None else [int(r[0]), expr_to_json(r[1])]
                for r in self.id_rules
            ],
            "id_pair": [None if p is None else [int(p[0]), int(p[1])] for p in self.id_pair],
            "id_leaves": [int(x) for x in self.id_leaves],
            "id_depth": [int(x) for x in self.id_depth],
            "id_period": [int(x) for x in self.id_period],
            "id_derived_mediated": [bool(x) for x in self.id_derived_mediated],
            "observed_tool_trees": list(self.observed_tool_trees),
            "app_cache": [
                [int(k[0]), int(k[1]), None if v is None else int(v)]
                for k, v in self.app_cache.items()
            ],
            "exec_allocs": int(self.exec_allocs),
            "theory_allocs": int(self.theory_allocs),
            "unique_eval_calls": int(self.unique_eval_calls),
            "cache_hits": int(self.cache_hits),
            "alternative_constructions": int(self.alternative_constructions),
            "abstains": int(self.abstains),
            "abstain_reasons": dict(self.abstain_reasons),
            "dangling_or_cyclic_errors": int(self.dangling_or_cyclic_errors),
            "total_episodes": int(self.total_episodes),
            "total_steps": int(self.total_steps),
            "wall_sec": float(self.wall_sec),
            "policy_table_updates": int(self.policy_table_updates),
            "policy_weight_ops": int(self.policy_weight_ops),
            "policy_wall_sec": float(self.policy_wall_sec),
            "verify_dag_calls": int(self.verify_dag_calls),
            "verify_wall_sec": float(self.verify_wall_sec),
            "theory_wall_sec": float(self.theory_wall_sec),
            "rewrite_attempts": int(self.rewrite_attempts),
            "rewrite_wall_sec": float(self.rewrite_wall_sec),
            "policy_state": self._serialize_policy_state(),
            "online_law_snapshots": list(self.online_law_snapshots),
            "online_trace_records": list(self.online_trace_records),
            "online_law_hits": int(self.online_law_hits),
            "online_law_evals_saved": int(self.online_law_evals_saved),
            "actions": [int(x) for x in self.actions],
            "action_depth": [int(x) for x in self.action_depth],
            "action_push_counts": [int(x) for x in self.action_push_counts],
            "promoted_meta": list(self.promoted_meta),
            "discovered": [int(x) for x in self.discovered],
            "period_logs": list(self.period_logs),
        }

    @classmethod
    def from_checkpoint(cls, data):
        cfg = CoreConfig.from_dict(data["config"])
        obj = cls(cfg)
        obj.rng.setstate(_rng_state_from_json(data["rng_state"]))
        obj.completed_periods = int(data["completed_periods"])
        obj.id_key = [key_from_json(k) for k in data["id_key"]]
        obj.key_id = {k: i for i, k in enumerate(obj.id_key)}
        obj.id_dl = [int(x) for x in data["id_dl"]]
        obj.id_rel = [bool(x) for x in data["id_rel"]]
        obj.id_rules = [
            None if r is None else (int(r[0]), expr_from_json(r[1]))
            for r in data["id_rules"]
        ]
        obj.id_pair = [None if p is None else (int(p[0]), int(p[1])) for p in data["id_pair"]]
        obj.id_leaves = [int(x) for x in data["id_leaves"]]
        obj.id_depth = [int(x) for x in data["id_depth"]]
        obj.id_period = [int(x) for x in data["id_period"]]
        obj.id_derived_mediated = [bool(x) for x in data["id_derived_mediated"]]
        obj.observed_tool_trees = list(data["observed_tool_trees"])
        obj._observed_tree_keys = {str(t) for t in obj.observed_tool_trees}
        obj.app_cache = {(int(a), int(b)): (None if v is None else int(v)) for a, b, v in data["app_cache"]}
        obj.exec_allocs = int(data["exec_allocs"])
        obj.theory_allocs = int(data["theory_allocs"])
        obj.unique_eval_calls = int(data["unique_eval_calls"])
        obj.cache_hits = int(data["cache_hits"])
        obj.alternative_constructions = int(data["alternative_constructions"])
        obj.abstains = int(data["abstains"])
        obj.abstain_reasons = Counter(data["abstain_reasons"])
        obj.dangling_or_cyclic_errors = int(data["dangling_or_cyclic_errors"])
        obj.total_episodes = int(data["total_episodes"])
        obj.total_steps = int(data["total_steps"])
        obj.wall_sec = float(data["wall_sec"])
        obj.policy_table_updates = int(data.get("policy_table_updates", 0))
        obj.policy_weight_ops = int(data.get("policy_weight_ops", 0))
        obj.policy_wall_sec = float(data.get("policy_wall_sec", 0.0))
        obj.verify_dag_calls = int(data.get("verify_dag_calls", 0))
        obj.verify_wall_sec = float(data.get("verify_wall_sec", 0.0))
        obj.theory_wall_sec = float(data.get("theory_wall_sec", 0.0))
        obj.rewrite_attempts = int(data.get("rewrite_attempts", 0))
        obj.rewrite_wall_sec = float(data.get("rewrite_wall_sec", 0.0))
        if "policy_state" in data:
            obj._restore_policy_state(data["policy_state"])
        obj.online_law_snapshots = list(data.get("online_law_snapshots", []))
        obj.online_trace_records = list(data.get("online_trace_records", []))
        obj.online_law_hits = int(data.get("online_law_hits", 0))
        obj.online_law_evals_saved = int(data.get("online_law_evals_saved", 0))
        obj.actions = [int(x) for x in data["actions"]]
        obj.action_depth = [int(x) for x in data["action_depth"]]
        obj.action_push_counts = [int(x) for x in data.get("action_push_counts", [0] * len(obj.actions))]
        obj.promoted_meta = list(data["promoted_meta"])
        obj.discovered = [int(x) for x in data["discovered"]]
        obj.discovered_set = set(obj.discovered)
        obj.period_logs = list(data["period_logs"])
        return obj


def run_external_solver(
    tool_dag_nodes,
    tool_eids,
    rng_seed,
    horizon,
    max_exec_allocs,
    policy_mode="uniform",
    max_consec_cached_eps=20000,
    limits=None,
):
    """Independent external random-stack solver (zero parent policy, zero evaluator access).

    Supports `policy_mode="uniform"` or `"survival"` (learns a fresh goal-free
    normalization-survival table strictly during the solver budget).
    """
    if policy_mode not in ("uniform", "survival"):
        raise ValueError(f"Unsupported external solver policy_mode: {policy_mode!r}")
    t0 = time.perf_counter()
    lim = DEFAULT_LIMITS if limits is None else limits
    max_allocs = int(lim["max_allocs"])
    rng = random.Random(rng_seed)
    rng_rr = rng.randrange
    rng_rand = rng.random

    id_key = [K_KEY, S_KEY]
    id_rules = [None, None]
    key_id = {K_KEY: 0, S_KEY: 1}
    old_to_new = {0: 0, 1: 1}

    def atom(i):
        return "K" if i == 0 else ("S" if i == 1 else ("D", i))

    supplied_keys = set()
    actions = [0, 1]
    if tool_dag_nodes and tool_eids:
        for old_id in sorted(int(k) for k in tool_dag_nodes.keys()):
            if old_id in (0, 1):
                continue
            rec = tool_dag_nodes[str(old_id)]
            lf = old_to_new[int(rec["left"])]
            rg = old_to_new[int(rec["right"])]
            ok, _, ca, raw_pair, cb, _, _, _, _ = eval_demand(
                (atom(lf), atom(rg)), rules=id_rules, need_raw=True, **lim
            )
            if not ok:
                raise RuntimeError(f"Failed to reconstruct supplied tool node {old_id}")
            k = (ca, cb)
            nid = key_id.get(k)
            if nid is None:
                nid = len(id_key)
                key_id[k] = nid
                id_key.append(k)
                id_rules.append(raw_pair)
            old_to_new[old_id] = nid
        for old_e in tool_eids:
            nid = old_to_new[int(old_e)]
            actions.append(nid)
            supplied_keys.add(id_key[nid])

    n_act = len(actions)
    na = 1 + n_act
    app_cache = {}
    exec_allocs = 0
    unique_evals = 0
    cache_hits = 0
    episodes = 0
    steps = 0
    consec_cached = 0
    stop_reason = "alloc_cap"
    discovered_ids = set(actions)

    use_surv = policy_mode == "survival"
    if use_surv:
        c_marg = [0.5] * na
        c_stk = {}
        batch_obs = []
        w_stk = 2.0
        decay = 0.6
        eps_exp = 0.15
        upd_every = 128

    while exec_allocs + max_allocs <= max_exec_allocs:
        episodes += 1
        ep_eval = False
        oob = False
        stk = []
        traj = [] if use_surv else None
        for t in range(horizon):
            rem = horizon - t
            sl = len(stk)
            can_app = sl >= 2
            can_push = sl + 1 <= rem
            if not can_app and not can_push:
                break
            if not use_surv:
                if can_app and can_push:
                    act = rng_rr(na)
                elif can_app:
                    act = 0
                else:
                    act = 1 + rng_rr(n_act)
            else:
                legal = range(na) if (can_app and can_push) else ((0,) if can_app else range(1, na))
                ssig = _stack_sig(stk, id_key, rem)
                if rng_rand() < eps_exp or len(legal) == 1:
                    act = legal[rng_rr(len(legal))]
                else:
                    sk = c_stk.get(ssig)
                    tot_w = 0.0
                    ws = []
                    for a in legal:
                        w = c_marg[a] + (w_stk * sk[a] if sk is not None else 0.0)
                        ws.append(w)
                        tot_w += w
                    r = rng_rand() * tot_w
                    acc = 0.0
                    act = legal[-1]
                    for a, w in zip(legal, ws):
                        acc += w
                        if acc >= r:
                            act = a
                            break
                traj.append((ssig, act))
            steps += 1
            if act == 0:
                ai = stk.pop()
                fi = stk.pop()
                pk = (fi, ai)
                if pk in app_cache:
                    cache_hits += 1
                    eid = app_cache[pk]
                else:
                    if exec_allocs + max_allocs > max_exec_allocs:
                        oob = True
                        break
                    unique_evals += 1
                    ep_eval = True
                    ok, _, ca, raw_pair, cb, _, _, ea, cal = eval_demand(
                        (atom(fi), atom(ai)), rules=id_rules, need_raw=True, **lim
                    )
                    exec_allocs += ea + cal
                    if not ok:
                        app_cache[pk] = None
                        eid = None
                    else:
                        k = (ca, cb)
                        eid = key_id.get(k)
                        if eid is None:
                            eid = len(id_key)
                            key_id[k] = eid
                            id_key.append(k)
                            id_rules.append(raw_pair)
                        app_cache[pk] = eid
                if eid is None:
                    break
                stk.append(eid)
                if len(stk) == 1:
                    discovered_ids.add(eid)
                    if use_surv and t >= 1:
                        batch_obs.append(list(traj))
            else:
                stk.append(actions[act - 1])
        if oob:
            stop_reason = "alloc_cap"
            break
        if ep_eval:
            consec_cached = 0
        else:
            consec_cached += 1
            if consec_cached >= max_consec_cached_eps:
                stop_reason = "cache_saturated"
                break
        if use_surv and episodes % upd_every == 0 and batch_obs:
            for a in range(na):
                c_marg[a] = 0.5 + decay * (c_marg[a] - 0.5)
            dead = []
            for k, vec in c_stk.items():
                mx = 0.0
                for a in range(na):
                    v = vec[a] * decay
                    vec[a] = v
                    if v > mx:
                        mx = v
                if mx < 1e-5:
                    dead.append(k)
            for k in dead:
                del c_stk[k]
            for tr in batch_obs:
                for ssig, a in tr:
                    c_marg[a] += 1.0
                    vs = c_stk.get(ssig)
                    if vs is None:
                        vs = [0.0] * na
                        c_stk[ssig] = vs
                    vs[a] += 1.0
            batch_obs.clear()

    all_keys = {id_key[i] for i in discovered_ids}
    newly_composed_keys = all_keys - supplied_keys - {K_KEY, S_KEY}
    return {
        "all_keys": all_keys,
        "newly_composed_keys": newly_composed_keys,
        "supplied_keys": supplied_keys,
        "exec_allocs": exec_allocs,
        "unique_evals": unique_evals,
        "cache_hits": cache_hits,
        "episodes": episodes,
        "steps": steps,
        "stop_reason": stop_reason,
        "policy_mode": policy_mode,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
