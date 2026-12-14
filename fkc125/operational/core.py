"""ProtoMindCore v1.9.0 — Standalone autonomous knowledge core with experience-relative retention.

Operates strictly inside pure {S, K} combinatory logic with ZERO imports from
any fkc* research phase and ZERO exposure to evaluator panels or target sets.

Upgrades in v1.9.0:
- `coherent_retention = "experience"`: a reducing law that the bounded bidirectional search can
  rebuild (gate class `S`; Phase-2 entailed; dormant and entailed) is kept explicit when its explicit
  form makes some of the Core's own observed ground relations executable by forward
  normalisation that are not executable without it (`_ExperienceCoverage`; gate class `U`,
  `MAINTAIN_EXECUTABLE_EXPERIENCE`, `REACTIVATE_EXECUTABLE_EXPERIENCE`). `"logical"` keeps v1.8.0.
- Single-factor switches for the coherent mechanism: `coherent_base_reconsider` (base laws in
  Phase 2, previously tied to the gate) and `online_revision_phase2_order` (largest or smallest
  first), alongside `coherent_gate`, `coherent_delta` and `coherent_schedule` (examined memory).

Upgrades in v1.8.0:
- `OnlineTheory` holds the operational online knowledge state (active and dormant laws plus
  coherent-mode metadata) and its refresh procedure; modes `fresh`, `raw`, `revise_v17`
  (v1.7.0 construction and revision) and `coherent`.
- `coherent` mode: an `AccessibilityGate` applies the revision's own deletion conditions to
  every construction candidate and every incoming base law before semantic verification, so
  accessible consequences stay implicit; semi-naive construction combines only premise tuples
  with at least one unprocessed premise; Phase-2 reconsideration examines unexamined laws first
  and keeps examined decisions until a law entering the theory touches them.
- Audit records (cycle, revision, every refresh snapshot, each period's rewrite traces) are
  emitted as immutable strict-JSON bytes to an external sink and are not part of Core state or
  checkpoints; only the latest snapshot (read by law feedback) is retained, and in `coherent`
  mode law hit counts are restricted to active and dormant laws. `state_digest()` hashes the canonical checkpoint
  without wall-clock fields. `check_equational_entailment` accepts a prebuilt rule index.

Upgrades through v1.7.0:
- Autonomous knowledge revision (`ProtoMindCore.revise_knowledge_state`) combining
  mutual inter-reduction (deletion of joinable/equivalent theorems and verified
  re-orientation/simplification with full `revision_parents`), sequential bounded
  equational entailment reconsideration (retaining online-used shortcuts and all
  unproved/independent laws, physically removing short-derivable theorems, and
  deactivating costly-derivable theorems into a distinct dormant buffer), and
  endogenous dormant review/reactivation. Audit records are strictly write-only.
- Full round-level `derivation_dag_all_proved` emitted by `expand_equational_knowledge`
  (retaining intermediate and subsequently subsumed proved derived laws), plus
  cross-form helpers `partition_ground_by_laws` and `audit_tool_dependencies`.
- Hardened 4-valued verification (`PROVED`, `REFUTED`, `INVALID_EVIDENCE`, `UNRESOLVED`)
  with encapsulated non-dict `VerifyCache` (honestly documented per m39-A as not
  hardened against arbitrary in-process Python reflection), full `lemma_db`
  closedness/shape validation (m-C), and configurable `max_depth=512` / iterative
  `whnf` (D1).
- Complete m39-D accounting: tool-DAG `verify_sk_dag_nodes` stats tracked at every
  call site, `total_wall_sec_incl_serialize` reported on persistent updates,
  `cost_ledger.endo_state_json_bytes` populated in online incremental/unified runs,
  `discover_laws` `unique_eval_calls` honestly incremented, and 5-key candidate-status
  accounting (`tested`, `proved`, `refuted`, `invalid`, `unresolved`).
- `PersistentEndoState` v2 lossless compact serialization (`compact_storage=True`)
  and explicit evidence-separation policies (`historical`, `active_only`,
  `prune_superseded_sup1`) that keep proved-law validity immutable across supersession.
- Single uniform iterated equational expansion operator `expand_equational_knowledge`
  (no staged K3/K4 levels) acting over concrete ground relations, proved open laws,
  and high-support semantically refuted conjectures (`crit_pair`, `ground_law_overlap`,
  `refutation_spec`, `erase_lift`, `law_lgg`).
- Online unified law feedback (`law_feedback_source="endogenous_unified"`) and optional
  rewrite-mediated execution of uncached strictly smaller rewritten trees
  (`online_eval_uncached_rewrite=True`), honestly charging all evaluations to `exec_allocs`.
- Three first-class exploration policies under strict allocation parity:
  - `survival` (default): goal-free normalization-survival reinforcement
    (`c_marg + w_stk * c_stk`, zero goal sampling or goal tables).
  - `uniform`: fixed uniform legal-action sampling.
  - `hindsight`: goal-conditioned backoff table sampling.
- Cross-period policy retention (`policy_retain=True`, `policy_retain_decay=0.5`,
  sparse pruning `< policy_prune_threshold`) with lossless JSON checkpointing and
  explicit end-of-period partial-batch flush (`flush_final_batch=True`).
- Endogenous knowledge extraction (`extract_endogenous_knowledge`) with before/after
  delta counters for `sk_eval_allocs` and `sk_unique_evals_delta` (m-A).
- Persistent incremental endogenous extraction (`PersistentEndoState`) tracking
  active-shortest vs superseded ground equivalences, provenance (`carried_over`,
  `from_new_experience`, `retroactive_old_experience`), and reused verified evidence.
- Knowledge-from-knowledge derivation (`derive_knowledge_from_knowledge`: `erase_lift`,
  `law_lgg`, `crit_pair`) and deductive ground-equivalence explanation tracing
  (`explain_ground_eq_with_traces`).
- Optional online verified-law feedback (`online_law_feedback=True`, sources:
  `endogenous_incremental`, `endogenous`, `batch`) emitting independently verifiable
  contextual `RewriteTrace` records.
- Complete multi-category `cost_ledger` including itemized batch `discover_laws`
  verifier calls / `db_steps` / `db_ops` / wall times / JSON bytes (D2).
"""

from collections import Counter, deque
from dataclasses import dataclass, field
import bisect
import hashlib
import heapq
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
    VerifyCache,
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
    law_feedback_source: str = "batch"  # "batch" | "endogenous" | "endogenous_incremental" | "endogenous_unified" | "none"
    online_eval_uncached_rewrite: bool = False
    online_unified_max_rounds: int = 1
    online_theory_mode: str = "fresh"  # "fresh" | "raw" | "revise_v17" | "coherent"
    coherent_gate: bool = True
    coherent_delta: bool = True
    coherent_schedule: bool = True
    coherent_base_reconsider: bool = True
    coherent_retention: str = "logical"  # "logical" | "experience"
    coherent_gate_witness_sample: int = 32
    online_revision_rw_steps: int = 6
    online_revision_enable_phase2: bool = True
    online_revision_phase2_order: str = "largest_first"  # "largest_first" | "smallest_first"
    online_revision_phase2_max_cands: int = 200
    online_revision_phase2_max_nodes: int = 18
    online_revision_phase2_max_term_size: int = 14
    online_revision_phase2_short_steps: int = 2
    online_revision_phase2_enable_cm: bool = False
    online_revision_max_observed_terms: int = 400
    online_revision_verify_max_steps: int = 6000
    online_revision_verify_max_depth: int = 512
    online_revision_verify_max_ops: int = 500000
    charge_theory_to_budget: bool = False
    law_refresh_periods: list = field(default_factory=lambda: [2, 4, 6])
    online_law_max_tools_2var: int = 12
    online_law_max_tools_3var: int = 8
    online_rewrite_max_steps: int = 3
    endo_max_tree_leaves: int = 7
    endo_max_pat_size: int = 11
    endo_min_shared_support: int = 2
    endo_min_erase_support: int = 3
    endo_lgg_bucket_cap: int = 80
    endo_min_lgg_support: int = 2
    endo_max_lift_vars: int = 4
    endo_subsumption_max_steps: int = 4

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
            "law_feedback_source": str(self.law_feedback_source),
            "online_eval_uncached_rewrite": bool(self.online_eval_uncached_rewrite),
            "online_unified_max_rounds": int(self.online_unified_max_rounds),
            "online_theory_mode": str(self.online_theory_mode),
            "coherent_gate": bool(self.coherent_gate),
            "coherent_delta": bool(self.coherent_delta),
            "coherent_schedule": bool(self.coherent_schedule),
            "coherent_base_reconsider": bool(self.coherent_base_reconsider),
            "coherent_retention": str(self.coherent_retention),
            "coherent_gate_witness_sample": int(self.coherent_gate_witness_sample),
            "online_revision_rw_steps": int(self.online_revision_rw_steps),
            "online_revision_enable_phase2": bool(self.online_revision_enable_phase2),
            "online_revision_phase2_order": str(self.online_revision_phase2_order),
            "online_revision_phase2_max_cands": (
                None if self.online_revision_phase2_max_cands is None else int(self.online_revision_phase2_max_cands)
            ),
            "online_revision_phase2_max_nodes": int(self.online_revision_phase2_max_nodes),
            "online_revision_phase2_max_term_size": int(self.online_revision_phase2_max_term_size),
            "online_revision_phase2_short_steps": int(self.online_revision_phase2_short_steps),
            "online_revision_phase2_enable_cm": bool(self.online_revision_phase2_enable_cm),
            "online_revision_max_observed_terms": int(self.online_revision_max_observed_terms),
            "online_revision_verify_max_steps": int(self.online_revision_verify_max_steps),
            "online_revision_verify_max_depth": int(self.online_revision_verify_max_depth),
            "online_revision_verify_max_ops": int(self.online_revision_verify_max_ops),
            "charge_theory_to_budget": bool(self.charge_theory_to_budget),
            "law_refresh_periods": [int(x) for x in self.law_refresh_periods],
            "online_law_max_tools_2var": int(self.online_law_max_tools_2var),
            "online_law_max_tools_3var": int(self.online_law_max_tools_3var),
            "online_rewrite_max_steps": int(self.online_rewrite_max_steps),
            "endo_max_tree_leaves": int(self.endo_max_tree_leaves),
            "endo_max_pat_size": int(self.endo_max_pat_size),
            "endo_min_shared_support": int(self.endo_min_shared_support),
            "endo_min_erase_support": int(self.endo_min_erase_support),
            "endo_lgg_bucket_cap": int(self.endo_lgg_bucket_cap),
            "endo_min_lgg_support": int(self.endo_min_lgg_support),
            "endo_max_lift_vars": int(self.endo_max_lift_vars),
            "endo_subsumption_max_steps": int(self.endo_subsumption_max_steps),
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


def _pleaves(p):
    if isinstance(p, int):
        return 1
    if isinstance(p, list) and p[0] == "V":
        return 1
    return _pleaves(p[0]) + _pleaves(p[1])


def _pat_consts(p, out=None):
    if out is None:
        out = set()
    if isinstance(p, int):
        out.add(p)
    elif isinstance(p, list) and p[0] != "V":
        _pat_consts(p[0], out)
        _pat_consts(p[1], out)
    return out


def _accounting_boundary(charge_theory_to_budget=False):
    inc = ["exec_allocs", "theory_allocs"] if charge_theory_to_budget else ["exec_allocs"]
    exc = ["endo_verifier_db_ops", "verify_dag_db_ops", "batch_verifier_db_ops"]
    if not charge_theory_to_budget:
        exc.insert(0, "theory_allocs")
    return {
        "rollout_cap_includes": inc,
        "rollout_cap_excludes": exc,
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
    }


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


def _leftmost_head(pat):
    """Return (depth, tool_id) of leftmost leaf if constant, else None (variable-headed)."""
    cur = pat
    depth = 0
    while isinstance(cur, list) and cur[0] != "V":
        cur = cur[0]
        depth += 1
    if isinstance(cur, int):
        return (depth, cur)
    return None


def build_rule_index(rules):
    """Index rules by (leftmost_depth, tool_id) preserving exact first-match order."""
    wild = []
    by_key = {}
    for i, (lhs, _rhs) in enumerate(rules):
        hk = _leftmost_head(lhs)
        if hk is None:
            wild.append(i)
        else:
            by_key.setdefault(hk, []).append(i)
    if wild:
        for hk, idxs in by_key.items():
            by_key[hk] = sorted(idxs + wild)
    return (by_key, wild)


_CACHE_MISS = object()


def _pat_tkey(t):
    if type(t) is int:
        return t
    if t[0] == "V":
        return ("V", t[1])
    return (_pat_tkey(t[0]), _pat_tkey(t[1]))


def _dt_path(pat):
    out = []
    stack = [pat]
    while stack:
        p = stack.pop()
        if isinstance(p, int):
            out.append(p)
        elif isinstance(p, list) and p[0] == "V":
            out.append("*")
        elif isinstance(p, list):
            out.append("@")
            stack.append(p[1])
            stack.append(p[0])
        else:
            return None
    return out


def _dt_collect(node, s, rest, out):
    star = node.get("*")
    if star is not None:
        if rest is None:
            lv = star.get(None)
            if lv:
                out.extend(lv)
        else:
            _dt_collect(star, rest[0], rest[1], out)
    if isinstance(s, int):
        ch = node.get(s)
        if ch is not None:
            if rest is None:
                lv = ch.get(None)
                if lv:
                    out.extend(lv)
            else:
                _dt_collect(ch, rest[0], rest[1], out)
    elif isinstance(s, list) and s[0] != "V":
        ch = node.get("@")
        if ch is not None:
            _dt_collect(ch, s[0], (s[1], rest), out)


class _SpineRuleIndex:
    """Discrimination-tree rule index; cands(term) lists, in ascending rule order, every rule whose lhs can match term."""

    def __init__(self, pairs):
        self.pairs = list(pairs)
        self.root = {}
        self.always = []
        for i, (lhs, _rhs) in enumerate(self.pairs):
            self._insert(lhs, i)

    def _insert(self, lhs, i):
        path = _dt_path(lhs)
        if path is None:
            bisect.insort(self.always, i)
            return
        node = self.root
        for sym in path:
            nxt = node.get(sym)
            if nxt is None:
                nxt = {}
                node[sym] = nxt
            node = nxt
        node.setdefault(None, []).append(i)

    def _remove(self, lhs, i):
        path = _dt_path(lhs)
        if path is None:
            self.always.remove(i)
            return
        node = self.root
        for sym in path:
            node = node[sym]
        node[None].remove(i)

    def replace(self, idx, lhs, rhs):
        self._remove(self.pairs[idx][0], idx)
        self.pairs[idx] = (lhs, rhs)
        self._insert(lhs, idx)

    def cands(self, term):
        out = []
        _dt_collect(self.root, term, None, out)
        if self.always:
            out.extend(self.always)
        out.sort()
        pairs = self.pairs
        return [(i, pairs[i][0], pairs[i][1]) for i in out]


def _make_rw_nf(sr_pairs):
    """Return a memoized leftmost-outermost bounded normalizer for immutable sr_pairs."""
    sidx = _SpineRuleIndex(sr_pairs)
    step1_cache = {}
    nf_cache = {}

    def _step1(t):
        tk = _pat_tkey(t)
        hit = step1_cache.get(tk, _CACHE_MISS)
        if hit is not _CACHE_MISS:
            return hit
        for _ri, rl, rr in sidx.cands(t):
            env = {}
            if _match_pat(rl, t, env):
                out = _subst_pat_int(rr, env)
                step1_cache[tk] = out
                return out
        if type(t) is list and t[0] != "V":
            nl = _step1(t[0])
            if nl is not None:
                out = [nl, t[1]]
                step1_cache[tk] = out
                return out
            nr = _step1(t[1])
            if nr is not None:
                out = [t[0], nr]
                step1_cache[tk] = out
                return out
        step1_cache[tk] = None
        return None

    def _rw_nf(t, steps):
        tk = (_pat_tkey(t), steps)
        hit = nf_cache.get(tk, _CACHE_MISS)
        if hit is not _CACHE_MISS:
            return hit
        cur = t
        for _ in range(steps):
            nxt = _step1(cur)
            if nxt is None:
                break
            cur = nxt
        nf_cache[tk] = cur
        return cur

    return _rw_nf


def _spine_sig(t):
    n = 0
    while type(t) is list and t[0] != "V":
        t = t[0]
        n += 1
    return (t if type(t) is int else None), n


class _ExperienceCoverage:
    """Executable coverage of observed ground relations by bounded forward normalisation.

    A relation `a = b` is executable under a reducing rule list (canonical order, priority = index)
    when the leftmost-outermost normaliser of `_make_rw_nf` maps `a` and `b` to the same term within
    `rw_steps` steps each. `contributes_add` asks whether adding one rule makes some unexecutable
    relation executable; `contributes_remove` whether removing an alive rule makes some executable
    relation unexecutable. A rule that is never selected on a relation's normalisation path cannot
    change that path when removed, and a rule whose lhs matches no subterm on the path cannot
    change it when added, so only those relations are recomputed.

    Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
    """

    def __init__(self, sr_pairs, relations, rw_steps):
        self.rules = [(l, r) for l, r in sr_pairs]
        self.alive = [True] * len(self.rules)
        self.sidx = _SpineRuleIndex(self.rules)
        self.steps = int(rw_steps)
        self.rel = [(a, b) for a, b in relations]
        self._memo = {}
        self.explained = [False] * len(self.rel)
        self.used = [frozenset()] * len(self.rel)
        self.users = {}
        self.sub_index = {}
        self.g_subs = [()] * len(self.rel)
        for g in range(len(self.rel)):
            self._set_state(g)

    def _step(self, t, extra):
        if extra is None:
            tk = _pat_tkey(t)
            hit = self._memo.get(tk, _CACHE_MISS)
            if hit is not _CACHE_MISS:
                return hit
        res = self._step_raw(t, extra)
        if extra is None:
            self._memo[tk] = res
        return res

    def _step_raw(self, t, extra, skip=-1):
        ext_done = extra is None
        for i, rl, rr in self.sidx.cands(t):
            if not ext_done and i >= extra[2]:
                ext_done = True
                env = {}
                if _match_pat(extra[0], t, env):
                    return _subst_pat_int(extra[1], env), -1, []
            if not self.alive[i] or i == skip:
                continue
            env = {}
            if _match_pat(rl, t, env):
                return _subst_pat_int(rr, env), i, []
        if not ext_done:
            env = {}
            if _match_pat(extra[0], t, env):
                return _subst_pat_int(extra[1], env), -1, []
        if type(t) is list and t[0] != "V":
            for b in (0, 1):
                sub = self._step_raw(t[b], extra, skip) if (extra is not None or skip >= 0) else self._step(t[b], None)
                if sub is not None:
                    nt = [sub[0], t[1]] if b == 0 else [t[0], sub[0]]
                    return nt, sub[1], [b] + sub[2]
        return None

    def _path(self, t, extra=None, skip=-1, trace=False):
        cur = t
        used = set()
        terms = [t]
        steps = []
        for _ in range(self.steps):
            r = self._step(cur, None) if (extra is None and skip < 0) else self._step_raw(cur, extra, skip)
            if r is None:
                break
            nxt, rid, pth = r
            if trace:
                rl, rr = extra[:2] if rid < 0 else self.rules[rid]
                steps.append({"rule_lhs": rl, "rule_rhs": rr, "path": pth, "direction": "fwd", "to": nxt})
            cur = nxt
            used.add(rid)
            terms.append(cur)
        return cur, used, terms, steps

    def _set_state(self, g):
        for rid in self.used[g]:
            s = self.users.get(rid)
            if s is not None:
                s.discard(g)
        for key in self.g_subs[g]:
            ent = self.sub_index.get(key[0], {}).get(key[1])
            if ent is not None:
                ent[1].discard(g)
        a, b = self.rel[g]
        na, ua, ta, _ = self._path(a)
        nb, ub, tb, _ = self._path(b)
        self.explained[g] = na == nb
        self.used[g] = frozenset(ua | ub)
        for rid in self.used[g]:
            self.users.setdefault(rid, set()).add(g)
        keys = []
        if not self.explained[g]:
            seen = set()
            for term in ta + tb:
                for _pth, sub in _nonvar_paths(term):
                    sk = _pat_tkey(sub)
                    if sk in seen:
                        continue
                    seen.add(sk)
                    sig = _spine_sig(sub)
                    bucket = self.sub_index.setdefault(sig, {})
                    ent = bucket.get(sk)
                    if ent is None:
                        ent = [sub, set()]
                        bucket[sk] = ent
                    ent[1].add(g)
                    keys.append((sig, sk))
        self.g_subs[g] = tuple(keys)

    def _cands_add(self, lhs):
        head, m = _spine_sig(lhs)
        out = set()
        if head is not None:
            buckets = [self.sub_index.get((head, m), {})]
        else:
            buckets = [bk for (h, n), bk in self.sub_index.items() if n >= m]
        for bk in buckets:
            for sub, gs in bk.values():
                if gs and _match_pat(lhs, sub, {}):
                    out.update(gs)
        return sorted(g for g in out if not self.explained[g])

    def _witness(self, g, extra=None, skip=-1):
        a, b = self.rel[g]
        na0, _, _, _ = self._path(a)
        nb0, _, _, _ = self._path(b)
        na, _, _, sa = self._path(a, extra, skip, trace=True)
        nb, _, _, sb = self._path(b, extra, skip, trace=True)
        return {"relation_lhs": a, "relation_rhs": b, "left_trace": sa, "right_trace": sb,
                "left_nf": na, "right_nf": nb, "base_left_nf": na0, "base_right_nf": nb0}

    def contributes_add(self, lhs, rhs, prio):
        extra = (lhs, rhs, int(prio))
        for g in self._cands_add(lhs):
            a, b = self.rel[g]
            if self._path(a, extra)[0] == self._path(b, extra)[0]:
                wit = self._witness(g, extra=extra)
                wit["kind"] = "EXPERIENCE_ADD"
                return wit
        return None

    def contributes_remove(self, i):
        for g in sorted(self.users.get(i, ())):
            if not self.explained[g]:
                continue
            a, b = self.rel[g]
            if self._path(a, skip=i)[0] != self._path(b, skip=i)[0]:
                wit = self._witness(g)
                wit["kind"] = "EXPERIENCE_REMOVE"
                wit["without_left_nf"] = self._path(a, skip=i)[0]
                wit["without_right_nf"] = self._path(b, skip=i)[0]
                return wit
        return None

    def remove(self, i):
        self.alive[i] = False
        self._memo = {}
        for g in sorted(self.users.get(i, ())):
            self._set_state(g)

    def coverage(self):
        return sum(1 for x in self.explained if x)


def _rewrite_once_spine_alive(term, skip_idx, sidx, alive):
    for i, lhs, rhs in sidx.cands(term):
        if i == skip_idx or not alive[i]:
            continue
        env = {}
        if _match_pat(lhs, term, env):
            return _subst_pat_int(rhs, env), i
    if type(term) is list and term[0] != "V":
        nl, ri = _rewrite_once_spine_alive(term[0], skip_idx, sidx, alive)
        if ri >= 0:
            return [nl, term[1]], ri
        nr, ri = _rewrite_once_spine_alive(term[1], skip_idx, sidx, alive)
        if ri >= 0:
            return [term[0], nr], ri
    return term, -1


def _rewrite_once_with_step_spine_alive(term, skip_idx, path, sidx, alive):
    for i, lhs, rhs in sidx.cands(term):
        if i == skip_idx or not alive[i]:
            continue
        env = {}
        if _match_pat(lhs, term, env):
            new_sub = _subst_pat_int(rhs, env)
            return new_sub, {
                "rule_lhs": lhs,
                "rule_rhs": rhs,
                "path": list(path),
                "direction": "fwd",
                "to": new_sub,
            }
    if type(term) is list and term[0] != "V":
        nl, st = _rewrite_once_with_step_spine_alive(term[0], skip_idx, path + [0], sidx, alive)
        if st is not None:
            return [nl, term[1]], st
        nr, st = _rewrite_once_with_step_spine_alive(term[1], skip_idx, path + [1], sidx, alive)
        if st is not None:
            return [term[0], nr], st
    return term, None


def _rewrite_spine_alive_with_trace(term, skip_idx, max_steps, sidx, alive):
    cur = term
    trace = []
    for _ in range(int(max_steps)):
        nxt, step = _rewrite_once_with_step_spine_alive(cur, skip_idx, [], sidx, alive)
        if step is None:
            break
        cur = nxt
        step["to"] = cur
        trace.append(step)
    return cur, trace


def _rewrite_once_with_step_spine(term, path, sidx):
    for i, lhs, rhs in sidx.cands(term):
        env = {}
        if _match_pat(lhs, term, env):
            return _subst_pat_int(rhs, env), {
                "law_idx": i,
                "path": list(path),
                "subst": {str(k): v for k, v in env.items()},
                "direction": "fwd",
            }
    if type(term) is list and term[0] != "V":
        nl, st = _rewrite_once_with_step_spine(term[0], path + [0], sidx)
        if st is not None:
            return [nl, term[1]], st
        nr, st = _rewrite_once_with_step_spine(term[1], path + [1], sidx)
        if st is not None:
            return [term[0], nr], st
    return term, None


def _rewrite_spine_with_trace(term, sidx, max_steps=6):
    cur = term
    trace = []
    for _ in range(max_steps):
        nxt, step = _rewrite_once_with_step_spine(cur, [], sidx)
        if step is None:
            break
        cur = nxt
        trace.append(step)
    return cur, trace


def _rewrite_once_with_step(term, rules, skip_idx=-1, path=None, rule_index=None):
    if path is None:
        path = []
    if rule_index is not None:
        by_key, wild = rule_index
        hk = _leftmost_head(term)
        cand_idxs = by_key.get(hk, wild) if hk is not None else wild
        for i in cand_idxs:
            if i == skip_idx:
                continue
            lhs, rhs = rules[i]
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
    else:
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
        nl, st = _rewrite_once_with_step(term[0], rules, skip_idx, path + [0], rule_index)
        if st is not None:
            return [nl, term[1]], st
        nr, st = _rewrite_once_with_step(term[1], rules, skip_idx, path + [1], rule_index)
        if st is not None:
            return [term[0], nr], st
    return term, None


def rewrite_with_trace(term, rules, max_steps=6, skip_idx=-1, rule_index=None):
    cur = term
    trace = []
    for _ in range(max_steps):
        nxt, step = _rewrite_once_with_step(cur, rules, skip_idx=skip_idx, rule_index=rule_index)
        if step is None:
            break
        cur = nxt
        trace.append(step)
    return cur, trace


def _rewrite_once_with_step_alive(term, rules, skip_idx, path, by_key, wild, alive):
    hk = _leftmost_head(term)
    cand_idxs = by_key.get(hk, wild) if hk is not None else wild
    for i in cand_idxs:
        if i == skip_idx or not alive[i]:
            continue
        lhs, rhs = rules[i]
        env = {}
        if _match_pat(lhs, term, env):
            new_sub = _subst_pat_int(rhs, env)
            step = {
                "rule_lhs": lhs,
                "rule_rhs": rhs,
                "path": list(path),
                "direction": "fwd",
                "to": new_sub,
            }
            return new_sub, step
    if isinstance(term, list) and term[0] != "V":
        nl, st = _rewrite_once_with_step_alive(term[0], rules, skip_idx, path + [0], by_key, wild, alive)
        if st is not None:
            return [nl, term[1]], st
        nr, st = _rewrite_once_with_step_alive(term[1], rules, skip_idx, path + [1], by_key, wild, alive)
        if st is not None:
            return [term[0], nr], st
    return term, None


def _rewrite_alive_with_trace(term, rules, skip_idx, max_steps, by_key, wild, alive):
    cur = term
    trace = []
    for _ in range(int(max_steps)):
        nxt, step = _rewrite_once_with_step_alive(cur, rules, skip_idx, [], by_key, wild, alive)
        if step is None:
            break
        cur = nxt
        step["to"] = cur
        trace.append(step)
    return cur, trace


def _rewrite_once_alive(term, rules, skip_idx, by_key, wild, alive):
    hk = _leftmost_head(term)
    cand_idxs = by_key.get(hk, wild) if hk is not None else wild
    for i in cand_idxs:
        if i == skip_idx or not alive[i]:
            continue
        lhs, rhs = rules[i]
        env = {}
        if _match_pat(lhs, term, env):
            return _subst_pat_int(rhs, env), i
    if isinstance(term, list) and term[0] != "V":
        nl, ri = _rewrite_once_alive(term[0], rules, skip_idx, by_key, wild, alive)
        if ri >= 0:
            return [nl, term[1]], ri
        nr, ri = _rewrite_once_alive(term[1], rules, skip_idx, by_key, wild, alive)
        if ri >= 0:
            return [term[0], nr], ri
    return term, -1


def lossless_backward_subsumption(laws, max_steps=6):
    """Prune law i only if remaining laws rewrite lhs_i -> rhs_i within max_steps.

    Uses reverse rule-dependency tracking with a max-heap so the exact largest
    prunable rule is removed in identical order to naive full-rescan iteration.
    """
    n = len(laws)
    if n == 0:
        return []
    pairs = [(lw["lhs"], lw["rhs"]) for lw in laws]
    sidx = _SpineRuleIndex(pairs)
    alive = [True] * n
    in_dirty = [True] * n
    dirty = [-i for i in range(n - 1, -1, -1)]
    heapq.heapify(dirty)
    dependents = [[] for _ in range(n)]

    while dirty:
        pos = -heapq.heappop(dirty)
        in_dirty[pos] = False
        if not alive[pos]:
            continue
        lhs_i, rhs_i = pairs[pos]
        cur = lhs_i
        used = []
        for _ in range(max_steps):
            nxt, ri = _rewrite_once_spine_alive(cur, pos, sidx, alive)
            if ri < 0:
                break
            used.append(ri)
            cur = nxt
        if cur == rhs_i:
            alive[pos] = False
            deps = dependents[pos]
            if deps:
                dependents[pos] = []
                for d in deps:
                    if alive[d] and not in_dirty[d]:
                        in_dirty[d] = True
                        heapq.heappush(dirty, -d)
        else:
            for ri in set(used):
                dependents[ri].append(pos)

    return [laws[i] for i in range(n) if alive[i]]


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


# ---------------------------------------------------------------------------
# Shared pattern generalization, unification, persistent extraction & proof
# ---------------------------------------------------------------------------

def _pat_subs(p):
    s = {}

    def w(t):
        k = _stable_pat_key(t)
        if k not in s:
            s[k] = t
        if isinstance(t, list) and len(t) == 2 and t[0] != "V":
            w(t[0])
            w(t[1])

    w(p)
    return s


def _rep_all(p, tk, rv):
    if _stable_pat_key(p) == tk:
        return rv
    if isinstance(p, list) and len(p) == 2 and p[0] != "V":
        return [_rep_all(p[0], tk, rv), _rep_all(p[1], tk, rv)]
    return p


def _leaf_paths(p, pfx=()):
    if type(p) is int:
        return [(pfx, p)]
    if isinstance(p, list) and len(p) == 2 and p[0] != "V":
        return _leaf_paths(p[0], pfx + (0,)) + _leaf_paths(p[1], pfx + (1,))
    return []


def _has_var(p):
    if isinstance(p, list) and len(p) == 2:
        return p[0] == "V" or _has_var(p[0]) or _has_var(p[1])
    return False


def _const_paths(p, pfx=()):
    if type(p) is int:
        return [(pfx, p)]
    if isinstance(p, list) and len(p) == 2 and p[0] != "V":
        out = []
        if not _has_var(p):
            out.append((pfx, p))
        out.extend(_const_paths(p[0], pfx + (0,)))
        out.extend(_const_paths(p[1], pfx + (1,)))
        return out
    return []


def _rep_path(p, pth, rv):
    if not pth:
        return rv
    if pth[0] == 0:
        return [_rep_path(p[0], pth[1:], rv), p[1]]
    return [p[0], _rep_path(p[1], pth[1:], rv)]


def _is_nonlinear(p):
    seen = set()
    stk = [p]
    while stk:
        c = stk.pop()
        if isinstance(c, list) and len(c) == 2:
            if c[0] == "V":
                v = c[1]
                if v in seen:
                    return True
                seen.add(v)
            else:
                stk.append(c[0])
                stk.append(c[1])
    return False


def _skel(p, d=2):
    if d == 0:
        return "*"
    if isinstance(p, list) and len(p) == 2 and p[0] != "V":
        return f"({_skel(p[0], d - 1)},{_skel(p[1], d - 1)})"
    return "A"


def _lgg_pair(a, b):
    env = {}
    nxt = [0]

    def go(x, y):
        if x == y:
            return x
        if (
            isinstance(x, list) and len(x) == 2 and x[0] != "V"
            and isinstance(y, list) and len(y) == 2 and y[0] != "V"
        ):
            return [go(x[0], y[0]), go(x[1], y[1])]
        kk = (_stable_pat_key(x), _stable_pat_key(y))
        v = env.get(kk)
        if v is None:
            v = nxt[0]
            nxt[0] += 1
            env[kk] = v
        return ["V", v]

    return go(a, b)


def _shift_vars(p, off):
    if type(p) is int:
        return p
    if p[0] == "V":
        return ["V", p[1] + off]
    return [_shift_vars(p[0], off), _shift_vars(p[1], off)]


def _apply_sub(p, sub):
    if type(p) is int:
        return p
    if p[0] == "V":
        v = p[1]
        return _apply_sub(sub[v], sub) if v in sub else p
    return [_apply_sub(p[0], sub), _apply_sub(p[1], sub)]


def _occurs_var(v, t, sub):
    if type(t) is int:
        return False
    if t[0] == "V":
        w = t[1]
        if w == v:
            return True
        return _occurs_var(v, sub[w], sub) if w in sub else False
    return _occurs_var(v, t[0], sub) or _occurs_var(v, t[1], sub)


def _unify_pats(a, b):
    sub = {}
    stk = [(a, b)]
    while stk:
        x, y = stk.pop()
        while isinstance(x, list) and x[0] == "V" and x[1] in sub:
            x = sub[x[1]]
        while isinstance(y, list) and y[0] == "V" and y[1] in sub:
            y = sub[y[1]]
        if x == y:
            continue
        if isinstance(x, list) and x[0] == "V":
            if _occurs_var(x[1], y, sub):
                return None
            sub[x[1]] = y
        elif isinstance(y, list) and y[0] == "V":
            if _occurs_var(y[1], x, sub):
                return None
            sub[y[1]] = x
        elif isinstance(x, list) and isinstance(y, list):
            stk.append((x[0], y[0]))
            stk.append((x[1], y[1]))
        else:
            return None
    return sub


def _nonvar_paths(p, pfx=()):
    if type(p) is int:
        return [(pfx, p)]
    if isinstance(p, list) and len(p) == 2 and p[0] != "V":
        return [(pfx, p)] + _nonvar_paths(p[0], pfx + (0,)) + _nonvar_paths(p[1], pfx + (1,))
    return []


def _pat_to_str_key(p):
    if type(p) is int:
        return str(p)
    if p[0] == "V":
        return f"v{p[1]}"
    return f"({_pat_to_str_key(p[0])},{_pat_to_str_key(p[1])})"


def _eq_key_pair(l, r):
    return (_pat_to_str_key(l), _pat_to_str_key(r))


def eq_key_str(l, r):
    return f"{_pat_to_str_key(l)}=={_pat_to_str_key(r)}"


_BASE_ENDO_SOURCES = frozenset({"shared_abs", "erase_abs", "plotkin_lgg", "iter_lift"})
_VALID_THEORY_MODES = ("fresh", "raw", "revise_v17", "coherent")


def _revision_law_sort_key(d, base_keys):
    k = _eq_key_pair(d["lhs"], d["rhs"])
    lsz = int(d.get("lhs_size", _psize(d["lhs"])))
    rsz = int(d.get("rhs_size", _psize(d["rhs"])))
    return (
        lsz + rsz,
        lsz,
        rsz,
        0 if k in base_keys else 1,
        _stable_pat_key(d["lhs"]),
        _stable_pat_key(d["rhs"]),
    )


def _embed_rewrite_steps(start_term, trace, rules_pairs):
    cur = start_term
    out = []
    for st in trace:
        rl, rr = rules_pairs[int(st["law_idx"])]
        pth = [int(x) for x in st["path"]]
        sub = _get_at_path(cur, pth)
        env = {}
        if not _match_pat(rl, sub, env):
            raise RuntimeError("Internal mismatch embedding rewrite trace step")
        cur = _rep_path(cur, pth, _subst_pat_int(rr, env))
        out.append({
            "rule_lhs": rl,
            "rule_rhs": rr,
            "path": pth,
            "direction": "fwd",
            "to": cur,
        })
    return out


def _embed_entail_steps(steps, all_rules_pairs):
    out = []
    for st in steps:
        rl, rr = all_rules_pairs[int(st["rule_idx"])]
        out.append({
            "rule_lhs": rl,
            "rule_rhs": rr,
            "path": [int(x) for x in st["path"]],
            "direction": str(st["direction"]),
            "to": st["to"],
        })
    return out


def _get_at_path(term, path):
    cur = term
    for b in path:
        if not (isinstance(cur, list) and len(cur) == 2 and cur[0] != "V") or b not in (0, 1):
            return None
        cur = cur[b]
    return cur


def _apply_embedded_step(term, step):
    rl = step["rule_lhs"]
    rr = step["rule_rhs"]
    dr = step.get("direction", "fwd")
    if dr == "fwd":
        src, dst = rl, rr
    elif dr == "bwd":
        src, dst = rr, rl
    else:
        return None
    pth = step["path"]
    sub = _get_at_path(term, pth)
    if sub is None:
        return None
    env = {}
    if not _match_pat(src, sub, env):
        return None
    nxt = _rep_path(term, pth, _subst_pat_int(dst, env))
    if "to" in step and nxt != step["to"]:
        return None
    return nxt


def partition_ground_by_laws(ground_eqs, sr_laws, max_rw_steps=6, include_traces=True):
    """Partition concrete Tier-1 ground equations into bounded-rewrite joinable vs irreducible."""
    sr_pairs = [(d["lhs"], d["rhs"]) if isinstance(d, dict) else (d[0], d[1]) for d in sr_laws]
    sr_idx = build_rule_index(sr_pairs) if sr_pairs else None
    joinable = []
    irreducible = []
    for gl, gr in ground_eqs:
        if sr_pairs:
            ln, tl = rewrite_with_trace(gl, sr_pairs, max_steps=int(max_rw_steps), rule_index=sr_idx)
            rn, tr = rewrite_with_trace(gr, sr_pairs, max_steps=int(max_rw_steps), rule_index=sr_idx)
        else:
            ln, rn, tl, tr = gl, gr, [], []
        if ln == rn:
            rec = {"lhs": gl, "rhs": gr, "meeting_term": ln}
            if include_traces:
                rec["left_trace"] = _embed_rewrite_steps(gl, tl, sr_pairs)
                rec["right_trace"] = _embed_rewrite_steps(gr, tr, sr_pairs)
            joinable.append(rec)
        else:
            irreducible.append([gl, gr])
    return {
        "total_count": int(len(ground_eqs)),
        "joinable_count": int(len(joinable)),
        "irreducible_count": int(len(irreducible)),
        "joinable_frac": round(len(joinable) / len(ground_eqs), 6) if ground_eqs else 0.0,
        "max_rw_steps": int(max_rw_steps),
        "joinable": joinable,
        "irreducible": irreducible,
    }


def audit_tool_dependencies(tool_eids, id_pair, active_laws, dormant_laws=(), irreducible_ground=()):
    """Audit executable tool references and transitive DAG dependencies over promoted_tool_eids."""
    n_tools = len(tool_eids)
    eid_to_tidx = {int(e): i for i, e in enumerate(tool_eids)}
    in_act = set()
    for d in active_laws:
        l, r = (d["lhs"], d["rhs"]) if isinstance(d, dict) else (d[0], d[1])
        in_act |= _pat_consts(l) | _pat_consts(r)
    in_dorm = set()
    for d in dormant_laws:
        l, r = (d["lhs"], d["rhs"]) if isinstance(d, dict) else (d[0], d[1])
        in_dorm |= _pat_consts(l) | _pat_consts(r)
    in_gnd = set()
    for g in irreducible_ground:
        l, r = (g["lhs"], g["rhs"]) if isinstance(g, dict) else (g[0], g[1])
        in_gnd |= _pat_consts(l) | _pat_consts(r)
    dep_eids = set()
    stack = [int(tool_eids[i]) for i in sorted(in_act) if 0 <= i < n_tools]
    while stack:
        u = stack.pop()
        if u in dep_eids or u < 0 or u >= len(id_pair):
            continue
        dep_eids.add(u)
        pair = id_pair[u]
        if pair is not None:
            stack.append(int(pair[0]))
            stack.append(int(pair[1]))
    in_dag_dep = {eid_to_tidx[e] for e in dep_eids if e in eid_to_tidx}
    all_t = set(range(n_tools))
    unref_laws = sorted(all_t - (in_act | in_dorm | in_dag_dep))
    return {
        "policy": "MAINTAIN_TOOL_IMMUTABLE_DAG_PREFIX",
        "n_tools": int(n_tools),
        "in_active_laws_count": int(len(in_act & all_t)),
        "in_dormant_laws_count": int(len(in_dorm & all_t)),
        "in_irreducible_ground_count": int(len(in_gnd & all_t)),
        "in_dag_dep_only_count": int(len((in_dag_dep - in_act) & all_t)),
        "unreferenced_by_laws_count": int(len(unref_laws)),
        "unreferenced_by_laws_indices": unref_laws,
    }


def _canonical_sr_pairs(pairs, base_keys):
    return sorted(pairs, key=lambda p: _revision_law_sort_key({"lhs": p[0], "rhs": p[1]}, base_keys))


def _experience_witness_check(wit, rules_ordered, law_key, kind, rw_steps):
    """Replay an experience witness against `rules_ordered`, the reducing rules in canonical order that
    contain the law `law_key` (for kind "remove" the list before removal, for "add" the list after
    addition). The traces must replay with these rules, meet, and use the law; the recorded normal forms
    with and without the law must be those of a fresh bounded normaliser, and differ without the law."""
    if not isinstance(wit, dict):
        return "missing"
    exp_kind = "EXPERIENCE_REMOVE" if kind == "remove" else "EXPERIENCE_ADD"
    if wit.get("kind") != exp_kind:
        return "kind"
    keys = [eq_key_str(l, r) for l, r in rules_ordered]
    if law_key not in keys:
        return "law_not_in_rules"
    allowed = set(keys)
    ends = []
    used = set()
    for side, trace in (("relation_lhs", "left_trace"), ("relation_rhs", "right_trace")):
        cur = wit[side]
        for st in wit[trace]:
            rk = eq_key_str(st["rule_lhs"], st["rule_rhs"])
            if rk not in allowed or st.get("direction", "fwd") != "fwd":
                return "rule_not_allowed"
            used.add(rk)
            nxt = _apply_embedded_step(cur, st)
            if nxt is None:
                return "step"
            cur = nxt
        ends.append(cur)
    if ends[0] != ends[1] or ends[0] != wit["left_nf"] or ends[1] != wit["right_nf"]:
        return "not_joined"
    if law_key not in used:
        return "law_unused"
    a, b = wit["relation_lhs"], wit["relation_rhs"]
    steps = int(rw_steps)
    nf_with = _make_rw_nf([tuple(p) for p in rules_ordered])
    if nf_with(a, steps) != wit["left_nf"] or nf_with(b, steps) != wit["right_nf"]:
        return "nf_with_mismatch"
    without = [tuple(p) for p, k in zip(rules_ordered, keys) if k != law_key]
    if without:
        nf_wo = _make_rw_nf(without)
        oa, ob = nf_wo(a, steps), nf_wo(b, steps)
    else:
        oa, ob = a, b
    rec = (wit["without_left_nf"], wit["without_right_nf"]) if kind == "remove" else (wit["base_left_nf"], wit["base_right_nf"])
    if (oa, ob) != tuple(rec):
        return "nf_without_mismatch"
    if oa == ob:
        return "joined_without"
    return "ok"


def verify_revision_audit_sequence(
    audit,
    lemma_db,
    tool_eids,
    verify_modified=True,
    verify_max_steps=6000,
    verify_max_depth=512,
    verify_max_ops=500000,
):
    """Replay a revise_knowledge_state audit sequentially from inputs to final operational pools."""
    alive_sr = {eq_key_str(l, r): (l, r) for l, r in audit["input_sr"]}
    alive_bal = {eq_key_str(l, r): (l, r) for l, r in audit["input_bal"]}
    in_dorm_sr = {eq_key_str(l, r): (l, r) for l, r in audit["input_dorm_sr"]}
    in_dorm_bal = {eq_key_str(l, r): (l, r) for l, r in audit["input_dorm_bal"]}
    new_dorm_sr = {}
    new_dorm_bal = {}
    sr_frozen_for_bal = None
    promoted_sr = {}
    entered_p2 = False
    entered_p3 = False
    out_dorm_sr = None
    out_dorm_bal = None
    deleted_keys = set()
    witness_failures = []
    mod_reproof_failures = 0
    bad_epistemic = 0
    exp_bkeys = {tuple(k.split("==")) for k in (audit.get("revision_base_keys") or ())}
    rw_steps_x = int(audit.get("max_rw_steps", 6))

    def _enter_p2():
        nonlocal entered_p2
        if not entered_p2:
            alive_sr.update(promoted_sr)
            promoted_sr.clear()
            entered_p2 = True

    def _enter_p3():
        nonlocal entered_p3, out_dorm_sr, out_dorm_bal
        _enter_p2()
        if not entered_p3:
            out_dorm_sr = dict(new_dorm_sr)
            out_dorm_bal = dict(new_dorm_bal)
            entered_p3 = True

    def _replay_trace(start_t, steps, allowed_sr, allowed_bal=None, forbid_key=None):
        cur = start_t
        for st in steps:
            rk = eq_key_str(st["rule_lhs"], st["rule_rhs"])
            if forbid_key is not None and rk == forbid_key:
                return None, "self_rule_used"
            dr = st.get("direction", "fwd")
            in_s = rk in allowed_sr
            in_b = allowed_bal is not None and rk in allowed_bal
            if dr == "fwd":
                if not (in_s or in_b):
                    return None, f"rule_not_alive:{rk}"
            elif dr == "bwd":
                if not in_b:
                    return None, f"bwd_rule_not_balanced_alive:{rk}"
            else:
                return None, f"bad_dir:{dr}"
            nxt = _apply_embedded_step(cur, st)
            if nxt is None:
                return None, "step_apply_failed"
            cur = nxt
        return cur, "ok"

    for idx, ev in enumerate(audit["decision_log"]):
        ep = str(ev.get("epistemic_status", ""))
        if ep in ("REFUTED", "INVALID_EVIDENCE"):
            bad_epistemic += 1
        ph = ev["phase"]
        act = ev["action"]
        ol0, or0 = ev["orig_lhs"], ev["orig_rhs"]
        ok = eq_key_str(ol0, or0)
        if ph == "phase1_inter_reduce_sr":
            if ok not in alive_sr:
                witness_failures.append((idx, "orig_not_in_alive_sr"))
                continue
            ln, ml = _replay_trace(ol0, ev["left_trace"], alive_sr, forbid_key=ok)
            rn, mr = _replay_trace(or0, ev["right_trace"], alive_sr, forbid_key=ok)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                witness_failures.append((idx, f"p1_sr_trace:{ml}/{mr}"))
                continue
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    witness_failures.append((idx, "p1_sr_not_joinable"))
                    continue
                alive_sr.pop(ok)
                deleted_keys.add(ok)
            elif act == "DELETE_EQUIVALENT":
                ori = _orient_law(ln, rn)
                if ori is None:
                    witness_failures.append((idx, "p1_sr_orient_none"))
                    continue
                nk = eq_key_str(ori[0], ori[1])
                if nk == ok or (nk not in alive_sr and nk not in alive_bal):
                    witness_failures.append((idx, "p1_sr_equiv_target_missing"))
                    continue
                alive_sr.pop(ok)
                deleted_keys.add(ok)
            elif act in ("MODIFY_SR_TO_SR", "MODIFY_SR_TO_BAL"):
                ori = _orient_law(ln, rn)
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                if ori is None or ori[0] != nl or ori[1] != nr:
                    witness_failures.append((idx, "p1_sr_mod_orient_mismatch"))
                    continue
                if not ev.get("revision_parents") or pat_has_primitive_ks(nl, tool_eids) or pat_has_primitive_ks(nr, tool_eids):
                    witness_failures.append((idx, "p1_sr_mod_parents_or_ks"))
                    continue
                if verify_modified:
                    st_v, _ = verify_open_equiv_db(nl, nr, lemma_db, max_steps=verify_max_steps, max_depth=verify_max_depth, max_ops=verify_max_ops)
                    if st_v != VerifyStatus.PROVED:
                        mod_reproof_failures += 1
                nk = eq_key_str(nl, nr)
                if nk in alive_sr or nk in alive_bal:
                    witness_failures.append((idx, "p1_sr_mod_dup"))
                    continue
                alive_sr.pop(ok)
                if act == "MODIFY_SR_TO_SR":
                    if _psize(nr) >= _psize(nl):
                        witness_failures.append((idx, "p1_sr_mod_not_reducing"))
                        continue
                    alive_sr[nk] = (nl, nr)
                else:
                    if _psize(nr) != _psize(nl):
                        witness_failures.append((idx, "p1_sr_mod_not_balanced"))
                        continue
                    alive_bal[nk] = (nl, nr)
            else:
                witness_failures.append((idx, f"unknown_p1_sr:{act}"))
        elif ph == "phase1_inter_reduce_bal":
            if sr_frozen_for_bal is None:
                sr_frozen_for_bal = dict(alive_sr)
            if ok not in alive_bal:
                witness_failures.append((idx, "orig_not_in_alive_bal"))
                continue
            ln, ml = _replay_trace(ol0, ev["left_trace"], sr_frozen_for_bal)
            rn, mr = _replay_trace(or0, ev["right_trace"], sr_frozen_for_bal)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                witness_failures.append((idx, f"p1_bal_trace:{ml}/{mr}"))
                continue
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    witness_failures.append((idx, "p1_bal_not_joinable"))
                    continue
                alive_bal.pop(ok)
                deleted_keys.add(ok)
            elif act == "DELETE_EQUIVALENT":
                ori = _orient_law(ln, rn)
                if ori is None:
                    witness_failures.append((idx, "p1_bal_orient_none"))
                    continue
                nk = eq_key_str(ori[0], ori[1])
                if nk == ok or (nk not in sr_frozen_for_bal and nk not in promoted_sr and nk not in alive_bal):
                    witness_failures.append((idx, "p1_bal_equiv_target_missing"))
                    continue
                alive_bal.pop(ok)
                deleted_keys.add(ok)
            elif act in ("MODIFY_BAL_TO_SR", "MODIFY_BAL_TO_BAL"):
                ori = _orient_law(ln, rn)
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                if ori is None or ori[0] != nl or ori[1] != nr:
                    witness_failures.append((idx, "p1_bal_mod_orient_mismatch"))
                    continue
                if not ev.get("revision_parents") or pat_has_primitive_ks(nl, tool_eids) or pat_has_primitive_ks(nr, tool_eids):
                    witness_failures.append((idx, "p1_bal_mod_parents_or_ks"))
                    continue
                if verify_modified:
                    st_v, _ = verify_open_equiv_db(nl, nr, lemma_db, max_steps=verify_max_steps, max_depth=verify_max_depth, max_ops=verify_max_ops)
                    if st_v != VerifyStatus.PROVED:
                        mod_reproof_failures += 1
                nk = eq_key_str(nl, nr)
                if nk in sr_frozen_for_bal or nk in promoted_sr or nk in alive_bal:
                    witness_failures.append((idx, "p1_bal_mod_dup"))
                    continue
                alive_bal.pop(ok)
                if act == "MODIFY_BAL_TO_SR":
                    if _psize(nr) >= _psize(nl):
                        witness_failures.append((idx, "p1_bal_mod_not_reducing"))
                        continue
                    promoted_sr[nk] = (nl, nr)
                else:
                    if _psize(nr) != _psize(nl):
                        witness_failures.append((idx, "p1_bal_mod_not_balanced"))
                        continue
                    alive_bal[nk] = (nl, nr)
            else:
                witness_failures.append((idx, f"unknown_p1_bal:{act}"))
        elif ph == "phase2_entailment":
            _enter_p2()
            kind = ev["kind"]
            pool = alive_sr if kind == "sr" else alive_bal
            if ok not in pool:
                witness_failures.append((idx, "p2_orig_not_alive"))
                continue
            if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_ENTAILED_SHORTCUT",
                       "MAINTAIN_EXECUTABLE_EXPERIENCE"):
                ln, ml = _replay_trace(ol0, ev["left_steps"], alive_sr, alive_bal, forbid_key=ok)
                rn, mr = _replay_trace(or0, ev["right_steps"], alive_sr, alive_bal, forbid_key=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    witness_failures.append((idx, f"p2_entail_replay:{ml}/{mr}"))
                    continue
                if act == "MAINTAIN_EXECUTABLE_EXPERIENCE":
                    msg_x = _experience_witness_check(
                        ev.get("experience_witness"), _canonical_sr_pairs(alive_sr.values(), exp_bkeys), ok, "remove", rw_steps_x
                    )
                    if msg_x != "ok":
                        witness_failures.append((idx, f"p2_experience:{msg_x}"))
                    continue
                if act == "DELETE_ENTAILED_SHORT":
                    pool.pop(ok)
                    deleted_keys.add(ok)
                elif act == "DEACTIVATE_ENTAILED_COSTLY":
                    pair = pool.pop(ok)
                    (new_dorm_sr if kind == "sr" else new_dorm_bal)[ok] = pair
            elif act == "MAINTAIN_INDEPENDENT_CM":
                all_oth = [p for k, p in alive_sr.items() if k != ok] + [p for k, p in alive_bal.items() if k != ok]
                ok_cm, msg_cm = verify_birkhoff_countermodel(ol0, or0, all_oth, ev["countermodel"], lemma_db=lemma_db)
                if not ok_cm:
                    witness_failures.append((idx, f"p2_cm:{msg_cm}"))
            elif act in ("MAINTAIN_UNESTABLISHED_3VAL", "MAINTAIN_NOT_PROVED_ENTAILED_2VAL"):
                pass
            else:
                witness_failures.append((idx, f"unknown_p2:{act}"))
        elif ph == "phase3_dormant_review":
            _enter_p3()
            kind = ev["kind"]
            src_d = in_dorm_sr if kind == "sr" else in_dorm_bal
            if ok not in src_d:
                witness_failures.append((idx, "p3_orig_not_in_input_dorm"))
                continue
            pair = src_d.pop(ok)
            if act == "DORMANT_ALREADY_PRESENT":
                if ok not in alive_sr and ok not in alive_bal and ok not in out_dorm_sr and ok not in out_dorm_bal:
                    witness_failures.append((idx, "p3_claimed_present_missing"))
            elif act == "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE":
                if ok not in deleted_keys:
                    witness_failures.append((idx, "p3_claimed_deleted_missing"))
            elif act in ("DORMANT_DELETE_NOW_SHORT", "DORMANT_KEEP"):
                ln, ml = _replay_trace(ol0, ev["left_steps"], alive_sr, alive_bal, forbid_key=ok)
                rn, mr = _replay_trace(or0, ev["right_steps"], alive_sr, alive_bal, forbid_key=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    witness_failures.append((idx, f"p3_entail_replay:{ml}/{mr}"))
                    continue
                if act == "DORMANT_DELETE_NOW_SHORT":
                    deleted_keys.add(ok)
                else:
                    (out_dorm_sr if kind == "sr" else out_dorm_bal)[ok] = pair
            elif act == "REACTIVATE_NOT_PROVED_ENTAILED_2VAL":
                (alive_sr if kind == "sr" else alive_bal)[ok] = pair
            elif act == "REACTIVATE_EXECUTABLE_EXPERIENCE":
                if kind != "sr":
                    witness_failures.append((idx, "p3_experience_not_sr"))
                    continue
                ln, ml = _replay_trace(ol0, ev["left_steps"], alive_sr, alive_bal, forbid_key=ok)
                rn, mr = _replay_trace(or0, ev["right_steps"], alive_sr, alive_bal, forbid_key=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    witness_failures.append((idx, f"p3_entail_replay:{ml}/{mr}"))
                    continue
                msg_x = _experience_witness_check(
                    ev.get("experience_witness"), _canonical_sr_pairs(list(alive_sr.values()) + [pair], exp_bkeys), ok, "add",
                    rw_steps_x,
                )
                if msg_x != "ok":
                    witness_failures.append((idx, f"p3_experience:{msg_x}"))
                    continue
                alive_sr[ok] = pair
            elif act == "REACTIVATE_OBSERVED_SHORTCUT":
                if kind != "sr":
                    witness_failures.append((idx, "p3_shortcut_not_sr"))
                    continue
                trig = ev["trigger_term"]
                rw_d, _ = rewrite_with_trace(trig, [pair], max_steps=1)
                sr_list = list(alive_sr.values())
                rw_a, _ = rewrite_with_trace(trig, sr_list, max_steps=int(audit.get("max_rw_steps", 6))) if sr_list else (trig, [])
                if _psize(rw_d) >= _psize(rw_a) or rw_d != ev["dormant_rewritten"]:
                    witness_failures.append((idx, "p3_shortcut_not_strictly_smaller"))
                    continue
                alive_sr[ok] = pair
            else:
                witness_failures.append((idx, f"unknown_p3:{act}"))
        else:
            witness_failures.append((idx, f"unknown_phase:{ph}"))

    _enter_p3()
    exact_match = (
        sorted(alive_sr) == sorted(audit["output_sr_keys"])
        and sorted(alive_bal) == sorted(audit["output_bal_keys"])
        and sorted(out_dorm_sr) == sorted(audit["output_dorm_sr_keys"])
        and sorted(out_dorm_bal) == sorted(audit["output_dorm_bal_keys"])
        and len(in_dorm_sr) == 0
        and len(in_dorm_bal) == 0
    )
    final_op = set(alive_sr) | set(alive_bal) | set(out_dorm_sr) | set(out_dorm_bal)
    leaked_deleted = sorted((deleted_keys | set(audit.get("deleted_keys", ()))) & final_op)
    return {
        "ok": (
            len(witness_failures) == 0
            and mod_reproof_failures == 0
            and bad_epistemic == 0
            and exact_match
            and len(leaked_deleted) == 0
        ),
        "witness_failures": witness_failures,
        "mod_reproof_failures": int(mod_reproof_failures),
        "bad_epistemic": int(bad_epistemic),
        "exact_match": bool(exact_match),
        "leaked_deleted": leaked_deleted,
    }


def _is_direct_mult(ol, or_):
    return type(or_) is int and isinstance(ol, list) and type(ol[0]) is int and type(ol[1]) is int


def _blank_vcounts():
    return {"PROVED": 0, "REFUTED": 0, "INVALID_EVIDENCE": 0, "UNRESOLVED": 0}


def explain_ground_eq_with_traces(
    lhs,
    rhs,
    rules_2a,
    rules_2b=None,
    max_fwd_steps=6,
    max_bridge_expansions=24,
    idx_2a=None,
):
    """Attempt to deductively join `lhs` and `rhs` using verified rewrite traces.

    `rules_2a` are indexed 0..len(rules_2a)-1; optional balanced `rules_2b` are
    indexed len(rules_2a)..len(rules_2a)+len(rules_2b)-1.
    Returns (explained: bool, common_term, trace_l, trace_r) verifiable via
    `verify_rewrite_trace` against `rules_2a + rules_2b`.
    """
    p2a = [(r["lhs"], r["rhs"]) if isinstance(r, dict) else r for r in rules_2a]
    p2b = [(r["lhs"], r["rhs"]) if isinstance(r, dict) else r for r in (rules_2b or [])]
    if idx_2a is None and p2a:
        idx_2a = build_rule_index(p2a)

    nl, tr_l = rewrite_with_trace(lhs, p2a, max_steps=max_fwd_steps, rule_index=idx_2a) if p2a else (lhs, [])
    nr, tr_r = rewrite_with_trace(rhs, p2a, max_steps=max_fwd_steps, rule_index=idx_2a) if p2a else (rhs, [])
    if nl == nr:
        return True, nl, tr_l, tr_r
    if not p2b or max_bridge_expansions <= 0:
        return False, None, None, None

    off_b = len(p2a)
    b_dirs = []
    for bi, (bl, br) in enumerate(p2b):
        lv = pat_vars(bl)
        rv = pat_vars(br)
        if rv.issubset(lv):
            b_dirs.append((off_b + bi, "fwd", bl, br))
        if lv.issubset(rv) and bl != br:
            b_dirs.append((off_b + bi, "bwd", br, bl))

    def _one_step_neighbors(term, cap):
        out = []
        seen_t = set()
        for pth, sub in _nonvar_paths(term):
            for lidx, dname, pl, pr in b_dirs:
                env = {}
                if _match_pat(pl, sub, env):
                    ir = _subst_pat_int(pr, env)
                    cand = _rep_path(term, pth, ir)
                    if cand == term:
                        continue
                    ck = _pat_to_str_key(cand)
                    if ck in seen_t:
                        continue
                    seen_t.add(ck)
                    step = {
                        "law_idx": lidx,
                        "path": list(pth),
                        "subst": {str(k): v for k, v in env.items()},
                        "direction": dname,
                    }
                    out.append((cand, step))
                    if len(out) >= cap:
                        return out
        return out

    left_reach = {_pat_to_str_key(nl): (nl, list(tr_l))}
    for cand, stp in _one_step_neighbors(nl, int(max_bridge_expansions)):
        cn, ctr = rewrite_with_trace(cand, p2a, max_steps=max_fwd_steps, rule_index=idx_2a) if p2a else (cand, [])
        full_l = list(tr_l) + [stp] + ctr
        if cn == nr:
            return True, nr, full_l, tr_r
        ck = _pat_to_str_key(cn)
        if ck not in left_reach:
            left_reach[ck] = (cn, full_l)

    for cand, stp in _one_step_neighbors(nr, int(max_bridge_expansions)):
        cn, ctr = rewrite_with_trace(cand, p2a, max_steps=max_fwd_steps, rule_index=idx_2a) if p2a else (cand, [])
        ck = _pat_to_str_key(cn)
        if ck in left_reach:
            common, full_l = left_reach[ck]
            return True, common, full_l, list(tr_r) + [stp] + ctr

    return False, None, None, None


def _status_5key(vc):
    p = int(vc.get("PROVED", 0))
    r = int(vc.get("REFUTED", 0))
    iv = int(vc.get("INVALID_EVIDENCE", 0))
    u = int(vc.get("UNRESOLVED", 0))
    return {"tested": p + r + iv + u, "proved": p, "refuted": r, "invalid": iv, "unresolved": u}


_KS_DB_CACHE = None


def _get_ks_db():
    global _KS_DB_CACHE
    if _KS_DB_CACHE is None:
        m, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})
        _KS_DB_CACHE = (m[0], m[1])
    return _KS_DB_CACHE


def _get_sub_at_path(t, path):
    cur = t
    for idx in path:
        if not isinstance(cur, list) or len(cur) != 2 or cur[0] == "V" or idx not in (0, 1):
            return None
        cur = cur[idx]
    return cur


def _single_fwd_step(t, by_h_red, wild_red):
    for pth, sub in _nonvar_paths(t):
        hk = _leftmost_head(sub)
        groups = (by_h_red.get(hk, ()), wild_red) if hk is not None else (wild_red,)
        for grp in groups:
            for rid, pl, pr in grp:
                env = {}
                if _match_pat(pl, sub, env):
                    nt = _rep_path(t, pth, _subst_pat_int(pr, env))
                    if nt != t:
                        return nt, rid, list(pth), [pl, pr]
    return None


def _find_sk_reinterp_countermodel(
    lhs,
    rhs,
    all_rules_pairs,
    lemma_db,
    max_rules_touching=40,
    max_steps=3000,
    max_depth=256,
    max_ops=100000,
    stats=None,
    reinterp_cache=None,
):
    """Exact Birkhoff countermodel in open untyped SK modulo beta-eta by reinterpreting one tool constant."""
    target_cs = _pat_consts(lhs) | _pat_consts(rhs)
    if not target_cs or lemma_db is None:
        return None
    use_cache = reinterp_cache is not None and stats is None
    by_c = None
    if use_cache:
        by_c = reinterp_cache.get("_by_c")
    if by_c is None:
        by_c = {}
        for l, r in all_rules_pairs:
            rc = _pat_consts(l) | _pat_consts(r)
            for c in rc:
                by_c.setdefault(c, []).append((l, r))
        if use_cache:
            reinterp_cache["_by_c"] = by_c
    cands_c = sorted(target_cs, key=lambda c: (len(by_c.get(c, ())), c))
    dk, ds = _get_ks_db()
    reps = [("K", dk), ("S", ds)] + [(f"L{j}", lemma_db[j]) for j in range(len(lemma_db))]
    n_db = len(lemma_db)
    for c in cands_c:
        if c < 0 or c >= n_db:
            continue
        touch = by_c.get(c, ())
        if len(touch) > int(max_rules_touching):
            continue
        for rname, rdb in reps:
            if rname == f"L{c}":
                continue
            ck = (int(c), rname)
            cached_ok = reinterp_cache.get(ck) if use_cache else None
            if cached_ok is False:
                continue
            mod_db = list(lemma_db)
            mod_db[c] = rdb
            st_t, _ = verify_open_equiv_db(
                lhs, rhs, mod_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats
            )
            if st_t != VerifyStatus.REFUTED:
                continue
            if cached_ok is True:
                all_ok = True
            else:
                all_ok = True
                for rl, rr in touch:
                    st_r, _ = verify_open_equiv_db(
                        rl, rr, mod_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats
                    )
                    if st_r != VerifyStatus.PROVED:
                        all_ok = False
                        break
                if use_cache:
                    reinterp_cache[ck] = all_ok
            if all_ok:
                return {
                    "kind": "sk_reinterp_fresh_const" if len(touch) == 0 else "sk_reinterp_shared_const",
                    "const_idx": int(c),
                    "replacement": rname,
                    "rules_rechecked": len(touch),
                }
    return None


def _eval_magma_2(p, cmap, mask, tbl):
    if isinstance(p, int):
        return cmap[p]
    if isinstance(p, list) and p[0] == "V":
        return (mask >> p[1]) & 1
    return tbl[(_eval_magma_2(p[0], cmap, mask, tbl) << 1) | _eval_magma_2(p[1], cmap, mask, tbl)]


def _rule_holds_magma_2(rl, rr, nv, cmap, tbl):
    for mask in range(1 << nv):
        if _eval_magma_2(rl, cmap, mask, tbl) != _eval_magma_2(rr, cmap, mask, tbl):
            return False
    return True


def _find_refuting_mask_magma_2(lhs, rhs, nv, cmap, tbl):
    for mask in range(1 << nv):
        lv = _eval_magma_2(lhs, cmap, mask, tbl)
        rv = _eval_magma_2(rhs, cmap, mask, tbl)
        if lv != rv:
            return mask, lv, rv
    return None


def _find_finite_magma_2_countermodel(lhs, rhs, all_rules_pairs, max_bt=1500, max_vars=5):
    """Exact Birkhoff countermodel over a 2-element magma ({0, 1}, tbl)."""
    tvs = pat_vars(lhs) | pat_vars(rhs)
    tnv = (max(tvs) + 1) if tvs else 0
    if tnv > int(max_vars):
        return None
    target_cs = sorted(_pat_consts(lhs) | _pat_consts(rhs))
    all_cs_set = set(target_cs)
    parsed_rules = []
    for rl, rr in all_rules_pairs:
        rvs = pat_vars(rl) | pat_vars(rr)
        rnv = (max(rvs) + 1) if rvs else 0
        if rnv > int(max_vars):
            return None
        rcs = _pat_consts(rl) | _pat_consts(rr)
        all_cs_set.update(rcs)
        parsed_rules.append((rl, rr, rnv, rcs))
    other_cs = sorted(all_cs_set - set(target_cs))
    order = target_cs + other_cs
    pos = {c: i for i, c in enumerate(order)}
    n_ord = len(order)
    t_end = len(target_cs) - 1
    const_free_rules = []
    rules_at_depth = [[] for _ in range(n_ord)]
    for rl, rr, rnv, rcs in parsed_rules:
        if not rcs:
            const_free_rules.append((rl, rr, rnv))
        else:
            d_last = max(pos[c] for c in rcs)
            rules_at_depth[d_last].append((rl, rr, rnv))

    for t_idx in range(16):
        tbl = [(t_idx >> b) & 1 for b in range(4)]
        cmap = {}
        if any(not _rule_holds_magma_2(rl, rr, rnv, cmap, tbl) for rl, rr, rnv in const_free_rules):
            continue
        if n_ord == 0:
            hit = _find_refuting_mask_magma_2(lhs, rhs, tnv, cmap, tbl)
            if hit is not None:
                mask, lv, rv = hit
                return {
                    "kind": "finite_magma_2",
                    "domain_size": 2,
                    "table": tbl,
                    "const_map": {},
                    "var_assignment": [(mask >> i) & 1 for i in range(tnv)],
                    "lhs_val": int(lv),
                    "rhs_val": int(rv),
                    "rules_checked": len(parsed_rules),
                }
            continue
        steps = [0]
        found_hit = [None]

        def _bt(d):
            if steps[0] >= int(max_bt):
                return False
            steps[0] += 1
            if d == n_ord:
                if t_end < 0:
                    hit = _find_refuting_mask_magma_2(lhs, rhs, tnv, cmap, tbl)
                    if hit is None:
                        return False
                    found_hit[0] = hit
                return True
            c = order[d]
            for val in (0, 1):
                cmap[c] = val
                if d == t_end:
                    hit = _find_refuting_mask_magma_2(lhs, rhs, tnv, cmap, tbl)
                    if hit is None:
                        continue
                    found_hit[0] = hit
                ok_d = True
                for rl, rr, rnv in rules_at_depth[d]:
                    if not _rule_holds_magma_2(rl, rr, rnv, cmap, tbl):
                        ok_d = False
                        break
                if ok_d and _bt(d + 1):
                    return True
            del cmap[c]
            return False

        if t_end < 0 and _find_refuting_mask_magma_2(lhs, rhs, tnv, cmap, tbl) is None:
            continue
        if _bt(0) and found_hit[0] is not None:
            if all(_rule_holds_magma_2(rl, rr, rnv, cmap, tbl) for rl, rr, rnv, _ in parsed_rules):
                mask, lv, rv = found_hit[0]
                return {
                    "kind": "finite_magma_2",
                    "domain_size": 2,
                    "table": tbl,
                    "const_map": {str(c): int(cmap[c]) for c in sorted(cmap)},
                    "var_assignment": [(mask >> i) & 1 for i in range(tnv)],
                    "lhs_val": int(lv),
                    "rhs_val": int(rv),
                    "rules_checked": len(parsed_rules),
                }
    return None


def verify_equational_entailment_witness(lhs, rhs, rules_red, rules_bal, res):
    """Independently replay an ENTAILED_VERIFIED equational proof trace."""
    if not isinstance(res, dict) or res.get("status") != "ENTAILED_VERIFIED":
        return False, "status_not_entailed"
    all_rules = list(rules_red) + list(rules_bal)

    def _replay(start, steps):
        cur = start
        if not isinstance(steps, list):
            return None, "steps_not_list"
        for st in steps:
            rid = st.get("rule_idx")
            dr = st.get("direction")
            pth = st.get("path")
            to_t = st.get("to")
            if not isinstance(rid, int) or rid < 0 or rid >= len(all_rules):
                return None, "bad_rule_idx"
            if dr not in ("fwd", "bwd") or not isinstance(pth, list):
                return None, "bad_dir_or_path"
            rl, rr = all_rules[rid]
            pl, pr = (rl, rr) if dr == "fwd" else (rr, rl)
            sub = _get_sub_at_path(cur, pth)
            if sub is None:
                return None, "invalid_path"
            env = {}
            if not _match_pat(pl, sub, env):
                return None, "pattern_mismatch"
            if not pat_vars(pr).issubset(env.keys()):
                return None, "unbound_rhs_var"
            nxt = _rep_path(cur, tuple(pth), _subst_pat_int(pr, env))
            if nxt != to_t:
                return None, "result_mismatch"
            cur = nxt
        return cur, "ok"

    end_l, msg_l = _replay(lhs, res.get("left_steps", []))
    if msg_l != "ok":
        return False, f"left:{msg_l}"
    end_r, msg_r = _replay(rhs, res.get("right_steps", []))
    if msg_r != "ok":
        return False, f"right:{msg_r}"
    if end_l != res.get("meeting_term") or end_r != res.get("meeting_term"):
        return False, "meeting_term_mismatch"
    return True, "ok"


def verify_birkhoff_countermodel(
    lhs,
    rhs,
    all_rules_pairs,
    witness,
    lemma_db=None,
    max_steps=3000,
    max_depth=256,
    max_ops=100000,
    stats=None,
):
    """Independently verify a Birkhoff equational countermodel witness."""
    if not isinstance(witness, dict):
        return False, "witness_not_dict"
    kind = witness.get("kind")
    if kind in ("sk_reinterp_fresh_const", "sk_reinterp_shared_const"):
        if lemma_db is None:
            return False, "missing_lemma_db"
        c = witness.get("const_idx")
        rname = witness.get("replacement")
        target_cs = _pat_consts(lhs) | _pat_consts(rhs)
        if not isinstance(c, int) or c < 0 or c >= len(lemma_db) or c not in target_cs:
            return False, "invalid_const_idx"
        dk, ds = _get_ks_db()
        if rname == "K":
            rdb = dk
        elif rname == "S":
            rdb = ds
        elif isinstance(rname, str) and rname.startswith("L") and rname[1:].isdigit():
            j = int(rname[1:])
            if j == c or j < 0 or j >= len(lemma_db):
                return False, "invalid_replacement_idx"
            rdb = lemma_db[j]
        else:
            return False, "invalid_replacement"
        touch = [(rl, rr) for rl, rr in all_rules_pairs if c in (_pat_consts(rl) | _pat_consts(rr))]
        if kind == "sk_reinterp_fresh_const" and len(touch) != 0:
            return False, "fresh_const_touched_by_rules"
        if kind == "sk_reinterp_shared_const" and len(touch) == 0:
            return False, "shared_const_untouched_by_rules"
        if witness.get("rules_rechecked") != len(touch):
            return False, "rules_rechecked_mismatch"
        mod_db = list(lemma_db)
        mod_db[c] = rdb
        st_t, _ = verify_open_equiv_db(
            lhs, rhs, mod_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats
        )
        if st_t != VerifyStatus.REFUTED:
            return False, f"target_not_refuted:{st_t.value}"
        for rl, rr in touch:
            st_r, _ = verify_open_equiv_db(
                rl, rr, mod_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats
            )
            if st_r != VerifyStatus.PROVED:
                return False, f"rule_not_proved:{st_r.value}"
        return True, "ok"
    if kind == "finite_magma_2":
        if witness.get("domain_size") != 2:
            return False, "bad_domain_size"
        tbl = witness.get("table")
        if not isinstance(tbl, list) or len(tbl) != 4 or any(x not in (0, 1) for x in tbl):
            return False, "bad_table"
        raw_cm = witness.get("const_map")
        if not isinstance(raw_cm, dict):
            return False, "bad_const_map"
        cmap = {}
        for k, v in raw_cm.items():
            if not (isinstance(k, str) and k.isdigit()) or v not in (0, 1):
                return False, "bad_const_entry"
            cmap[int(k)] = int(v)
        needed_cs = _pat_consts(lhs) | _pat_consts(rhs)
        for rl, rr in all_rules_pairs:
            needed_cs.update(_pat_consts(rl) | _pat_consts(rr))
        if not needed_cs.issubset(cmap.keys()):
            return False, "missing_const_assignment"
        for rl, rr in all_rules_pairs:
            rvs = pat_vars(rl) | pat_vars(rr)
            rnv = (max(rvs) + 1) if rvs else 0
            if rnv > 5:
                return False, "rule_too_many_vars"
            if not _rule_holds_magma_2(rl, rr, rnv, cmap, tbl):
                return False, "rule_falsified"
        tvs = pat_vars(lhs) | pat_vars(rhs)
        tnv = (max(tvs) + 1) if tvs else 0
        va = witness.get("var_assignment")
        if not isinstance(va, list) or len(va) != tnv or any(x not in (0, 1) for x in va):
            return False, "bad_var_assignment"
        mask = 0
        for i, b in enumerate(va):
            if b:
                mask |= 1 << i
        lv = _eval_magma_2(lhs, cmap, mask, tbl)
        rv = _eval_magma_2(rhs, cmap, mask, tbl)
        if lv == rv:
            return False, "target_not_refuted"
        return True, "ok"
    return False, f"unknown_kind:{kind}"


def verify_conditional_horn_cert(cert, lemma_db, max_steps=4000, max_depth=512, max_ops=500000, stats=None):
    """Independently verify a non-trivial SINGLE_CTX_SUBST conditional Horn preservation certificate."""
    if not isinstance(cert, dict) or cert.get("proof_rule") != "SINGLE_CTX_SUBST":
        return False, "bad_proof_rule"
    ant = cert.get("antecedent")
    con = cert.get("consequent")
    ctx = cert.get("context_pattern")
    orient = cert.get("antecedent_orientation", "fwd")
    if not (isinstance(ant, list) and len(ant) == 2 and isinstance(con, list) and len(con) == 2):
        return False, "bad_ant_or_con"
    if orient not in ("fwd", "bwd"):
        return False, "bad_orientation"
    if 1 not in pat_vars(ctx):
        return False, "hole_v1_missing_from_context"
    al_raw, ar_raw = ant[0], ant[1]
    cl, cr = con[0], con[1]
    al, ar = (al_raw, ar_raw) if orient == "fwd" else (ar_raw, al_raw)
    e_a = _subst_pat_int(ctx, {1: al})
    e_b = _subst_pat_int(ctx, {1: ar})
    if cl == e_a and e_b == cr:
        return False, "trivial_syntactic_congruence"
    if cert.get("wrapper_side") == "left" and isinstance(al, list) and ar == ["V", 0] and isinstance(al[0], int) and al[1] == ["V", 0]:
        if isinstance(ctx, list) and isinstance(ctx[0], int) and ctx[1] == ["V", 1]:
            st_eq, _ = verify_open_equiv_db(al[0], ctx[0], lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
            if st_eq != VerifyStatus.REFUTED:
                return False, "trivial_alias_left_wrapper"
    if cert.get("wrapper_side") == "right" and isinstance(al, list) and ar == ["V", 0] and al[0] == ["V", 0] and isinstance(al[1], int):
        if isinstance(ctx, list) and ctx[0] == ["V", 1] and isinstance(ctx[1], int):
            st_eq, _ = verify_open_equiv_db(al[1], ctx[1], lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
            if st_eq != VerifyStatus.REFUTED:
                return False, "trivial_alias_right_wrapper"
    st_ant, _ = verify_open_equiv_db(al_raw, ar_raw, lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
    if st_ant != VerifyStatus.REFUTED:
        return False, f"antecedent_not_refuted:{st_ant.value}"
    st_con, _ = verify_open_equiv_db(cl, cr, lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
    if st_con != VerifyStatus.REFUTED:
        return False, f"consequent_not_refuted:{st_con.value}"
    st_bl, _ = verify_open_equiv_db(cl, e_a, lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
    if st_bl != VerifyStatus.PROVED:
        return False, f"bridge_left_not_proved:{st_bl.value}"
    st_br, _ = verify_open_equiv_db(e_b, cr, lemma_db, max_steps=int(max_steps), max_depth=int(max_depth), max_ops=int(max_ops), stats=stats)
    if st_br != VerifyStatus.PROVED:
        return False, f"bridge_right_not_proved:{st_br.value}"
    return True, "ok"


def build_entailment_index(rules_red, rules_bal, allow_expanding_steps=False):
    """Rule index for `check_equational_entailment` over fixed rule lists (built once, reused)."""
    all_rules = list(rules_red) + list(rules_bal)
    literal = {}
    for rid, (rl, rr) in enumerate(all_rules):
        kl, kr = _pat_to_str_key(rl), _pat_to_str_key(rr)
        literal.setdefault((kl, kr), (rid, "fwd"))
        literal.setdefault((kr, kl), (rid, "bwd"))
    by_h_red = {}
    wild_red = []
    n_red = len(rules_red)
    for rid, (l, r) in enumerate(rules_red):
        hk = _leftmost_head(l)
        if hk is not None:
            by_h_red.setdefault(hk, []).append((rid, l, r))
        else:
            wild_red.append((rid, l, r))
    dirs = []
    for rid, (l, r) in enumerate(rules_red):
        dirs.append((rid, "fwd", l, r))
        if allow_expanding_steps and l != r and pat_vars(l).issubset(pat_vars(r)):
            dirs.append((rid, "bwd", r, l))
    for j, (l, r) in enumerate(rules_bal):
        rid = n_red + j
        dirs.append((rid, "fwd", l, r))
        if l != r and pat_vars(l).issubset(pat_vars(r)):
            dirs.append((rid, "bwd", r, l))
    by_h = {}
    wild = []
    for item in dirs:
        hk = _leftmost_head(item[2])
        if hk is not None:
            by_h.setdefault(hk, []).append(item)
        else:
            wild.append(item)
    return {
        "all_rules": all_rules,
        "has_red": bool(n_red),
        "allow_expanding_steps": bool(allow_expanding_steps),
        "literal": literal,
        "by_h_red": by_h_red,
        "wild_red": wild_red,
        "by_h": by_h,
        "wild": wild,
    }


def check_equational_entailment(
    lhs,
    rhs,
    rules_red,
    rules_bal,
    max_nodes=120,
    max_term_size=14,
    fwd_rewrite_steps=8,
    allow_expanding_steps=False,
    enable_countermodel=False,
    lemma_db=None,
    max_rules_touching_sk_reinterp=40,
    enable_finite_magma_2=True,
    finite_magma_max_bt=1500,
    verify_max_steps=3000,
    verify_max_depth=256,
    verify_max_ops=100000,
    stats=None,
    reinterp_cache=None,
    index=None,
):
    """3-valued equational entailment check seeded from unmodified original (lhs, rhs).

    `index` (from `build_entailment_index(rules_red, rules_bal, allow_expanding_steps)`) may be
    passed to reuse one index across many queries against the same rules.

    Returns status in:
      - ENTAILED_VERIFIED: explicit replayable equational proof trace connecting lhs and rhs.
      - NOT_ENTAILED_ESTABLISHED: explicit Birkhoff countermodel falsifying entailment.
      - UNESTABLISHED_WITHIN_BUDGET: neither proof nor countermodel found within limits.
    """
    if lhs == rhs:
        return {
            "status": "ENTAILED_VERIFIED",
            "method": "reflexive",
            "meeting_term": lhs,
            "left_steps": [],
            "right_steps": [],
        }
    if index is None:
        index = build_entailment_index(rules_red, rules_bal, allow_expanding_steps)
    elif bool(index["allow_expanding_steps"]) != bool(allow_expanding_steps):
        raise ValueError("entailment index built with a different allow_expanding_steps")
    all_rules = index["all_rules"]
    lit = index["literal"].get((_pat_to_str_key(lhs), _pat_to_str_key(rhs)))
    if lit is not None:
        return {
            "status": "ENTAILED_VERIFIED",
            "method": "literal_member",
            "meeting_term": rhs,
            "left_steps": [{"rule_idx": lit[0], "direction": lit[1], "path": [], "to": rhs}],
            "right_steps": [],
        }
    has_red = index["has_red"]
    by_h_red = index["by_h_red"]
    wild_red = index["wild_red"]
    by_h = index["by_h"]
    wild = index["wild"]

    def _trace_from(seen_map, key):
        rev = []
        cur_k = key
        while True:
            _d, parent = seen_map[cur_k]
            if parent is None:
                break
            prev_k, step = parent
            rev.append(step)
            cur_k = prev_k
        rev.reverse()
        return rev

    def _make_entailed(meet_term, meet_key, sl_map, sr_map):
        return {
            "status": "ENTAILED_VERIFIED",
            "method": "bidir_bfs_original_seeded",
            "meeting_term": meet_term,
            "left_steps": _trace_from(sl_map, meet_key),
            "right_steps": _trace_from(sr_map, meet_key),
        }

    def _add_fwd_chain(start_t, start_k, base_d, side_seen, other_seen, q):
        cur_t, cur_k = start_t, start_k
        for _ in range(int(fwd_rewrite_steps)):
            if not has_red:
                break
            step_res = _single_fwd_step(cur_t, by_h_red, wild_red)
            if step_res is None:
                break
            nt, rid, pth, _rp = step_res
            nk = _pat_to_str_key(nt)
            if nk == cur_k:
                break
            step = {"rule_idx": rid, "direction": "fwd", "path": pth, "to": nt}
            if nk not in side_seen:
                if len(side_seen) >= int(max_nodes) and nk not in other_seen:
                    break
                side_seen[nk] = (base_d, (cur_k, step))
                if nk in other_seen:
                    return nt, nk
                q.append((nt, nk, base_d))
            elif nk in other_seen:
                return nt, nk
            cur_t, cur_k = nt, nk
        return None

    kl = _pat_to_str_key(lhs)
    kr = _pat_to_str_key(rhs)
    sl = {kl: (0, None)}
    sr = {kr: (0, None)}
    ql = deque([(lhs, kl, 0)])
    qr = deque([(rhs, kr, 0)])

    if int(max_nodes) > 0:
        hit_l = _add_fwd_chain(lhs, kl, 0, sl, sr, ql)
        if hit_l is not None:
            return _make_entailed(hit_l[0], hit_l[1], sl, sr)
        hit_r = _add_fwd_chain(rhs, kr, 0, sr, sl, qr)
        if hit_r is not None:
            return _make_entailed(hit_r[0], hit_r[1], sl, sr)

    def _expand(side_seen, other_seen, q):
        if not q:
            return None
        t, tk, d = q.popleft()
        for pth, sub in _nonvar_paths(t):
            hk = _leftmost_head(sub)
            groups = (by_h.get(hk, ()), wild) if hk is not None else (wild,)
            for grp in groups:
                for rid, dr, pl, pr in grp:
                    env = {}
                    if _match_pat(pl, sub, env):
                        nt = _rep_path(t, pth, _subst_pat_int(pr, env))
                        if nt == t or _psize(nt) > int(max_term_size):
                            continue
                        nk = _pat_to_str_key(nt)
                        step = {"rule_idx": rid, "direction": dr, "path": list(pth), "to": nt}
                        if nk not in side_seen:
                            if nk in other_seen:
                                side_seen[nk] = (d + 1, (tk, step))
                                return nt, nk
                            if len(side_seen) >= int(max_nodes):
                                continue
                            side_seen[nk] = (d + 1, (tk, step))
                            q.append((nt, nk, d + 1))
                            hit = _add_fwd_chain(nt, nk, d + 1, side_seen, other_seen, q)
                            if hit is not None:
                                return hit
        return None

    while (ql or qr) and (len(sl) < int(max_nodes) or len(sr) < int(max_nodes)):
        if ql and (not qr or len(sl) <= len(sr)):
            hit = _expand(sl, sr, ql)
            if hit is not None:
                return _make_entailed(hit[0], hit[1], sl, sr)
        elif qr:
            hit = _expand(sr, sl, qr)
            if hit is not None:
                return _make_entailed(hit[0], hit[1], sl, sr)

    if enable_countermodel:
        cm = _find_sk_reinterp_countermodel(
            lhs,
            rhs,
            all_rules,
            lemma_db,
            max_rules_touching=max_rules_touching_sk_reinterp,
            max_steps=verify_max_steps,
            max_depth=verify_max_depth,
            max_ops=verify_max_ops,
            stats=stats,
            reinterp_cache=reinterp_cache,
        )
        if cm is None and enable_finite_magma_2:
            cm = _find_finite_magma_2_countermodel(lhs, rhs, all_rules, max_bt=finite_magma_max_bt)
        if cm is not None:
            return {
                "status": "NOT_ENTAILED_ESTABLISHED",
                "method": cm["kind"],
                "countermodel": cm,
                "nodes_explored_left": len(sl),
                "nodes_explored_right": len(sr),
            }

    return {
        "status": "UNESTABLISHED_WITHIN_BUDGET",
        "method": "budget_exhausted",
        "nodes_explored_left": len(sl),
        "nodes_explored_right": len(sr),
    }


def bidir_equational_entailed(
    lhs,
    rhs,
    rules_red,
    rules_bal,
    max_nodes=120,
    max_term_size=14,
    fwd_rewrite_steps=8,
    idx_red=None,
):
    """Boolean wrapper over check_equational_entailment (returns True iff ENTAILED_VERIFIED)."""
    del idx_red
    res = check_equational_entailment(
        lhs,
        rhs,
        rules_red,
        rules_bal,
        max_nodes=max_nodes,
        max_term_size=max_term_size,
        fwd_rewrite_steps=fwd_rewrite_steps,
        enable_countermodel=False,
    )
    return res["status"] == "ENTAILED_VERIFIED"


GATE_NOT_MATERIALISED = ("MEMBER", "DORMANT_MEMBER", "J", "EQ", "S")
GATE_MATERIALISE = ("L", "NONE", "U")
RETENTION_MODES = ("logical", "experience")


class AccessibilityGate:
    """Bounded accessibility `Acc(W, l = r)` of candidate laws from a fixed theory snapshot `W`.

    Outcome classes: `MEMBER` (key is a law of `W`), `DORMANT_MEMBER` (key is a dormant law),
    `J` (joinable by the reducing laws of `W` under the revision rule order, leftmost-outermost,
    `rw_steps` per side), `EQ` (the oriented normal-form pair is a law of `W`), `S` (bounded
    bidirectional proof of at most `short_steps` steps), `L` (longer proof), `NONE` (no proof within
    budget; unresolved, not non-entailment). `J`, `EQ`, `S` are the v1.7.0 revision deletion
    conditions and `L` its deactivation condition.

    With `experience` (observed ground relations) a reducing candidate classified `S` gets `U`
    instead when adding it to the reducing laws of `W` (at its canonical rule position) makes some
    observed relation executable by forward normalisation that is not executable without it; the
    `U` witness is always returned.

    Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
    """

    def __init__(
        self,
        sr_laws,
        bal_laws,
        base_keys=(),
        dormant_keys=(),
        rw_steps=6,
        max_nodes=18,
        max_term_size=14,
        short_steps=2,
        experience=None,
    ):
        bk = set(base_keys)
        self.base_keys = bk
        sr_sorted = sorted(sr_laws, key=lambda d: _revision_law_sort_key(d, bk))
        self.sr_pairs = [(d["lhs"], d["rhs"]) for d in sr_sorted]
        self.sr_sort_keys = [_revision_law_sort_key(d, bk) for d in sr_sorted]
        self.cov = None if experience is None else _ExperienceCoverage(self.sr_pairs, experience, rw_steps)
        self.bal_pairs = [(d["lhs"], d["rhs"]) for d in sorted(bal_laws, key=lambda d: _revision_law_sort_key(d, bk))]
        self.keys = {eq_key_str(l, r) for l, r in self.sr_pairs + self.bal_pairs}
        self.dormant_keys = set(dormant_keys)
        self.rw_steps = int(rw_steps)
        self.max_nodes = int(max_nodes)
        self.max_term_size = int(max_term_size)
        self.short_steps = int(short_steps)
        self._nf = _make_rw_nf(self.sr_pairs) if self.sr_pairs else None
        self._sidx = _SpineRuleIndex(self.sr_pairs) if self.sr_pairs else None
        self._eidx = build_entailment_index(self.sr_pairs, self.bal_pairs, allow_expanding_steps=False)
        self.counts = Counter()
        self.wall_sec = 0.0

    def _traces(self, lhs, rhs):
        if self._sidx is None:
            return lhs, rhs, [], []
        ln, tl = _rewrite_spine_with_trace(lhs, self._sidx, max_steps=self.rw_steps)
        rn, tr = _rewrite_spine_with_trace(rhs, self._sidx, max_steps=self.rw_steps)
        return ln, rn, _embed_rewrite_steps(lhs, tl, self.sr_pairs), _embed_rewrite_steps(rhs, tr, self.sr_pairs)

    def classify(self, lhs, rhs, with_witness=False):
        t0 = time.perf_counter()
        cls, wit = self._classify(lhs, rhs, with_witness)
        self.counts[cls] += 1
        self.wall_sec += time.perf_counter() - t0
        return cls, wit

    def _classify(self, lhs, rhs, with_witness):
        k = eq_key_str(lhs, rhs)
        if k in self.keys:
            return "MEMBER", ({"kind": "MEMBER"} if with_witness else None)
        if k in self.dormant_keys:
            return "DORMANT_MEMBER", ({"kind": "DORMANT_MEMBER"} if with_witness else None)
        if self._nf is not None:
            ln = self._nf(lhs, self.rw_steps)
            rn = self._nf(rhs, self.rw_steps)
        else:
            ln, rn = lhs, rhs
        if ln == rn:
            if not with_witness:
                return "J", None
            tln, trn, tl, tr = self._traces(lhs, rhs)
            if tln != ln or trn != rn:
                raise RuntimeError("AccessibilityGate: traced normal form differs from memoized normal form")
            return "J", {"kind": "J", "meeting_term": ln, "left_trace": tl, "right_trace": tr}
        ori = _orient_law(ln, rn)
        if ori is not None and eq_key_str(ori[0], ori[1]) in self.keys:
            if not with_witness:
                return "EQ", None
            tln, trn, tl, tr = self._traces(lhs, rhs)
            if tln != ln or trn != rn:
                raise RuntimeError("AccessibilityGate: traced normal form differs from memoized normal form")
            return "EQ", {
                "kind": "EQ",
                "left_trace": tl,
                "right_trace": tr,
                "left_nf": ln,
                "right_nf": rn,
                "oriented_lhs": ori[0],
                "oriented_rhs": ori[1],
            }
        res = check_equational_entailment(
            lhs,
            rhs,
            self.sr_pairs,
            self.bal_pairs,
            max_nodes=self.max_nodes,
            max_term_size=self.max_term_size,
            fwd_rewrite_steps=self.rw_steps,
            allow_expanding_steps=False,
            enable_countermodel=False,
            index=self._eidx,
        )
        if res["status"] != "ENTAILED_VERIFIED":
            return "NONE", None
        n_steps = len(res["left_steps"]) + len(res["right_steps"])
        cls = "S" if n_steps <= self.short_steps else "L"
        all_pairs = self._eidx["all_rules"]
        if cls == "S" and self.cov is not None and _psize(rhs) < _psize(lhs):
            prio = bisect.bisect_left(self.sr_sort_keys, _revision_law_sort_key({"lhs": lhs, "rhs": rhs}, self.base_keys))
            cwit = self.cov.contributes_add(lhs, rhs, prio)
            if cwit is not None:
                cwit["entailment"] = {
                    "kind": "S",
                    "meeting_term": res["meeting_term"],
                    "left_steps": _embed_entail_steps(res["left_steps"], all_pairs),
                    "right_steps": _embed_entail_steps(res["right_steps"], all_pairs),
                }
                return "U", cwit
        if not with_witness:
            return cls, None
        return cls, {
            "kind": cls,
            "meeting_term": res["meeting_term"],
            "left_steps": _embed_entail_steps(res["left_steps"], all_pairs),
            "right_steps": _embed_entail_steps(res["right_steps"], all_pairs),
        }


_ENDO_SRC_TO_ID = {"shared_abs": 0, "erase_abs": 1, "plotkin_lgg": 2, "iter_lift": 3}
_ENDO_ID_TO_SRC = {v: k for k, v in _ENDO_SRC_TO_ID.items()}
_ENDO_ST_TO_ID = {"PROVED": 0, "REFUTED": 1, "INVALID_EVIDENCE": 2, "UNRESOLVED": 3}
_ENDO_ID_TO_ST = {v: k for k, v in _ENDO_ST_TO_ID.items()}
_VALID_SUPPORT_POLICIES = ("historical", "active_only", "prune_superseded_sup1")


class PersistentEndoState:
    """Stateful incremental endogenous relational knowledge base (Core v1.9.0).

    Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
    Stored knowledge provenance: PROTOMIND_CORE_GENERATED.
    """

    def __init__(
        self,
        max_tree_leaves=7,
        max_pat_size=11,
        min_shared_support=2,
        min_erase_support=3,
        lgg_bucket_cap=80,
        min_lgg_support=2,
        max_lift_vars=4,
        verify_max_steps=6000,
        verify_max_depth=512,
        verify_max_ops=500000,
        verify_dag_max_ops=8000000,
        subsumption_max_steps=4,
        propagate_old_edges=True,
        support_policy="historical",
        compact_storage=False,
        track_lineage=False,
    ):
        if support_policy not in _VALID_SUPPORT_POLICIES:
            raise ValueError(f"Unknown support_policy: {support_policy!r}")
        self.max_tree_leaves = int(max_tree_leaves)
        self.max_pat_size = int(max_pat_size)
        self.min_shared_support = int(min_shared_support)
        self.min_erase_support = int(min_erase_support)
        self.lgg_bucket_cap = int(lgg_bucket_cap)
        self.min_lgg_support = int(min_lgg_support)
        self.max_lift_vars = int(max_lift_vars)
        self.verify_max_steps = int(verify_max_steps)
        self.verify_max_depth = int(verify_max_depth)
        self.verify_max_ops = int(verify_max_ops)
        self.verify_dag_max_ops = int(verify_dag_max_ops)
        self.subsumption_max_steps = int(subsumption_max_steps)
        self.propagate_old_edges = bool(propagate_old_edges)
        self.support_policy = str(support_policy)
        self.compact_storage = bool(compact_storage)
        self.track_lineage = bool(track_lineage)
        self._track_active = self.support_policy != "historical"

        self.tool_eids = []
        self.seen_edges = set()
        self.out_adj = {}
        self.in_adj = {}
        self.rep_tree = {}
        self.rep_size = {}
        self.rep_key = {}

        self.edge_to_gk = {}
        self.gk_refcount = Counter()
        self.gk_pair = {}
        self.superseded_gks = set()
        self.ever_conjectured_gks = set()
        self.lgg_buckets = {}

        self.cand_eq = {}
        self.cand_src = {}
        self.cand_sup = Counter()
        self.lgg_pair_sup = Counter()
        self.cand_witnesses = {}
        self.cand_active_sup = Counter()
        self.lgg_active_sup = Counter()
        self.gk_to_cands = {}
        self.lgg_pairs = []
        self.lgg_gk_to_partners = {}
        self.reg_gk_to_cands = {}
        self.reg_lgg_pairs = []
        self.lift_parents = {}
        self.gk_ever_edges = {}

        self.verified_cache = {}
        self.verified_mult_cache = {}
        self.weak_class_cache = {}
        self.proved = {}
        self._formation = None
        self.refuted_meta = {}
        self.verified_sup_meta = {}
        self.verified_threshold_count = 0
        self.pruned_stale_sup1_cum = 0
        self.lifted_done = set()
        self.prev_min_keys = set()
        self.update_count = 0

    def _thr_for_src(self, src):
        if src == "shared_abs":
            return self.min_shared_support
        if src == "erase_abs":
            return self.min_erase_support
        return self.min_lgg_support

    def _sup_detail(self, k, fallback_src):
        meta = self.verified_sup_meta.get(k)
        if meta is not None:
            return meta
        if k in self.cand_src:
            return (self.cand_src[k], int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)))
        return (fallback_src, 0, 0)

    def _index_edge(self, edge):
        fi, ai, eid = edge
        self.out_adj.setdefault(fi, []).append(edge)
        if ai != fi:
            self.out_adj.setdefault(ai, []).append(edge)
        self.in_adj.setdefault(eid, []).append(edge)

    def _drop_cand_payload(self, k):
        if self._formation is not None:
            self._formation.registrations.discard(k)
        self.cand_eq.pop(k, None)
        self.cand_src.pop(k, None)
        self.cand_witnesses.pop(k, None)
        self.cand_sup.pop(k, None)
        self.lgg_pair_sup.pop(k, None)

    def _reg_cand(self, fl, fr, nv, src, wit, tool_eids, is_lgg=False, gk=None, gk_partner=None):
        if nv <= 0 or pat_has_primitive_ks(fl, tool_eids) or pat_has_primitive_ks(fr, tool_eids):
            return None
        k = _eq_key_pair(fl, fr)
        if self.track_lineage and gk is not None:
            if is_lgg and gk_partner is not None:
                self.reg_lgg_pairs.append((gk_partner, gk, k))
            else:
                self.reg_gk_to_cands.setdefault(gk, set()).add(k)
        if self._track_active and gk is not None:
            if is_lgg and gk_partner is not None:
                self.lgg_pairs.append((gk_partner, gk, k))
                self.lgg_gk_to_partners.setdefault(gk_partner, []).append((gk, k))
                self.lgg_gk_to_partners.setdefault(gk, []).append((gk_partner, k))
                if (
                    gk_partner not in self.superseded_gks
                    and gk_partner in self.gk_refcount
                    and gk not in self.superseded_gks
                    and gk in self.gk_refcount
                ):
                    self.lgg_active_sup[k] += 1
            else:
                self.gk_to_cands.setdefault(gk, []).append((k, bool(is_lgg)))
                if is_lgg:
                    self.lgg_active_sup[k] += 1
                else:
                    self.cand_active_sup[k] += 1
        if self.compact_storage and k in self.verified_cache and k not in self.cand_eq:
            meta = self.verified_sup_meta.get(k)
            if meta is not None:
                csrc, csup, lsup = meta
                if is_lgg:
                    lsup = int(lsup) + 1
                else:
                    csup = int(csup) + 1
                self.verified_sup_meta[k] = (csrc, csup, lsup)
                hist_sup = lsup if csrc == "plotkin_lgg" else csup
                act_sup = (
                    int(self.lgg_active_sup[k] if csrc == "plotkin_lgg" else self.cand_active_sup[k])
                    if self._track_active
                    else hist_sup
                )
                eff_sup = act_sup if self.support_policy == "active_only" else hist_sup
                if eff_sup >= self._thr_for_src(csrc):
                    if k in self.proved:
                        pfl, pfr, pnv, psrc, _psup, pwit = self.proved[k]
                        nwit = list(pwit)
                        if len(nwit) < 3 and wit not in nwit:
                            nwit.append(wit)
                        self.proved[k] = (pfl, pfr, pnv, psrc, int(hist_sup), nwit)
                    elif k in self.refuted_meta:
                        rfl, rfr, rnv, rsrc, _rsup = self.refuted_meta[k]
                        self.refuted_meta[k] = (rfl, rfr, rnv, rsrc, int(hist_sup))
                return k
            if k not in self.proved:
                return k
        if is_lgg:
            self.lgg_pair_sup[k] += 1
        else:
            self.cand_sup[k] += 1
        if k not in self.cand_eq:
            self.cand_eq[k] = (fl, fr, int(nv))
            self.cand_src[k] = src
            self.cand_witnesses[k] = [wit]
        elif len(self.cand_witnesses[k]) < 3 and wit not in self.cand_witnesses[k]:
            self.cand_witnesses[k].append(wit)
        if self._formation is not None:
            self._formation.registrations.capture(self, k, src, gk, gk_partner)
        return k

    def refuted_candidates_list(self, min_support=4, max_pat_sum=5, nvars=1):
        """Return deterministically sorted high-support semantically REFUTED conjectures."""
        out = []
        for k, (fl, fr, nv, src, sup) in self.refuted_meta.items():
            if int(nv) == int(nvars) and int(sup) >= int(min_support) and (_psize(fl) + _psize(fr)) <= int(max_pat_sum):
                _csrc, csup, lsup = self._sup_detail(k, src)
                out.append({
                    "lhs": fl,
                    "rhs": fr,
                    "nvars": int(nv),
                    "source": str(src),
                    "support": int(sup),
                    "direct_support_count": int(csup),
                    "lgg_pair_support_count": int(lsup),
                    "status": VerifyStatus.REFUTED.value,
                    "_k": k,
                })
        out.sort(key=lambda d: (-d["support"], d["_k"][0], d["_k"][1]))
        for d in out:
            del d["_k"]
        return out

    def _edge_ground_eq(self, fi, ai, eid, tool_eids):
        rt_f = self.rep_tree.get(fi)
        if rt_f is None:
            return None
        rt_a = self.rep_tree.get(ai)
        if rt_a is None:
            return None
        rt_e = self.rep_tree.get(eid)
        if rt_e is None:
            return None
        lt = [rt_f, rt_a]
        if lt == rt_e or _psize(lt) > self.max_pat_size or _psize(rt_e) > self.max_pat_size:
            return None
        ori = _orient_law(lt, rt_e)
        if ori is None:
            return None
        ol, or_, nv = ori
        if nv != 0 or pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
            return None
        return _eq_key_pair(ol, or_), ol, or_

    def active_tier1_keys(self):
        return {k for k, c in self.gk_refcount.items() if c > 0}

    def active_tier1_sorted(self):
        cur = self.active_tier1_keys()
        return sorted(
            (self.gk_pair[gk] for gk in cur),
            key=lambda x: (_psize(x[0]), _psize(x[1]), _stable_pat_key(x[0]), _stable_pat_key(x[1])),
        )

    def active_gk_to_edges(self):
        out = {}
        for edge, gk in self.edge_to_gk.items():
            out.setdefault(gk, []).append(edge)
        for gk in out:
            out[gk].sort()
        return out

    def classify_new_gks(self, frozen_ever_gks, frozen_ever_edges):
        gk_edges = self.active_gk_to_edges()
        all_new, mixed, old_only = [], [], []
        for gk in sorted(self.active_tier1_keys() - frozen_ever_gks):
            es = gk_edges.get(gk, ())
            n_new = sum(1 for e in es if e not in frozen_ever_edges)
            if es and n_new == len(es):
                all_new.append(gk)
            elif n_new > 0:
                mixed.append(gk)
            else:
                old_only.append(gk)
        return {
            "all_edges_new": all_new,
            "mixed_edges": mixed,
            "old_edges_only": old_only,
        }

    def build_law_lineage_map(self):
        """Return dict mapping candidate/law key -> set of all tracked source ground-eq keys."""
        law_to_gks = {}
        for gk, cks in self.reg_gk_to_cands.items():
            for ck in cks:
                law_to_gks.setdefault(ck, set()).add(gk)
        for g1, g2, ck in self.reg_lgg_pairs:
            s = law_to_gks.setdefault(ck, set())
            s.add(g1)
            s.add(g2)
        if self.lift_parents:
            memo = {}

            def _resolve(ck, visiting):
                if ck in memo:
                    return memo[ck]
                res = set(law_to_gks.get(ck, ()))
                if ck in visiting:
                    return res
                visiting.add(ck)
                for pk in self.lift_parents.get(ck, ()):
                    res.update(_resolve(pk, visiting))
                visiting.discard(ck)
                memo[ck] = res
                return res

            for ck in list(self.lift_parents):
                law_to_gks[ck] = _resolve(ck, set())
        return law_to_gks

    def update(
        self,
        core,
        verify_direct_mult_all=True,
        verify_ground_sample_count=200,
        classify_weak=True,
        accumulate_ledger=False,
        measure_state_bytes=False,
    ):
        allocs_before = int(core.exec_allocs + core.theory_allocs)
        evals_before = int(core.unique_eval_calls)
        t_all0 = time.perf_counter()
        t_form0 = t_all0

        tool_eids = [int(e) for e in core.promoted_tool_eids]
        prev_n_tools = len(self.tool_eids)
        if len(tool_eids) < prev_n_tools or tool_eids[:prev_n_tools] != self.tool_eids:
            raise ValueError("PersistentEndoState requires append-only promoted tool library")
        new_tools = [(i, tool_eids[i]) for i in range(prev_n_tools, len(tool_eids))]
        self.tool_eids = tool_eids
        n_tools = len(tool_eids)

        prev_proved_keys = set(self.proved.keys())
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = core.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag,
            max_steps=max(8000, self.verify_max_steps),
            max_depth=self.verify_max_depth,
            max_ops=self.verify_dag_max_ops,
            stats=vstats_dag,
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096) if classify_weak else None

        prev_active = self.active_tier1_keys()

        new_edges = sorted(
            (int(fi), int(ai), int(eid))
            for (fi, ai), eid in core.app_cache.items()
            if eid is not None and (int(fi), int(ai), int(eid)) not in self.seen_edges
        )
        for edge in new_edges:
            self.seen_edges.add(edge)
            if self.propagate_old_edges:
                self._index_edge(edge)

        # Stage 1: incremental shortest pure-tool representative propagation
        dirty_eids = set()
        pq = []
        for idx, e in new_tools:
            sk = _stable_pat_key(idx)
            ps = self.rep_size.get(e)
            if ps is None or 1 < ps or (ps == 1 and sk < self.rep_key[e]):
                self.rep_tree[e] = idx
                self.rep_size[e] = 1
                self.rep_key[e] = sk
                dirty_eids.add(e)
                heapq.heappush(pq, (1, sk, e))

        if self.propagate_old_edges:
            for fi, ai, eid in new_edges:
                sf = self.rep_size.get(fi)
                sa = self.rep_size.get(ai)
                if sf is not None and sa is not None:
                    ns = sf + sa
                    if ns <= self.max_tree_leaves:
                        ct = [self.rep_tree[fi], self.rep_tree[ai]]
                        sk = _stable_pat_key(ct)
                        ps = self.rep_size.get(eid)
                        if ps is None or ns < ps or (ns == ps and sk < self.rep_key[eid]):
                            self.rep_tree[eid] = ct
                            self.rep_size[eid] = ns
                            self.rep_key[eid] = sk
                            dirty_eids.add(eid)
                            heapq.heappush(pq, (ns, sk, eid))
            while pq:
                sz, sk, u = heapq.heappop(pq)
                if self.rep_size.get(u) != sz or self.rep_key.get(u) != sk:
                    continue
                for fi, ai, eid in self.out_adj.get(u, ()):
                    sf = self.rep_size.get(fi)
                    sa = self.rep_size.get(ai)
                    if sf is not None and sa is not None:
                        ns = sf + sa
                        if ns <= self.max_tree_leaves:
                            ct = [self.rep_tree[fi], self.rep_tree[ai]]
                            csk = _stable_pat_key(ct)
                            ps = self.rep_size.get(eid)
                            if ps is None or ns < ps or (ns == ps and csk < self.rep_key[eid]):
                                self.rep_tree[eid] = ct
                                self.rep_size[eid] = ns
                                self.rep_key[eid] = csk
                                dirty_eids.add(eid)
                                heapq.heappush(pq, (ns, csk, eid))
        else:
            for _ in range(max(1, self.max_tree_leaves - 1)):
                ch = False
                for fi, ai, eid in new_edges:
                    sf = self.rep_size.get(fi)
                    sa = self.rep_size.get(ai)
                    if sf is not None and sa is not None:
                        ns = sf + sa
                        if ns <= self.max_tree_leaves:
                            ct = [self.rep_tree[fi], self.rep_tree[ai]]
                            csk = _stable_pat_key(ct)
                            ps = self.rep_size.get(eid)
                            if ps is None or ns < ps or (ns == ps and csk < self.rep_key[eid]):
                                self.rep_tree[eid] = ct
                                self.rep_size[eid] = ns
                                self.rep_key[eid] = csk
                                ch = True
                if not ch:
                    break

        # Stage 2: update Tier 1 active ground eqs over affected edges only
        new_edge_set = set(new_edges)
        if self.propagate_old_edges:
            affected = set(new_edges)
            for u in dirty_eids:
                for edge in self.out_adj.get(u, ()):
                    affected.add(edge)
                for edge in self.in_adj.get(u, ()):
                    affected.add(edge)
            affected_list = sorted(affected)
        else:
            affected_list = new_edges

        gks_from_new_edge = set()
        reactivated_cands = set()
        for edge in affected_list:
            old_gk = self.edge_to_gk.pop(edge, None)
            if old_gk is not None:
                self.gk_refcount[old_gk] -= 1
                if self.gk_refcount[old_gk] <= 0:
                    del self.gk_refcount[old_gk]
                    if old_gk not in self.superseded_gks:
                        self.superseded_gks.add(old_gk)
                        if self._track_active:
                            for ck, is_lgg in self.gk_to_cands.get(old_gk, ()):
                                if is_lgg:
                                    self.lgg_active_sup[ck] = max(0, self.lgg_active_sup[ck] - 1)
                                else:
                                    self.cand_active_sup[ck] = max(0, self.cand_active_sup[ck] - 1)
                            for other_gk, ck in self.lgg_gk_to_partners.get(old_gk, ()):
                                if other_gk not in self.superseded_gks and other_gk in self.gk_refcount:
                                    self.lgg_active_sup[ck] = max(0, self.lgg_active_sup[ck] - 1)
            res = self._edge_ground_eq(edge[0], edge[1], edge[2], tool_eids)
            if res is not None:
                gk, ol, or_ = res
                self.edge_to_gk[edge] = gk
                if self.track_lineage:
                    self.gk_ever_edges.setdefault(gk, set()).add(edge)
                self.gk_refcount[gk] = self.gk_refcount.get(gk, 0) + 1
                if gk not in self.gk_pair:
                    self.gk_pair[gk] = (ol, or_)
                if gk in self.superseded_gks:
                    self.superseded_gks.discard(gk)
                    if self._track_active:
                        for ck, is_lgg in self.gk_to_cands.get(gk, ()):
                            if is_lgg:
                                self.lgg_active_sup[ck] += 1
                            else:
                                self.cand_active_sup[ck] += 1
                            reactivated_cands.add(ck)
                        for other_gk, ck in self.lgg_gk_to_partners.get(gk, ()):
                            if other_gk not in self.superseded_gks and other_gk in self.gk_refcount:
                                self.lgg_active_sup[ck] += 1
                                reactivated_cands.add(ck)
                if edge in new_edge_set:
                    gks_from_new_edge.add(gk)

        cur_active = self.active_tier1_keys()
        if self._track_active and self.lgg_buckets:
            for bk in list(self.lgg_buckets):
                kept = [pair for pair in self.lgg_buckets[bk] if _eq_key_pair(pair[0], pair[1]) in cur_active]
                if kept:
                    self.lgg_buckets[bk] = kept
                else:
                    del self.lgg_buckets[bk]
        carried_over_count = len(cur_active & prev_active)
        superseded_this_step = len(prev_active - cur_active)
        brand_new_gks = cur_active - prev_active
        from_new_exp_count = len(brand_new_gks & gks_from_new_edge)
        retro_old_only_count = len(brand_new_gks - gks_from_new_edge)

        # Stage 3: incremental conjecture formation ONLY on never-before-conjectured ground eqs
        to_conj = [gk for gk in sorted(brand_new_gks) if gk not in self.ever_conjectured_gks]
        to_conj.sort(
            key=lambda gk: (
                _psize(self.gk_pair[gk][0]),
                _psize(self.gk_pair[gk][1]),
                _stable_pat_key(self.gk_pair[gk][0]),
                _stable_pat_key(self.gk_pair[gk][1]),
            )
        )
        touched_cands = set(reactivated_cands)
        for gk in to_conj:
            self.ever_conjectured_gks.add(gk)
            ol, or_ = self.gk_pair[gk]
            wit = [ol, or_]
            ls = _pat_subs(ol)
            rs = _pat_subs(or_)
            for ck in sorted(set(ls) & set(rs)):
                nl = _rep_all(ol, ck, ["V", 0])
                nr = _rep_all(or_, ck, ["V", 0])
                ori = _orient_law(nl, nr)
                if ori is not None:
                    rk = self._reg_cand(ori[0], ori[1], ori[2], "shared_abs", wit, tool_eids, is_lgg=False, gk=gk)
                    if rk is not None:
                        touched_cands.add(rk)
            if _psize(or_) < _psize(ol):
                for pth, _tid in _leaf_paths(ol):
                    nl = _rep_path(ol, pth, ["V", 0])
                    ori = _orient_law(nl, or_)
                    if ori is not None:
                        rk = self._reg_cand(ori[0], ori[1], ori[2], "erase_abs", wit, tool_eids, is_lgg=False, gk=gk)
                        if rk is not None:
                            touched_cands.add(rk)
            bk = f"{_skel(ol, 2)}|{_skel(or_, 2)}"
            bkt = self.lgg_buckets.setdefault(bk, [])
            if len(bkt) < self.lgg_bucket_cap:
                for l1, r1 in bkt:
                    gen = _lgg_pair([l1, r1], [ol, or_])
                    gl, gr = gen[0], gen[1]
                    if not _has_var(gl) or (isinstance(gl, list) and gl[0] == "V"):
                        continue
                    if not pat_vars(gr).issubset(pat_vars(gl)):
                        continue
                    ori = _orient_law(gl, gr)
                    if ori is not None and ori[2] > 0:
                        rk = self._reg_cand(
                            ori[0], ori[1], ori[2], "plotkin_lgg", [l1, r1], tool_eids,
                            is_lgg=True, gk=gk, gk_partner=_eq_key_pair(l1, r1),
                        )
                        if rk is not None:
                            touched_cands.add(rk)
                bkt.append((ol, or_))

        direct_mult_eqs = sorted(
            (self.gk_pair[gk] for gk in cur_active if _is_direct_mult(self.gk_pair[gk][0], self.gk_pair[gk][1])),
            key=lambda x: (_stable_pat_key(x[0]), _stable_pat_key(x[1])),
        )
        t_form = time.perf_counter() - t_form0

        # Stage 4: incremental verification reusing persistent verified_cache
        t_ver0 = time.perf_counter()
        vstats_ground = {"calls": 0, "db_steps": 0, "db_ops": 0}
        vstats_conj = {"calls": 0, "db_steps": 0, "db_ops": 0}
        vstats_lift = {"calls": 0, "db_steps": 0, "db_ops": 0}
        cache_hits_mult = 0
        cache_hits_conj = 0

        mult_counts = _blank_vcounts()
        if verify_direct_mult_all:
            for ol, or_ in direct_mult_eqs:
                mk = _eq_key_pair(ol, or_)
                prev_st = self.verified_mult_cache.get(mk)
                if prev_st is not None:
                    mult_counts[prev_st] += 1
                    cache_hits_mult += 1
                else:
                    st, _ = verify_open_equiv_db(
                        ol, or_, lemma_db,
                        max_steps=self.verify_max_steps,
                        max_depth=self.verify_max_depth,
                        max_ops=self.verify_max_ops,
                        stats=vstats_ground,
                    )
                    self.verified_mult_cache[mk] = st.value
                    mult_counts[st.value] += 1

        gsamp_counts = _blank_vcounts()
        if verify_ground_sample_count > 0 and cur_active:
            active_sorted = self.active_tier1_sorted()
            n_gsamp = min(int(verify_ground_sample_count), len(active_sorted))
            sampled_g = (
                active_sorted
                if n_gsamp >= len(active_sorted)
                else random.Random(int(self.update_count)).sample(active_sorted, n_gsamp)
            )
            for ol, or_ in sampled_g:
                st, _ = verify_open_equiv_db(
                    ol, or_, lemma_db,
                    max_steps=self.verify_max_steps,
                    max_depth=self.verify_max_depth,
                    max_ops=self.verify_max_ops,
                    stats=vstats_ground,
                )
                gsamp_counts[st.value] += 1

        by_source_new = {
            "shared_abs": _blank_vcounts(),
            "erase_abs": _blank_vcounts(),
            "plotkin_lgg": _blank_vcounts(),
            "iter_lift": _blank_vcounts(),
        }
        newly_proved_frontier = []
        for k in sorted(touched_cands):
            prev_st = self.verified_cache.get(k)
            if k not in self.cand_src:
                if prev_st is not None:
                    cache_hits_conj += 1
                continue
            src = self.cand_src[k]
            hist_sup = int(self.lgg_pair_sup[k] if src == "plotkin_lgg" else self.cand_sup[k])
            act_sup = (
                int(self.lgg_active_sup[k] if src == "plotkin_lgg" else self.cand_active_sup[k])
                if self._track_active
                else hist_sup
            )
            eff_sup = act_sup if self.support_policy == "active_only" else hist_sup
            ok_thr = (
                (src == "shared_abs" and eff_sup >= self.min_shared_support)
                or (src == "erase_abs" and eff_sup >= self.min_erase_support)
                or (src == "plotkin_lgg" and eff_sup >= self.min_lgg_support)
            )
            if not ok_thr:
                continue
            fl, fr, nv = self.cand_eq[k]
            if prev_st is not None:
                cache_hits_conj += 1
                if prev_st == VerifyStatus.PROVED.value and k in self.proved:
                    _pfl, _pfr, _pnv, psrc, _old_sup, _pwit = self.proved[k]
                    self.proved[k] = (fl, fr, nv, psrc, hist_sup, list(self.cand_witnesses[k]))
                    self.verified_sup_meta[k] = (src, int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)))
                elif prev_st == VerifyStatus.REFUTED.value and nv == 1 and (_psize(fl) + _psize(fr)) <= 5:
                    self.refuted_meta[k] = (fl, fr, int(nv), src, int(hist_sup))
                    self.verified_sup_meta[k] = (src, int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)))
                if self.compact_storage:
                    self._drop_cand_payload(k)
                continue
            st, _ = verify_open_equiv_db(
                fl, fr, lemma_db,
                max_steps=self.verify_max_steps,
                max_depth=self.verify_max_depth,
                max_ops=self.verify_max_ops,
                stats=vstats_conj,
            )
            sv = st.value
            self.verified_cache[k] = sv
            self.verified_threshold_count += 1
            by_source_new[src][sv] += 1
            if st == VerifyStatus.PROVED:
                self.proved[k] = (fl, fr, nv, src, hist_sup, list(self.cand_witnesses[k]))
                if self._formation is not None:
                    self._formation.direct(self, k, fl, fr, src, hist_sup)
                self.verified_sup_meta[k] = (src, int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)))
                newly_proved_frontier.append(k)
            elif st == VerifyStatus.REFUTED and nv == 1 and (_psize(fl) + _psize(fr)) <= 5:
                self.refuted_meta[k] = (fl, fr, int(nv), src, int(hist_sup))
                self.verified_sup_meta[k] = (src, int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)))
            if self.compact_storage:
                self._drop_cand_payload(k)

        pruned_step = 0
        if self.support_policy == "prune_superseded_sup1":
            to_prune = []
            for k in list(self.cand_eq):
                if k in self.verified_cache:
                    continue
                is_lgg = self.cand_src[k] == "plotkin_lgg"
                hsup = int(self.lgg_pair_sup[k] if is_lgg else self.cand_sup[k])
                asup = int(self.lgg_active_sup[k] if is_lgg else self.cand_active_sup[k])
                if hsup <= 1 and asup == 0:
                    to_prune.append(k)
            for k in to_prune:
                self._drop_cand_payload(k)
            pruned_step = len(to_prune)
            self.pruned_stale_sup1_cum += pruned_step

        newly_verified_conj_count = sum(
            sum(by_source_new[s].values()) for s in ("shared_abs", "erase_abs", "plotkin_lgg")
        )
        reused_verified_conj_count = max(0, self.verified_threshold_count - newly_verified_conj_count)

        frontier = [k for k in sorted(newly_proved_frontier) if k not in self.lifted_done]
        while frontier:
            nxt = []
            for pk in frontier:
                if pk in self.lifted_done:
                    continue
                self.lifted_done.add(pk)
                fl, fr, nv, _psrc, psup, pwit = self.proved[pk]
                if nv >= self.max_lift_vars:
                    continue
                ls = {sk: t for sk, t in _pat_subs(fl).items() if not _has_var(t)}
                rs = {sk: t for sk, t in _pat_subs(fr).items() if not _has_var(t)}
                for ck in sorted(set(ls) & set(rs)):
                    nl = _rep_all(fl, ck, ["V", nv])
                    nr = _rep_all(fr, ck, ["V", nv])
                    ori = _orient_law(nl, nr)
                    if ori is None:
                        continue
                    gl, gr, gnv = ori
                    if gnv <= 0 or pat_has_primitive_ks(gl, tool_eids) or pat_has_primitive_ks(gr, tool_eids):
                        continue
                    gk = _eq_key_pair(gl, gr)
                    if gk in self.verified_cache:
                        cache_hits_conj += 1
                        if self.track_lineage and gk in self.proved:
                            self.lift_parents.setdefault(gk, set()).add(pk)
                        continue
                    st, _ = verify_open_equiv_db(
                        gl, gr, lemma_db,
                        max_steps=self.verify_max_steps,
                        max_depth=self.verify_max_depth,
                        max_ops=self.verify_max_ops,
                        stats=vstats_lift,
                    )
                    self.verified_cache[gk] = st.value
                    by_source_new["iter_lift"][st.value] += 1
                    if st == VerifyStatus.PROVED:
                        self.proved[gk] = (gl, gr, int(gnv), "iter_lift", int(psup), list(pwit))
                        if self._formation is not None:
                            self._formation.birth("extract", "iter_lift", (gl, gr), [self.proved[pk][:2]], {})
                            self._formation.registrations.discard(gk)
                        if self.track_lineage:
                            self.lift_parents.setdefault(gk, set()).add(pk)
                        nxt.append(gk)
            frontier = nxt
        t_ver = time.perf_counter() - t_ver0

        # Stage 5: stratify & backward-subsume current proved universal laws
        t_prune0 = time.perf_counter()
        sr_full = []
        eq_full = []
        for _k, (fl, fr, nv, src, sup_val, wits) in self.proved.items():
            lsz = int(_psize(fl))
            rsz = int(_psize(fr))
            lvars = pat_vars(fl)
            rvars = pat_vars(fr)
            _csrc, csup, lsup = self._sup_detail(_k, src)
            rec = {
                "lhs": fl,
                "rhs": fr,
                "nvars": int(nv),
                "tier": "tier2a_reducing" if rsz < lsz else "tier2b_balanced",
                "source": src,
                "support_count": int(sup_val),
                "direct_support_count": int(csup),
                "lgg_pair_support_count": int(lsup),
                "witness_ground_eqs": wits,
                "weak_class": "weak_unresolved",
                "all_vars_retained": bool(lvars == rvars),
                "is_nonlinear": bool(_is_nonlinear(fl)),
                "var_headed_lhs": bool(_leftmost_head(fl) is None),
                "lhs_size": lsz,
                "rhs_size": rsz,
                "status": VerifyStatus.PROVED.value,
            }
            if rsz < lsz:
                sr_full.append(rec)
            elif rsz == lsz:
                eq_full.append(rec)
        sr_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        eq_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        sr_min = lossless_backward_subsumption(sr_full, max_steps=self.subsumption_max_steps)
        sr_pairs = [(d["lhs"], d["rhs"]) for d in sr_min]
        sr_index = build_rule_index(sr_pairs) if sr_pairs else None
        eq_min = []
        for d in eq_full:
            if sr_pairs:
                rl, _ = rewrite_with_trace(d["lhs"], sr_pairs, max_steps=self.subsumption_max_steps, rule_index=sr_index)
                rr, _ = rewrite_with_trace(d["rhs"], sr_pairs, max_steps=self.subsumption_max_steps, rule_index=sr_index)
                if rl == rr:
                    continue
            eq_min.append(d)
        t_prune = time.perf_counter() - t_prune0

        t_weak0 = time.perf_counter()
        if classify_weak and lemma_sk is not None and all(s is not None for s in lemma_sk):
            for d in sr_min:
                wk = _eq_key_pair(d["lhs"], d["rhs"])
                wc = self.weak_class_cache.get(wk)
                if wc is None:
                    wc = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
                    self.weak_class_cache[wk] = wc
                d["weak_class"] = wc
            for d in eq_min:
                wk = _eq_key_pair(d["lhs"], d["rhs"])
                wc = self.weak_class_cache.get(wk)
                if wc is None:
                    wc = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
                    self.weak_class_cache[wk] = wc
                d["weak_class"] = wc
        t_weak = time.perf_counter() - t_weak0

        all_min = sr_min + eq_min
        cur_min_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in all_min}
        retained_min = len(cur_min_keys & self.prev_min_keys)
        newly_disc_min = len(cur_min_keys - self.prev_min_keys)
        subsumed_prior_min = len(self.prev_min_keys - cur_min_keys)
        self.prev_min_keys = cur_min_keys
        self.update_count += 1

        tot_calls = vstats_dag["calls"] + vstats_ground["calls"] + vstats_conj["calls"] + vstats_lift["calls"]
        tot_steps = vstats_dag["db_steps"] + vstats_ground["db_steps"] + vstats_conj["db_steps"] + vstats_lift["db_steps"]
        tot_ops = vstats_dag["db_ops"] + vstats_ground["db_ops"] + vstats_conj["db_ops"] + vstats_lift["db_ops"]
        retracted_proved_count = len(prev_proved_keys - set(self.proved.keys()))
        if self._track_active:
            proved_no_act = sum(
                1 for k, v in self.proved.items()
                if v[3] != "iter_lift"
                and (self.lgg_active_sup.get(k, 0) if v[3] == "plotkin_lgg" else self.cand_active_sup.get(k, 0)) == 0
            )
            hist_only_cnt = sum(
                1 for k, src in self.cand_src.items()
                if (self.lgg_pair_sup.get(k, 0) if src == "plotkin_lgg" else self.cand_sup.get(k, 0))
                > (self.lgg_active_sup.get(k, 0) if src == "plotkin_lgg" else self.cand_active_sup.get(k, 0))
            )
        else:
            proved_no_act = None
            hist_only_cnt = None
        conj_tested_new = sum(sum(c.values()) for c in by_source_new.values())
        conj_proved_new = sum(c["PROVED"] for c in by_source_new.values())
        conj_refuted_new = sum(c["REFUTED"] for c in by_source_new.values())
        conj_invalid_new = sum(c["INVALID_EVIDENCE"] for c in by_source_new.values())
        conj_unres_new = sum(c["UNRESOLVED"] for c in by_source_new.values())

        repr_bytes = len(
            dumps_strict_json({"tier2a": sr_min, "tier2b": eq_min}, separators=(",", ":")).encode("utf-8")
        )
        t_total = time.perf_counter() - t_all0
        t_ser0 = time.perf_counter()
        state_bytes = (
            len(dumps_strict_json(self.to_dict(), separators=(",", ":")).encode("utf-8"))
            if measure_state_bytes
            else 0
        )
        t_ser = time.perf_counter() - t_ser0 if measure_state_bytes else 0.0

        sk_eval_allocs_delta = int((core.exec_allocs + core.theory_allocs) - allocs_before)
        sk_unique_evals_delta = int(core.unique_eval_calls - evals_before)

        if accumulate_ledger:
            core.endo_verifier_calls += tot_calls
            core.endo_verifier_db_steps += tot_steps
            core.endo_verifier_db_ops += tot_ops
            core.endo_form_wall_sec += t_form
            core.endo_verify_wall_sec += t_ver
            core.endo_weak_wall_sec += t_weak
            core.endo_prune_wall_sec += t_prune
            core.endo_conjectures_tested += conj_tested_new
            core.endo_conjectures_proved += conj_proved_new
            core.endo_conjectures_refuted += conj_refuted_new
            core.endo_conjectures_invalid += conj_invalid_new
            core.endo_conjectures_unresolved += conj_unres_new
            core.endo_repr_json_bytes = max(core.endo_repr_json_bytes, repr_bytes)
            if state_bytes > 0:
                core.endo_state_json_bytes = max(core.endo_state_json_bytes, state_bytes)

        return {
            "mode": "PERSISTENT_PROPAGATED" if self.propagate_old_edges else "NAIVE_NEW_ONLY",
            "update_index": int(self.update_count),
            "n_tools": n_tools,
            "new_tools_added": len(new_tools),
            "tool_eids": list(tool_eids),
            "ok_cache_pairs": len(self.seen_edges),
            "new_edges_ingested": len(new_edges),
            "affected_edges_rechecked": len(affected_list),
            "dirty_eids_count": len(dirty_eids),
            "tool_reachable_eids": len(self.rep_tree),
            "tier1_unique_ground_eqs": len(cur_active),
            "tier1_provenance": {
                "carried_over": int(carried_over_count),
                "from_new_experience": int(from_new_exp_count),
                "retroactive_old_experience": int(retro_old_only_count),
                "superseded_this_step": int(superseded_this_step),
                "superseded_cum_total": len(self.superseded_gks),
                "ever_conjectured_total": len(self.ever_conjectured_gks),
            },
            "tier1_direct_mult_count": len(direct_mult_eqs),
            "tier1_direct_mult_verify": mult_counts,
            "tier1_direct_mult_cache_hits": int(cache_hits_mult),
            "tier1_direct_mult_sample": [[l, r] for l, r in direct_mult_eqs[:20]],
            "tier1_ground_sample_verify": gsamp_counts,
            "new_conjectures_tested": int(conj_tested_new),
            "new_conjectures_proved": int(conj_proved_new),
            "new_conjectures_refuted": int(conj_refuted_new),
            "new_conjectures_invalid": int(conj_invalid_new),
            "new_conjectures_unresolved": int(conj_unres_new),
            "status_5key": {
                "tested": int(conj_tested_new),
                "proved": int(conj_proved_new),
                "refuted": int(conj_refuted_new),
                "invalid": int(conj_invalid_new),
                "unresolved": int(conj_unres_new),
            },
            "evidence_separation": {
                "support_policy": self.support_policy,
                "compact_storage": bool(self.compact_storage),
                "retracted_proved_count": int(retracted_proved_count),
                "proved_without_active_support_count": proved_no_act,
                "historical_only_sup_candidates": hist_only_cnt,
                "pruned_stale_sup1_this_step": int(pruned_step),
                "pruned_stale_sup1_cum": int(self.pruned_stale_sup1_cum),
                "unverified_cand_count": len(self.cand_eq),
                "refuted_meta_count": len(self.refuted_meta),
            },
            "reused_verified_conjectures": int(reused_verified_conj_count),
            "verified_cache_size": len(self.verified_cache),
            "verified_cache_touch_hits": int(cache_hits_conj),
            "by_source_new": by_source_new,
            "law_evolution": {
                "retained_min_laws": int(retained_min),
                "newly_discovered_min_laws": int(newly_disc_min),
                "subsumed_prior_min_laws": int(subsumed_prior_min),
            },
            "tier2a_reducing_full_count": len(sr_full),
            "tier2a_reducing_min_count": len(sr_min),
            "tier2b_balanced_full_count": len(eq_full),
            "tier2b_balanced_min_count": len(eq_min),
            "universal_min_total": len(all_min),
            "universal_min_by_nvars": {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in all_min).items())},
            "universal_min_weak_beta": sum(1 for d in all_min if d["weak_class"] == "weak_beta"),
            "universal_min_ext_beta_eta": sum(1 for d in all_min if d["weak_class"] == "extensional_beta_eta"),
            "universal_min_weak_unresolved": sum(1 for d in all_min if d["weak_class"] == "weak_unresolved"),
            "universal_min_nonlinear": sum(1 for d in all_min if d["is_nonlinear"]),
            "universal_min_var_dropping": sum(1 for d in all_min if not d["all_vars_retained"]),
            "universal_min_var_headed": sum(1 for d in all_min if d["var_headed_lhs"]),
            "tier2a_reducing_min": sr_min,
            "tier2b_balanced_min": eq_min,
            "verification_budget": {
                "max_steps": self.verify_max_steps,
                "max_depth": self.verify_max_depth,
                "max_ops": self.verify_max_ops,
            },
            "cost_ledger": {
                "sk_eval_allocs": sk_eval_allocs_delta,
                "sk_unique_evals_delta": sk_unique_evals_delta,
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": {
                    "tool_dag": vstats_dag,
                    "ground": vstats_ground,
                    "conjectures": vstats_conj,
                    "lifting": vstats_lift,
                },
                "candidate_form_wall_sec": round(t_form, 4),
                "verify_wall_sec": round(t_ver, 4),
                "prune_wall_sec": round(t_prune, 4),
                "weak_class_wall_sec": round(t_weak, 4),
                "total_wall_sec": round(t_total, 4),
                "state_serialize_wall_sec": round(t_ser, 4),
                "total_wall_sec_incl_serialize": round(t_total + t_ser, 4),
                "representation_json_bytes": int(repr_bytes),
                "persistent_state_json_bytes": int(state_bytes),
                "accounting_boundary": _accounting_boundary(core.cfg.charge_theory_to_budget),
            },
        }

    def to_dict(self, compact=None):
        use_compact = self.compact_storage if compact is None else bool(compact)
        params = {
            "max_tree_leaves": self.max_tree_leaves,
            "max_pat_size": self.max_pat_size,
            "min_shared_support": self.min_shared_support,
            "min_erase_support": self.min_erase_support,
            "lgg_bucket_cap": self.lgg_bucket_cap,
            "min_lgg_support": self.min_lgg_support,
            "max_lift_vars": self.max_lift_vars,
            "verify_max_steps": self.verify_max_steps,
            "verify_max_depth": self.verify_max_depth,
            "verify_max_ops": self.verify_max_ops,
            "subsumption_max_steps": self.subsumption_max_steps,
            "propagate_old_edges": self.propagate_old_edges,
        }
        if not use_compact:
            if self.support_policy != "historical":
                params["support_policy"] = self.support_policy
            if self.compact_storage:
                params["compact_storage"] = True
            if self.track_lineage:
                params["track_lineage"] = True
            out_v1 = {
                "params": params,
                "tool_eids": list(self.tool_eids),
                "seen_edges": [list(e) for e in sorted(self.seen_edges)],
                "rep_tree": [[int(e), self.rep_tree[e], int(self.rep_size[e])] for e in sorted(self.rep_tree)],
                "edge_to_gk": [[list(e), list(gk)] for e, gk in sorted(self.edge_to_gk.items())],
                "gk_refcount": [[list(gk), int(c)] for gk, c in sorted(self.gk_refcount.items()) if c > 0],
                "gk_pair": [[list(gk), [self.gk_pair[gk][0], self.gk_pair[gk][1]]] for gk in sorted(self.gk_pair)],
                "superseded_gks": [list(gk) for gk in sorted(self.superseded_gks)],
                "ever_conjectured_gks": [list(gk) for gk in sorted(self.ever_conjectured_gks)],
                "lgg_buckets": [[bk, [[l, r] for l, r in self.lgg_buckets[bk]]] for bk in sorted(self.lgg_buckets)],
                "cand_eq": [
                    [list(k), self.cand_eq[k][0], self.cand_eq[k][1], int(self.cand_eq[k][2]),
                     self.cand_src[k], int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)),
                     self.cand_witnesses[k]]
                    for k in sorted(self.cand_eq)
                ],
                "verified_cache": [[list(k), v] for k, v in sorted(self.verified_cache.items())],
                "verified_mult_cache": [[list(k), v] for k, v in sorted(self.verified_mult_cache.items())],
                "weak_class_cache": [[list(k), v] for k, v in sorted(self.weak_class_cache.items())],
                "proved": [
                    [list(k), v[0], v[1], int(v[2]), v[3], int(v[4]), v[5]]
                    for k, v in sorted(self.proved.items())
                ],
                "lifted_done": [list(k) for k in sorted(self.lifted_done)],
                "prev_min_keys": [list(k) for k in sorted(self.prev_min_keys)],
                "update_count": int(self.update_count),
            }
            if self.track_lineage:
                out_v1["reg_gk_to_cands"] = [
                    [list(gk), [list(ck) for ck in sorted(cks)]]
                    for gk, cks in sorted(self.reg_gk_to_cands.items())
                ]
                out_v1["reg_lgg_pairs"] = [
                    [list(g1), list(g2), list(ck)] for g1, g2, ck in self.reg_lgg_pairs
                ]
                out_v1["lift_parents"] = [
                    [list(ck), [list(pk) for pk in sorted(pks)]]
                    for ck, pks in sorted(self.lift_parents.items())
                ]
                out_v1["gk_ever_edges"] = [
                    [list(gk), [list(e) for e in sorted(es)]]
                    for gk, es in sorted(self.gk_ever_edges.items())
                ]
            return out_v1

        params["verify_dag_max_ops"] = self.verify_dag_max_ops
        params["support_policy"] = self.support_policy
        params["compact_storage"] = self.compact_storage
        if self.track_lineage:
            params["track_lineage"] = True
        gks = sorted(self.gk_pair)
        gk_id = {gk: i for i, gk in enumerate(gks)}
        pool = {}
        str_pool = []

        def _intern(s):
            idx = pool.get(s)
            if idx is None:
                idx = len(str_pool)
                pool[s] = idx
                str_pool.append(s)
            return idx

        def _enc_wits(wits):
            out = []
            for w in wits:
                if isinstance(w, (list, tuple)) and len(w) == 2:
                    gi = gk_id.get(_eq_key_pair(w[0], w[1]))
                    out.append(gi if gi is not None else [w[0], w[1]])
                else:
                    out.append(w)
            return out

        cand_unver = []
        for k in sorted(self.cand_eq):
            if k in self.verified_cache and not (k in self.proved and k not in self.verified_sup_meta):
                continue
            fl, fr, nv = self.cand_eq[k]
            cand_unver.append([
                fl, fr, int(nv), _ENDO_SRC_TO_ID.get(self.cand_src[k], self.cand_src[k]),
                int(self.cand_sup.get(k, 0)), int(self.lgg_pair_sup.get(k, 0)),
                _enc_wits(self.cand_witnesses[k]),
            ])
        out_v2 = {
            "v": 2,
            "params": params,
            "tool_eids": list(self.tool_eids),
            "seen_edges": [list(e) for e in sorted(self.seen_edges)],
            "rep_tree": [[int(e), self.rep_tree[e]] for e in sorted(self.rep_tree)],
            "gk_pair": [[self.gk_pair[gk][0], self.gk_pair[gk][1]] for gk in gks],
            "edge_to_gk": [[e[0], e[1], e[2], gk_id[gk]] for e, gk in sorted(self.edge_to_gk.items())],
            "superseded_gks": sorted(gk_id[gk] for gk in self.superseded_gks if gk in gk_id),
            "unconjectured_gks": sorted(gk_id[gk] for gk in gks if gk not in self.ever_conjectured_gks),
            "lgg_buckets": [
                [bk, [gk_id[_eq_key_pair(l, r)] for l, r in self.lgg_buckets[bk]]]
                for bk in sorted(self.lgg_buckets)
            ],
            "cand_unver": cand_unver,
            "verified_cache": [
                [_intern(k[0]), _intern(k[1]), _ENDO_ST_TO_ID.get(v, v)]
                for k, v in sorted(self.verified_cache.items())
            ],
            "verified_mult_cache": [
                [_intern(k[0]), _intern(k[1]), _ENDO_ST_TO_ID.get(v, v)]
                for k, v in sorted(self.verified_mult_cache.items())
            ],
            "weak_class_cache": [
                [_intern(k[0]), _intern(k[1]), v]
                for k, v in sorted(self.weak_class_cache.items())
            ],
            "proved": [
                (
                    [v[0], v[1], int(v[2]), _ENDO_SRC_TO_ID.get(v[3], v[3]), int(v[4]), _enc_wits(v[5]),
                     _ENDO_SRC_TO_ID.get(self.verified_sup_meta[_k][0], self.verified_sup_meta[_k][0]),
                     int(self.verified_sup_meta[_k][1]), int(self.verified_sup_meta[_k][2])]
                    if _k in self.verified_sup_meta
                    else [v[0], v[1], int(v[2]), _ENDO_SRC_TO_ID.get(v[3], v[3]), int(v[4]), _enc_wits(v[5])]
                )
                for _k, v in sorted(self.proved.items())
            ],
            "refuted_meta": [
                (
                    [v[0], v[1], int(v[2]), _ENDO_SRC_TO_ID.get(v[3], v[3]), int(v[4]),
                     _ENDO_SRC_TO_ID.get(self.verified_sup_meta[_k][0], self.verified_sup_meta[_k][0]),
                     int(self.verified_sup_meta[_k][1]), int(self.verified_sup_meta[_k][2])]
                    if _k in self.verified_sup_meta
                    else [v[0], v[1], int(v[2]), _ENDO_SRC_TO_ID.get(v[3], v[3]), int(v[4])]
                )
                for _k, v in sorted(self.refuted_meta.items())
            ],
            "verified_threshold_count": int(self.verified_threshold_count),
            "pruned_stale_sup1_cum": int(self.pruned_stale_sup1_cum),
            "lifted_done": [[_intern(k[0]), _intern(k[1])] for k in sorted(self.lifted_done)],
            "prev_min_keys": [[_intern(k[0]), _intern(k[1])] for k in sorted(self.prev_min_keys)],
            "str_pool": str_pool,
            "update_count": int(self.update_count),
        }
        if self._track_active:
            out_v2["gk_to_cands"] = [
                [gk_id[gk], [[_intern(ck[0]), _intern(ck[1]), 1 if is_lgg else 0] for ck, is_lgg in items]]
                for gk, items in sorted(self.gk_to_cands.items())
                if gk in gk_id
            ]
            out_v2["lgg_pairs"] = [
                [gk_id[g1], gk_id[g2], _intern(ck[0]), _intern(ck[1])]
                for g1, g2, ck in self.lgg_pairs
                if g1 in gk_id and g2 in gk_id
            ]
        if self.track_lineage:
            out_v2["reg_gk_to_cands"] = [
                [gk_id[gk], [[_intern(ck[0]), _intern(ck[1])] for ck in sorted(cks)]]
                for gk, cks in sorted(self.reg_gk_to_cands.items())
                if gk in gk_id
            ]
            out_v2["reg_lgg_pairs"] = [
                [gk_id[g1], gk_id[g2], _intern(ck[0]), _intern(ck[1])]
                for g1, g2, ck in self.reg_lgg_pairs
                if g1 in gk_id and g2 in gk_id
            ]
            out_v2["lift_parents"] = [
                [[_intern(ck[0]), _intern(ck[1])], [[_intern(pk[0]), _intern(pk[1])] for pk in sorted(pks)]]
                for ck, pks in sorted(self.lift_parents.items())
            ]
            out_v2["gk_ever_edges"] = [
                [gk_id[gk], [list(e) for e in sorted(es)]]
                for gk, es in sorted(self.gk_ever_edges.items())
                if gk in gk_id
            ]
        return out_v2

    @classmethod
    def from_dict(cls, data):
        obj = cls(**data["params"])
        if int(data.get("v", 1)) == 2:
            str_pool = data["str_pool"]
            obj.tool_eids = [int(e) for e in data["tool_eids"]]
            for fi, ai, eid in data["seen_edges"]:
                edge = (int(fi), int(ai), int(eid))
                obj.seen_edges.add(edge)
                if obj.propagate_old_edges:
                    obj._index_edge(edge)
            def _leaf_cnt(node):
                return 1 if type(node) is int else _leaf_cnt(node[0]) + _leaf_cnt(node[1])

            for e, t in data["rep_tree"]:
                ei = int(e)
                obj.rep_tree[ei] = t
                obj.rep_size[ei] = _leaf_cnt(t)
                obj.rep_key[ei] = _stable_pat_key(t)
            gk_list = []
            for ol, or_ in data["gk_pair"]:
                gk = _eq_key_pair(ol, or_)
                obj.gk_pair[gk] = (ol, or_)
                gk_list.append(gk)
            for fi, ai, eid, gi in data["edge_to_gk"]:
                gk = gk_list[int(gi)]
                obj.edge_to_gk[(int(fi), int(ai), int(eid))] = gk
                obj.gk_refcount[gk] = obj.gk_refcount.get(gk, 0) + 1
            obj.superseded_gks = {gk_list[int(gi)] for gi in data["superseded_gks"]}
            unconj = {gk_list[int(gi)] for gi in data.get("unconjectured_gks", ())}
            obj.ever_conjectured_gks = set(gk_list) - unconj
            obj.lgg_buckets = {
                bk: [obj.gk_pair[gk_list[int(gi)]] for gi in gids]
                for bk, gids in data["lgg_buckets"]
            }

            def _dec_wits(wids):
                out = []
                for w in wids:
                    if isinstance(w, int):
                        p = obj.gk_pair[gk_list[w]]
                        out.append([p[0], p[1]])
                    else:
                        out.append(w)
                return out

            def _dec_src(s):
                return _ENDO_ID_TO_SRC[s] if isinstance(s, int) else s

            def _dec_st(s):
                return _ENDO_ID_TO_ST[s] if isinstance(s, int) else s

            for fl, fr, nv, src, csup, lsup, wids in data["cand_unver"]:
                k = _eq_key_pair(fl, fr)
                obj.cand_eq[k] = (fl, fr, int(nv))
                obj.cand_src[k] = _dec_src(src)
                if csup:
                    obj.cand_sup[k] = int(csup)
                if lsup:
                    obj.lgg_pair_sup[k] = int(lsup)
                obj.cand_witnesses[k] = _dec_wits(wids)
            obj.verified_cache = {
                (str_pool[int(a)], str_pool[int(b)]): _dec_st(v)
                for a, b, v in data["verified_cache"]
            }
            obj.verified_mult_cache = {
                (str_pool[int(a)], str_pool[int(b)]): _dec_st(v)
                for a, b, v in data.get("verified_mult_cache", ())
            }
            obj.weak_class_cache = {
                (str_pool[int(a)], str_pool[int(b)]): v
                for a, b, v in data.get("weak_class_cache", ())
            }
            for entry in data["proved"]:
                fl, fr, nv, src, sup, wids = entry[:6]
                k = _eq_key_pair(fl, fr)
                obj.proved[k] = (fl, fr, int(nv), _dec_src(src), int(sup), _dec_wits(wids))
                if len(entry) >= 9:
                    obj.verified_sup_meta[k] = (_dec_src(entry[6]), int(entry[7]), int(entry[8]))
            for entry in data.get("refuted_meta", ()):
                fl, fr, nv, src, sup = entry[:5]
                k = _eq_key_pair(fl, fr)
                obj.refuted_meta[k] = (fl, fr, int(nv), _dec_src(src), int(sup))
                if len(entry) >= 8:
                    obj.verified_sup_meta[k] = (_dec_src(entry[5]), int(entry[6]), int(entry[7]))
            obj.verified_threshold_count = int(data.get("verified_threshold_count", 0))
            obj.pruned_stale_sup1_cum = int(data.get("pruned_stale_sup1_cum", 0))
            obj.lifted_done = {(str_pool[int(a)], str_pool[int(b)]) for a, b in data["lifted_done"]}
            obj.prev_min_keys = {(str_pool[int(a)], str_pool[int(b)]) for a, b in data["prev_min_keys"]}
            obj.update_count = int(data["update_count"])
            if obj._track_active:
                active_set = obj.active_tier1_keys()
                for gi, items in data.get("gk_to_cands", ()):
                    gk = gk_list[int(gi)]
                    dec = [((str_pool[int(a)], str_pool[int(b)]), bool(flag)) for a, b, flag in items]
                    obj.gk_to_cands[gk] = dec
                    if gk in active_set:
                        for ck, is_lgg in dec:
                            if is_lgg:
                                obj.lgg_active_sup[ck] += 1
                            else:
                                obj.cand_active_sup[ck] += 1
                for g1i, g2i, ca, cb in data.get("lgg_pairs", ()):
                    g1 = gk_list[int(g1i)]
                    g2 = gk_list[int(g2i)]
                    ck = (str_pool[int(ca)], str_pool[int(cb)])
                    obj.lgg_pairs.append((g1, g2, ck))
                    obj.lgg_gk_to_partners.setdefault(g1, []).append((g2, ck))
                    obj.lgg_gk_to_partners.setdefault(g2, []).append((g1, ck))
                    if g1 in active_set and g2 in active_set:
                        obj.lgg_active_sup[ck] += 1
            if obj.track_lineage:
                for gi, items in data.get("reg_gk_to_cands", ()):
                    gk = gk_list[int(gi)]
                    obj.reg_gk_to_cands[gk] = {(str_pool[int(a)], str_pool[int(b)]) for a, b in items}
                for g1i, g2i, ca, cb in data.get("reg_lgg_pairs", ()):
                    obj.reg_lgg_pairs.append((gk_list[int(g1i)], gk_list[int(g2i)], (str_pool[int(ca)], str_pool[int(cb)])))
                for ck_l, pks_l in data.get("lift_parents", ()):
                    obj.lift_parents[(str_pool[int(ck_l[0])], str_pool[int(ck_l[1])])] = {
                        (str_pool[int(a)], str_pool[int(b)]) for a, b in pks_l
                    }
                for gi, es in data.get("gk_ever_edges", ()):
                    obj.gk_ever_edges[gk_list[int(gi)]] = {(int(e[0]), int(e[1]), int(e[2])) for e in es}
            return obj

        obj.tool_eids = [int(e) for e in data["tool_eids"]]
        for fi, ai, eid in data["seen_edges"]:
            edge = (int(fi), int(ai), int(eid))
            obj.seen_edges.add(edge)
            if obj.propagate_old_edges:
                obj._index_edge(edge)
        for e, t, sz in data["rep_tree"]:
            ei = int(e)
            obj.rep_tree[ei] = t
            obj.rep_size[ei] = int(sz)
            obj.rep_key[ei] = _stable_pat_key(t)
        for edge_l, gk_l in data["edge_to_gk"]:
            obj.edge_to_gk[(int(edge_l[0]), int(edge_l[1]), int(edge_l[2]))] = (gk_l[0], gk_l[1])
        for gk_l, c in data["gk_refcount"]:
            obj.gk_refcount[(gk_l[0], gk_l[1])] = int(c)
        for gk_l, pair in data["gk_pair"]:
            obj.gk_pair[(gk_l[0], gk_l[1])] = (pair[0], pair[1])
        obj.superseded_gks = {(a, b) for a, b in data["superseded_gks"]}
        obj.ever_conjectured_gks = {(a, b) for a, b in data["ever_conjectured_gks"]}
        obj.lgg_buckets = {bk: [(l, r) for l, r in items] for bk, items in data["lgg_buckets"]}
        for k_l, fl, fr, nv, src, csup, lsup, wits in data["cand_eq"]:
            k = (k_l[0], k_l[1])
            obj.cand_eq[k] = (fl, fr, int(nv))
            obj.cand_src[k] = src
            if csup:
                obj.cand_sup[k] = int(csup)
            if lsup:
                obj.lgg_pair_sup[k] = int(lsup)
            obj.cand_witnesses[k] = wits
        obj.verified_cache = {(k_l[0], k_l[1]): v for k_l, v in data["verified_cache"]}
        obj.verified_mult_cache = {(k_l[0], k_l[1]): v for k_l, v in data["verified_mult_cache"]}
        obj.weak_class_cache = {(k_l[0], k_l[1]): v for k_l, v in data.get("weak_class_cache", [])}
        obj.proved = {
            (k_l[0], k_l[1]): (fl, fr, int(nv), src, int(sup), wits)
            for k_l, fl, fr, nv, src, sup, wits in data["proved"]
        }
        for k, sv in obj.verified_cache.items():
            if k in obj.cand_src:
                src = obj.cand_src[k]
                hsup = int(obj.lgg_pair_sup.get(k, 0) if src == "plotkin_lgg" else obj.cand_sup.get(k, 0))
                if (
                    (src == "shared_abs" and hsup >= obj.min_shared_support)
                    or (src == "erase_abs" and hsup >= obj.min_erase_support)
                    or (src == "plotkin_lgg" and hsup >= obj.min_lgg_support)
                ):
                    obj.verified_threshold_count += 1
                if sv == VerifyStatus.REFUTED.value:
                    fl, fr, nv = obj.cand_eq[k]
                    if nv == 1 and (_psize(fl) + _psize(fr)) <= 5:
                        obj.refuted_meta[k] = (fl, fr, int(nv), src, int(hsup))
        obj.lifted_done = {(a, b) for a, b in data["lifted_done"]}
        obj.prev_min_keys = {(a, b) for a, b in data["prev_min_keys"]}
        obj.update_count = int(data["update_count"])
        if obj.track_lineage:
            for gk_l, cks_l in data.get("reg_gk_to_cands", ()):
                obj.reg_gk_to_cands[(gk_l[0], gk_l[1])] = {(c[0], c[1]) for c in cks_l}
            for g1_l, g2_l, ck_l in data.get("reg_lgg_pairs", ()):
                obj.reg_lgg_pairs.append(((g1_l[0], g1_l[1]), (g2_l[0], g2_l[1]), (ck_l[0], ck_l[1])))
            for ck_l, pks_l in data.get("lift_parents", ()):
                obj.lift_parents[(ck_l[0], ck_l[1])] = {(p[0], p[1]) for p in pks_l}
            for gk_l, es in data.get("gk_ever_edges", ()):
                obj.gk_ever_edges[(gk_l[0], gk_l[1])] = {(int(e[0]), int(e[1]), int(e[2])) for e in es}
        return obj


def _split_key(k):
    a, b = k.split("==")
    return (a, b)


def _strip_wall_clock(obj):
    if isinstance(obj, dict):
        return {k: _strip_wall_clock(v) for k, v in obj.items() if "wall" not in str(k)}
    if isinstance(obj, list):
        return [_strip_wall_clock(x) for x in obj]
    return obj


def _touched_examined_keys(examined_laws, entering_laws):
    """Keys of examined laws that a law entering the active set can rewrite in one step (D8)."""
    pairs = []
    for d in entering_laws:
        l, r = d["lhs"], d["rhs"]
        pairs.append((l, r))
        if _psize(l) == _psize(r):
            pairs.append((r, l))
    if not pairs:
        return set()
    sidx = _SpineRuleIndex(pairs)
    touched = set()
    for k, l, r in examined_laws:
        hit = False
        for side in (l, r):
            for _pth, sub in _nonvar_paths(side):
                for _i, pl, _pr in sidx.cands(sub):
                    if _match_pat(pl, sub, {}):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            touched.add(k)
    return touched


class OnlineTheory:
    """Operational online knowledge state and its refresh procedure (Core v1.9.0).

    Retains only operational knowledge: active and dormant laws, the tool prefix they are
    expressed over, and the coherent-mode metadata (processed and examined keys of active laws,
    processed ground-relation keys, processed refuted-candidate keys, processed tool count).
    Audit records are passed to an external sink as immutable bytes and are not retained.

    Modes: `fresh` (no carry), `raw` (carry unrevised construction output), `revise_v17`
    (v1.7.0 construction and revision), `coherent` (admission gate, semi-naive construction and
    unexamined-first reconsideration, each switchable for ablations). In `coherent` mode,
    `coherent_retention = "experience"` adds experience-relative executable retention; the
    observed ground relations it reads are the endogenous state's current active relations, not
    stored here.

    Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
    """

    _LEDGER_INT_FIELDS = (
        "cycles",
        "expansion_verifier_calls",
        "expansion_verifier_db_steps",
        "expansion_verifier_db_ops",
        "expansion_gate_checks",
        "gate_not_materialised",
        "gate_passed_to_verification",
        "base_gate_checks",
        "base_gate_not_materialised",
        "revision_verifier_calls",
        "revision_verifier_db_steps",
        "revision_verifier_db_ops",
        "touched_resets",
        "peak_revision_input",
        "peak_active",
        "theory_tested",
        "theory_proved",
        "theory_refuted",
        "theory_invalid",
        "theory_unresolved",
        "revision_tested",
        "revision_proved",
        "revision_refuted",
        "revision_invalid",
        "revision_unresolved",
    )
    _LEDGER_WALL_FIELDS = (
        "expansion_wall_sec",
        "expansion_gate_wall_sec",
        "base_gate_wall_sec",
        "revision_internal_wall_sec",
        "revision_call_wall_sec",
        "touched_wall_sec",
        "refresh_wall_sec",
    )

    def __init__(self, cfg):
        if cfg.online_theory_mode not in _VALID_THEORY_MODES:
            raise ValueError(f"Unknown online_theory_mode: {cfg.online_theory_mode!r}")
        if cfg.coherent_retention not in RETENTION_MODES:
            raise ValueError(f"Unknown coherent_retention: {cfg.coherent_retention!r}")
        self.cfg = cfg
        self.mode = str(cfg.online_theory_mode)
        self.active_red = []
        self.active_bal = []
        self.dormant_red = []
        self.dormant_bal = []
        self.teids = []
        self.processed_keys = set()
        self.examined_keys = set()
        self.processed_ground_keys = set()
        self.processed_ref_keys = set()
        self.processed_n_tools = 0
        self.ledger = {k: 0 for k in self._LEDGER_INT_FIELDS}
        self.ledger.update({k: 0.0 for k in self._LEDGER_WALL_FIELDS})
        # Cost of producing scientific audit records; not operational state, never checkpointed.
        self.audit_ledger = {"audit_bytes_total": 0, "audit_emit_wall_sec": 0.0}

    @property
    def gate_on(self):
        return self.mode == "coherent" and bool(self.cfg.coherent_gate)

    @property
    def delta_on(self):
        return self.mode == "coherent" and bool(self.cfg.coherent_delta)

    @property
    def schedule_on(self):
        return self.mode == "coherent" and bool(self.cfg.coherent_schedule)

    @property
    def base_reconsider_on(self):
        return self.mode == "coherent" and bool(self.cfg.coherent_base_reconsider)

    @property
    def experience_on(self):
        return self.mode == "coherent" and self.cfg.coherent_retention == "experience"

    def _acc_cfg(self):
        return {
            "rw_steps": int(self.cfg.online_revision_rw_steps),
            "max_nodes": int(self.cfg.online_revision_phase2_max_nodes),
            "max_term_size": int(self.cfg.online_revision_phase2_max_term_size),
            "short_steps": int(self.cfg.online_revision_phase2_short_steps),
        }

    def counts(self):
        return {
            "active_red": len(self.active_red),
            "active_bal": len(self.active_bal),
            "dormant": len(self.dormant_red) + len(self.dormant_bal),
            "processed_keys": len(self.processed_keys),
            "examined_keys": len(self.examined_keys),
            "processed_ground_keys": len(self.processed_ground_keys),
            "processed_ref_keys": len(self.processed_ref_keys),
        }

    def refresh(self, core, endo_state, eres, period_num, audit_sink=None):
        """Construct and (per mode) revise the online theory from the current base laws."""
        t0 = time.perf_counter()
        cfg = self.cfg
        mode = self.mode
        gate_on, delta_on, sched_on = self.gate_on, self.delta_on, self.schedule_on
        snap_teids = [int(e) for e in eres["tool_eids"]]
        base_sr = list(eres["tier2a_reducing_min"])
        base_bal = list(eres["tier2b_balanced_min"])
        bkeys_pair = {_eq_key_pair(lw["lhs"], lw["rhs"]) for lw in (base_sr + base_bal)}
        tier1 = endo_state.active_tier1_sorted()
        dm_eqs = [(l, r) for l, r in tier1 if _is_direct_mult(l, r)]
        experience = list(tier1) if self.experience_on else None
        carry = mode != "fresh"
        if carry and (self.active_red or self.active_bal or self.dormant_red or self.dormant_bal):
            plen = len(self.teids)
            if len(snap_teids) < plen or snap_teids[:plen] != self.teids:
                raise RuntimeError("promoted_tool_eids prefix mismatch while carrying online derived laws")
        prev_active_keys = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in (self.active_red + self.active_bal)}
        prev_red = list(self.active_red)
        dormant_keys = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in (self.dormant_red + self.dormant_bal)}
        acc = self._acc_cfg()

        base_gate_records = []
        if gate_on:
            tg0 = time.perf_counter()
            bgate = AccessibilityGate(
                self.active_red, self.active_bal, base_keys=bkeys_pair, dormant_keys=dormant_keys,
                experience=experience, **acc
            )
            in_sr, in_eq = [], []
            for dst, src_list in ((in_sr, base_sr), (in_eq, base_bal)):
                for lw in src_list:
                    k = eq_key_str(lw["lhs"], lw["rhs"])
                    if k not in prev_active_keys:
                        cls, wit = bgate.classify(lw["lhs"], lw["rhs"], with_witness=True)
                        base_gate_records.append({"lhs": lw["lhs"], "rhs": lw["rhs"], "class": cls, "witness": wit})
                        if cls in GATE_NOT_MATERIALISED:
                            continue
                    dst.append(lw)
            self.ledger["base_gate_checks"] += int(sum(bgate.counts.values()))
            self.ledger["base_gate_not_materialised"] += int(
                sum(v for c, v in bgate.counts.items() if c in GATE_NOT_MATERIALISED)
            )
            self.ledger["base_gate_wall_sec"] += time.perf_counter() - tg0
        else:
            in_sr, in_eq = list(base_sr), list(base_bal)
        seen_in = {_eq_key_pair(lw["lhs"], lw["rhs"]) for lw in (in_sr + in_eq)}
        carried_in_n = 0
        if carry:
            for dst, src_list in ((in_sr, self.active_red), (in_eq, self.active_bal)):
                for lw in src_list:
                    lk = _eq_key_pair(lw["lhs"], lw["rhs"])
                    if lk not in seen_in:
                        seen_in.add(lk)
                        dst.append(lw)
                        carried_in_n += 1

        exp_kw = {
            "ground_eqs": dm_eqs,
            "refuted_cands": endo_state.refuted_candidates_list(),
            "max_rounds": int(cfg.online_unified_max_rounds),
            "classify_weak": False,
            "accumulate_ledger": False,
        }
        exp_kw["refuted_cands"].extend(core.notebook.schedule(period_num))
        if delta_on:
            exp_kw["delta_processed_keys"] = {_split_key(k) for k in self.processed_keys}
            exp_kw["delta_processed_ground_keys"] = {_split_key(k) for k in self.processed_ground_keys}
            exp_kw["delta_processed_ref_keys"] = {_split_key(k) for k in self.processed_ref_keys}
            exp_kw["delta_processed_n_tools"] = int(self.processed_n_tools)
        if gate_on:
            exp_kw["admission_gate_cfg"] = dict(
                acc, base_keys=bkeys_pair, dormant_keys=dormant_keys, experience=experience,
            )
            exp_kw["gate_witness_sample"] = int(cfg.coherent_gate_witness_sample)
        te0 = time.perf_counter()
        ures = core.expand_equational_knowledge(in_sr, in_eq, **exp_kw)
        self.ledger["expansion_wall_sec"] += time.perf_counter() - te0
        ecl = ures["cost_ledger"]
        self.ledger["expansion_verifier_calls"] += int(ecl["verifier_calls_total"])
        self.ledger["expansion_verifier_db_steps"] += int(ecl["verifier_db_steps_total"])
        self.ledger["expansion_verifier_db_ops"] += int(ecl["verifier_db_ops_total"])
        self.ledger["expansion_gate_checks"] += int(ecl["gate_checks_total"])
        self.ledger["expansion_gate_wall_sec"] += float(ecl["gate_wall_sec"])
        self.ledger["gate_not_materialised"] += int(ures["gate"]["not_materialised_total"])
        self.ledger["gate_passed_to_verification"] += int(ures["gate"]["passed_to_verification_total"])
        for f in ("tested", "proved", "refuted", "invalid", "unresolved"):
            self.ledger["theory_" + f] += int(ures["status_5key"][f])

        raw_sr = [dict(lw) for lw in ures["combined_min_reducing"] if lw["status"] == VerifyStatus.PROVED.value]
        raw_bal = [dict(lw) for lw in ures["combined_min_balanced"] if lw["status"] == VerifyStatus.PROVED.value]
        rev_in_keys = sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in (raw_sr + raw_bal))
        self.ledger["peak_revision_input"] = max(int(self.ledger["peak_revision_input"]), len(rev_in_keys))

        rev_led = None
        touched = set()
        if mode == "fresh":
            sr_laws = [
                lw for lw in ures["combined_min_reducing"]
                if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
            ]
        else:
            if mode == "raw":
                self.active_red, self.active_bal = raw_sr, raw_bal
                self.dormant_red, self.dormant_bal = [], []
            else:
                rt_map = endo_state.rep_tree
                max_obs = int(cfg.online_revision_max_observed_terms)
                obs_slice = [rt_map[k] for k in sorted(rt_map)[-max_obs:]] if max_obs > 0 else []
                tr0 = time.perf_counter()
                from .reconsider import periodic
                rev_out, rev_bytes, rev_led = periodic(
                    core,
                    raw_sr,
                    raw_bal,
                    base_keys=bkeys_pair,
                    tool_eids=snap_teids,
                    hit_counts=core.online_law_hit_counts,
                    dormant_sr=self.dormant_red,
                    dormant_bal=self.dormant_bal,
                    observed_terms=obs_slice,
                    max_rw_steps=int(cfg.online_revision_rw_steps),
                    enable_phase2=bool(cfg.online_revision_enable_phase2),
                    phase2_max_cands=cfg.online_revision_phase2_max_cands,
                    phase2_max_nodes=int(cfg.online_revision_phase2_max_nodes),
                    phase2_max_term_size=int(cfg.online_revision_phase2_max_term_size),
                    short_entail_steps=int(cfg.online_revision_phase2_short_steps),
                    phase2_enable_cm=bool(cfg.online_revision_phase2_enable_cm),
                    verify_max_steps=int(cfg.online_revision_verify_max_steps),
                    verify_max_depth=int(cfg.online_revision_verify_max_depth),
                    verify_max_ops=int(cfg.online_revision_verify_max_ops),
                    accumulate_ledger=False,
                    phase2_order=str(cfg.online_revision_phase2_order),
                    examined_keys=self.examined_keys if sched_on else None,
                    phase2_exclude_base=not self.base_reconsider_on,
                    experience=experience,
                )
                self.ledger["revision_call_wall_sec"] += time.perf_counter() - tr0
                self.ledger["revision_internal_wall_sec"] += float(rev_led["total_wall_sec"])
                self.ledger["revision_verifier_calls"] += int(rev_led["verifier_calls_total"])
                self.ledger["revision_verifier_db_steps"] += int(rev_led["verifier_db_steps_total"])
                self.ledger["revision_verifier_db_ops"] += int(rev_led["verifier_db_ops_total"])
                for f in ("tested", "proved", "refuted", "invalid", "unresolved"):
                    self.ledger["revision_" + f] += int(rev_led["revision_5key"][f])
                self.active_red = rev_out["active_reducing"]
                self.active_bal = rev_out["active_balanced"]
                self.dormant_red = rev_out["dormant_reducing"]
                self.dormant_bal = rev_out["dormant_balanced"]
                if audit_sink is not None:
                    ta0 = time.perf_counter()
                    audit_sink("revision", int(period_num), rev_bytes)
                    self.audit_ledger["audit_emit_wall_sec"] += time.perf_counter() - ta0
                    self.audit_ledger["audit_bytes_total"] += len(rev_bytes)
                del rev_bytes
                out_keys = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in (self.active_red + self.active_bal)}
                if delta_on:
                    premise = set(ures["delta"]["premise_keys_last_round"])
                    self.processed_keys = premise & out_keys
                    self.processed_ground_keys = set(ures["delta"]["ground_keys_eligible"])
                    self.processed_ref_keys = set(ures["delta"]["ref_keys_eligible"])
                    self.processed_n_tools = int(ures["delta"]["n_tools"])
                if sched_on:
                    tt0 = time.perf_counter()
                    examined = set(rev_out["examined_keys"])
                    reactivated = set(rev_led["reactivated_keys"])
                    active_now = self.active_red + self.active_bal
                    entering = [lw for lw in active_now if eq_key_str(lw["lhs"], lw["rhs"]) not in prev_active_keys]
                    entering_after_phase2 = [lw for lw in active_now if eq_key_str(lw["lhs"], lw["rhs"]) in reactivated]
                    # D7/D8: a law examined in this cycle's Phase 2 already saw every law that entered before
                    # Phase 2; only Phase-3 reactivations enter after its examination.
                    ex_earlier, ex_now = [], []
                    for lw in active_now:
                        k = eq_key_str(lw["lhs"], lw["rhs"])
                        if k in examined:
                            (ex_earlier if k in self.examined_keys else ex_now).append((k, lw["lhs"], lw["rhs"]))
                    touched = _touched_examined_keys(ex_earlier, entering) | _touched_examined_keys(ex_now, entering_after_phase2)
                    self.examined_keys = examined - touched
                    self.ledger["touched_resets"] += len(touched)
                    self.ledger["touched_wall_sec"] += time.perf_counter() - tt0
            self.teids = list(snap_teids)
            sr_laws = [
                lw for lw in self.active_red
                if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
            ]
        n_active = len(self.active_red) + len(self.active_bal)
        self.ledger["peak_active"] = max(int(self.ledger["peak_active"]), n_active)
        self.ledger["cycles"] += 1

        if audit_sink is not None:
            ta0 = time.perf_counter()
            new_min = []
            for lw in ures["new_reducing_min"] + ures["new_balanced_min"]:
                new_min.append({
                    "lhs": lw["lhs"],
                    "rhs": lw["rhs"],
                    "source": lw["source"],
                    "round": int(lw["round_discovered"]),
                    "parent_keys": [eq_key_str(p[0], p[1]) for p in lw.get("parent_laws", ())],
                })
            cycle_audit = {
                "period": int(period_num),
                "mode": mode,
                "flags": {
                    "gate": gate_on,
                    "delta": delta_on,
                    "schedule": sched_on,
                    "base_reconsider": self.base_reconsider_on,
                    "experience": self.experience_on,
                },
                "tool_eids": snap_teids,
                "base_keys": sorted(f"{a}=={b}" for a, b in bkeys_pair),
                "experience": None if experience is None else [[a, b] for a, b in experience],
                "base_gate_pool_red": None if experience is None else [
                    [lw["lhs"], lw["rhs"]] for lw in sorted(prev_red, key=lambda x: _revision_law_sort_key(x, bkeys_pair))
                ],
                "expansion_pool_red": None if experience is None else [
                    [lw["lhs"], lw["rhs"]] for lw in sorted(in_sr, key=lambda x: _revision_law_sort_key(x, bkeys_pair))
                ],
                "carried_in_keys": sorted(prev_active_keys),
                "dormant_in_keys": sorted(dormant_keys),
                "base_gate": base_gate_records,
                "expansion_input_keys": sorted(f"{a}=={b}" for a, b in seen_in),
                "expansion": {
                    "status_5key": ures["status_5key"],
                    "by_operator": ures["by_operator"],
                    "new_min": new_min,
                    "gate": ures["gate"],
                    "delta": {
                        "enabled": ures["delta"]["enabled"],
                        "new_premises_round1": ures["delta"]["new_premises_round1"],
                        "processed_premises_round1": ures["delta"]["processed_premises_round1"],
                    },
                    "derivation_dag_all_proved_count": int(ures["derivation_dag_all_proved_count"]),
                    "cost_ledger": ecl,
                },
                "revision_input_keys": rev_in_keys,
                "revision_ledger": rev_led,
                "active_out_keys": sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in (self.active_red + self.active_bal)),
                "dormant_out_keys": sorted(eq_key_str(lw["lhs"], lw["rhs"]) for lw in (self.dormant_red + self.dormant_bal)),
                "processed_keys_out": sorted(self.processed_keys),
                "examined_keys_out": sorted(self.examined_keys),
                "touched_reset_keys": sorted(touched),
            }
            blob = dumps_strict_json(cycle_audit, separators=(",", ":")).encode("utf-8")
            audit_sink("cycle", int(period_num), blob)
            self.audit_ledger["audit_bytes_total"] += len(blob)
            self.audit_ledger["audit_emit_wall_sec"] += time.perf_counter() - ta0
        self.ledger["refresh_wall_sec"] += time.perf_counter() - t0
        return sr_laws, {
            "period": int(period_num),
            "carried_in_count": int(carried_in_n),
            "revision_input_count": len(rev_in_keys),
            "gate_not_materialised": int(ures["gate"]["not_materialised_total"]),
            "base_gate_not_materialised": int(
                sum(1 for b in base_gate_records if b["class"] in GATE_NOT_MATERIALISED)
            ),
            "status_5key": dict(ures["status_5key"]),
            "revision_ledger": rev_led,
            **self.counts(),
        }

    def to_dict(self):
        return {
            "mode": self.mode,
            "active_red": list(self.active_red),
            "active_bal": list(self.active_bal),
            "dormant_red": list(self.dormant_red),
            "dormant_bal": list(self.dormant_bal),
            "teids": [int(e) for e in self.teids],
            "processed_keys": sorted(self.processed_keys),
            "examined_keys": sorted(self.examined_keys),
            "processed_ground_keys": sorted(self.processed_ground_keys),
            "processed_ref_keys": sorted(self.processed_ref_keys),
            "processed_n_tools": int(self.processed_n_tools),
            "ledger": {
                **{k: int(self.ledger[k]) for k in self._LEDGER_INT_FIELDS},
                **{k: float(self.ledger[k]) for k in self._LEDGER_WALL_FIELDS},
            },
        }

    def operational_dict(self):
        """Operationally retained information only (laws and coherent-mode metadata, no ledger)."""
        d = self.to_dict()
        del d["ledger"]
        return d

    @classmethod
    def from_dict(cls, cfg, data):
        obj = cls(cfg)
        if str(data["mode"]) != obj.mode:
            raise ValueError("OnlineTheory checkpoint mode differs from config")
        obj.active_red = list(data["active_red"])
        obj.active_bal = list(data["active_bal"])
        obj.dormant_red = list(data["dormant_red"])
        obj.dormant_bal = list(data["dormant_bal"])
        obj.teids = [int(e) for e in data["teids"]]
        obj.processed_keys = set(data["processed_keys"])
        obj.examined_keys = set(data["examined_keys"])
        obj.processed_ground_keys = set(data["processed_ground_keys"])
        obj.processed_ref_keys = set(data["processed_ref_keys"])
        obj.processed_n_tools = int(data["processed_n_tools"])
        for k in cls._LEDGER_INT_FIELDS:
            obj.ledger[k] = int(data["ledger"][k])
        for k in cls._LEDGER_WALL_FIELDS:
            obj.ledger[k] = float(data["ledger"][k])
        return obj


class ProtoMindCore:
    """Versioned standalone autonomous knowledge core (v1.9.0)."""

    VERSION = "1.9.0+joint.durable_corrections"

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

        # Structured cost ledger (includes D2 endogenous + D3 decay/_stack_sig accounting)
        self.policy_table_updates = 0
        self.policy_weight_ops = 0
        self.policy_decay_ops = 0
        self.policy_wall_sec = 0.0
        self.verify_dag_calls = 0
        self.verify_dag_db_steps = 0
        self.verify_dag_db_ops = 0
        self.verify_wall_sec = 0.0
        self.theory_wall_sec = 0.0
        self.rewrite_attempts = 0
        self.rewrite_wall_sec = 0.0
        self.endo_verifier_calls = 0
        self.endo_verifier_db_steps = 0
        self.endo_verifier_db_ops = 0
        self.endo_form_wall_sec = 0.0
        self.endo_verify_wall_sec = 0.0
        self.endo_weak_wall_sec = 0.0
        self.endo_prune_wall_sec = 0.0
        self.endo_conjectures_tested = 0
        self.endo_conjectures_proved = 0
        self.endo_conjectures_refuted = 0
        self.endo_conjectures_invalid = 0
        self.endo_conjectures_unresolved = 0
        self.endo_repr_json_bytes = 0
        self.endo_state_json_bytes = 0
        self.batch_verifier_calls = 0
        self.batch_verifier_db_steps = 0
        self.batch_verifier_db_ops = 0
        self.batch_probe_wall_sec = 0.0
        self.batch_verify_wall_sec = 0.0
        self.batch_weak_wall_sec = 0.0
        self.batch_prune_wall_sec = 0.0
        self.batch_repr_json_bytes = 0

        # Persistent learned policy tables (retained across periods if policy_retain=True)
        self._pol_na = 0
        self._pol_marg = None
        self._pol_stk = {}
        self._pol_goal = {}
        self._pol_full = {}
        self._pol_exact = {}

        # Online verified-law feedback and operational theory state
        self._online_endo_state = None
        self.online_theory = OnlineTheory(self.cfg)
        from .formation import FormationMemory
        self.formation = FormationMemory(self)
        self.last_feedback = []
        self.notebook = None
        self.online_law_hit_counts = {}
        # External audit sink `sink(kind, period, blob_bytes)`; not part of Core state or checkpoint.
        self.audit_sink = None
        self.revision_cycles_count = 0
        self.revision_verifier_calls = 0
        self.revision_verifier_db_steps = 0
        self.revision_verifier_db_ops = 0
        self.revision_conjectures_tested = 0
        self.revision_conjectures_proved = 0
        self.revision_conjectures_refuted = 0
        self.revision_conjectures_invalid = 0
        self.revision_conjectures_unresolved = 0
        self.revision_wall_sec = 0.0
        # Latest refresh snapshot {"period", "tool_eids", "laws", ...}: operational, read by law feedback.
        # Every snapshot and each period's rewrite-trace records go to audit_sink ("snapshot", "trace").
        self.online_law_snapshot = None
        self.online_law_snapshot_count = 0
        self._period_trace_records = []
        self.online_law_hits = 0
        self.online_law_evals_saved = 0
        self.online_uncached_rewrite_execs = 0
        self.online_uncached_rewrite_none = 0
        self.online_uncached_rewrite_fallback_calls = 0
        self.online_rw_intermediate_evals = 0
        self.online_rw_intermediate_new_bank = 0
        self.online_law_hits_by_source = {}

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
            "policy_decay_ops": int(self.policy_decay_ops),
            "policy_wall_sec": round(self.policy_wall_sec, 4),
            "verify_dag_calls": int(self.verify_dag_calls),
            "verify_dag_db_steps": int(self.verify_dag_db_steps),
            "verify_dag_db_ops": int(self.verify_dag_db_ops),
            "verify_wall_sec": round(self.verify_wall_sec, 4),
            "theory_wall_sec": round(self.theory_wall_sec, 4),
            "rewrite_attempts": int(self.rewrite_attempts),
            "rewrite_wall_sec": round(self.rewrite_wall_sec, 4),
            "endo_verifier_calls": int(self.endo_verifier_calls),
            "endo_verifier_db_steps": int(self.endo_verifier_db_steps),
            "endo_verifier_db_ops": int(self.endo_verifier_db_ops),
            "endo_form_wall_sec": round(self.endo_form_wall_sec, 4),
            "endo_verify_wall_sec": round(self.endo_verify_wall_sec, 4),
            "endo_weak_wall_sec": round(self.endo_weak_wall_sec, 4),
            "endo_prune_wall_sec": round(self.endo_prune_wall_sec, 4),
            "endo_conjectures_tested": int(self.endo_conjectures_tested),
            "endo_conjectures_proved": int(self.endo_conjectures_proved),
            "endo_conjectures_refuted": int(self.endo_conjectures_refuted),
            "endo_conjectures_invalid": int(self.endo_conjectures_invalid),
            "endo_conjectures_unresolved": int(self.endo_conjectures_unresolved),
            "endo_repr_json_bytes": int(self.endo_repr_json_bytes),
            "endo_state_json_bytes": int(self.endo_state_json_bytes),
            "batch_verifier_calls": int(self.batch_verifier_calls),
            "batch_verifier_db_steps": int(self.batch_verifier_db_steps),
            "batch_verifier_db_ops": int(self.batch_verifier_db_ops),
            "batch_probe_wall_sec": round(self.batch_probe_wall_sec, 4),
            "batch_verify_wall_sec": round(self.batch_verify_wall_sec, 4),
            "batch_weak_wall_sec": round(self.batch_weak_wall_sec, 4),
            "batch_prune_wall_sec": round(self.batch_prune_wall_sec, 4),
            "batch_repr_json_bytes": int(self.batch_repr_json_bytes),
            "online_law_hits": int(self.online_law_hits),
            "online_law_evals_saved": int(self.online_law_evals_saved),
            "online_uncached_rewrite_execs": int(self.online_uncached_rewrite_execs),
            "online_uncached_rewrite_none": int(self.online_uncached_rewrite_none),
            "online_uncached_rewrite_fallback_calls": int(self.online_uncached_rewrite_fallback_calls),
            "online_rw_intermediate_evals": int(self.online_rw_intermediate_evals),
            "online_rw_intermediate_new_bank": int(self.online_rw_intermediate_new_bank),
            "online_law_hits_by_source": {str(k): int(v) for k, v in sorted(self.online_law_hits_by_source.items())},
            "online_theory": {
                "mode": self.online_theory.mode,
                **self.online_theory.counts(),
                **{k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in self.online_theory.ledger.items()},
            },
            "revision_cycles_count": int(self.revision_cycles_count),
            "revision_verifier_calls": int(self.revision_verifier_calls),
            "revision_verifier_db_steps": int(self.revision_verifier_db_steps),
            "revision_verifier_db_ops": int(self.revision_verifier_db_ops),
            "revision_conjectures_tested": int(self.revision_conjectures_tested),
            "revision_conjectures_proved": int(self.revision_conjectures_proved),
            "revision_conjectures_refuted": int(self.revision_conjectures_refuted),
            "revision_conjectures_invalid": int(self.revision_conjectures_invalid),
            "revision_conjectures_unresolved": int(self.revision_conjectures_unresolved),
            "revision_wall_sec": round(self.revision_wall_sec, 4),
            "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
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
        tp0 = time.perf_counter()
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
            self.policy_wall_sec += time.perf_counter() - tp0
            return
        ext = max(0, na - self._pol_na)
        dops = len(self._pol_marg)
        self._pol_marg = [0.5 + rdec * (v - 0.5) for v in self._pol_marg] + ([0.5] * ext)
        for attr in ("_pol_stk", "_pol_goal", "_pol_full", "_pol_exact"):
            old = getattr(self, attr)
            nxt = {}
            for k, vec in old.items():
                dops += len(vec)
                nv = [rdec * v for v in vec]
                if max(nv) >= prune:
                    if ext:
                        nv.extend([0.0] * ext)
                    nxt[k] = nv
            setattr(self, attr, nxt)
        self.policy_decay_ops += dops
        self.policy_weight_ops += dops
        self._pol_na = na
        self.policy_wall_sec += time.perf_counter() - tp0

    def _apply_policy_batch(self, batch_obs, na, decay, prune, use_goal):
        if not batch_obs:
            return
        t0 = time.perf_counter()
        self.policy_table_updates += 1
        c_marg = self._pol_marg
        dops = na
        for a in range(na):
            c_marg[a] = 0.5 + decay * (c_marg[a] - 0.5)
        tables = (self._pol_stk, self._pol_goal, self._pol_full, self._pol_exact) if use_goal else (self._pol_stk,)
        for tbl in tables:
            dead = []
            for k, vec in tbl.items():
                dops += na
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
        self.policy_decay_ops += dops
        self.policy_weight_ops += dops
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

    def _eval_tool_tree_exec(self, tree, teids, used_derived, cap, period_num):
        """Evaluate a pure-tool expression tree bottom-up through _apply_ids, charging exec_allocs."""
        if isinstance(tree, int):
            return teids[tree], True, 0, 0
        lf, ok_l, ev_l, nb_l = self._eval_tool_tree_exec(tree[0], teids, used_derived, cap, period_num)
        if not ok_l:
            return None, False, ev_l, nb_l
        if lf is None:
            return None, True, ev_l, nb_l
        rg, ok_r, ev_r, nb_r = self._eval_tool_tree_exec(tree[1], teids, used_derived, cap, period_num)
        if not ok_r:
            return None, False, ev_l + ev_r, nb_l + nb_r
        if rg is None:
            return None, True, ev_l + ev_r, nb_l + nb_r
        prev_b = len(self.id_key)
        eid, ok_b, did_eval = self._apply_ids(
            lf, rg, self.id_depth[lf], self.id_depth[rg], used_derived, cap, period_num
        )
        add_ev = 1 if did_eval else 0
        add_nb = 1 if (eid is not None and len(self.id_key) > prev_b) else 0
        return eid, ok_b, ev_l + ev_r + add_ev, nb_l + nb_r + add_nb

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
        late = self.notebook.nominee(period_num)
        if late is not None:
            if k_add or not self.cfg.expand or self.cfg.extract_mode != "compact_rel":
                raise ValueError("unmatched promotion")
            k_add = 1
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
            if late is not None:
                if late not in cands:
                    raise ValueError("not an eligible discovered operation")
                cands = [late]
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
            dstats = {"calls": 0, "db_steps": 0, "db_ops": 0}
            db_map, ref, inv, unr = verify_sk_dag_nodes(dag, max_steps=8000, max_ops=8000000, stats=dstats)
            self.verify_dag_db_steps += int(dstats["db_steps"])
            self.verify_dag_db_ops += int(dstats["db_ops"])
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
        if not (self.cfg.online_law_feedback and self.cfg.law_feedback_source == "endogenous_unified"
                and self.online_theory.mode == "coherent" and
                list(self.cfg.law_refresh_periods) == list(range(4, int(self.cfg.periods)+1, 4))
                and period_num <= self.cfg.periods and self.formation.due == 4 * (gi//4 + 1)):
            raise ValueError("this candidate requires the validated unified four-period lifecycle")
        self.formation.new_record = None
        if self.notebook is None or self.cfg.policy_mode != "survival":
            raise ValueError("inquiry requires an adopted survival policy")
        self.notebook.begin(self, period_num)
        cap = period_num * int(self.cfg.allocs_per_period)
        max_allocs = int(self.cfg.limits["max_allocs"])
        horizon = int(self.cfg.horizon)
        pmode = self.cfg.policy_mode
        use_policy = pmode in ("survival", "hindsight")
        use_goal = pmode == "hindsight"
        max_consec_cached = int(self.cfg.max_consec_cached_eps)
        emit_snapshot = False
        use_law_fb = bool(self.cfg.online_law_feedback) and self.online_law_snapshot is not None
        if use_law_fb:
            snap_idx = self.online_law_snapshot_count - 1
            snap = self.online_law_snapshot
            active_teids = snap["tool_eids"]
            active_n_tools = len(active_teids)
            active_rules = [(lw["lhs"], lw["rhs"]) for lw in snap["laws"]]
            active_rule_sources = [str(lw.get("source", "unknown")) for lw in snap["laws"]]
            active_rule_revised = [bool(lw.get("revised", False)) for lw in snap["laws"]]
            active_rule_eq_keys = [eq_key_str(lw["lhs"], lw["rhs"]) for lw in snap["laws"]]
            active_rule_index = build_rule_index(active_rules) if active_rules else None
            rw_max = int(self.cfg.online_rewrite_max_steps)
        else:
            snap_idx = -1
            active_teids = []
            active_n_tools = 0
            active_rules = []
            active_rule_sources = []
            active_rule_revised = []
            active_rule_eq_keys = []
            active_rule_index = None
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
            self.notebook.start_episode(self, gen_eps)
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
                    tp0 = time.perf_counter()
                    ssig = self.notebook.view(_stack_sig(stk, self.id_key, rem))
                    stored = self.notebook.decide(self, t, ssig, legal, stk)
                    if stored is not None:
                        act, ops = stored
                        self.policy_weight_ops += ops
                    elif rng_rand() < eps_exp or len(legal) == 1:
                        act = legal[rng_rr(len(legal))]
                    else:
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
                    self.notebook.observed_choice(t, act)
                    # Working access is a charged step, not a permanent action.
                    # It cannot train a stock action by indexing it as -1.
                    if act != -1:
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
                    self.notebook.open(self, t, rem, stk, fi, ai, nt)
                    prev_bank = len(self.id_key)
                    resolved_by_law = False
                    need_rw_fallback = False
                    rw_had_eval = False
                    if (
                        use_law_fb
                        and active_rules
                        and nt is not None
                        and (fi, ai) not in self.app_cache
                        and self._tree_max_tool_idx(nt) < active_n_tools
                    ):
                        tr0 = time.perf_counter()
                        self.rewrite_attempts += 1
                        rw, trace = rewrite_with_trace(
                            nt, active_rules, max_steps=rw_max, rule_index=active_rule_index
                        )
                        self.rewrite_wall_sec += time.perf_counter() - tr0
                        if trace and _psize(rw) < _psize(nt):
                            self.online_law_hits += 1
                            used_idxs = sorted({
                                int(st["law_idx"])
                                for st in trace
                                if 0 <= st.get("law_idx", -1) < len(active_rule_sources)
                            })
                            used_sources = sorted({active_rule_sources[li] for li in used_idxs})
                            used_derived = any(s not in _BASE_ENDO_SOURCES for s in used_sources)
                            used_revised = any(active_rule_revised[li] for li in used_idxs)
                            for li in used_idxs:
                                rek = active_rule_eq_keys[li]
                                self.online_law_hit_counts[rek] = self.online_law_hit_counts.get(rek, 0) + 1
                            for us in used_sources:
                                self.online_law_hits_by_source[us] = self.online_law_hits_by_source.get(us, 0) + 1
                            self.notebook.bridge(self, nt, rw, trace, snap_idx, active_teids, active_rule_eq_keys)
                            ceid = self._eval_tool_tree_cached(rw, active_teids)
                            if ceid is not None:
                                self.app_cache[(fi, ai)] = ceid
                                self.alternative_constructions += 1
                                self.online_law_evals_saved += 1
                                self._period_trace_records.append({
                                    "snapshot_idx": snap_idx,
                                    "period": period_num,
                                    "resolution_kind": "cached_shortcut",
                                    "rule_sources": used_sources,
                                    "used_derived_law": bool(used_derived),
                                    "used_revised_law": bool(used_revised),
                                    "used_derived_or_revised_law": bool(used_derived or used_revised),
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
                            elif self.cfg.online_eval_uncached_rewrite:
                                rw_eid, rw_ok, rw_evals, rw_new_bank = self._eval_tool_tree_exec(
                                    rw, active_teids, True, cap, period_num
                                )
                                if not rw_ok:
                                    self.notebook.close(self, None, False, "REWRITE_STOP")
                                    out_of_budget = True
                                    break
                                self.online_rw_intermediate_evals += int(rw_evals)
                                self.online_rw_intermediate_new_bank += int(rw_new_bank)
                                if rw_eid is not None:
                                    self.app_cache[(fi, ai)] = rw_eid
                                    self.alternative_constructions += 1
                                    self.online_uncached_rewrite_execs += 1
                                    self._period_trace_records.append({
                                        "snapshot_idx": snap_idx,
                                        "period": period_num,
                                        "resolution_kind": "uncached_rewrite_exec",
                                        "rule_sources": used_sources,
                                        "used_derived_law": bool(used_derived),
                                        "used_revised_law": bool(used_revised),
                                        "used_derived_or_revised_law": bool(used_derived or used_revised),
                                        "rw_intermediate_evals": int(rw_evals),
                                        "rw_intermediate_new_bank": int(rw_new_bank),
                                        "fi": int(fi),
                                        "ai": int(ai),
                                        "resolved_eid": int(rw_eid),
                                        "orig": nt,
                                        "rewritten": rw,
                                        "trace": trace,
                                    })
                                    eid = rw_eid
                                    ok_b = True
                                    did_eval = rw_evals > 0
                                    resolved_by_law = True
                                    nt = rw
                                else:
                                    self.online_uncached_rewrite_none += 1
                                    need_rw_fallback = True
                                    rw_had_eval = rw_evals > 0
                    if not resolved_by_law:
                        eid, ok_b, did_eval = self._apply_ids(fi, ai, df, da, used_d, cap, period_num)
                        if need_rw_fallback:
                            self.online_uncached_rewrite_fallback_calls += 1
                    self.notebook.close(self, eid, ok_b,
                        "RULE" if resolved_by_law else "FALLBACK" if need_rw_fallback else
                        "DIRECT" if did_eval else "UNEVALUATED")
                    if not ok_b:
                        out_of_budget = True
                        break
                    if did_eval or rw_had_eval:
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
                elif act == -1:
                    # An episode-local bank handle never becomes a permanent
                    # symbol or an invented promoted term for online equations.
                    if not can_push or not use_policy or len(stk) != (0 if t == 0 else 1):
                        raise ValueError("working read outside an ordinary push")
                    eid = self.notebook.carry.read(self, self.notebook, t)
                    if type(eid) is not int or not 2 <= eid < len(self.id_key):
                        raise ValueError("invalid working address")
                    stk.append(eid)
                    dstk.append(self.id_depth[eid])
                    mstk.append(True)
                    tstk.append(None)
                    self.notebook.push()
                else:
                    if act < 1 or act > n_act:
                        raise ValueError("unknown stock opcode")
                    idx = act - 1
                    push_counts[idx] += 1
                    eid = actions[idx]
                    stk.append(eid)
                    dstk.append(action_depth[idx])
                    mstk.append(idx >= 2)
                    tstk.append(idx - 2 if idx >= 2 else None)
                    self.notebook.push()

            self.notebook.end_episode(self)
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
            and self.cfg.law_feedback_source != "none"
            and period_num in self.cfg.law_refresh_periods
            and len(self.promoted_tool_eids) >= 4
        ):
            tt0 = time.perf_counter()
            src_mode = str(self.cfg.law_feedback_source)
            _pre_5 = (
                int(self.endo_conjectures_tested),
                int(self.endo_conjectures_proved),
                int(self.endo_conjectures_refuted),
                int(self.endo_conjectures_invalid),
                int(self.endo_conjectures_unresolved),
            )
            _otl0 = self.online_theory.ledger
            _pre_th_5 = tuple(int(_otl0["theory_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
            _pre_rev_5 = tuple(int(_otl0["revision_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
            if src_mode == "batch":
                lres = self.discover_laws(
                    rng_seed=int(self.cfg.seed) * 100 + period_num,
                    max_tools_2var=int(self.cfg.online_law_max_tools_2var),
                    max_tools_3var=int(self.cfg.online_law_max_tools_3var),
                    rewrite_max_steps=6,
                    ground_sub_samples=0,
                    run_shuffled_ctrl=False,
                )
                sr_laws = [
                    lw for lw in lres["t_min_laws"]
                    if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
                ]
                snap_teids = [int(e) for e in lres["tool_eids"]]
            elif src_mode == "endogenous":
                eres = self.extract_endogenous_knowledge(
                    max_tree_leaves=int(self.cfg.endo_max_tree_leaves),
                    max_pat_size=int(self.cfg.endo_max_pat_size),
                    min_shared_support=int(self.cfg.endo_min_shared_support),
                    min_erase_support=int(self.cfg.endo_min_erase_support),
                    lgg_bucket_cap=int(self.cfg.endo_lgg_bucket_cap),
                    min_lgg_support=int(self.cfg.endo_min_lgg_support),
                    max_lift_vars=int(self.cfg.endo_max_lift_vars),
                    subsumption_max_steps=int(self.cfg.endo_subsumption_max_steps),
                    verify_direct_mult_all=False,
                    verify_ground_sample_count=0,
                    classify_weak=False,
                    accumulate_ledger=True,
                )
                sr_laws = [
                    lw for lw in eres["tier2a_reducing_min"]
                    if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
                ]
                snap_teids = [int(e) for e in eres["tool_eids"]]
            elif src_mode in ("endogenous_incremental", "endogenous_unified"):
                if self._online_endo_state is None:
                    self._online_endo_state = PersistentEndoState(
                        max_tree_leaves=int(self.cfg.endo_max_tree_leaves),
                        max_pat_size=int(self.cfg.endo_max_pat_size),
                        min_shared_support=int(self.cfg.endo_min_shared_support),
                        min_erase_support=int(self.cfg.endo_min_erase_support),
                        lgg_bucket_cap=int(self.cfg.endo_lgg_bucket_cap),
                        min_lgg_support=int(self.cfg.endo_min_lgg_support),
                        max_lift_vars=int(self.cfg.endo_max_lift_vars),
                        subsumption_max_steps=int(self.cfg.endo_subsumption_max_steps),
                        propagate_old_edges=True,
                        compact_storage=True,
                    )
                self.formation.attach(self._online_endo_state)
                eres = self._online_endo_state.update(
                    self,
                    verify_direct_mult_all=False,
                    verify_ground_sample_count=0,
                    classify_weak=False,
                    accumulate_ledger=True,
                    measure_state_bytes=True,
                )
                snap_teids = [int(e) for e in eres["tool_eids"]]
                prev_carried_n = 0
                if src_mode == "endogenous_unified":
                    sr_laws, theory_cycle = self.online_theory.refresh(
                        self, self._online_endo_state, eres, period_num, audit_sink=self.audit_sink
                    )
                    prev_carried_n = int(theory_cycle["carried_in_count"])
                    if self.online_theory.mode == "coherent":
                        th = self.online_theory
                        held = {eq_key_str(lw["lhs"], lw["rhs"]) for lw in (th.active_red + th.active_bal + th.dormant_red + th.dormant_bal)}
                        self.online_law_hit_counts = {k: v for k, v in self.online_law_hit_counts.items() if k in held}
                else:
                    sr_laws = [
                        lw for lw in eres["tier2a_reducing_min"]
                        if lw["status"] == VerifyStatus.PROVED.value and lw["rhs_size"] < lw["lhs_size"]
                    ]
            else:
                raise ValueError(f"Unknown law_feedback_source: {src_mode!r}")
            self.theory_wall_sec += time.perf_counter() - tt0
            _post_5 = (
                int(self.endo_conjectures_tested),
                int(self.endo_conjectures_proved),
                int(self.endo_conjectures_refuted),
                int(self.endo_conjectures_invalid),
                int(self.endo_conjectures_unresolved),
            )
            _d_p = _post_5[1] - _pre_5[1]
            _d_r = _post_5[2] - _pre_5[2]
            _d_i = _post_5[3] - _pre_5[3]
            _d_u = _post_5[4] - _pre_5[4]
            _otl = self.online_theory.ledger
            _post_th_5 = tuple(int(_otl["theory_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
            _post_rev_5 = tuple(int(_otl["revision_" + f]) for f in ("tested", "proved", "refuted", "invalid", "unresolved"))
            _ot = self.online_theory
            self.online_law_snapshot = {
                "period": int(period_num),
                "source": src_mode,
                "theory_mode": str(self.cfg.online_theory_mode),
                "tool_eids": snap_teids,
                "laws": sr_laws,
                "carried_laws_in_count": int(prev_carried_n) if src_mode in ("endogenous_incremental", "endogenous_unified") else 0,
                "carried_laws_out_count": int(len(_ot.active_red) + len(_ot.active_bal)),
                "carried_laws_out_red_count": int(len(_ot.active_red)),
                "carried_laws_out_bal_count": int(len(_ot.active_bal)),
                "dormant_laws_out_count": int(len(_ot.dormant_red) + len(_ot.dormant_bal)),
                "theory_5key_cum": {
                    "tested": _post_th_5[0],
                    "proved": _post_th_5[1],
                    "refuted": _post_th_5[2],
                    "invalid": _post_th_5[3],
                    "unresolved": _post_th_5[4],
                },
                "theory_5key_delta": {
                    "tested": _post_th_5[0] - _pre_th_5[0],
                    "proved": _post_th_5[1] - _pre_th_5[1],
                    "refuted": _post_th_5[2] - _pre_th_5[2],
                    "invalid": _post_th_5[3] - _pre_th_5[3],
                    "unresolved": _post_th_5[4] - _pre_th_5[4],
                },
                "status_5key_cum": {
                    "tested": _post_5[0],
                    "proved": _post_5[1],
                    "refuted": _post_5[2],
                    "invalid": _post_5[3],
                    "unresolved": _post_5[4],
                },
                "status_5key_delta": {
                    "tested": _post_5[0] - _pre_5[0],
                    "proved": _d_p,
                    "refuted": _d_r,
                    "invalid": _d_i,
                    "unresolved": _d_u,
                },
                "revision_5key_cum": {
                    "tested": _post_rev_5[0],
                    "proved": _post_rev_5[1],
                    "refuted": _post_rev_5[2],
                    "invalid": _post_rev_5[3],
                    "unresolved": _post_rev_5[4],
                },
                "revision_5key_delta": {
                    "tested": _post_rev_5[0] - _pre_rev_5[0],
                    "proved": _post_rev_5[1] - _pre_rev_5[1],
                    "refuted": _post_rev_5[2] - _pre_rev_5[2],
                    "invalid": _post_rev_5[3] - _pre_rev_5[3],
                    "unresolved": _post_rev_5[4] - _pre_rev_5[4],
                },
            }
            self.online_law_snapshot_count += 1
            emit_snapshot = True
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
                len(self.online_law_snapshot["laws"]) if self.online_law_snapshot is not None else 0
            ),
            "wall_sec": round(dt, 4),
        }
        self.period_logs.append(rec)
        if (self.formation.new_record is not None) != (period_num % 4 == 0):
            raise ValueError("missing or unscheduled reconsideration")
        if self.audit_sink is not None:
            if emit_snapshot:
                self.audit_sink("snapshot", period_num, dumps_strict_json(self.online_law_snapshot, separators=(",", ":")).encode("utf-8"))
            if self._period_trace_records:
                self.audit_sink("trace", period_num, dumps_strict_json(self._period_trace_records, separators=(",", ":")).encode("utf-8"))
        self.notebook.finish(self, period_num)
        self.last_feedback = self._period_trace_records
        self._period_trace_records = []
        return rec

    def run_all_periods(self):
        while self.completed_periods < int(self.cfg.periods):
            self.step_period()
        return self.period_logs

    def extract_endogenous_knowledge(
        self,
        max_tree_leaves=7,
        max_pat_size=11,
        min_shared_support=2,
        min_erase_support=3,
        lgg_bucket_cap=80,
        min_lgg_support=2,
        max_lift_vars=4,
        verify_max_steps=6000,
        verify_max_depth=512,
        verify_max_ops=500000,
        subsumption_max_steps=4,
        verify_direct_mult_all=True,
        verify_ground_sample_count=200,
        classify_weak=True,
        accumulate_ledger=False,
        include_ground_eqs=False,
        _debug_hook=None,
    ):
        """Extract & verify relational/equational knowledge endogenously from existing
        `app_cache` alternative constructions (zero new `sk_engine.eval_demand` calls).

        Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
        Extracted concrete/universal knowledge provenance: PROTOMIND_CORE_GENERATED.

        Strictly separates:
        - Tier 1: observed concrete ground equivalences (nvars == 0), incl. direct
          multiplication-table identities (L_a L_b = L_c). Never treated as universal.
        - Tier 2a: independently PROVED strictly size-reducing universal open laws
          (nvars >= 1, rhs_size < lhs_size, rvars <= lvars), lossless backward subsumed.
        - Tier 2b: independently PROVED equal-size / defining universal open laws
          (nvars >= 1, rhs_size == lhs_size, rvars <= lvars), non-joinable under Tier 2a.

        NOT cost-free: logs exact candidate formation wall time, verifier calls /
        db_steps / db_ops / wall time, weak-classification time, subsumption time,
        and serialized JSON byte size.
        """
        allocs_before = int(self.exec_allocs + self.theory_allocs)
        evals_before = int(self.unique_eval_calls)
        t_all0 = time.perf_counter()
        t_form0 = t_all0
        if _debug_hook is not None:
            _debug_hook(self)
        tool_eids = list(self.promoted_tool_eids)
        n_tools = len(tool_eids)
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag, max_steps=max(8000, int(verify_max_steps)), max_depth=int(verify_max_depth), max_ops=8000000, stats=vstats_dag
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096) if classify_weak else None

        # Stage 1: shortest pure-tool representative tree over existing app_cache
        ok_pairs = sorted(
            (int(fi), int(ai), int(eid))
            for (fi, ai), eid in self.app_cache.items()
            if eid is not None
        )
        rep_tree = {e: i for i, e in enumerate(tool_eids)}
        rep_size = {e: 1 for e in tool_eids}
        for _ in range(max(1, int(max_tree_leaves) - 1)):
            changed = False
            for fi, ai, eid in ok_pairs:
                if fi in rep_tree and ai in rep_tree:
                    ns = rep_size[fi] + rep_size[ai]
                    if ns <= max_tree_leaves:
                        cand_t = [rep_tree[fi], rep_tree[ai]]
                        prev_s = rep_size.get(eid)
                        if prev_s is None or ns < prev_s or (
                            ns == prev_s and _stable_pat_key(cand_t) < _stable_pat_key(rep_tree[eid])
                        ):
                            rep_tree[eid] = cand_t
                            rep_size[eid] = ns
                            changed = True
            if not changed:
                break

        # Stage 2: collect unique oriented pure-tool concrete ground equivalences (0 K/S)
        ground_eqs = []
        direct_mult_eqs = []
        seen_g = set()
        for fi, ai, eid in ok_pairs:
            if fi in rep_tree and ai in rep_tree and eid in rep_tree:
                lt = [rep_tree[fi], rep_tree[ai]]
                rt = rep_tree[eid]
                if lt == rt or _psize(lt) > max_pat_size or _psize(rt) > max_pat_size:
                    continue
                ori = _orient_law(lt, rt)
                if ori is None:
                    continue
                ol, or_, nv = ori
                if nv != 0 or pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                    continue
                gk = (_stable_pat_key(ol), _stable_pat_key(or_))
                if gk not in seen_g:
                    seen_g.add(gk)
                    ground_eqs.append((ol, or_))
                    if type(or_) is int and isinstance(ol, list) and type(ol[0]) is int and type(ol[1]) is int:
                        direct_mult_eqs.append((ol, or_))
        ground_eqs.sort(key=lambda x: (_psize(x[0]), _psize(x[1]), _stable_pat_key(x[0]), _stable_pat_key(x[1])))
        direct_mult_eqs.sort(key=lambda x: (_stable_pat_key(x[0]), _stable_pat_key(x[1])))

        def _pat_subs(p):
            s = {}
            def w(t):
                k = _stable_pat_key(t)
                if k not in s:
                    s[k] = t
                if isinstance(t, list) and len(t) == 2 and t[0] != "V":
                    w(t[0])
                    w(t[1])
            w(p)
            return s

        def _rep_all(p, tk, rv):
            if _stable_pat_key(p) == tk:
                return rv
            if isinstance(p, list) and len(p) == 2 and p[0] != "V":
                return [_rep_all(p[0], tk, rv), _rep_all(p[1], tk, rv)]
            return p

        def _leaf_paths(p, pfx=()):
            if type(p) is int:
                return [(pfx, p)]
            if isinstance(p, list) and len(p) == 2 and p[0] != "V":
                return _leaf_paths(p[0], pfx + (0,)) + _leaf_paths(p[1], pfx + (1,))
            return []

        def _rep_path(p, pth, rv):
            if not pth:
                return rv
            if pth[0] == 0:
                return [_rep_path(p[0], pth[1:], rv), p[1]]
            return [p[0], _rep_path(p[1], pth[1:], rv)]

        def _has_var(p):
            if isinstance(p, list) and len(p) == 2:
                return p[0] == "V" or _has_var(p[0]) or _has_var(p[1])
            return False

        def _is_nonlinear(p):
            seen = set()
            stk = [p]
            while stk:
                c = stk.pop()
                if isinstance(c, list) and len(c) == 2:
                    if c[0] == "V":
                        v = c[1]
                        if v in seen:
                            return True
                        seen.add(v)
                    else:
                        stk.append(c[0])
                        stk.append(c[1])
            return False

        def _skel(p, d=2):
            if d == 0:
                return "*"
            if isinstance(p, list) and len(p) == 2 and p[0] != "V":
                return f"({_skel(p[0], d - 1)},{_skel(p[1], d - 1)})"
            return "A"

        def _lgg_pair(a, b):
            env = {}
            nxt = [0]
            def go(x, y):
                if x == y:
                    return x
                if (
                    isinstance(x, list) and len(x) == 2 and x[0] != "V"
                    and isinstance(y, list) and len(y) == 2 and y[0] != "V"
                ):
                    return [go(x[0], y[0]), go(x[1], y[1])]
                kk = (_stable_pat_key(x), _stable_pat_key(y))
                v = env.get(kk)
                if v is None:
                    v = nxt[0]
                    nxt[0] += 1
                    env[kk] = v
                return ["V", v]
            return go(a, b)

        # Stage 3: template-free universal conjecture formation (NEVER admitted unverified)
        cand_eq = {}
        cand_src = {}
        cand_sup = Counter()
        cand_witnesses = {}
        lgg_pair_sup = Counter()

        def _reg_cand(fl, fr, nv, src, wit, is_lgg=False):
            if nv <= 0 or pat_has_primitive_ks(fl, tool_eids) or pat_has_primitive_ks(fr, tool_eids):
                return
            k = (_stable_pat_key(fl), _stable_pat_key(fr))
            if is_lgg:
                lgg_pair_sup[k] += 1
            else:
                cand_sup[k] += 1
            if k not in cand_eq:
                cand_eq[k] = (fl, fr, int(nv))
                cand_src[k] = src
                cand_witnesses[k] = [wit]
            elif len(cand_witnesses[k]) < 3 and wit not in cand_witnesses[k]:
                cand_witnesses[k].append(wit)

        for ol, or_ in ground_eqs:
            ls = _pat_subs(ol)
            rs = _pat_subs(or_)
            wit = [ol, or_]
            for ck in sorted(set(ls) & set(rs)):
                nl = _rep_all(ol, ck, ["V", 0])
                nr = _rep_all(or_, ck, ["V", 0])
                ori = _orient_law(nl, nr)
                if ori is not None:
                    _reg_cand(ori[0], ori[1], ori[2], "shared_abs", wit, is_lgg=False)
            if _psize(or_) < _psize(ol):
                for pth, _tid in _leaf_paths(ol):
                    nl = _rep_path(ol, pth, ["V", 0])
                    ori = _orient_law(nl, or_)
                    if ori is not None:
                        _reg_cand(ori[0], ori[1], ori[2], "erase_abs", wit, is_lgg=False)

        buckets = {}
        for ol, or_ in ground_eqs:
            bk = (_skel(ol, 2), _skel(or_, 2))
            buckets.setdefault(bk, []).append((ol, or_))
        for bk in sorted(buckets):
            sub = buckets[bk][: int(lgg_bucket_cap)]
            m = len(sub)
            for i in range(m):
                l1, r1 = sub[i]
                for j in range(i + 1, m):
                    l2, r2 = sub[j]
                    gen = _lgg_pair([l1, r1], [l2, r2])
                    gl, gr = gen[0], gen[1]
                    if not _has_var(gl) or (isinstance(gl, list) and gl[0] == "V"):
                        continue
                    if not pat_vars(gr).issubset(pat_vars(gl)):
                        continue
                    ori = _orient_law(gl, gr)
                    if ori is not None and ori[2] > 0:
                        _reg_cand(ori[0], ori[1], ori[2], "plotkin_lgg", [l1, r1], is_lgg=True)

        t_form = time.perf_counter() - t_form0

        # Stage 4: independent 4-valued formal verification with exact db_ops tracking
        t_ver0 = time.perf_counter()
        vstats_ground = {"calls": 0, "db_steps": 0, "db_ops": 0}
        vstats_conj = {"calls": 0, "db_steps": 0, "db_ops": 0}
        vstats_lift = {"calls": 0, "db_steps": 0, "db_ops": 0}

        mult_counts = {"PROVED": 0, "REFUTED": 0, "INVALID_EVIDENCE": 0, "UNRESOLVED": 0}
        if verify_direct_mult_all:
            for ol, or_ in direct_mult_eqs:
                st, _ = verify_open_equiv_db(
                    ol, or_, lemma_db, max_steps=verify_max_steps, max_depth=int(verify_max_depth), max_ops=verify_max_ops, stats=vstats_ground
                )
                mult_counts[st.value] += 1

        gsamp_counts = {"PROVED": 0, "REFUTED": 0, "INVALID_EVIDENCE": 0, "UNRESOLVED": 0}
        n_gsamp = min(int(verify_ground_sample_count), len(ground_eqs))
        if n_gsamp > 0:
            step_stride = max(1, len(ground_eqs) // n_gsamp)
            sampled_g = [ground_eqs[i] for i in range(0, len(ground_eqs), step_stride)][:n_gsamp]
            for ol, or_ in sampled_g:
                st, _ = verify_open_equiv_db(
                    ol, or_, lemma_db, max_steps=verify_max_steps, max_depth=int(verify_max_depth), max_ops=verify_max_ops, stats=vstats_ground
                )
                gsamp_counts[st.value] += 1

        def _blank_counts():
            return {"PROVED": 0, "REFUTED": 0, "INVALID_EVIDENCE": 0, "UNRESOLVED": 0}

        by_source = {
            "shared_abs": _blank_counts(),
            "erase_abs": _blank_counts(),
            "plotkin_lgg": _blank_counts(),
            "iter_lift": _blank_counts(),
        }
        sup_strat = {
            "sup_2": _blank_counts(),
            "sup_3_4": _blank_counts(),
            "sup_5_plus": _blank_counts(),
            "all_sup_ge_2": _blank_counts(),
        }

        proved = {}
        checked = set()
        for k in sorted(cand_eq):
            src = cand_src[k]
            sup_val = int(lgg_pair_sup[k] if src == "plotkin_lgg" else cand_sup[k])
            ok_thr = (
                (src == "shared_abs" and sup_val >= min_shared_support)
                or (src == "erase_abs" and sup_val >= min_erase_support)
                or (src == "plotkin_lgg" and sup_val >= min_lgg_support)
            )
            if not ok_thr:
                continue
            fl, fr, nv = cand_eq[k]
            checked.add(k)
            st, _ = verify_open_equiv_db(
                fl, fr, lemma_db, max_steps=verify_max_steps, max_depth=int(verify_max_depth), max_ops=verify_max_ops, stats=vstats_conj
            )
            sv = st.value
            by_source[src][sv] += 1
            if sup_val >= 2:
                sup_strat["all_sup_ge_2"][sv] += 1
                if sup_val == 2:
                    sup_strat["sup_2"][sv] += 1
                elif sup_val <= 4:
                    sup_strat["sup_3_4"][sv] += 1
                else:
                    sup_strat["sup_5_plus"][sv] += 1
            if st == VerifyStatus.PROVED:
                proved[k] = (fl, fr, nv, src, sup_val, cand_witnesses[k])

        # Iterative verified lifting on proved open laws (1v -> 2v -> ... -> max_lift_vars)
        frontier = [(k, v[0], v[1], v[2], v[4], v[5]) for k, v in sorted(proved.items())]
        while frontier:
            nxt = []
            for _pk, fl, fr, nv, psup, pwit in frontier:
                if nv >= int(max_lift_vars):
                    continue
                ls = {sk: t for sk, t in _pat_subs(fl).items() if not _has_var(t)}
                rs = {sk: t for sk, t in _pat_subs(fr).items() if not _has_var(t)}
                for ck in sorted(set(ls) & set(rs)):
                    nl = _rep_all(fl, ck, ["V", nv])
                    nr = _rep_all(fr, ck, ["V", nv])
                    ori = _orient_law(nl, nr)
                    if ori is None:
                        continue
                    gl, gr, gnv = ori
                    if gnv <= 0 or pat_has_primitive_ks(gl, tool_eids) or pat_has_primitive_ks(gr, tool_eids):
                        continue
                    gk = (_stable_pat_key(gl), _stable_pat_key(gr))
                    if gk in checked:
                        continue
                    checked.add(gk)
                    st, _ = verify_open_equiv_db(
                        gl, gr, lemma_db, max_steps=verify_max_steps, max_depth=int(verify_max_depth), max_ops=verify_max_ops, stats=vstats_lift
                    )
                    by_source["iter_lift"][st.value] += 1
                    if st == VerifyStatus.PROVED:
                        proved[gk] = (gl, gr, int(gnv), "iter_lift", int(psup), pwit)
                        nxt.append((gk, gl, gr, int(gnv), int(psup), pwit))
            frontier = nxt
        t_ver = time.perf_counter() - t_ver0

        # Stage 5: stratify into Tier 2a (strictly reducing) and Tier 2b (balanced/defining) & prune
        t_prune0 = time.perf_counter()
        sr_full = []
        eq_full = []
        for _k, (fl, fr, nv, src, sup_val, wits) in proved.items():
            lsz = int(_psize(fl))
            rsz = int(_psize(fr))
            lvars = pat_vars(fl)
            rvars = pat_vars(fr)
            rec = {
                "lhs": fl,
                "rhs": fr,
                "nvars": int(nv),
                "tier": "tier2a_reducing" if rsz < lsz else "tier2b_balanced",
                "source": src,
                "support_count": int(sup_val),
                "witness_ground_eqs": wits,
                "weak_class": "weak_unresolved",
                "all_vars_retained": bool(lvars == rvars),
                "is_nonlinear": bool(_is_nonlinear(fl)),
                "var_headed_lhs": bool(_leftmost_head(fl) is None),
                "lhs_size": lsz,
                "rhs_size": rsz,
                "status": VerifyStatus.PROVED.value,
            }
            if rsz < lsz:
                sr_full.append(rec)
            elif rsz == lsz:
                eq_full.append(rec)

        sr_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        eq_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        sr_min = lossless_backward_subsumption(sr_full, max_steps=int(subsumption_max_steps))
        sr_pairs = [(d["lhs"], d["rhs"]) for d in sr_min]
        sr_index = build_rule_index(sr_pairs) if sr_pairs else None
        eq_min = []
        for d in eq_full:
            if sr_pairs:
                rl, _ = rewrite_with_trace(d["lhs"], sr_pairs, max_steps=int(subsumption_max_steps), rule_index=sr_index)
                rr, _ = rewrite_with_trace(d["rhs"], sr_pairs, max_steps=int(subsumption_max_steps), rule_index=sr_index)
                if rl == rr:
                    continue
            eq_min.append(d)
        t_prune = time.perf_counter() - t_prune0

        # Weak vs extensional classification on minimal admitted laws only
        t_weak0 = time.perf_counter()
        if classify_weak and lemma_sk is not None and all(s is not None for s in lemma_sk):
            for d in sr_min:
                d["weak_class"] = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
            for d in eq_min:
                d["weak_class"] = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
        t_weak = time.perf_counter() - t_weak0

        tot_calls = vstats_dag["calls"] + vstats_ground["calls"] + vstats_conj["calls"] + vstats_lift["calls"]
        tot_steps = vstats_dag["db_steps"] + vstats_ground["db_steps"] + vstats_conj["db_steps"] + vstats_lift["db_steps"]
        tot_ops = vstats_dag["db_ops"] + vstats_ground["db_ops"] + vstats_conj["db_ops"] + vstats_lift["db_ops"]
        conj_tested = sum(sum(c.values()) for c in by_source.values())
        conj_proved = sum(c["PROVED"] for c in by_source.values())
        conj_refuted = sum(c["REFUTED"] for c in by_source.values())
        conj_invalid = sum(c["INVALID_EVIDENCE"] for c in by_source.values())
        conj_unres = sum(c["UNRESOLVED"] for c in by_source.values())

        repr_bytes = len(
            dumps_strict_json({"tier2a": sr_min, "tier2b": eq_min}, separators=(",", ":")).encode("utf-8")
        )
        t_total = time.perf_counter() - t_all0

        if accumulate_ledger:
            self.endo_verifier_calls += tot_calls
            self.endo_verifier_db_steps += tot_steps
            self.endo_verifier_db_ops += tot_ops
            self.endo_form_wall_sec += t_form
            self.endo_verify_wall_sec += t_ver
            self.endo_weak_wall_sec += t_weak
            self.endo_prune_wall_sec += t_prune
            self.endo_conjectures_tested += conj_tested
            self.endo_conjectures_proved += conj_proved
            self.endo_conjectures_refuted += conj_refuted
            self.endo_conjectures_invalid += conj_invalid
            self.endo_conjectures_unresolved += conj_unres
            self.endo_repr_json_bytes = max(self.endo_repr_json_bytes, repr_bytes)

        all_min = sr_min + eq_min
        sup2 = sup_strat["all_sup_ge_2"]
        sup2_tot = sum(sup2.values())
        out_res = {
            "n_tools": n_tools,
            "tool_eids": [int(e) for e in tool_eids],
            "ok_cache_pairs": len(ok_pairs),
            "tool_reachable_eids": len(rep_tree),
            "alternative_constructions_cum": int(self.alternative_constructions),
            "tier1_unique_ground_eqs": len(ground_eqs),
            "tier1_strictly_reducing_ground_eqs": sum(1 for l, r in ground_eqs if _psize(r) < _psize(l)),
            "tier1_equal_size_ground_eqs": sum(1 for l, r in ground_eqs if _psize(r) == _psize(l)),
            "tier1_direct_mult_count": len(direct_mult_eqs),
            "tier1_direct_mult_verify": mult_counts,
            "tier1_direct_mult_sample": [[l, r] for l, r in direct_mult_eqs[:20]],
            "tier1_ground_sample_verify": gsamp_counts,
            "raw_unique_conjectures_formed": len(cand_eq),
            "conjectures_tested": int(conj_tested),
            "conjectures_proved": int(conj_proved),
            "conjectures_refuted": int(conj_refuted),
            "conjectures_invalid": int(conj_invalid),
            "conjectures_unresolved": int(conj_unres),
            "status_5key": {
                "tested": int(conj_tested),
                "proved": int(conj_proved),
                "refuted": int(conj_refuted),
                "invalid": int(conj_invalid),
                "unresolved": int(conj_unres),
            },
            "by_source": by_source,
            "support_stratification": sup_strat,
            "sup_ge_2_tested": int(sup2_tot),
            "sup_ge_2_refuted_frac": round(sup2["REFUTED"] / sup2_tot, 6) if sup2_tot > 0 else None,
            "tier2a_reducing_full_count": len(sr_full),
            "tier2a_reducing_min_count": len(sr_min),
            "tier2b_balanced_full_count": len(eq_full),
            "tier2b_balanced_min_count": len(eq_min),
            "universal_min_total": len(all_min),
            "universal_min_by_nvars": {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in all_min).items())},
            "universal_min_weak_beta": sum(1 for d in all_min if d["weak_class"] == "weak_beta"),
            "universal_min_ext_beta_eta": sum(1 for d in all_min if d["weak_class"] == "extensional_beta_eta"),
            "universal_min_weak_unresolved": sum(1 for d in all_min if d["weak_class"] == "weak_unresolved"),
            "universal_min_nonlinear": sum(1 for d in all_min if d["is_nonlinear"]),
            "universal_min_var_dropping": sum(1 for d in all_min if not d["all_vars_retained"]),
            "universal_min_var_headed": sum(1 for d in all_min if d["var_headed_lhs"]),
            "tier2a_reducing_min": sr_min,
            "tier2b_balanced_min": eq_min,
            "verification_budget": {
                "max_steps": int(verify_max_steps),
                "max_depth": int(verify_max_depth),
                "max_ops": int(verify_max_ops),
            },
            "cost_ledger": {
                "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
                "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": {
                    "tool_dag": vstats_dag,
                    "ground": vstats_ground,
                    "conjectures": vstats_conj,
                    "lifting": vstats_lift,
                },
                "candidate_form_wall_sec": round(t_form, 4),
                "verify_wall_sec": round(t_ver, 4),
                "prune_wall_sec": round(t_prune, 4),
                "weak_class_wall_sec": round(t_weak, 4),
                "total_wall_sec": round(t_total, 4),
                "representation_json_bytes": int(repr_bytes),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
        }
        if include_ground_eqs:
            out_res["tier1_ground_eqs"] = [[l, r] for l, r in ground_eqs]
        return out_res

    def derive_knowledge_from_knowledge(
        self,
        base_tier2a,
        base_tier2b,
        max_lift_vars=4,
        max_pat_size=11,
        lgg_bucket_cap=80,
        crit_pair_max_lhs_size=7,
        crit_pair_max_out_size=10,
        join_check_max_steps=6,
        subsumption_max_steps=4,
        verify_max_steps=6000,
        verify_max_depth=512,
        verify_max_ops=500000,
        classify_weak=True,
    ):
        """Derive new verified equational laws strictly from previously verified open laws.

        Zero sk_engine.eval_demand calls (measured via m-A delta counters).
        Applies three pure, target-free operators (provenance: EXTERNAL_RESEARCH_AGENT):
        - `erase_lift` (inductive): LHS constant-subterm lifting to fresh variable.
        - `law_lgg` (inductive): pairwise Plotkin anti-unification over PROVED open laws.
        - `crit_pair` (deductive): first-order unification overlaps over T2a U T2b.

        Every candidate is independently verified via `verify_open_equiv_db`.
        Joint lossless backward subsumption separates genuinely new minimal laws
        (`k2a_min_new`, `k2b_min_new`) from original base laws simplified by them.
        """
        allocs_before = int(self.exec_allocs + self.theory_allocs)
        evals_before = int(self.unique_eval_calls)
        t_all0 = time.perf_counter()

        tool_eids = [int(e) for e in self.promoted_tool_eids]
        n_tools = len(tool_eids)
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag, max_steps=max(8000, int(verify_max_steps)), max_depth=int(verify_max_depth), max_ops=8000000, stats=vstats_dag
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096) if classify_weak else None

        base_2a_recs = [dict(d) for d in base_tier2a]
        base_2b_recs = [dict(d) for d in base_tier2b]
        base_2a_pairs = [(d["lhs"], d["rhs"]) for d in base_2a_recs]
        base_2b_pairs = [(d["lhs"], d["rhs"]) for d in base_2b_recs]
        base_all_tagged = [(d["lhs"], d["rhs"], "tier2a") for d in base_2a_recs] + [
            (d["lhs"], d["rhs"], "tier2b") for d in base_2b_recs
        ]
        base_2a_keys = {_eq_key_pair(l, r) for l, r in base_2a_pairs}
        base_2b_keys = {_eq_key_pair(l, r) for l, r in base_2b_pairs}
        seen = set(base_2a_keys | base_2b_keys)
        idx_2a = build_rule_index(base_2a_pairs) if base_2a_pairs else None

        def _is_joinable_base_2a(l, r):
            if not base_2a_pairs:
                return l == r
            rl, _ = rewrite_with_trace(l, base_2a_pairs, max_steps=int(join_check_max_steps), rule_index=idx_2a)
            rr, _ = rewrite_with_trace(r, base_2a_pairs, max_steps=int(join_check_max_steps), rule_index=idx_2a)
            return rl == rr

        vstats = {
            "tool_dag": vstats_dag,
            "erase_lift": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "law_lgg": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "crit_pair": {"calls": 0, "db_steps": 0, "db_ops": 0},
        }
        op_counts = {
            "erase_lift": _blank_vcounts(),
            "law_lgg": _blank_vcounts(),
            "crit_pair": _blank_vcounts(),
        }
        raw_proved = {}

        # Operator A: inductive erase_lift (iterative)
        t_el0 = time.perf_counter()
        el_front = [(l, r, tg) for l, r, tg in base_all_tagged]
        while el_front:
            nxt = []
            for l, r, tg in el_front:
                vs = pat_vars(l) | pat_vars(r)
                nv = (max(vs) + 1) if vs else 0
                if nv >= int(max_lift_vars):
                    continue
                for pth, _sub in _const_paths(l):
                    nl = _rep_path(l, pth, ["V", nv])
                    ori = _orient_law(nl, r)
                    if ori is None or ori[2] <= 0:
                        continue
                    gl, gr, gnv = ori
                    if _psize(gl) > int(max_pat_size) or _psize(gr) > int(max_pat_size):
                        continue
                    if pat_has_primitive_ks(gl, tool_eids) or pat_has_primitive_ks(gr, tool_eids):
                        continue
                    k = _eq_key_pair(gl, gr)
                    if k in seen:
                        continue
                    seen.add(k)
                    st, _ = verify_open_equiv_db(
                        gl, gr, lemma_db,
                        max_steps=int(verify_max_steps),
                        max_depth=int(verify_max_depth),
                        max_ops=int(verify_max_ops),
                        stats=vstats["erase_lift"],
                    )
                    op_counts["erase_lift"][st.value] += 1
                    if st == VerifyStatus.PROVED:
                        raw_proved[k] = (gl, gr, int(gnv), "erase_lift", tg == "tier2b", [l, r])
                        nxt.append((gl, gr, tg))
            el_front = nxt
        t_el = time.perf_counter() - t_el0

        # Operator B: inductive law_lgg (pairwise anti-unification over PROVED open laws)
        t_lgg0 = time.perf_counter()
        lgg_buckets = {}
        for l, r, tg in base_all_tagged:
            lgg_buckets.setdefault((_skel(l, 2), _skel(r, 2)), []).append((l, r, tg))
        lgg_cands = {}
        for bk in sorted(lgg_buckets):
            items = lgg_buckets[bk][: int(lgg_bucket_cap)]
            m = len(items)
            for i in range(m):
                l1, r1, tg1 = items[i]
                for j in range(i + 1, m):
                    l2, r2, tg2 = items[j]
                    gen = _lgg_pair([l1, r1], [l2, r2])
                    gl, gr = gen[0], gen[1]
                    if not _has_var(gl) or (isinstance(gl, list) and gl[0] == "V"):
                        continue
                    if not pat_vars(gr).issubset(pat_vars(gl)):
                        continue
                    ori = _orient_law(gl, gr)
                    if ori is None or ori[2] <= 0:
                        continue
                    ol, or_, onv = ori
                    if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                        continue
                    if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                        continue
                    k = _eq_key_pair(ol, or_)
                    if k in seen or k in lgg_cands:
                        continue
                    lgg_cands[k] = (ol, or_, int(onv), (tg1 == "tier2b" or tg2 == "tier2b"), [l1, r1])
        for k in sorted(lgg_cands):
            ol, or_, onv, ut2b, pw = lgg_cands[k]
            seen.add(k)
            st, _ = verify_open_equiv_db(
                ol, or_, lemma_db,
                max_steps=int(verify_max_steps),
                max_depth=int(verify_max_depth),
                max_ops=int(verify_max_ops),
                stats=vstats["law_lgg"],
            )
            op_counts["law_lgg"][st.value] += 1
            if st == VerifyStatus.PROVED:
                raw_proved[k] = (ol, or_, onv, "law_lgg", ut2b, pw)
        t_lgg = time.perf_counter() - t_lgg0

        # Operator C: deductive crit_pair (Knuth-Bendix overlap over T2a U T2b)
        t_cp0 = time.perf_counter()
        small_laws = [(l, r, tg) for l, r, tg in base_all_tagged if _psize(l) <= int(crit_pair_max_lhs_size)]
        cp_overlaps_total = 0
        cp_trivial_joinable = 0
        for i, (l1, r1, tg1) in enumerate(small_laws):
            vs1 = pat_vars(l1) | pat_vars(r1)
            off = (max(vs1) + 1) if vs1 else 0
            for j, (l2, r2, tg2) in enumerate(small_laws):
                l2s = _shift_vars(l2, off)
                r2s = _shift_vars(r2, off)
                for pth, sub in _nonvar_paths(l2s):
                    if i == j and pth == ():
                        continue
                    if type(sub) is int and isinstance(l1, list):
                        continue
                    sigma = _unify_pats(l1, sub)
                    if sigma is None:
                        continue
                    cp1 = _apply_sub(r2s, sigma)
                    cp2 = _apply_sub(_rep_path(l2s, pth, r1), sigma)
                    if cp1 == cp2:
                        continue
                    if _psize(cp1) > int(crit_pair_max_out_size) or _psize(cp2) > int(crit_pair_max_out_size):
                        continue
                    cp_overlaps_total += 1
                    if _is_joinable_base_2a(cp1, cp2):
                        cp_trivial_joinable += 1
                        continue
                    ori = _orient_law(cp1, cp2)
                    if ori is None or ori[2] <= 0:
                        continue
                    ol, or_, onv = ori
                    if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                        continue
                    k = _eq_key_pair(ol, or_)
                    if k in seen:
                        continue
                    seen.add(k)
                    st, _ = verify_open_equiv_db(
                        ol, or_, lemma_db,
                        max_steps=int(verify_max_steps),
                        max_depth=int(verify_max_depth),
                        max_ops=int(verify_max_ops),
                        stats=vstats["crit_pair"],
                    )
                    op_counts["crit_pair"][st.value] += 1
                    if st == VerifyStatus.PROVED:
                        raw_proved[k] = (
                            ol, or_, int(onv), "crit_pair", (tg1 == "tier2b" or tg2 == "tier2b"), [l1, r1]
                        )
        t_cp = time.perf_counter() - t_cp0

        # Joint lossless backward subsumption against base T2a/T2b
        t_prune0 = time.perf_counter()
        k2_sr_raw = []
        k2_eq_raw = []
        for k in sorted(raw_proved):
            fl, fr, nv, src, ut2b, pw = raw_proved[k]
            lsz = int(_psize(fl))
            rsz = int(_psize(fr))
            lvars = pat_vars(fl)
            rvars = pat_vars(fr)
            rec = {
                "lhs": fl,
                "rhs": fr,
                "nvars": int(nv),
                "tier": "k2a_reducing" if rsz < lsz else "k2b_balanced",
                "source": src,
                "uses_tier2b_parent": bool(ut2b),
                "parent_sample": pw,
                "weak_class": "weak_unresolved",
                "all_vars_retained": bool(lvars == rvars),
                "is_nonlinear": bool(_is_nonlinear(fl)),
                "var_headed_lhs": bool(_leftmost_head(fl) is None),
                "lhs_size": lsz,
                "rhs_size": rsz,
                "status": VerifyStatus.PROVED.value,
                "_origin": "k2",
            }
            if rsz < lsz:
                k2_sr_raw.append(rec)
            elif rsz == lsz:
                k2_eq_raw.append(rec)

        joint_2a = []
        for d in base_2a_recs:
            dc = dict(d)
            dc["_origin"] = "base"
            joint_2a.append(dc)
        joint_2a.extend(k2_sr_raw)
        joint_2a.sort(
            key=lambda d: (
                d["lhs_size"], d["rhs_size"], 0 if d["_origin"] == "base" else 1,
                _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"]),
            )
        )
        comb_2a_min_raw = lossless_backward_subsumption(joint_2a, max_steps=int(subsumption_max_steps))
        base_2a_retained = []
        k2a_min_new = []
        for d in comb_2a_min_raw:
            orig_tag = d.pop("_origin")
            if orig_tag == "base":
                base_2a_retained.append(d)
            else:
                k2a_min_new.append(d)
        base_2a_subsumed = len(base_2a_recs) - len(base_2a_retained)

        comb_2a_pairs = [(d["lhs"], d["rhs"]) for d in (base_2a_retained + k2a_min_new)]
        comb_2a_idx = build_rule_index(comb_2a_pairs) if comb_2a_pairs else None
        base_2b_retained = []
        for d in base_2b_recs:
            if comb_2a_pairs:
                rl, _ = rewrite_with_trace(d["lhs"], comb_2a_pairs, max_steps=int(subsumption_max_steps), rule_index=comb_2a_idx)
                rr, _ = rewrite_with_trace(d["rhs"], comb_2a_pairs, max_steps=int(subsumption_max_steps), rule_index=comb_2a_idx)
                if rl == rr:
                    continue
            base_2b_retained.append(d)
        base_2b_subsumed = len(base_2b_recs) - len(base_2b_retained)

        k2b_min_new = []
        for d in sorted(
            k2_eq_raw,
            key=lambda x: (x["lhs_size"], x["rhs_size"], _stable_pat_key(x["lhs"]), _stable_pat_key(x["rhs"])),
        ):
            d.pop("_origin", None)
            if comb_2a_pairs:
                rl, _ = rewrite_with_trace(d["lhs"], comb_2a_pairs, max_steps=int(subsumption_max_steps), rule_index=comb_2a_idx)
                rr, _ = rewrite_with_trace(d["rhs"], comb_2a_pairs, max_steps=int(subsumption_max_steps), rule_index=comb_2a_idx)
                if rl == rr:
                    continue
            k2b_min_new.append(d)
        t_prune = time.perf_counter() - t_prune0

        t_weak0 = time.perf_counter()
        if classify_weak and lemma_sk is not None and all(s is not None for s in lemma_sk):
            for d in k2a_min_new:
                d["weak_class"] = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
            for d in k2b_min_new:
                d["weak_class"] = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
        t_weak = time.perf_counter() - t_weak0

        base_all_min = base_2a_recs + base_2b_recs
        k2_all_min = k2a_min_new + k2b_min_new
        comb_all_min = base_2a_retained + base_2b_retained + k2_all_min

        def _nv_dist(lst):
            return {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in lst).items())}

        def _mv_cnt(lst):
            return sum(1 for d in lst if d["nvars"] >= 2)

        tot_calls = sum(v["calls"] for v in vstats.values())
        tot_steps = sum(v["db_steps"] for v in vstats.values())
        tot_ops = sum(v["db_ops"] for v in vstats.values())
        repr_bytes = len(
            dumps_strict_json({"k2a": k2a_min_new, "k2b": k2b_min_new}, separators=(",", ":")).encode("utf-8")
        )
        t_total = time.perf_counter() - t_all0

        return {
            "n_tools": n_tools,
            "tool_eids": tool_eids,
            "base_min_total": len(base_all_min),
            "base_min_by_nvars": _nv_dist(base_all_min),
            "base_min_multivar": int(_mv_cnt(base_all_min)),
            "by_operator": op_counts,
            "crit_pair_overlaps_total": int(cp_overlaps_total),
            "crit_pair_trivial_joinable": int(cp_trivial_joinable),
            "raw_proved_total": len(raw_proved),
            "k2a_min_new_count": len(k2a_min_new),
            "k2b_min_new_count": len(k2b_min_new),
            "k2_min_new_total": len(k2_all_min),
            "k2_min_new_by_source": {str(k): int(v) for k, v in sorted(Counter(d["source"] for d in k2_all_min).items())},
            "k2_min_new_uses_tier2b": sum(1 for d in k2_all_min if d["uses_tier2b_parent"]),
            "k2_min_new_by_nvars": _nv_dist(k2_all_min),
            "k2_min_new_multivar": int(_mv_cnt(k2_all_min)),
            "k2_min_new_weak_beta": sum(1 for d in k2_all_min if d["weak_class"] == "weak_beta"),
            "k2_min_new_ext_beta_eta": sum(1 for d in k2_all_min if d["weak_class"] == "extensional_beta_eta"),
            "k2_min_new_weak_unresolved": sum(1 for d in k2_all_min if d["weak_class"] == "weak_unresolved"),
            "base_2a_subsumed_by_k2": int(base_2a_subsumed),
            "base_2b_subsumed_by_k2": int(base_2b_subsumed),
            "combined_min_total": len(comb_all_min),
            "combined_min_by_nvars": _nv_dist(comb_all_min),
            "combined_min_multivar": int(_mv_cnt(comb_all_min)),
            "combined_1var_frac": (
                round(sum(1 for d in comb_all_min if d["nvars"] == 1) / len(comb_all_min), 6)
                if comb_all_min else None
            ),
            "base_1var_frac": (
                round(sum(1 for d in base_all_min if d["nvars"] == 1) / len(base_all_min), 6)
                if base_all_min else None
            ),
            "k2a_min_new": k2a_min_new,
            "k2b_min_new": k2b_min_new,
            "verification_budget": {
                "max_steps": int(verify_max_steps),
                "max_depth": int(verify_max_depth),
                "max_ops": int(verify_max_ops),
            },
            "cost_ledger": {
                "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
                "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": vstats,
                "erase_lift_wall_sec": round(t_el, 4),
                "law_lgg_wall_sec": round(t_lgg, 4),
                "crit_pair_wall_sec": round(t_cp, 4),
                "prune_wall_sec": round(t_prune, 4),
                "weak_class_wall_sec": round(t_weak, 4),
                "total_wall_sec": round(t_total, 4),
                "representation_json_bytes": int(repr_bytes),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
        }

    def expand_equational_knowledge(
        self,
        base_tier2a,
        base_tier2b,
        ground_eqs=None,
        refuted_cands=None,
        conditional_horns=None,
        bounded_domains=None,
        enable_law_ops=True,
        enable_ground_overlap=True,
        enable_refutation_spec=True,
        cond_detach_max_ground=200,
        cond_detach_max_open=120,
        cond_detach_feed_ground=False,
        max_rounds=3,
        max_pool_size_for_next_round=600,
        max_lift_vars=4,
        max_pat_size=11,
        lgg_bucket_cap=80,
        crit_pair_max_lhs_size=7,
        crit_pair_max_out_size=10,
        ground_overlap_size_unit="leaves",
        ground_overlap_max_lhs_size=2,
        ground_overlap_max_rhs_size=1,
        ground_overlap_max_out_size=11,
        ground_overlap_direction="reduce",
        ground_overlap_reduce_max_cands_per_round=300,
        ground_overlap_expand_max_cands_per_round=120,
        refutation_spec_min_support=4,
        refutation_spec_max_pat_sum=5,
        refutation_spec_top_k=40,
        refutation_spec_max_out_size=9,
        join_check_max_steps=6,
        subsumption_max_steps=4,
        verify_max_steps=6000,
        verify_max_depth=512,
        verify_max_ops=500000,
        dag_max_steps=8000,
        dag_max_depth=512,
        dag_max_ops=8000000,
        classify_weak=True,
        accumulate_ledger=False,
        delta_processed_keys=None,
        delta_processed_ground_keys=None,
        delta_processed_ref_keys=None,
        delta_processed_n_tools=0,
        admission_gate_cfg=None,
        gate_witness_sample=0,
    ):
        """Uniform iterated equational knowledge expansion (Core v1.9.0, non-staged).

        `ground_overlap_size_unit` defaults to `"leaves"` (`_pleaves`,
        counting constants and variables rather than AST nodes). Supports reducing
        (`ground_law_overlap_reduce`: `gl -> gr`), expanding (`ground_law_overlap_expand`:
        `gr -> gl`), or `"both"` overlap directions, optional verified conditional Horn
        detachment (`cond_detach_ground`, `cond_detach_open`), and complete `parent_laws`
        provenance on every derived law record. Zero sk_engine.eval_demand calls.

        Semi-naive construction (`delta_processed_keys` not None): in round 1 only premise
        tuples containing an unprocessed law, a ground relation outside
        `delta_processed_ground_keys`, or a (refuted conjecture, tool) pair outside
        (`delta_processed_ref_keys`, `delta_processed_n_tools`) are combined. `cond_detach_open`
        keeps its own rule of combining conditions only with laws new in the round (in round 1 of
        semi-naive construction these are the unprocessed laws); `cond_detach_ground` is not restricted.

        Admission gate (`admission_gate_cfg` not None): every candidate is classified by an
        `AccessibilityGate` over the round-start pool before semantic verification; classes in
        `GATE_NOT_MATERIALISED` are neither verified nor materialised.
        """
        if ground_overlap_size_unit not in ("leaves", "nodes"):
            raise ValueError(f"Invalid ground_overlap_size_unit: {ground_overlap_size_unit!r}")
        if ground_overlap_direction not in ("reduce", "expand", "both"):
            raise ValueError(f"Invalid ground_overlap_direction: {ground_overlap_direction!r}")
        _gsize = _pleaves if ground_overlap_size_unit == "leaves" else _psize
        do_gl_reduce = bool(enable_ground_overlap) and ground_overlap_direction in ("reduce", "both")
        do_gl_expand = bool(enable_ground_overlap) and ground_overlap_direction in ("expand", "both")
        _epistemic = {
            "crit_pair": "deductive_from_laws",
            "ground_law_overlap_reduce": "deductive_ground_x_law_reduce",
            "ground_law_overlap_expand": "deductive_ground_x_law_expand",
            "refutation_spec": "inductive_refutation_spec",
            "erase_lift": "inductive_generalization",
            "law_lgg": "inductive_generalization",
            "cond_detach_ground": "deductive_conditional_ground",
            "cond_detach_open": "deductive_conditional_open",
        }
        allocs_before = int(self.exec_allocs + self.theory_allocs)
        evals_before = int(self.unique_eval_calls)
        t_all0 = time.perf_counter()

        tool_eids = [int(e) for e in self.promoted_tool_eids]
        n_tools = len(tool_eids)
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag, max_steps=int(dag_max_steps), max_depth=int(dag_max_depth), max_ops=int(dag_max_ops), stats=vstats_dag
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096) if classify_weak else None

        cur_sr = [dict(d) for d in base_tier2a]
        cur_eq = [dict(d) for d in base_tier2b]
        base_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
        seen = set(base_keys)
        delta_on = delta_processed_keys is not None
        if delta_on:
            new_in_prev = set(base_keys) - set(delta_processed_keys)
            proc_ground = set(delta_processed_ground_keys or ())
            proc_ref = set(delta_processed_ref_keys or ())
            proc_n_tools = int(delta_processed_n_tools)
        else:
            new_in_prev = set(base_keys)
            proc_ground = set()
            proc_ref = set()
            proc_n_tools = 0
        delta_new_round1 = len(new_in_prev)

        g_by_h = {}
        g_exp_by_r = {}
        g_by_h_new = {}
        g_exp_by_r_new = {}
        g_seen = set()
        ground_passed = len(ground_eqs) if ground_eqs else 0
        ground_eligible = 0
        if enable_ground_overlap and ground_eqs:
            for gl, gr in ground_eqs:
                if (
                    isinstance(gl, list)
                    and _gsize(gl) <= int(ground_overlap_max_lhs_size)
                    and _gsize(gr) <= int(ground_overlap_max_rhs_size)
                ):
                    hk = _leftmost_head(gl)
                    if hk is not None:
                        gk_e = _eq_key_pair(gl, gr)
                        g_new = delta_on and gk_e not in proc_ground
                        g_seen.add(gk_e)
                        g_by_h.setdefault(hk, []).append((gl, gr))
                        if g_new:
                            g_by_h_new.setdefault(hk, []).append((gl, gr))
                        ground_eligible += 1
                        if do_gl_expand and _psize(gl) > _psize(gr):
                            rk_exp = gr if isinstance(gr, int) else _leftmost_head(gr)
                            if rk_exp is not None:
                                g_exp_by_r.setdefault(rk_exp, []).append((gl, gr))
                                if g_new:
                                    g_exp_by_r_new.setdefault(rk_exp, []).append((gl, gr))

        cond_pool = []
        if conditional_horns:
            for ch in conditional_horns:
                al, ar = ch["antecedent"]
                cl, cr = ch["consequent"]
                if (
                    pat_has_primitive_ks(al, tool_eids)
                    or pat_has_primitive_ks(ar, tool_eids)
                    or pat_has_primitive_ks(cl, tool_eids)
                    or pat_has_primitive_ks(cr, tool_eids)
                ):
                    continue
                cond_pool.append((al, ar, cl, cr, str(ch.get("kind", ""))))
        bd_dom_map = {}
        if bounded_domains:
            for bd in bounded_domains:
                bk_d = _eq_key_pair(bd["lhs"], bd["rhs"])
                bd_dom_map[bk_d] = [int(g) for g in bd.get("domain_proved", ())]

        ref_pool = []
        if enable_refutation_spec and refuted_cands:
            for rc in refuted_cands:
                rl, rr = rc["lhs"], rc["rhs"]
                nv = int(rc.get("nvars", len(pat_vars(rl) | pat_vars(rr))))
                sup = int(rc.get("support", 0))
                if nv == 1 and sup >= int(refutation_spec_min_support) and (_psize(rl) + _psize(rr)) <= int(refutation_spec_max_pat_sum):
                    rk = _eq_key_pair(rl, rr)
                    ref_pool.append((sup, rk, rl, rr))
            ref_pool.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
            ref_pool = ref_pool[: int(refutation_spec_top_k)]

        ops_order = (
            "erase_lift",
            "law_lgg",
            "crit_pair",
            "ground_law_overlap_reduce",
            "ground_law_overlap_expand",
            "refutation_spec",
            "cond_detach_ground",
            "cond_detach_open",
        )
        gl_reduce_raw_total = 0
        gl_expand_raw_total = 0
        expanding_proved_records = []
        derivation_dag_all = {}
        detached_ground_records = []
        detached_ground_fed = 0
        seen_detached_g = set()
        vstats = {"tool_dag": vstats_dag}
        for op in ops_order:
            vstats[op] = {"calls": 0, "db_steps": 0, "db_ops": 0}
        op_counts_total = {op: _blank_vcounts() for op in ops_order}
        gate_counts = {op: Counter() for op in ops_order}
        gate_balanced_short = Counter()
        gate_wits = []
        gate_exp = []
        gate_wall = 0.0
        gate_on = admission_gate_cfg is not None
        gate_experience = gate_on and admission_gate_cfg.get("experience") is not None
        last_round_premise_keys = set()
        rounds_log = []
        stop_reason = "max_rounds"
        weak_cache = {}
        t_prune_total = 0.0
        t_weak_total = 0.0

        def _compose_sub(s1, s2):
            out_s = {vk: _apply_sub(vv, s2) for vk, vv in s1.items()}
            out_s.update(s2)
            return out_s

        if cond_pool and int(cond_detach_max_ground) > 0:
            dg_cands = {}
            for al, ar, cl, cr, ckind in cond_pool:
                ak = _eq_key_pair(al, ar)
                for g in bd_dom_map.get(ak, ()):
                    il = _subst_pat_int(cl, {0: g})
                    ir = _subst_pat_int(cr, {0: g})
                    ori = _orient_law(il, ir)
                    if ori is None or ori[2] != 0:
                        continue
                    ol, or_, _ = ori
                    if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                        continue
                    if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                        continue
                    gk = _eq_key_pair(ol, or_)
                    if gk not in dg_cands:
                        dg_cands[gk] = (
                            ol, or_,
                            {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                            int(g),
                            [_subst_pat_int(al, {0: g}), _subst_pat_int(ar, {0: g})],
                        )
                if ground_eqs:
                    for gl, gr in ground_eqs:
                        for a1, a2 in ((al, ar), (ar, al)):
                            s1 = _unify_pats(a1, gl)
                            if s1 is None:
                                continue
                            s2 = _unify_pats(_apply_sub(a2, s1), gr)
                            if s2 is None:
                                continue
                            sub = _compose_sub(s1, s2)
                            il = _apply_sub(cl, sub)
                            ir = _apply_sub(cr, sub)
                            ori = _orient_law(il, ir)
                            if ori is None or ori[2] != 0:
                                continue
                            ol, or_, _ = ori
                            if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                                continue
                            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                continue
                            gk = _eq_key_pair(ol, or_)
                            if gk not in dg_cands:
                                b_val = sub.get(0) if isinstance(sub.get(0), int) else None
                                dg_cands[gk] = (
                                    ol, or_,
                                    {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                                    b_val,
                                    [gl, gr],
                                )
            ordered_dg = sorted(
                dg_cands.items(),
                key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
            )[: int(cond_detach_max_ground)]
            for gk, (ol, or_, pcond, btool, ant_g) in ordered_dg:
                if gk in seen_detached_g:
                    continue
                seen_detached_g.add(gk)
                st_dg, _ = verify_open_equiv_db(
                    ol, or_, lemma_db,
                    max_steps=int(verify_max_steps),
                    max_depth=int(verify_max_depth),
                    max_ops=int(verify_max_ops),
                    stats=vstats["cond_detach_ground"],
                )
                op_counts_total["cond_detach_ground"][st_dg.value] += 1
                if st_dg == VerifyStatus.PROVED:
                    fed = False
                    if (
                        cond_detach_feed_ground
                        and enable_ground_overlap
                        and gk not in g_seen
                        and isinstance(ol, list)
                        and _gsize(ol) <= int(ground_overlap_max_lhs_size)
                        and _gsize(or_) <= int(ground_overlap_max_rhs_size)
                    ):
                        hk = _leftmost_head(ol)
                        if hk is not None:
                            g_seen.add(gk)
                            g_by_h.setdefault(hk, []).append((ol, or_))
                            ground_eligible += 1
                            detached_ground_fed += 1
                            fed = True
                            if do_gl_expand and _psize(ol) > _psize(or_):
                                rk_exp = or_ if isinstance(or_, int) else _leftmost_head(or_)
                                if rk_exp is not None:
                                    g_exp_by_r.setdefault(rk_exp, []).append((ol, or_))
                    detached_ground_records.append({
                        "lhs": ol,
                        "rhs": or_,
                        "nvars": 0,
                        "lhs_size": int(_psize(ol)),
                        "rhs_size": int(_psize(or_)),
                        "source": "cond_detach_ground",
                        "epistemic_class": _epistemic["cond_detach_ground"],
                        "status": VerifyStatus.PROVED.value,
                        "parent_cond": pcond,
                        "binding_tool": btool,
                        "antecedent_ground": ant_g,
                        "fed_to_ground_overlap": bool(fed),
                    })

        for rd in range(1, max(1, int(max_rounds)) + 1):
            t_rd0 = time.perf_counter()
            rd_counts = {op: _blank_vcounts() for op in ops_order}
            rd_ops_before = sum(v["db_ops"] for v in vstats.values())
            sr_pairs = [(d["lhs"], d["rhs"]) for d in cur_sr]
            _rw_nf = _make_rw_nf(sr_pairs) if sr_pairs else None
            _joinable_seen = set()

            def _is_joinable(l, r):
                if _rw_nf is None:
                    return l == r
                jsteps = int(join_check_max_steps)
                return _rw_nf(l, jsteps) == _rw_nf(r, jsteps)

            pool_tagged = [
                (d["lhs"], d["rhs"], "red", _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
                for d in cur_sr
            ] + [
                (d["lhs"], d["rhs"], "bal", _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
                for d in cur_eq
            ]
            last_round_premise_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
            pair_needs_new = rd > 1 or delta_on
            raw_proved = {}
            gate = None
            if gate_on:
                t_g0 = time.perf_counter()
                gate = AccessibilityGate(
                    cur_sr,
                    cur_eq,
                    base_keys=admission_gate_cfg.get("base_keys", ()),
                    dormant_keys=admission_gate_cfg.get("dormant_keys", ()),
                    rw_steps=int(admission_gate_cfg["rw_steps"]),
                    max_nodes=int(admission_gate_cfg["max_nodes"]),
                    max_term_size=int(admission_gate_cfg["max_term_size"]),
                    short_steps=int(admission_gate_cfg["short_steps"]),
                    experience=admission_gate_cfg["experience"],
                )
                gate_wall += time.perf_counter() - t_g0

            def _test_cand(ol, or_, onv, src, extra):
                k = _eq_key_pair(ol, or_)
                if k in seen:
                    return False
                seen.add(k)
                if gate is not None:
                    gcls, gwit = gate.classify(ol, or_, with_witness=len(gate_wits) < int(gate_witness_sample))
                    gate_counts[src][gcls] += 1
                    if gate_experience and gcls in ("S", "U"):
                        if _psize(or_) < _psize(ol):
                            gate_exp.append({"op": src, "round": int(rd), "lhs": ol, "rhs": or_, "class": gcls,
                                             "witness": gwit if gcls == "U" else None})
                        elif gcls == "S":
                            gate_balanced_short[src] += 1
                    if gcls in GATE_NOT_MATERIALISED:
                        if gwit is not None:
                            gate_wits.append({"op": src, "round": int(rd), "lhs": ol, "rhs": or_, "class": gcls, "witness": gwit})
                        return False
                st, _ = verify_open_equiv_db(
                    ol, or_, lemma_db,
                    max_steps=int(verify_max_steps),
                    max_depth=int(verify_max_depth),
                    max_ops=int(verify_max_ops),
                    stats=vstats[src],
                )
                sv = st.value
                rd_counts[src][sv] += 1
                op_counts_total[src][sv] += 1
                if st == VerifyStatus.PROVED:
                    raw_proved[k] = (ol, or_, int(onv), src, rd, extra)
                    if self.formation.due == self.completed_periods + 1:
                        self.formation.expansion(ol, or_, src, extra)
                    return True
                return False

            if enable_law_ops:
                # erase_lift (only seeded by laws newly present for this round)
                el_front = [(l, r, tg) for l, r, tg, is_new in pool_tagged if is_new]
                while el_front:
                    nxt = []
                    for l, r, tg in el_front:
                        vs = pat_vars(l) | pat_vars(r)
                        nv = (max(vs) + 1) if vs else 0
                        if nv >= int(max_lift_vars):
                            continue
                        for pth, _sub in _const_paths(l):
                            nl = _rep_path(l, pth, ["V", nv])
                            ori = _orient_law(nl, r)
                            if ori is None or ori[2] <= 0:
                                continue
                            gl, gr, gnv = ori
                            if _psize(gl) > int(max_pat_size) or _psize(gr) > int(max_pat_size):
                                continue
                            if pat_has_primitive_ks(gl, tool_eids) or pat_has_primitive_ks(gr, tool_eids):
                                continue
                            if _test_cand(gl, gr, gnv, "erase_lift", {"parent_laws": [[l, r]]}):
                                nxt.append((gl, gr, tg))
                    el_front = nxt

                # law_lgg
                lgg_buckets = {}
                for l, r, tg, is_new in pool_tagged:
                    lgg_buckets.setdefault((_skel(l, 2), _skel(r, 2)), []).append((l, r, tg, is_new))
                lgg_cands = {}
                for bk in sorted(lgg_buckets):
                    items = lgg_buckets[bk][: int(lgg_bucket_cap)]
                    m = len(items)
                    for i in range(m):
                        l1, r1, _t1, n1 = items[i]
                        for j in range(i + 1, m):
                            l2, r2, _t2, n2 = items[j]
                            if pair_needs_new and not (n1 or n2):
                                continue
                            gen = _lgg_pair([l1, r1], [l2, r2])
                            gl, gr = gen[0], gen[1]
                            if not _has_var(gl) or (isinstance(gl, list) and gl[0] == "V"):
                                continue
                            if not pat_vars(gr).issubset(pat_vars(gl)):
                                continue
                            ori = _orient_law(gl, gr)
                            if ori is None or ori[2] <= 0:
                                continue
                            ol, or_, onv = ori
                            if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                                continue
                            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                continue
                            k = _eq_key_pair(ol, or_)
                            if k not in seen and k not in lgg_cands:
                                lgg_cands[k] = (ol, or_, int(onv), [[l1, r1], [l2, r2]])
                for k in sorted(lgg_cands):
                    ol, or_, onv, plaws = lgg_cands[k]
                    _test_cand(ol, or_, onv, "law_lgg", {"parent_laws": plaws})

                # crit_pair (head-indexed in exact (i, j, path) order; filter orientation/seen before joinability)
                small_laws = [(l, r, tg, is_new) for l, r, tg, is_new in pool_tagged if _psize(l) <= int(crit_pair_max_lhs_size)]
                _cp_sub_by_hk = {}
                _cp_sub_wild = []
                for _j, (_l2, _r2, _t2, _n2) in enumerate(small_laws):
                    for _pi, (_pth, _sub) in enumerate(_nonvar_paths(_l2)):
                        _hk2 = _leftmost_head(_sub)
                        if _hk2 is None:
                            _cp_sub_wild.append((_j, _pi))
                        else:
                            _cp_sub_by_hk.setdefault(_hk2, []).append((_j, _pi))
                _cp_cand_cache = {}
                _cp_shift_cache = {}
                _cp_all_subs = None
                for i, (l1, r1, _t1, n1) in enumerate(small_laws):
                    vs1 = pat_vars(l1) | pat_vars(r1)
                    off = (max(vs1) + 1) if vs1 else 0
                    sh_map = _cp_shift_cache.get(off)
                    if sh_map is None:
                        sh_map = {}
                        _cp_shift_cache[off] = sh_map
                    hk1 = _leftmost_head(l1)
                    if hk1 is None:
                        if _cp_all_subs is None:
                            _cp_all_subs = sorted(
                                [x for lst in _cp_sub_by_hk.values() for x in lst] + _cp_sub_wild
                            )
                        cand_locs = _cp_all_subs
                    else:
                        cand_locs = _cp_cand_cache.get(hk1)
                        if cand_locs is None:
                            base_lst = _cp_sub_by_hk.get(hk1, ())
                            cand_locs = sorted(list(base_lst) + _cp_sub_wild) if _cp_sub_wild else base_lst
                            _cp_cand_cache[hk1] = cand_locs
                    l1_is_list = isinstance(l1, list)
                    for j, pi in cand_locs:
                        l2, r2, _t2, n2 = small_laws[j]
                        if pair_needs_new and not (n1 or n2):
                            continue
                        sh_entry = sh_map.get(j)
                        if sh_entry is None:
                            l2s = _shift_vars(l2, off)
                            r2s = _shift_vars(r2, off)
                            sh_entry = (l2s, r2s, list(_nonvar_paths(l2s)))
                            sh_map[j] = sh_entry
                        l2s, r2s, pths2 = sh_entry
                        pth, sub = pths2[pi]
                        if i == j and pth == ():
                            continue
                        if type(sub) is int and l1_is_list:
                            continue
                        sigma = _unify_pats(l1, sub)
                        if sigma is None:
                            continue
                        cp1 = _apply_sub(r2s, sigma)
                        cp2 = _apply_sub(_rep_path(l2s, pth, r1), sigma)
                        if cp1 == cp2:
                            continue
                        if _psize(cp1) > int(crit_pair_max_out_size) or _psize(cp2) > int(crit_pair_max_out_size):
                            continue
                        ori = _orient_law(cp1, cp2)
                        if ori is None or ori[2] <= 0:
                            continue
                        ol, or_, onv = ori
                        k = _eq_key_pair(ol, or_)
                        if k in seen or k in _joinable_seen:
                            continue
                        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                            continue
                        if _is_joinable(ol, or_):
                            _joinable_seen.add(k)
                            continue
                        _test_cand(ol, or_, onv, "crit_pair", {"parent_laws": [[l1, r1], [l2, r2]]})

            if do_gl_reduce and g_by_h:
                gl_cands = {}
                for ll, lr, _tg, is_new in pool_tagged:
                    g_map = g_by_h if is_new else (g_by_h_new if rd == 1 else {})
                    if not g_map:
                        continue
                    parent_sum = int(_psize(ll) + _psize(lr))
                    for s_pat, o_pat in ((ll, lr), (lr, ll)):
                        for pth, sub in _nonvar_paths(s_pat):
                            if isinstance(sub, int):
                                continue
                            hk = _leftmost_head(sub)
                            if hk is None:
                                continue
                            for gl, gr in g_map.get(hk, ()):
                                sigma = _unify_pats(gl, sub)
                                if sigma is None:
                                    continue
                                ns = _rep_path(_apply_sub(s_pat, sigma), pth, gr)
                                no = _apply_sub(o_pat, sigma)
                                if ns == no:
                                    continue
                                ori = _orient_law(ns, no)
                                if ori is None or ori[2] <= 0:
                                    continue
                                ol, or_, onv = ori
                                out_sum = int(_psize(ol) + _psize(or_))
                                if out_sum > int(ground_overlap_max_out_size):
                                    continue
                                if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                    continue
                                if _is_joinable(ol, or_):
                                    continue
                                k = _eq_key_pair(ol, or_)
                                if k not in seen and k not in gl_cands:
                                    gl_cands[k] = (ol, or_, int(onv), [gl, gr], [ll, lr], [ns, no], out_sum - parent_sum)
                gl_reduce_raw_total += len(gl_cands)
                ordered_red = sorted(
                    gl_cands.items(),
                    key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
                )[: int(ground_overlap_reduce_max_cands_per_round)]
                for _k, (ol, or_, onv, gpar, lpar, unori, sdelta) in ordered_red:
                    _test_cand(
                        ol, or_, onv, "ground_law_overlap_reduce",
                        {
                            "parent_ground": gpar,
                            "parent_laws": [lpar],
                            "unoriented_pair": unori,
                            "derivation_direction": "reduce_gl_to_gr",
                            "size_delta": int(sdelta),
                        },
                    )

            if do_gl_expand and g_exp_by_r:
                gle_cands = {}
                for ll, lr, _tg, is_new in pool_tagged:
                    ge_map = g_exp_by_r if is_new else (g_exp_by_r_new if rd == 1 else {})
                    if not ge_map:
                        continue
                    parent_sum = int(_psize(ll) + _psize(lr))
                    for s_pat, o_pat in ((ll, lr), (lr, ll)):
                        for pth, sub in _nonvar_paths(s_pat):
                            rk_exp = sub if isinstance(sub, int) else _leftmost_head(sub)
                            if rk_exp is None:
                                continue
                            for gl, gr in ge_map.get(rk_exp, ()):
                                if isinstance(gr, int):
                                    if sub != gr:
                                        continue
                                    sigma = {}
                                else:
                                    if isinstance(sub, int):
                                        continue
                                    sigma = _unify_pats(gr, sub)
                                    if sigma is None:
                                        continue
                                ns = _rep_path(_apply_sub(s_pat, sigma), pth, gl)
                                no = _apply_sub(o_pat, sigma)
                                if ns == no:
                                    continue
                                ori = _orient_law(ns, no)
                                if ori is None or ori[2] <= 0:
                                    continue
                                ol, or_, onv = ori
                                out_sum = int(_psize(ol) + _psize(or_))
                                if out_sum > int(ground_overlap_max_out_size):
                                    continue
                                if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                    continue
                                k = _eq_key_pair(ol, or_)
                                if k not in seen and k not in gle_cands:
                                    gle_cands[k] = (
                                        ol, or_, int(onv), [gl, gr], [ll, lr], [ns, no],
                                        out_sum - parent_sum, bool(_is_joinable(ol, or_)),
                                    )
                gl_expand_raw_total += len(gle_cands)
                ordered_exp = sorted(
                    gle_cands.items(),
                    key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), -kv[1][6], kv[0][0], kv[0][1]),
                )[: int(ground_overlap_expand_max_cands_per_round)]
                for _k, (ol, or_, onv, gpar, lpar, unori, sdelta, j_sr) in ordered_exp:
                    extra_e = {
                        "parent_ground": gpar,
                        "parent_laws": [lpar],
                        "unoriented_pair": unori,
                        "derivation_direction": "expand_gr_to_gl",
                        "size_delta": int(sdelta),
                        "joinable_by_round_sr": bool(j_sr),
                    }
                    if _test_cand(ol, or_, onv, "ground_law_overlap_expand", extra_e):
                        expanding_proved_records.append({
                            "lhs": ol,
                            "rhs": or_,
                            "nvars": int(onv),
                            "lhs_size": int(_psize(ol)),
                            "rhs_size": int(_psize(or_)),
                            "source": "ground_law_overlap_expand",
                            "epistemic_class": _epistemic["ground_law_overlap_expand"],
                            "round_discovered": int(rd),
                            "status": VerifyStatus.PROVED.value,
                            **extra_e,
                        })

            if enable_refutation_spec and rd == 1 and ref_pool:
                for sup, _rk, rl, rr in ref_pool:
                    rl_s = _shift_vars(rl, 1)
                    rr_s = _shift_vars(rr, 1)
                    ref_done = delta_on and _rk in proc_ref
                    for f in range(n_tools):
                        if ref_done and f < proc_n_tools:
                            continue
                        sub_t = [f, ["V", 0]]
                        nl = _apply_sub(rl_s, {1: sub_t})
                        nr = _apply_sub(rr_s, {1: sub_t})
                        if nl == nr:
                            continue
                        ori = _orient_law(nl, nr)
                        if ori is None or ori[2] <= 0:
                            continue
                        ol, or_, onv = ori
                        if _psize(ol) + _psize(or_) > int(refutation_spec_max_out_size):
                            continue
                        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                            continue
                        k = _eq_key_pair(ol, or_)
                        if k in seen:
                            continue
                        if _is_joinable(ol, or_):
                            continue
                        _test_cand(
                            ol, or_, onv, "refutation_spec",
                            {"parent_laws": [], "parent_refuted": [rl, rr], "parent_refuted_support": int(sup), "spec_tool_idx": int(f)},
                        )

            if enable_refutation_spec and rd == 1:
                from .scope import try_images
                self.scope_attempts = try_images(
                    refuted_cands, tool_eids, max_pat_size, seen, _is_joinable, _test_cand,
                    gate_counts["refutation_spec"], rd_counts["refutation_spec"],
                )

            if cond_pool and int(cond_detach_max_open) > 0:
                do_cands = {}
                for al, ar, cl, cr, ckind in cond_pool:
                    cvs = pat_vars(al) | pat_vars(ar) | pat_vars(cl) | pat_vars(cr)
                    off_c = (max(cvs) + 1) if cvs else 0
                    for ll, lr, _tg, is_new in pool_tagged:
                        if not is_new:
                            continue
                        ll_s = _shift_vars(ll, off_c)
                        lr_s = _shift_vars(lr, off_c)
                        for a1, a2 in ((al, ar), (ar, al)):
                            s1 = _unify_pats(a1, ll_s)
                            if s1 is None:
                                continue
                            s2 = _unify_pats(_apply_sub(a2, s1), _apply_sub(lr_s, s1))
                            if s2 is None:
                                continue
                            sub = _compose_sub(s1, s2)
                            il = _apply_sub(cl, sub)
                            ir = _apply_sub(cr, sub)
                            if il == ir:
                                continue
                            ori = _orient_law(il, ir)
                            if ori is None or ori[2] <= 0:
                                continue
                            ol, or_, onv = ori
                            if _psize(ol) > int(max_pat_size) or _psize(or_) > int(max_pat_size):
                                continue
                            if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(or_, tool_eids):
                                continue
                            if _is_joinable(ol, or_):
                                continue
                            k = _eq_key_pair(ol, or_)
                            if k not in seen and k not in do_cands:
                                do_cands[k] = (
                                    ol, or_, int(onv),
                                    [[ll, lr]],
                                    {"antecedent": [al, ar], "consequent": [cl, cr], "kind": ckind},
                                )
                ordered_do = sorted(
                    do_cands.items(),
                    key=lambda kv: (_psize(kv[1][0]) + _psize(kv[1][1]), kv[0][0], kv[0][1]),
                )[: int(cond_detach_max_open)]
                for _k, (ol, or_, onv, plaws, pcond) in ordered_do:
                    _test_cand(ol, or_, onv, "cond_detach_open", {"parent_laws": plaws, "parent_cond": pcond})

            t_p0 = time.perf_counter()
            new_sr_raw = []
            new_eq_raw = []
            for k in sorted(raw_proved):
                fl, fr, nv, src, rdisc, extra = raw_proved[k]
                lsz = int(_psize(fl))
                rsz = int(_psize(fr))
                lvars = pat_vars(fl)
                rvars = pat_vars(fr)
                rec = {
                    "lhs": fl,
                    "rhs": fr,
                    "nvars": int(nv),
                    "tier": "unified_reducing" if rsz < lsz else ("unified_balanced" if rsz == lsz else "unified_expanding"),
                    "source": src,
                    "epistemic_class": _epistemic[src],
                    "round_discovered": int(rdisc),
                    "weak_class": "weak_unresolved",
                    "all_vars_retained": bool(lvars == rvars),
                    "is_nonlinear": bool(_is_nonlinear(fl)),
                    "var_headed_lhs": bool(_leftmost_head(fl) is None),
                    "lhs_size": lsz,
                    "rhs_size": rsz,
                    "status": VerifyStatus.PROVED.value,
                    **extra,
                }
                dkey = eq_key_str(fl, fr)
                if dkey not in derivation_dag_all:
                    dag_entry = {
                        "lhs": fl,
                        "rhs": fr,
                        "tier": rec["tier"],
                        "source": src,
                        "round_discovered": int(rdisc),
                        "parent_laws": list(extra.get("parent_laws", ())),
                    }
                    if "parent_ground" in extra:
                        dag_entry["parent_ground"] = extra["parent_ground"]
                    if "parent_refuted" in extra:
                        dag_entry["parent_refuted"] = extra["parent_refuted"]
                    if "parent_cond" in extra:
                        dag_entry["parent_cond"] = extra["parent_cond"]
                    derivation_dag_all[dkey] = dag_entry
                if rsz < lsz:
                    new_sr_raw.append(rec)
                elif rsz == lsz:
                    new_eq_raw.append(rec)

            prev_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
            joint_sr = list(cur_sr) + new_sr_raw
            joint_sr.sort(
                key=lambda d: (
                    d["lhs_size"],
                    d["rhs_size"],
                    0 if _eq_key_pair(d["lhs"], d["rhs"]) in prev_keys else 1,
                    _stable_pat_key(d["lhs"]),
                    _stable_pat_key(d["rhs"]),
                )
            )
            cur_sr = lossless_backward_subsumption(joint_sr, max_steps=int(subsumption_max_steps))
            c_sr_pairs = [(d["lhs"], d["rhs"]) for d in cur_sr]
            c_sr_nf = _make_rw_nf(c_sr_pairs) if c_sr_pairs else None
            joint_eq = []
            eq_seen = set()
            for d in sorted(
                list(cur_eq) + new_eq_raw,
                key=lambda d: (
                    d["lhs_size"],
                    d["rhs_size"],
                    0 if _eq_key_pair(d["lhs"], d["rhs"]) in prev_keys else 1,
                    _stable_pat_key(d["lhs"]),
                    _stable_pat_key(d["rhs"]),
                ),
            ):
                ek = _eq_key_pair(d["lhs"], d["rhs"])
                if ek in eq_seen:
                    continue
                if c_sr_nf is not None:
                    ssteps = int(subsumption_max_steps)
                    if c_sr_nf(d["lhs"], ssteps) == c_sr_nf(d["rhs"], ssteps):
                        continue
                eq_seen.add(ek)
                joint_eq.append(d)
            cur_eq = joint_eq
            t_prune_total += time.perf_counter() - t_p0

            cur_keys = {_eq_key_pair(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
            new_in_prev = cur_keys - prev_keys
            added_red = sum(1 for d in cur_sr if _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
            added_bal = sum(1 for d in cur_eq if _eq_key_pair(d["lhs"], d["rhs"]) in new_in_prev)
            rd_tot_vc = _blank_vcounts()
            for op in ops_order:
                for sk_v in rd_tot_vc:
                    rd_tot_vc[sk_v] += rd_counts[op][sk_v]
            if gate is not None:
                gate_wall += gate.wall_sec
            rounds_log.append({
                "round": int(rd),
                "raw_proved": len(raw_proved),
                "admitted_min_reducing": int(added_red),
                "admitted_min_balanced": int(added_bal),
                "pool_size_after": len(cur_sr) + len(cur_eq),
                "by_operator": {op: _status_5key(rd_counts[op]) for op in ops_order},
                "status_5key": _status_5key(rd_tot_vc),
                "verifier_db_ops_delta": int(sum(v["db_ops"] for v in vstats.values()) - rd_ops_before),
                "wall_sec": round(time.perf_counter() - t_rd0, 4),
            })
            if not new_in_prev:
                stop_reason = "fixpoint"
                break
            if rd < int(max_rounds) and (len(cur_sr) + len(cur_eq)) > int(max_pool_size_for_next_round):
                stop_reason = "pool_cap"
                break

        new_red_min = [d for d in cur_sr if _eq_key_pair(d["lhs"], d["rhs"]) not in base_keys]
        new_bal_min = [d for d in cur_eq if _eq_key_pair(d["lhs"], d["rhs"]) not in base_keys]
        t_w0 = time.perf_counter()
        if classify_weak and lemma_sk is not None and all(s is not None for s in lemma_sk):
            for d in new_red_min + new_bal_min:
                wk = _eq_key_pair(d["lhs"], d["rhs"])
                wc = weak_cache.get(wk)
                if wc is None:
                    wc = classify_law_weak_vs_ext(d["lhs"], d["rhs"], lemma_sk)
                    weak_cache[wk] = wc
                d["weak_class"] = wc
        t_weak_total = time.perf_counter() - t_w0

        tot_vc = _blank_vcounts()
        for op in ops_order:
            for sk_v in tot_vc:
                tot_vc[sk_v] += op_counts_total[op][sk_v]
        tot_5 = _status_5key(tot_vc)
        tot_calls = sum(v["calls"] for v in vstats.values())
        tot_steps = sum(v["db_steps"] for v in vstats.values())
        tot_ops = sum(v["db_ops"] for v in vstats.values())
        repr_bytes = len(
            dumps_strict_json({"new_red": new_red_min, "new_bal": new_bal_min}, separators=(",", ":")).encode("utf-8")
        )
        t_total = time.perf_counter() - t_all0

        if accumulate_ledger:
            self.endo_verifier_calls += int(tot_calls)
            self.endo_verifier_db_steps += int(tot_steps)
            self.endo_verifier_db_ops += int(tot_ops)
            self.endo_verify_wall_sec += float(t_total - t_prune_total - t_weak_total)
            self.endo_prune_wall_sec += float(t_prune_total)
            self.endo_weak_wall_sec += float(t_weak_total)
            self.endo_conjectures_tested += int(tot_5["tested"])
            self.endo_conjectures_proved += int(tot_5["proved"])
            self.endo_conjectures_refuted += int(tot_5["refuted"])
            self.endo_conjectures_invalid += int(tot_5["invalid"])
            self.endo_conjectures_unresolved += int(tot_5["unresolved"])

        new_all = new_red_min + new_bal_min
        final_min_str_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in (cur_sr + cur_eq)}
        derivation_dag_out = {}
        for dkey in sorted(derivation_dag_all):
            ent = dict(derivation_dag_all[dkey])
            ent["subsumed_in_final"] = bool(dkey not in final_min_str_keys)
            derivation_dag_out[dkey] = ent
        by_op_5 = {op: _status_5key(op_counts_total[op]) for op in ops_order}
        return {
            "n_tools": n_tools,
            "tool_eids": tool_eids,
            "ground_eqs_passed": int(ground_passed),
            "ground_eqs_eligible": int(ground_eligible),
            "ground_overlap_size_unit": str(ground_overlap_size_unit),
            "ground_overlap_direction": str(ground_overlap_direction),
            "refuted_cands_eligible": len(ref_pool),
            "manipulation_checks": {
                "ground_overlap_size_unit": str(ground_overlap_size_unit),
                "ground_overlap_direction": str(ground_overlap_direction),
                "ground_eqs_passed": int(ground_passed),
                "ground_eqs_eligible": int(ground_eligible),
                "gl_reduce_raw_candidates": int(gl_reduce_raw_total),
                "gl_reduce_tested": int(by_op_5["ground_law_overlap_reduce"]["tested"]),
                "gl_expand_raw_candidates": int(gl_expand_raw_total),
                "gl_expand_tested": int(by_op_5["ground_law_overlap_expand"]["tested"]),
                "refutation_spec_eligible": len(ref_pool),
                "refutation_spec_round_policy": "round_1_only_fixed_ref_pool_and_tools",
            },
            "rounds_executed": len(rounds_log),
            "stop_reason": stop_reason,
            "rounds": rounds_log,
            "by_operator": by_op_5,
            "status_5key": tot_5,
            "base_min_total": len(base_tier2a) + len(base_tier2b),
            "new_reducing_min_count": len(new_red_min),
            "new_balanced_min_count": len(new_bal_min),
            "new_min_total": len(new_all),
            "new_min_by_source": {str(k): int(v) for k, v in sorted(Counter(d["source"] for d in new_all).items())},
            "new_min_by_epistemic_class": {
                str(k): int(v) for k, v in sorted(Counter(d["epistemic_class"] for d in new_all).items())
            },
            "new_min_by_round": {
                str(k): int(v) for k, v in sorted(Counter(d["round_discovered"] for d in new_all).items())
            },
            "new_min_by_nvars": {str(k): int(v) for k, v in sorted(Counter(d["nvars"] for d in new_all).items())},
            "new_min_multivar": sum(1 for d in new_all if d["nvars"] >= 2),
            "combined_min_reducing_count": len(cur_sr),
            "combined_min_balanced_count": len(cur_eq),
            "new_reducing_min": new_red_min,
            "new_balanced_min": new_bal_min,
            "combined_min_reducing": cur_sr,
            "combined_min_balanced": cur_eq,
            "expanding_proved_count": len(expanding_proved_records),
            "expanding_proved_records": expanding_proved_records,
            "derivation_dag_all_proved_count": len(derivation_dag_out),
            "derivation_dag_all_proved": derivation_dag_out,
            "detached_ground_count": len(detached_ground_records),
            "detached_ground_fed_count": int(detached_ground_fed),
            "detached_ground_records": detached_ground_records,
            "delta": {
                "enabled": bool(delta_on),
                "new_premises_round1": int(delta_new_round1),
                "processed_premises_round1": int(len(base_keys) - delta_new_round1),
                "premise_keys_last_round": sorted(f"{a}=={b}" for a, b in last_round_premise_keys),
                "ground_keys_eligible": sorted(f"{a}=={b}" for a, b in g_seen),
                "ref_keys_eligible": sorted(f"{rk[0]}=={rk[1]}" for _s, rk, _l, _r in ref_pool),
                "n_tools": int(n_tools),
            },
            "gate": {
                "enabled": bool(gate_on),
                "counts_by_op": {op: {str(c): int(v) for c, v in sorted(gate_counts[op].items())} for op in ops_order},
                "not_materialised_total": int(
                    sum(v for op in ops_order for c, v in gate_counts[op].items() if c in GATE_NOT_MATERIALISED)
                ),
                "passed_to_verification_total": int(
                    sum(v for op in ops_order for c, v in gate_counts[op].items() if c in GATE_MATERIALISE)
                ),
                "witness_samples": gate_wits,
                "experience_decisions": gate_exp,
                **({"balanced_short_by_op": {op: gate_balanced_short[op] for op in ops_order}} if gate_experience else {}),
            },
            "verification_budget": {
                "dag_max_steps": int(dag_max_steps),
                "dag_max_depth": int(dag_max_depth),
                "dag_max_ops": int(dag_max_ops),
                "law_max_steps": int(verify_max_steps),
                "law_max_depth": int(verify_max_depth),
                "law_max_ops": int(verify_max_ops),
            },
            "cost_ledger": {
                "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
                "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": vstats,
                "prune_wall_sec": round(t_prune_total, 4),
                "weak_class_wall_sec": round(t_weak_total, 4),
                "gate_checks_total": int(sum(sum(gate_counts[op].values()) for op in ops_order)),
                "gate_wall_sec": round(gate_wall, 4),
                "total_wall_sec": round(t_total, 4),
                "representation_json_bytes": int(repr_bytes),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
        }

    def revise_knowledge_state(
        self,
        sr_laws,
        bal_laws,
        base_keys=None,
        tool_eids=None,
        lemma_db=None,
        hit_counts=None,
        dormant_sr=(),
        dormant_bal=(),
        observed_terms=(),
        max_rw_steps=6,
        enable_phase2=True,
        phase2_max_cands=200,
        phase2_max_nodes=18,
        phase2_max_term_size=14,
        short_entail_steps=2,
        phase2_enable_cm=False,
        max_rules_touching_sk_reinterp=40,
        enable_finite_magma_2=False,
        verify_max_steps=6000,
        verify_max_depth=512,
        verify_max_ops=500000,
        dag_max_steps=8000,
        dag_max_depth=512,
        dag_max_ops=8000000,
        accumulate_ledger=False,
        phase2_order="largest_first",
        examined_keys=None,
        phase2_exclude_base=True,
        experience=None,
    ):
        """Autonomous knowledge revision over verified equational laws (Core v1.9.0).

        Returns `(operational_state, audit_bytes, ledger)`. `operational_state` contains only
        `active_reducing`, `active_balanced`, `dormant_reducing`, `dormant_balanced`,
        `examined_keys` and `tool_eids`; permanently deleted laws are physically absent from it.
        `audit_bytes` is the strict-JSON serialisation (UTF-8 bytes) of the scientific audit
        record with full sequential witnesses; it shares no object with the operational state.
        `ledger` holds integer counts and costs only.

        Phase 2 reconsiders candidates in `phase2_order` (`"largest_first"`, v1.7.0, or
        `"smallest_first"`) up to `phase2_max_cands` per call. With `examined_keys=None` it keeps no
        examined-law memory (v1.7.0); otherwise it skips laws whose keys are in `examined_keys`
        (unexamined first) and returns the laws examined and maintained in `examined_keys`.

        With `experience` (observed ground relations), a reducing law that Phase 2 finds entailed by
        the other laws is maintained (`MAINTAIN_EXECUTABLE_EXPERIENCE`) when removing it would make
        some observed relation unexecutable by forward normalisation with the other reducing laws,
        and an entailed dormant reducing law is reactivated (`REACTIVATE_EXECUTABLE_EXPERIENCE`)
        when adding it would make some observed relation executable.

        Mechanism provenance: EXTERNAL_RESEARCH_AGENT.
        Concrete decisions/witnesses provenance: PROTOMIND_CORE_GENERATED.
        """
        if phase2_order not in ("largest_first", "smallest_first"):
            raise ValueError(f"Unknown phase2_order: {phase2_order!r}")
        examined_memory = examined_keys is not None
        prev_examined = set() if examined_keys is None else set(examined_keys)
        t_start = time.perf_counter()
        allocs_before = int(self.exec_allocs + self.theory_allocs)
        evals_before = int(self.unique_eval_calls)
        teids = [int(e) for e in (self.promoted_tool_eids if tool_eids is None else tool_eids)]
        bkeys = set() if base_keys is None else set(base_keys)
        hit_map = {} if hit_counts is None else hit_counts
        vstats = {
            "tool_dag": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "phase1_sr_verify": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "phase1_bal_verify": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "phase2_entailment": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "phase3_dormant": {"calls": 0, "db_steps": 0, "db_ops": 0},
        }
        if lemma_db is None:
            dag = self.export_minimal_dag(teids)
            db_map, *_ = verify_sk_dag_nodes(
                dag,
                max_steps=int(dag_max_steps),
                max_depth=int(dag_max_depth),
                max_ops=int(dag_max_ops),
                stats=vstats["tool_dag"],
            )
            ldb = [db_map[e] for e in teids]
        else:
            ldb = list(lemma_db)

        def _clean_dedup(laws, expect_sr, forbid=()):
            seen_k = set(forbid)
            out = []
            for lw in sorted(laws, key=lambda x: _revision_law_sort_key(x, bkeys)):
                if lw.get("status", VerifyStatus.PROVED.value) != VerifyStatus.PROVED.value:
                    continue
                l, r = lw["lhs"], lw["rhs"]
                lsz, rsz = _psize(l), _psize(r)
                if expect_sr and not (rsz < lsz):
                    continue
                if (not expect_sr) and not (rsz == lsz):
                    continue
                if pat_has_primitive_ks(l, teids) or pat_has_primitive_ks(r, teids):
                    continue
                ks = eq_key_str(l, r)
                if ks in seen_k:
                    continue
                seen_k.add(ks)
                nd = dict(lw)
                nd["lhs_size"] = int(lsz)
                nd["rhs_size"] = int(rsz)
                nd["status"] = VerifyStatus.PROVED.value
                out.append(nd)
            return out

        def _collect_rev_parents(orig_l, orig_r, ltrace, rtrace):
            parents = [[orig_l, orig_r]]
            seen_p = {eq_key_str(orig_l, orig_r)}
            for st in list(ltrace) + list(rtrace):
                pk = eq_key_str(st["rule_lhs"], st["rule_rhs"])
                if pk not in seen_p:
                    seen_p.add(pk)
                    parents.append([st["rule_lhs"], st["rule_rhs"]])
            return parents

        init_sr = _clean_dedup(sr_laws, True)
        init_sr_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in init_sr}
        init_bal = _clean_dedup(bal_laws, False, forbid=init_sr_keys)
        init_bal_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in init_bal}
        init_dorm_sr = _clean_dedup(dormant_sr, True)
        init_dorm_sr_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in init_dorm_sr}
        init_dorm_bal = _clean_dedup(dormant_bal, False, forbid=init_dorm_sr_keys)

        decision_log = []
        action_counts = Counter()
        deleted_keys = set()
        rev_vcounts = _blank_vcounts()
        skipped_reintro_same_cycle = 0

        # Phase 1a: Mutual inter-reduction among strictly reducing laws (largest-first, up to 2 passes)
        t_p1 = time.perf_counter()
        items = [dict(d) for d in init_sr]
        alive = [True] * len(items)
        pairs = [(d["lhs"], d["rhs"]) for d in items]
        sidx_p1a = _SpineRuleIndex(pairs)
        seen_sr = {eq_key_str(d["lhs"], d["rhs"]): i for i, d in enumerate(items)}
        seen_bal = {eq_key_str(d["lhs"], d["rhs"]): dict(d) for d in init_bal}

        for _pass in range(2):
            changed = False
            for i in range(len(items) - 1, -1, -1):
                if not alive[i]:
                    continue
                l, r = pairs[i]
                ok_pair = _eq_key_pair(l, r)
                ok_str = eq_key_str(l, r)
                ln, tl = _rewrite_spine_alive_with_trace(l, i, max_rw_steps, sidx_p1a, alive)
                rn, tr = _rewrite_spine_alive_with_trace(r, i, max_rw_steps, sidx_p1a, alive)
                if not tl and not tr:
                    continue
                if ln == rn:
                    alive[i] = False
                    seen_sr.pop(ok_str, None)
                    deleted_keys.add(ok_str)
                    action_counts["DELETE_JOINABLE"] += 1
                    decision_log.append({
                        "phase": "phase1_inter_reduce_sr",
                        "action": "DELETE_JOINABLE",
                        "kind": "sr",
                        "orig_is_base": bool(ok_pair in bkeys),
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                        "left_trace": tl,
                        "right_trace": tr,
                        "meeting_term": ln,
                    })
                    changed = True
                    continue
                ori = _orient_law(ln, rn)
                if ori is None:
                    continue
                ol, or_, nv = ori
                if pat_has_primitive_ks(ol, teids) or pat_has_primitive_ks(or_, teids):
                    continue
                nk_str = eq_key_str(ol, or_)
                if nk_str == ok_str:
                    continue
                if nk_str in seen_sr or nk_str in seen_bal:
                    alive[i] = False
                    seen_sr.pop(ok_str, None)
                    deleted_keys.add(ok_str)
                    action_counts["DELETE_EQUIVALENT"] += 1
                    decision_log.append({
                        "phase": "phase1_inter_reduce_sr",
                        "action": "DELETE_EQUIVALENT",
                        "kind": "sr",
                        "orig_is_base": bool(ok_pair in bkeys),
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                        "left_trace": tl,
                        "right_trace": tr,
                        "oriented_lhs": ol,
                        "oriented_rhs": or_,
                        "matched_pool": "sr" if nk_str in seen_sr else "bal",
                    })
                    changed = True
                    continue
                if nk_str in deleted_keys:
                    skipped_reintro_same_cycle += 1
                    continue
                st_v, _ = verify_open_equiv_db(
                    ol,
                    or_,
                    ldb,
                    max_steps=int(verify_max_steps),
                    max_depth=int(verify_max_depth),
                    max_ops=int(verify_max_ops),
                    stats=vstats["phase1_sr_verify"],
                )
                rev_vcounts[st_v.value] += 1
                if st_v != VerifyStatus.PROVED:
                    action_counts["MODIFY_UNPROVED_SKIP"] += 1
                    continue
                lsz, rsz = int(_psize(ol)), int(_psize(or_))
                rev_parents = _collect_rev_parents(l, r, tl, tr)
                lvars, rvars = pat_vars(ol), pat_vars(or_)
                nd = dict(items[i])
                nd.update({
                    "lhs": ol,
                    "rhs": or_,
                    "nvars": int(nv),
                    "lhs_size": lsz,
                    "rhs_size": rsz,
                    "all_vars_retained": bool(lvars == rvars),
                    "is_nonlinear": bool(_is_nonlinear(ol)),
                    "var_headed_lhs": bool(_leftmost_head(ol) is None),
                    "status": VerifyStatus.PROVED.value,
                    "revised": True,
                    "revision_parents": rev_parents,
                    "parent_laws": rev_parents,
                })
                seen_sr.pop(ok_str, None)
                if rsz < lsz:
                    nd["tier"] = "unified_reducing"
                    items[i] = nd
                    pairs[i] = (ol, or_)
                    seen_sr[nk_str] = i
                    sidx_p1a.replace(i, ol, or_)
                    act_name = "MODIFY_SR_TO_SR"
                else:
                    nd["tier"] = "unified_balanced"
                    alive[i] = False
                    seen_bal[nk_str] = nd
                    act_name = "MODIFY_SR_TO_BAL"
                action_counts[act_name] += 1
                decision_log.append({
                    "phase": "phase1_inter_reduce_sr",
                    "action": act_name,
                    "kind": "sr",
                    "orig_is_base": bool(ok_pair in bkeys),
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "new_lhs": ol,
                    "new_rhs": or_,
                    "new_nvars": int(nv),
                    "epistemic_status": "THEOREM_MODIFIED_REPRESENTATION",
                    "left_trace": tl,
                    "right_trace": tr,
                    "revision_parents": rev_parents,
                })
                changed = True
            if not changed:
                break

        # Phase 1b: Normalize balanced laws against the frozen post-Phase-1a reducing set
        kept_sr = [items[i] for i in range(len(items)) if alive[i]]
        sr_pairs = [(d["lhs"], d["rhs"]) for d in kept_sr]
        sidx_p1b = _SpineRuleIndex(sr_pairs) if sr_pairs else None
        sr_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in kept_sr}
        bal_alive_map = dict(seen_bal)
        bal_order = sorted(seen_bal.values(), key=lambda x: _revision_law_sort_key(x, bkeys))
        promoted_sr = []
        promoted_sr_keys = set()

        for d in bal_order:
            l, r = d["lhs"], d["rhs"]
            ok_pair = _eq_key_pair(l, r)
            ok_str = eq_key_str(l, r)
            if ok_str not in bal_alive_map:
                continue
            if sidx_p1b is not None:
                ln, tl_raw = _rewrite_spine_with_trace(l, sidx_p1b, max_steps=int(max_rw_steps))
                rn, tr_raw = _rewrite_spine_with_trace(r, sidx_p1b, max_steps=int(max_rw_steps))
            else:
                ln, rn, tl_raw, tr_raw = l, r, [], []
            if not tl_raw and not tr_raw:
                continue
            tl = _embed_rewrite_steps(l, tl_raw, sr_pairs)
            tr = _embed_rewrite_steps(r, tr_raw, sr_pairs)
            if ln == rn:
                bal_alive_map.pop(ok_str, None)
                deleted_keys.add(ok_str)
                action_counts["DELETE_JOINABLE"] += 1
                decision_log.append({
                    "phase": "phase1_inter_reduce_bal",
                    "action": "DELETE_JOINABLE",
                    "kind": "bal",
                    "orig_is_base": bool(ok_pair in bkeys),
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                    "left_trace": tl,
                    "right_trace": tr,
                    "meeting_term": ln,
                })
                continue
            ori = _orient_law(ln, rn)
            if ori is None:
                continue
            ol, or_, nv = ori
            if pat_has_primitive_ks(ol, teids) or pat_has_primitive_ks(or_, teids):
                continue
            nk_str = eq_key_str(ol, or_)
            if nk_str == ok_str:
                continue
            if nk_str in sr_keys or nk_str in promoted_sr_keys or nk_str in bal_alive_map:
                bal_alive_map.pop(ok_str, None)
                deleted_keys.add(ok_str)
                action_counts["DELETE_EQUIVALENT"] += 1
                decision_log.append({
                    "phase": "phase1_inter_reduce_bal",
                    "action": "DELETE_EQUIVALENT",
                    "kind": "bal",
                    "orig_is_base": bool(ok_pair in bkeys),
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                    "left_trace": tl,
                    "right_trace": tr,
                    "oriented_lhs": ol,
                    "oriented_rhs": or_,
                })
                continue
            if nk_str in deleted_keys:
                skipped_reintro_same_cycle += 1
                continue
            st_v, _ = verify_open_equiv_db(
                ol,
                or_,
                ldb,
                max_steps=int(verify_max_steps),
                max_depth=int(verify_max_depth),
                max_ops=int(verify_max_ops),
                stats=vstats["phase1_bal_verify"],
            )
            rev_vcounts[st_v.value] += 1
            if st_v != VerifyStatus.PROVED:
                action_counts["MODIFY_UNPROVED_SKIP"] += 1
                continue
            lsz, rsz = int(_psize(ol)), int(_psize(or_))
            rev_parents = _collect_rev_parents(l, r, tl, tr)
            lvars, rvars = pat_vars(ol), pat_vars(or_)
            nd = dict(d)
            nd.update({
                "lhs": ol,
                "rhs": or_,
                "nvars": int(nv),
                "lhs_size": lsz,
                "rhs_size": rsz,
                "all_vars_retained": bool(lvars == rvars),
                "is_nonlinear": bool(_is_nonlinear(ol)),
                "var_headed_lhs": bool(_leftmost_head(ol) is None),
                "status": VerifyStatus.PROVED.value,
                "revised": True,
                "revision_parents": rev_parents,
                "parent_laws": rev_parents,
            })
            bal_alive_map.pop(ok_str, None)
            if rsz < lsz:
                nd["tier"] = "unified_reducing"
                promoted_sr.append(nd)
                promoted_sr_keys.add(nk_str)
                act_name = "MODIFY_BAL_TO_SR"
            else:
                nd["tier"] = "unified_balanced"
                bal_alive_map[nk_str] = nd
                act_name = "MODIFY_BAL_TO_BAL"
            action_counts[act_name] += 1
            decision_log.append({
                "phase": "phase1_inter_reduce_bal",
                "action": act_name,
                "kind": "bal",
                "orig_is_base": bool(ok_pair in bkeys),
                "orig_lhs": l,
                "orig_rhs": r,
                "new_lhs": ol,
                "new_rhs": or_,
                "new_nvars": int(nv),
                "epistemic_status": "THEOREM_MODIFIED_REPRESENTATION",
                "left_trace": tl,
                "right_trace": tr,
                "revision_parents": rev_parents,
            })

        kept_sr.extend(promoted_sr)
        kept_bal = sorted(bal_alive_map.values(), key=lambda x: _revision_law_sort_key(x, bkeys))
        t_p1_sec = time.perf_counter() - t_p1

        # Phase 2: Sequential bounded entailment over derived laws (largest-first)
        t_p2 = time.perf_counter()
        ent_mode = "3_valued_with_cm" if bool(phase2_enable_cm) else "2_valued_bounded_no_cm"
        new_dorm_sr = []
        new_dorm_bal = []
        phase2_deferred = 0
        phase2_skipped_examined = 0
        phase2_examined = 0
        examined_now = set()
        if enable_phase2:
            all_active = [("sr", d) for d in kept_sr] + [("bal", d) for d in kept_bal]
            all_active.sort(key=lambda x: _revision_law_sort_key(x[1], bkeys))
            act_alive = [True] * len(all_active)
            order = range(len(all_active) - 1, -1, -1) if phase2_order == "largest_first" else range(len(all_active))
            cand_indices = [
                i for i in order
                if not (phase2_exclude_base and _eq_key_pair(all_active[i][1]["lhs"], all_active[i][1]["rhs"]) in bkeys)
            ]
            if examined_memory:
                n_all_cands = len(cand_indices)
                cand_indices = [
                    i for i in cand_indices
                    if eq_key_str(all_active[i][1]["lhs"], all_active[i][1]["rhs"]) not in prev_examined
                ]
                phase2_skipped_examined = int(n_all_cands - len(cand_indices))
            if phase2_max_cands is not None and len(cand_indices) > int(phase2_max_cands):
                phase2_deferred = int(len(cand_indices) - int(phase2_max_cands))
                cand_indices = cand_indices[:int(phase2_max_cands)]
            phase2_examined = int(len(cand_indices))
            cov = None
            cov_pos = {}
            if experience is not None:
                sr_order = [i for i in range(len(all_active)) if all_active[i][0] == "sr"]
                cov_pos = {i: n for n, i in enumerate(sr_order)}
                cov = _ExperienceCoverage(
                    [(all_active[i][1]["lhs"], all_active[i][1]["rhs"]) for i in sr_order], experience, max_rw_steps
                )
            for idx in cand_indices:
                kind, d = all_active[idx]
                l, r = d["lhs"], d["rhs"]
                ks = eq_key_str(l, r)
                r_oth = [
                    (all_active[j][1]["lhs"], all_active[j][1]["rhs"])
                    for j in range(len(all_active))
                    if j != idx and act_alive[j] and all_active[j][0] == "sr"
                ]
                b_oth = [
                    (all_active[j][1]["lhs"], all_active[j][1]["rhs"])
                    for j in range(len(all_active))
                    if j != idx and act_alive[j] and all_active[j][0] == "bal"
                ]
                res = check_equational_entailment(
                    l,
                    r,
                    r_oth,
                    b_oth,
                    lemma_db=ldb,
                    max_nodes=int(phase2_max_nodes),
                    max_term_size=int(phase2_max_term_size),
                    fwd_rewrite_steps=int(max_rw_steps),
                    allow_expanding_steps=False,
                    enable_countermodel=bool(phase2_enable_cm),
                    max_rules_touching_sk_reinterp=int(max_rules_touching_sk_reinterp),
                    enable_finite_magma_2=bool(enable_finite_magma_2),
                    stats=vstats["phase2_entailment"],
                )
                hc = int(hit_map.get(ks, 0))
                st_e = res["status"]
                if st_e == "ENTAILED_VERIFIED":
                    all_oth = r_oth + b_oth
                    lsteps = _embed_entail_steps(res["left_steps"], all_oth)
                    rsteps = _embed_entail_steps(res["right_steps"], all_oth)
                    n_steps = len(lsteps) + len(rsteps)
                    cwit = None
                    if hc == 0 and cov is not None and kind == "sr":
                        cwit = cov.contributes_remove(cov_pos[idx])
                    if hc > 0:
                        act_name = "MAINTAIN_ENTAILED_SHORTCUT"
                        ep_st = "THEOREM_MAINTAINED"
                    elif cwit is not None:
                        act_name = "MAINTAIN_EXECUTABLE_EXPERIENCE"
                        ep_st = "THEOREM_MAINTAINED"
                    elif n_steps <= int(short_entail_steps):
                        act_name = "DELETE_ENTAILED_SHORT"
                        ep_st = "THEOREM_REMOVED_DERIVABLE"
                        act_alive[idx] = False
                        deleted_keys.add(ks)
                    else:
                        act_name = "DEACTIVATE_ENTAILED_COSTLY"
                        ep_st = "THEOREM_DEACTIVATED_DERIVABLE"
                        act_alive[idx] = False
                        if kind == "sr":
                            new_dorm_sr.append(d)
                        else:
                            new_dorm_bal.append(d)
                    if cov is not None and kind == "sr" and not act_alive[idx]:
                        cov.remove(cov_pos[idx])
                    action_counts[act_name] += 1
                    ev_rec = {
                        "phase": "phase2_entailment",
                        "entailment_mode": ent_mode,
                        "action": act_name,
                        "kind": kind,
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "online_hit_count": hc,
                        "entailment_status": st_e,
                        "epistemic_status": ep_st,
                        "entailment_steps": int(n_steps),
                        "meeting_term": res["meeting_term"],
                        "left_steps": lsteps,
                        "right_steps": rsteps,
                    }
                    if cwit is not None:
                        ev_rec["experience_witness"] = cwit
                    decision_log.append(ev_rec)
                elif st_e == "NOT_ENTAILED_ESTABLISHED":
                    action_counts["MAINTAIN_INDEPENDENT_CM"] += 1
                    decision_log.append({
                        "phase": "phase2_entailment",
                        "entailment_mode": ent_mode,
                        "action": "MAINTAIN_INDEPENDENT_CM",
                        "kind": kind,
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "online_hit_count": hc,
                        "entailment_status": st_e,
                        "epistemic_status": "THEOREM_MAINTAINED",
                        "countermodel": res["countermodel"],
                    })
                else:
                    act_name = "MAINTAIN_UNESTABLISHED_3VAL" if phase2_enable_cm else "MAINTAIN_NOT_PROVED_ENTAILED_2VAL"
                    action_counts[act_name] += 1
                    decision_log.append({
                        "phase": "phase2_entailment",
                        "entailment_mode": ent_mode,
                        "action": act_name,
                        "kind": kind,
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "online_hit_count": hc,
                        "entailment_status": st_e,
                        "epistemic_status": "THEOREM_MAINTAINED",
                    })
                if act_alive[idx]:
                    examined_now.add(ks)
            kept_sr = [all_active[i][1] for i in range(len(all_active)) if act_alive[i] and all_active[i][0] == "sr"]
            kept_bal = [all_active[i][1] for i in range(len(all_active)) if act_alive[i] and all_active[i][0] == "bal"]
        t_p2_sec = time.perf_counter() - t_p2

        # Phase 3: Endogenous dormant buffer review (reactivate if derivation lost or provides observed shortcut)
        t_p3 = time.perf_counter()
        act_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in (kept_sr + kept_bal)}
        final_dorm_sr = list(new_dorm_sr)
        final_dorm_bal = list(new_dorm_bal)
        dorm_keys = {eq_key_str(d["lhs"], d["rhs"]) for d in (final_dorm_sr + final_dorm_bal)}
        sr_pairs_p3 = [(d["lhs"], d["rhs"]) for d in kept_sr]
        bal_pairs_p3 = [(d["lhs"], d["rhs"]) for d in kept_bal]
        sr_idx_p3 = build_rule_index(sr_pairs_p3) if sr_pairs_p3 else None
        n_teids = len(teids)
        valid_obs = [t for t in observed_terms if self._tree_max_tool_idx(t) < n_teids]
        reactivated_keys = set()
        cov3 = None
        cov3_keys = []

        for kind, d in [("sr", x) for x in init_dorm_sr] + [("bal", x) for x in init_dorm_bal]:
            l, r = d["lhs"], d["rhs"]
            ks = eq_key_str(l, r)
            if ks in act_keys or ks in dorm_keys:
                action_counts["DORMANT_ALREADY_PRESENT"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "action": "DORMANT_ALREADY_PRESENT",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_MAINTAINED",
                })
                continue
            if ks in deleted_keys:
                action_counts["DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "action": "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                })
                continue
            res = check_equational_entailment(
                l,
                r,
                sr_pairs_p3,
                bal_pairs_p3,
                lemma_db=ldb,
                max_nodes=int(phase2_max_nodes),
                max_term_size=int(phase2_max_term_size),
                fwd_rewrite_steps=int(max_rw_steps),
                allow_expanding_steps=False,
                enable_countermodel=False,
                stats=vstats["phase3_dormant"],
            )
            if res["status"] != "ENTAILED_VERIFIED":
                if kind == "sr":
                    kept_sr.append(d)
                    sr_pairs_p3.append((l, r))
                    sr_idx_p3 = build_rule_index(sr_pairs_p3)
                    cov3 = None
                else:
                    kept_bal.append(d)
                    bal_pairs_p3.append((l, r))
                act_keys.add(ks)
                reactivated_keys.add(ks)
                action_counts["REACTIVATE_NOT_PROVED_ENTAILED_2VAL"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "entailment_mode": "2_valued_bounded_no_cm",
                    "action": "REACTIVATE_NOT_PROVED_ENTAILED_2VAL",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_MAINTAINED",
                })
                continue
            all_cur = sr_pairs_p3 + bal_pairs_p3
            lsteps = _embed_entail_steps(res["left_steps"], all_cur)
            rsteps = _embed_entail_steps(res["right_steps"], all_cur)
            n_steps = len(lsteps) + len(rsteps)
            if experience is not None and kind == "sr":
                if cov3 is None:
                    p3_sorted = sorted(kept_sr, key=lambda x: _revision_law_sort_key(x, bkeys))
                    cov3_keys = [_revision_law_sort_key(x, bkeys) for x in p3_sorted]
                    cov3 = _ExperienceCoverage([(x["lhs"], x["rhs"]) for x in p3_sorted], experience, max_rw_steps)
                prio = bisect.bisect_left(cov3_keys, _revision_law_sort_key(d, bkeys))
                cwit = cov3.contributes_add(l, r, prio)
                if cwit is not None:
                    kept_sr.append(d)
                    sr_pairs_p3.append((l, r))
                    sr_idx_p3 = build_rule_index(sr_pairs_p3)
                    act_keys.add(ks)
                    reactivated_keys.add(ks)
                    cov3 = None
                    action_counts["REACTIVATE_EXECUTABLE_EXPERIENCE"] += 1
                    decision_log.append({
                        "phase": "phase3_dormant_review",
                        "entailment_mode": "2_valued_bounded_no_cm",
                        "action": "REACTIVATE_EXECUTABLE_EXPERIENCE",
                        "kind": kind,
                        "orig_lhs": l,
                        "orig_rhs": r,
                        "epistemic_status": "THEOREM_MAINTAINED",
                        "entailment_steps": int(n_steps),
                        "meeting_term": res["meeting_term"],
                        "left_steps": lsteps,
                        "right_steps": rsteps,
                        "experience_witness": cwit,
                    })
                    continue
            if n_steps <= int(short_entail_steps):
                deleted_keys.add(ks)
                action_counts["DORMANT_DELETE_NOW_SHORT"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "entailment_mode": "2_valued_bounded_no_cm",
                    "action": "DORMANT_DELETE_NOW_SHORT",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_REMOVED_DERIVABLE",
                    "entailment_steps": int(n_steps),
                    "meeting_term": res["meeting_term"],
                    "left_steps": lsteps,
                    "right_steps": rsteps,
                })
                continue
            shortcut_hit = None
            if kind == "sr" and valid_obs:
                single_r = [(l, r)]
                for ot in valid_obs:
                    rw_d, td = rewrite_with_trace(ot, single_r, max_steps=1)
                    if td and _psize(rw_d) < _psize(ot):
                        rw_a, _ = (
                            rewrite_with_trace(ot, sr_pairs_p3, max_steps=int(max_rw_steps), rule_index=sr_idx_p3)
                            if sr_pairs_p3
                            else (ot, [])
                        )
                        if _psize(rw_d) < _psize(rw_a):
                            shortcut_hit = (ot, rw_d, rw_a)
                            break
            if shortcut_hit is not None:
                kept_sr.append(d)
                sr_pairs_p3.append((l, r))
                sr_idx_p3 = build_rule_index(sr_pairs_p3)
                cov3 = None
                act_keys.add(ks)
                reactivated_keys.add(ks)
                action_counts["REACTIVATE_OBSERVED_SHORTCUT"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "action": "REACTIVATE_OBSERVED_SHORTCUT",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_MAINTAINED",
                    "trigger_term": shortcut_hit[0],
                    "dormant_rewritten": shortcut_hit[1],
                    "active_rewritten": shortcut_hit[2],
                })
            else:
                if kind == "sr":
                    final_dorm_sr.append(d)
                else:
                    final_dorm_bal.append(d)
                dorm_keys.add(ks)
                action_counts["DORMANT_KEEP"] += 1
                decision_log.append({
                    "phase": "phase3_dormant_review",
                    "entailment_mode": "2_valued_bounded_no_cm",
                    "action": "DORMANT_KEEP",
                    "kind": kind,
                    "orig_lhs": l,
                    "orig_rhs": r,
                    "epistemic_status": "THEOREM_DEACTIVATED_DERIVABLE",
                    "entailment_steps": int(n_steps),
                    "meeting_term": res["meeting_term"],
                    "left_steps": lsteps,
                    "right_steps": rsteps,
                })
        t_p3_sec = time.perf_counter() - t_p3

        kept_sr.sort(key=lambda x: _revision_law_sort_key(x, bkeys))
        kept_bal.sort(key=lambda x: _revision_law_sort_key(x, bkeys))
        final_dorm_sr.sort(key=lambda x: _revision_law_sort_key(x, bkeys))
        final_dorm_bal.sort(key=lambda x: _revision_law_sort_key(x, bkeys))
        out_sr_keys = [eq_key_str(d["lhs"], d["rhs"]) for d in kept_sr]
        out_bal_keys = [eq_key_str(d["lhs"], d["rhs"]) for d in kept_bal]
        out_dorm_sr_keys = [eq_key_str(d["lhs"], d["rhs"]) for d in final_dorm_sr]
        out_dorm_bal_keys = [eq_key_str(d["lhs"], d["rhs"]) for d in final_dorm_bal]

        tot_calls = sum(int(v["calls"]) for v in vstats.values())
        tot_steps = sum(int(v["db_steps"]) for v in vstats.values())
        tot_ops = sum(int(v["db_ops"]) for v in vstats.values())
        t_total = time.perf_counter() - t_start
        rev_5 = _status_5key(rev_vcounts)
        if accumulate_ledger:
            self.revision_cycles_count += 1
            self.revision_verifier_calls += int(tot_calls)
            self.revision_verifier_db_steps += int(tot_steps)
            self.revision_verifier_db_ops += int(tot_ops)
            self.revision_conjectures_tested += int(rev_5["tested"])
            self.revision_conjectures_proved += int(rev_5["proved"])
            self.revision_conjectures_refuted += int(rev_5["refuted"])
            self.revision_conjectures_invalid += int(rev_5["invalid"])
            self.revision_conjectures_unresolved += int(rev_5["unresolved"])
            self.revision_wall_sec += float(t_total)

        del_cnt = int(
            action_counts["DELETE_JOINABLE"]
            + action_counts["DELETE_EQUIVALENT"]
            + action_counts["DELETE_ENTAILED_SHORT"]
            + action_counts["DORMANT_DELETE_NOW_SHORT"]
        )
        mod_cnt = int(
            action_counts["MODIFY_SR_TO_SR"]
            + action_counts["MODIFY_SR_TO_BAL"]
            + action_counts["MODIFY_BAL_TO_SR"]
            + action_counts["MODIFY_BAL_TO_BAL"]
        )
        deact_cnt = int(action_counts["DEACTIVATE_ENTAILED_COSTLY"])
        react_cnt = int(
            action_counts["REACTIVATE_NOT_PROVED_ENTAILED_2VAL"]
            + action_counts["REACTIVATE_OBSERVED_SHORTCUT"]
            + action_counts["REACTIVATE_EXECUTABLE_EXPERIENCE"]
        )
        maint_unchanged = int(len((init_sr_keys | init_bal_keys) & (set(out_sr_keys) | set(out_bal_keys))))
        examined_out = sorted((prev_examined | examined_now) & (set(out_sr_keys) | set(out_bal_keys)))

        operational_state = {
            "active_reducing": kept_sr,
            "active_balanced": kept_bal,
            "dormant_reducing": final_dorm_sr,
            "dormant_balanced": final_dorm_bal,
            "examined_keys": examined_out,
            "tool_eids": list(teids),
        }
        audit_record = {
            "entailment_mode": ent_mode,
            "max_rw_steps": int(max_rw_steps),
            "tool_eids": list(teids),
            "base_keys_count": int(len(bkeys)),
            "input_sr": [[d["lhs"], d["rhs"]] for d in init_sr],
            "input_bal": [[d["lhs"], d["rhs"]] for d in init_bal],
            "input_dorm_sr": [[d["lhs"], d["rhs"]] for d in init_dorm_sr],
            "input_dorm_bal": [[d["lhs"], d["rhs"]] for d in init_dorm_bal],
            "output_sr_keys": out_sr_keys,
            "output_bal_keys": out_bal_keys,
            "output_dorm_sr_keys": out_dorm_sr_keys,
            "output_dorm_bal_keys": out_dorm_bal_keys,
            "deleted_keys": sorted(deleted_keys),
            "skipped_reintro_same_cycle": int(skipped_reintro_same_cycle),
            "decision_log": decision_log,
            "action_counts": {str(k): int(v) for k, v in sorted(action_counts.items())},
            "summary_counts": {
                "maintain": maint_unchanged,
                "delete": del_cnt,
                "modify": mod_cnt,
                "deactivate": deact_cnt,
                "reactivate": react_cnt,
                "dormant_keep": int(action_counts["DORMANT_KEEP"]),
                "dormant_already_present": int(action_counts["DORMANT_ALREADY_PRESENT"]),
                "phase2_deferred_budget": int(phase2_deferred),
                "phase2_examined": int(phase2_examined),
                "phase2_skipped_previously_examined": int(phase2_skipped_examined),
                "phase2_maintain_shortcut": int(action_counts["MAINTAIN_ENTAILED_SHORTCUT"]),
                "phase2_maintain_independent_cm": int(action_counts["MAINTAIN_INDEPENDENT_CM"]),
                "phase2_maintain_unestablished_3val": int(action_counts["MAINTAIN_UNESTABLISHED_3VAL"]),
                "phase2_maintain_not_proved_2val": int(action_counts["MAINTAIN_NOT_PROVED_ENTAILED_2VAL"]),
                "phase2_maintain_executable_experience": int(action_counts["MAINTAIN_EXECUTABLE_EXPERIENCE"]),
                "phase3_reactivate_executable_experience": int(action_counts["REACTIVATE_EXECUTABLE_EXPERIENCE"]),
            },
            "phase2_order": str(phase2_order),
            "phase2_examined_memory": bool(examined_memory),
            "phase2_exclude_base": bool(phase2_exclude_base),
            "experience_count": None if experience is None else len(experience),
            "revision_base_keys": None if experience is None else sorted(f"{a}=={b}" for a, b in bkeys),
            "examined_keys_in": sorted(prev_examined),
            "examined_keys_out": examined_out,
            "revision_5key": rev_5,
            "cost_ledger": {
                "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
                "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": vstats,
                "phase1_wall_sec": round(t_p1_sec, 4),
                "phase2_wall_sec": round(t_p2_sec, 4),
                "phase3_wall_sec": round(t_p3_sec, 4),
                "total_wall_sec": round(t_total, 4),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
        }
        ledger = {
            "summary_counts": dict(audit_record["summary_counts"]),
            "action_counts": dict(audit_record["action_counts"]),
            "revision_5key": dict(rev_5),
            "verifier_calls_total": int(tot_calls),
            "verifier_db_steps_total": int(tot_steps),
            "verifier_db_ops_total": int(tot_ops),
            "deleted_count": int(len(deleted_keys)),
            "reactivated_keys": sorted(reactivated_keys),
            "total_wall_sec": round(t_total, 4),
        }
        return operational_state, dumps_strict_json(audit_record, separators=(",", ":")).encode("utf-8"), ledger

    def discover_scoped_knowledge(
        self,
        refuted_cands,
        min_support=4,
        max_pat_sum=5,
        top_k_refuted=25,
        max_out_size=10,
        check_left_wrapper=True,
        check_right_wrapper=True,
        check_cross_conjecture_horn=True,
        verify_max_steps=4000,
        verify_max_depth=512,
        verify_max_ops=500000,
        dag_max_steps=8000,
        dag_max_depth=512,
        dag_max_ops=8000000,
    ):
        """Autonomous scoped-validity discovery from empirically supported REFUTED 1-var conjectures.

        Separates:
          - bounded_domain: explicit finite verified subset of promoted tools (universal_status = REFUTED).
          - image_guarded_universal: universally PROVED specialization L(w x0) = R(w x0).
          - conditional_horn: non-trivial Horn rule (A = B => C = D) proved via SINGLE_CTX_SUBST
            with both antecedent and consequent universally REFUTED.
        Zero sk_engine.eval_demand calls.
        """
        allocs_before = int(self.exec_allocs + self.theory_allocs)
        evals_before = int(self.unique_eval_calls)
        t0 = time.perf_counter()

        tool_eids = [int(e) for e in self.promoted_tool_eids]
        n_tools = len(tool_eids)
        vstats = {
            "tool_dag": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "tool_equiv": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "domain": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "wrapper_guard": {"calls": 0, "db_steps": 0, "db_ops": 0},
            "conditional_horn": {"calls": 0, "db_steps": 0, "db_ops": 0},
        }
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag, max_steps=int(dag_max_steps), max_depth=int(dag_max_depth), max_ops=int(dag_max_ops), stats=vstats["tool_dag"]
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]

        rep_class = {}
        reps = []
        for i in range(n_tools):
            matched = None
            for r in reps:
                st_e, _ = verify_open_equiv_db(
                    i, r, lemma_db,
                    max_steps=int(verify_max_steps), max_depth=int(verify_max_depth), max_ops=int(verify_max_ops),
                    stats=vstats["tool_equiv"],
                )
                if st_e == VerifyStatus.PROVED:
                    matched = r
                    break
            if matched is None:
                reps.append(i)
                rep_class[i] = i
            else:
                rep_class[i] = matched

        eligible = []
        seen_rk = set()
        for rc in (refuted_cands or ()):
            rl, rr = rc["lhs"], rc["rhs"]
            nv = int(rc.get("nvars", len(pat_vars(rl) | pat_vars(rr))))
            sup = int(rc.get("support", 0))
            if nv != 1 or sup < int(min_support) or (_psize(rl) + _psize(rr)) > int(max_pat_sum):
                continue
            if pat_has_primitive_ks(rl, tool_eids) or pat_has_primitive_ks(rr, tool_eids):
                continue
            rk = _eq_key_pair(rl, rr)
            if rk in seen_rk:
                continue
            seen_rk.add(rk)
            eligible.append((sup, rk, rl, rr, str(rc.get("source", ""))))
        eligible.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))
        eligible = eligible[: int(top_k_refuted)]

        vc = _blank_vcounts()
        bounded_domain = []
        img_guards = []
        seen_ig = set()
        cond_horns = []
        seen_ch = set()

        def _v(p1, p2, bucket):
            st, _ = verify_open_equiv_db(
                p1, p2, lemma_db,
                max_steps=int(verify_max_steps), max_depth=int(verify_max_depth), max_ops=int(verify_max_ops),
                stats=vstats[bucket],
            )
            vc[st.value] += 1
            return st

        dom_entries = []
        for sup, rk, rl, rr, src in eligible:
            st_univ = _v(rl, rr, "domain")
            if st_univ != VerifyStatus.REFUTED:
                continue
            d_pro, d_ref, d_unr = [], [], []
            for f in range(n_tools):
                st_f = _v(_subst_pat_int(rl, {0: f}), _subst_pat_int(rr, {0: f}), "domain")
                if st_f == VerifyStatus.PROVED:
                    d_pro.append(f)
                elif st_f == VerifyStatus.REFUTED:
                    d_ref.append(f)
                else:
                    d_unr.append(f)
            dist_cnt = len({rep_class[f] for f in d_pro})
            bd_rec = {
                "lhs": rl,
                "rhs": rr,
                "nvars": 1,
                "source": src,
                "support": int(sup),
                "validity_scope": "BOUNDED_FINITE_TOOL_DOMAIN",
                "universal_status": VerifyStatus.REFUTED.value,
                "domain_proved": d_pro,
                "domain_proved_count": len(d_pro),
                "domain_proved_distinct_count": int(dist_cnt),
                "domain_refuted_count": len(d_ref),
                "domain_unresolved_count": len(d_unr),
            }
            bounded_domain.append(bd_rec)
            dom_entries.append((bd_rec, set(d_pro)))

        sides = []
        if check_left_wrapper:
            sides.append("left")
        if check_right_wrapper:
            sides.append("right")

        def _try_cond(rl, rr, cl, cr, ctx, side, g_idx, bd_rec, kind_tag):
            for orient, al, ar in (("fwd", rl, rr), ("bwd", rr, rl)):
                e_a = _subst_pat_int(ctx, {1: al})
                e_b = _subst_pat_int(ctx, {1: ar})
                if cl == e_a and e_b == cr:
                    continue
                if side == "left" and isinstance(al, list) and ar == ["V", 0] and isinstance(al[0], int) and al[1] == ["V", 0] and g_idx is not None:
                    if rep_class.get(al[0]) == rep_class.get(g_idx) or _v(al[0], g_idx, "conditional_horn") != VerifyStatus.REFUTED:
                        continue
                if side == "right" and isinstance(al, list) and ar == ["V", 0] and al[0] == ["V", 0] and isinstance(al[1], int) and g_idx is not None:
                    if rep_class.get(al[1]) == rep_class.get(g_idx) or _v(al[1], g_idx, "conditional_horn") != VerifyStatus.REFUTED:
                        continue
                st_bl = VerifyStatus.PROVED if cl == e_a else _v(cl, e_a, "conditional_horn")
                if st_bl != VerifyStatus.PROVED:
                    continue
                st_br = VerifyStatus.PROVED if e_b == cr else _v(e_b, cr, "conditional_horn")
                if st_br != VerifyStatus.PROVED:
                    continue
                ck = (_eq_key_pair(rl, rr), _eq_key_pair(cl, cr), _pat_to_str_key(ctx), orient)
                if ck in seen_ch:
                    return True
                seen_ch.add(ck)
                extends_dom = False
                ext_witness = None
                if g_idx is not None and side in ("left", "right"):
                    d_pro = bd_rec["domain_proved"]
                    for d_el in d_pro[:6]:
                        cand_t = [g_idx, d_el] if side == "left" else [d_el, g_idx]
                        all_diff = True
                        for f in d_pro:
                            if _v(cand_t, f, "conditional_horn") != VerifyStatus.REFUTED:
                                all_diff = False
                                break
                        if all_diff:
                            extends_dom = True
                            ext_witness = cand_t
                            break
                cond_horns.append({
                    "kind": kind_tag,
                    "validity_scope": "CONDITIONAL_HORN_VERIFIED",
                    "proof_rule": "SINGLE_CTX_SUBST",
                    "antecedent": [rl, rr],
                    "consequent": [cl, cr],
                    "antecedent_orientation": orient,
                    "context_pattern": ctx,
                    "bridge_left": [cl, e_a],
                    "bridge_right": [e_b, cr],
                    "bridge_left_syntactic": bool(cl == e_a),
                    "bridge_right_syntactic": bool(e_b == cr),
                    "wrapper_side": side,
                    "wrapper_tool": g_idx,
                    "antecedent_support": int(bd_rec["support"]),
                    "antecedent_universal_status": VerifyStatus.REFUTED.value,
                    "consequent_universal_status": VerifyStatus.REFUTED.value,
                    "antecedent_domain_proved": list(bd_rec["domain_proved"]),
                    "antecedent_domain_distinct_count": int(bd_rec["domain_proved_distinct_count"]),
                    "wrapper_extends_finite_domain": bool(extends_dom),
                    "domain_extension_witness": ext_witness,
                })
                return True
            return False

        for bd_rec, _dset in dom_entries:
            rl, rr = bd_rec["lhs"], bd_rec["rhs"]
            for side in sides:
                for g in range(n_tools):
                    w = [g, ["V", 0]] if side == "left" else [["V", 0], g]
                    cl = _subst_pat_int(rl, {0: w})
                    cr = _subst_pat_int(rr, {0: w})
                    if cl == cr or (_psize(cl) + _psize(cr)) > int(max_out_size):
                        continue
                    if pat_has_primitive_ks(cl, tool_eids) or pat_has_primitive_ks(cr, tool_eids):
                        continue
                    st_w = _v(cl, cr, "wrapper_guard")
                    if st_w == VerifyStatus.PROVED:
                        ori = _orient_law(cl, cr)
                        if ori is not None and ori[2] > 0:
                            ol, or_, onv = ori
                            ik = _eq_key_pair(ol, or_)
                            if ik not in seen_ig:
                                seen_ig.add(ik)
                                img_guards.append({
                                    "lhs": ol,
                                    "rhs": or_,
                                    "nvars": int(onv),
                                    "lhs_size": int(_psize(ol)),
                                    "rhs_size": int(_psize(or_)),
                                    "validity_scope": "UNIVERSAL_IMAGE_GUARDED",
                                    "source": f"image_guard_{side}",
                                    "wrapper_side": side,
                                    "wrapper_tool": int(g),
                                    "parent_refuted": [rl, rr],
                                    "parent_support": int(bd_rec["support"]),
                                    "parent_domain_distinct_count": int(bd_rec["domain_proved_distinct_count"]),
                                    "status": VerifyStatus.PROVED.value,
                                })
                    elif st_w == VerifyStatus.REFUTED and bd_rec["domain_proved_distinct_count"] >= 1:
                        ctx = [g, ["V", 1]] if side == "left" else [["V", 1], g]
                        _try_cond(rl, rr, cl, cr, ctx, side, int(g), bd_rec, f"wrapper_invariance_{side}")

        if check_cross_conjecture_horn:
            for i, (ra, dpa) in enumerate(dom_entries):
                if ra["domain_proved_distinct_count"] < 2:
                    continue
                al, ar = ra["lhs"], ra["rhs"]
                if ar != ["V", 0] and al != ["V", 0]:
                    continue
                for j, (rc, dpc) in enumerate(dom_entries):
                    if i == j or not dpa.issubset(dpc):
                        continue
                    cl, cr = rc["lhs"], rc["rhs"]
                    if 0 in pat_vars(cl):
                        _try_cond(al, ar, cl, cr, _subst_pat_int(cl, {0: ["V", 1]}), "cross", None, ra, "cross_conjecture_horn")
                    if 0 in pat_vars(cr):
                        _try_cond(al, ar, cl, cr, _subst_pat_int(cr, {0: ["V", 1]}), "cross", None, ra, "cross_conjecture_horn")

        tot_calls = sum(v["calls"] for v in vstats.values())
        tot_steps = sum(v["db_steps"] for v in vstats.values())
        tot_ops = sum(v["db_ops"] for v in vstats.values())
        return {
            "n_tools": n_tools,
            "tool_eids": tool_eids,
            "tool_equiv_class_count": len(reps),
            "refuted_cands_evaluated": len(dom_entries),
            "bounded_domain_count": len(bounded_domain),
            "bounded_domain_distinct_ge2_count": sum(1 for d in bounded_domain if d["domain_proved_distinct_count"] >= 2),
            "image_guarded_universal_count": len(img_guards),
            "conditional_horn_count": len(cond_horns),
            "bounded_domain": bounded_domain,
            "image_guarded_universal": img_guards,
            "conditional_horn": cond_horns,
            "status_5key": _status_5key(vc),
            "verification_budget": {
                "dag_max_steps": int(dag_max_steps),
                "dag_max_depth": int(dag_max_depth),
                "dag_max_ops": int(dag_max_ops),
                "law_max_steps": int(verify_max_steps),
                "law_max_depth": int(verify_max_depth),
                "law_max_ops": int(verify_max_ops),
            },
            "cost_ledger": {
                "sk_eval_allocs": int((self.exec_allocs + self.theory_allocs) - allocs_before),
                "sk_unique_evals_delta": int(self.unique_eval_calls - evals_before),
                "verifier_calls_total": int(tot_calls),
                "verifier_db_steps_total": int(tot_steps),
                "verifier_db_ops_total": int(tot_ops),
                "verifier_breakdown": vstats,
                "total_wall_sec": round(time.perf_counter() - t0, 4),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
        }

    def discover_laws(
        self,
        rng_seed,
        max_tools_2var=18,
        max_tools_3var=12,
        rewrite_max_steps=6,
        ground_sub_samples=6,
        run_shuffled_ctrl=False,
        verify_max_steps=8000,
        verify_max_depth=512,
        verify_max_ops=8000000,
    ):
        """Certify strict derived x derived laws (zero K/S atoms) over promoted tools."""
        t0 = time.perf_counter()
        t_probe0 = t0
        rng = random.Random(rng_seed)
        tool_eids = self.promoted_tool_eids
        n_tools = len(tool_eids)
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = self.export_minimal_dag(tool_eids)
        db_map, dag_ref, dag_inv, dag_unr = verify_sk_dag_nodes(
            dag, max_steps=int(verify_max_steps), max_depth=int(verify_max_depth), max_ops=int(verify_max_ops), stats=vstats_dag
        )
        if dag_ref or dag_inv or dag_unr:
            raise RuntimeError(
                f"Tool DAG failed independent verification: ref={dag_ref} inv={dag_inv} unr={dag_unr}"
            )
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096)

        lim = self.cfg.limits
        alloc_used = 0
        probe_eval_calls_used = 0
        gs_eval_calls_used = 0
        eval_calls_used = 0
        seen_keys = set()
        raw_laws = []

        def pat_to_exec(p):
            if isinstance(p, int):
                return ("D", tool_eids[p])
            if isinstance(p, list) and p[0] == "V":
                return int(p[1])
            return (pat_to_exec(p[0]), pat_to_exec(p[1]))

        def eval_open(pat, nv):
            nonlocal alloc_used, probe_eval_calls_used, eval_calls_used
            probe_eval_calls_used += 1
            eval_calls_used += 1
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

        t_probe = time.perf_counter() - t_probe0
        # Independently verify every law with 4-valued de Bruijn verifier (D2 itemized accounting)
        t_ver0 = time.perf_counter()
        vstats_batch = {"calls": 0, "db_steps": 0, "db_ops": 0}
        t_full = []
        law_refuted = 0
        law_invalid = 0
        law_unresolved = 0
        for ol, or_, nv, schema in raw_laws:
            st, _rsn = verify_open_equiv_db(
                ol, or_, lemma_db,
                max_steps=int(verify_max_steps),
                max_depth=int(verify_max_depth),
                max_ops=int(verify_max_ops),
                stats=vstats_batch,
            )
            if st == VerifyStatus.REFUTED:
                law_refuted += 1
                continue
            if st == VerifyStatus.INVALID_EVIDENCE:
                law_invalid += 1
                continue
            if st == VerifyStatus.UNRESOLVED:
                law_unresolved += 1
                continue
            lvars = pat_vars(ol)
            rvars = pat_vars(or_)
            t_full.append({
                "lhs": ol,
                "rhs": or_,
                "nvars": int(nv),
                "schema": schema,
                "weak_class": "weak_unresolved",
                "all_vars_retained": bool(lvars == rvars),
                "lhs_size": int(_psize(ol)),
                "rhs_size": int(_psize(or_)),
                "status": VerifyStatus.PROVED.value,
            })
        t_ver = time.perf_counter() - t_ver0

        t_weak0 = time.perf_counter()
        if all(s is not None for s in lemma_sk):
            for rec_l in t_full:
                rec_l["weak_class"] = classify_law_weak_vs_ext(rec_l["lhs"], rec_l["rhs"], lemma_sk)
        t_weak = time.perf_counter() - t_weak0

        t_prune0 = time.perf_counter()
        t_full.sort(key=lambda d: (d["lhs_size"], d["rhs_size"], _stable_pat_key(d["lhs"]), _stable_pat_key(d["rhs"])))
        t_min = lossless_backward_subsumption(t_full, max_steps=int(rewrite_max_steps))
        t_prune = time.perf_counter() - t_prune0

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
                gs_eval_calls_used += 1
                eval_calls_used += 1
                if not ok_l:
                    gs_unresolved += 1
                    continue
                ok_r, _, car_a, _, car_b, _, _, ear, ccr = eval_demand(
                    pat_to_ground(law["rhs"], veids), rules=self.id_rules, need_raw=False, **lim
                )
                alloc_used += ear + ccr
                gs_eval_calls_used += 1
                eval_calls_used += 1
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
        self.unique_eval_calls += eval_calls_used
        batch_repr_bytes = len(dumps_strict_json(t_min, separators=(",", ":")).encode("utf-8"))
        batch_tot_calls = int(vstats_dag["calls"] + vstats_batch["calls"])
        batch_tot_steps = int(vstats_dag["db_steps"] + vstats_batch["db_steps"])
        batch_tot_ops = int(vstats_dag["db_ops"] + vstats_batch["db_ops"])
        self.batch_verifier_calls += batch_tot_calls
        self.batch_verifier_db_steps += batch_tot_steps
        self.batch_verifier_db_ops += batch_tot_ops
        self.batch_probe_wall_sec += t_probe
        self.batch_verify_wall_sec += t_ver
        self.batch_weak_wall_sec += t_weak
        self.batch_prune_wall_sec += t_prune
        self.batch_repr_json_bytes = max(self.batch_repr_json_bytes, batch_repr_bytes)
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
            "cost_ledger": {
                "theory_allocs": int(alloc_used),
                "probe_eval_calls": int(probe_eval_calls_used),
                "ground_sub_eval_calls": int(gs_eval_calls_used),
                "sk_unique_evals_delta": int(eval_calls_used),
                "verifier_calls_total": batch_tot_calls,
                "verifier_db_steps_total": batch_tot_steps,
                "verifier_db_ops_total": batch_tot_ops,
                "verifier_breakdown": {
                    "tool_dag": vstats_dag,
                    "laws": vstats_batch,
                },
                "probe_wall_sec": round(t_probe, 4),
                "verify_wall_sec": round(t_ver, 4),
                "weak_class_wall_sec": round(t_weak, 4),
                "prune_wall_sec": round(t_prune, 4),
                "total_wall_sec": round(time.perf_counter() - t0, 4),
                "representation_json_bytes": int(batch_repr_bytes),
                "accounting_boundary": _accounting_boundary(self.cfg.charge_theory_to_budget),
            },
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
        vstats_dag = {"calls": 0, "db_steps": 0, "db_ops": 0}
        dag = self.export_minimal_dag(tool_eids)
        db_map, _, _, _ = verify_sk_dag_nodes(dag, max_steps=8000, max_ops=8000000, stats=vstats_dag)
        lemma_db = [db_map[e] for e in tool_eids]
        lemma_sk = expand_dag_to_sk(dag, tool_eids, max_leaves=4096)
        vcache = VerifyCache()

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
                    cache=vcache,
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
            "tool_dag_verify_stats": vstats_dag,
            "records": records,
        }

    def checkpoint(self):
        state = self._operational_state()
        previous = self.formation.export(state)
        return {**state, "joint_review": previous, "inquiry": self.notebook.export(previous["seal"])}

    def _operational_state(self):
        """All policy, execution and theory fields of the preserved reference."""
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
            "policy_decay_ops": int(self.policy_decay_ops),
            "policy_wall_sec": float(self.policy_wall_sec),
            "verify_dag_calls": int(self.verify_dag_calls),
            "verify_dag_db_steps": int(self.verify_dag_db_steps),
            "verify_dag_db_ops": int(self.verify_dag_db_ops),
            "verify_wall_sec": float(self.verify_wall_sec),
            "theory_wall_sec": float(self.theory_wall_sec),
            "rewrite_attempts": int(self.rewrite_attempts),
            "rewrite_wall_sec": float(self.rewrite_wall_sec),
            "endo_verifier_calls": int(self.endo_verifier_calls),
            "endo_verifier_db_steps": int(self.endo_verifier_db_steps),
            "endo_verifier_db_ops": int(self.endo_verifier_db_ops),
            "endo_form_wall_sec": float(self.endo_form_wall_sec),
            "endo_verify_wall_sec": float(self.endo_verify_wall_sec),
            "endo_weak_wall_sec": float(self.endo_weak_wall_sec),
            "endo_prune_wall_sec": float(self.endo_prune_wall_sec),
            "endo_conjectures_tested": int(self.endo_conjectures_tested),
            "endo_conjectures_proved": int(self.endo_conjectures_proved),
            "endo_conjectures_refuted": int(self.endo_conjectures_refuted),
            "endo_conjectures_invalid": int(self.endo_conjectures_invalid),
            "endo_conjectures_unresolved": int(self.endo_conjectures_unresolved),
            "endo_repr_json_bytes": int(self.endo_repr_json_bytes),
            "endo_state_json_bytes": int(self.endo_state_json_bytes),
            "batch_verifier_calls": int(self.batch_verifier_calls),
            "batch_verifier_db_steps": int(self.batch_verifier_db_steps),
            "batch_verifier_db_ops": int(self.batch_verifier_db_ops),
            "batch_probe_wall_sec": float(self.batch_probe_wall_sec),
            "batch_verify_wall_sec": float(self.batch_verify_wall_sec),
            "batch_weak_wall_sec": float(self.batch_weak_wall_sec),
            "batch_prune_wall_sec": float(self.batch_prune_wall_sec),
            "batch_repr_json_bytes": int(self.batch_repr_json_bytes),
            "policy_state": self._serialize_policy_state(),
            "online_endo_state": None if self._online_endo_state is None else self._online_endo_state.to_dict(),
            "online_theory": self.online_theory.to_dict(),
            "online_law_hit_counts": {str(k): int(v) for k, v in sorted(self.online_law_hit_counts.items())},
            "revision_cycles_count": int(self.revision_cycles_count),
            "revision_verifier_calls": int(self.revision_verifier_calls),
            "revision_verifier_db_steps": int(self.revision_verifier_db_steps),
            "revision_verifier_db_ops": int(self.revision_verifier_db_ops),
            "revision_conjectures_tested": int(self.revision_conjectures_tested),
            "revision_conjectures_proved": int(self.revision_conjectures_proved),
            "revision_conjectures_refuted": int(self.revision_conjectures_refuted),
            "revision_conjectures_invalid": int(self.revision_conjectures_invalid),
            "revision_conjectures_unresolved": int(self.revision_conjectures_unresolved),
            "revision_wall_sec": float(self.revision_wall_sec),
            "online_law_snapshot": self.online_law_snapshot,
            "online_law_snapshot_count": int(self.online_law_snapshot_count),
            "online_law_hits": int(self.online_law_hits),
            "online_law_evals_saved": int(self.online_law_evals_saved),
            "online_uncached_rewrite_execs": int(self.online_uncached_rewrite_execs),
            "online_uncached_rewrite_none": int(self.online_uncached_rewrite_none),
            "online_uncached_rewrite_fallback_calls": int(self.online_uncached_rewrite_fallback_calls),
            "online_rw_intermediate_evals": int(self.online_rw_intermediate_evals),
            "online_rw_intermediate_new_bank": int(self.online_rw_intermediate_new_bank),
            "online_law_hits_by_source": {str(k): int(v) for k, v in sorted(self.online_law_hits_by_source.items())},
            "actions": [int(x) for x in self.actions],
            "action_depth": [int(x) for x in self.action_depth],
            "action_push_counts": [int(x) for x in self.action_push_counts],
            "promoted_meta": list(self.promoted_meta),
            "discovered": [int(x) for x in self.discovered],
            "period_logs": list(self.period_logs),
        }

    def state_digest(self):
        """SHA-256 of the checkpoint as sorted-key strict JSON with every wall-clock field removed."""
        canon = dumps_strict_json(_strip_wall_clock(self.checkpoint()), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    @classmethod
    def from_checkpoint(cls, data, *, authenticated_parent):
        from .formation import FormationMemory, checksum
        from .clock_view import omit
        if (not isinstance(authenticated_parent, dict)
                or checksum(omit(authenticated_parent)) != data["inquiry"]["header"]["anchor"]
                or authenticated_parent["config"]["seed"] != data["config"]["seed"]
                or authenticated_parent["completed_periods"] != data["inquiry"]["header"]["start"]
                or authenticated_parent["core_version"] != "1.9.0+joint.first_slot_callables"):
            raise ValueError("missing or incorrect directly authenticated predecessor")
        if data.get("core_version") != cls.VERSION or "joint_review" not in data:
            raise ValueError("not a joint-history checkpoint; use an explicit legacy boundary")
        from .policy import ChoiceBook as PlanBook
        state = {k: v for k, v in data.items() if k not in ("joint_review", "inquiry")}
        obj = cls._load_reference_fields(state)
        obj.formation = FormationMemory.restore(obj, state, data["joint_review"])
        obj.notebook = PlanBook.restore(data["inquiry"], data["joint_review"]["seal"], obj.completed_periods,
                                        parent_inquiry=authenticated_parent["inquiry"])
        return obj

    @classmethod
    def adopt(cls, data, mode):
        from .formation import FormationMemory, checksum
        from .policy import ChoiceBook as PlanBook
        expected = {"D": ("1.9.0+joint.first_slot_callables", "D")}
        if data["inquiry"]["header"]["scheme"] != "pure-sk/first-slot-callables/1":
            raise ValueError("requires original D predecessor")
        if (data["core_version"],data["inquiry"]["header"]["mode"]) != expected[mode]:
            raise ValueError("requires original D checkpoint")
        state = {k:v for k,v in data.items() if k not in ("joint_review","inquiry")}
        obj = cls._load_reference_fields(state)
        obj.formation = FormationMemory.restore(obj, state, data["joint_review"])
        if ({**obj._operational_state(), "core_version": data["core_version"]} != state or
                data["inquiry"]["state"] != data["joint_review"]["seal"]):
            raise ValueError("prior state or notebook changed")
        from .clock_view import omit
        obj.notebook = PlanBook(mode, obj.completed_periods, checksum(omit(data)), data["inquiry"])
        return obj

    @classmethod
    def _load_reference_fields(cls, data):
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
        obj.policy_decay_ops = int(data.get("policy_decay_ops", 0))
        obj.policy_wall_sec = float(data.get("policy_wall_sec", 0.0))
        obj.verify_dag_calls = int(data.get("verify_dag_calls", 0))
        obj.verify_dag_db_steps = int(data.get("verify_dag_db_steps", 0))
        obj.verify_dag_db_ops = int(data.get("verify_dag_db_ops", 0))
        obj.verify_wall_sec = float(data.get("verify_wall_sec", 0.0))
        obj.theory_wall_sec = float(data.get("theory_wall_sec", 0.0))
        obj.rewrite_attempts = int(data.get("rewrite_attempts", 0))
        obj.rewrite_wall_sec = float(data.get("rewrite_wall_sec", 0.0))
        obj.endo_verifier_calls = int(data.get("endo_verifier_calls", 0))
        obj.endo_verifier_db_steps = int(data.get("endo_verifier_db_steps", 0))
        obj.endo_verifier_db_ops = int(data.get("endo_verifier_db_ops", 0))
        obj.endo_form_wall_sec = float(data.get("endo_form_wall_sec", 0.0))
        obj.endo_verify_wall_sec = float(data.get("endo_verify_wall_sec", 0.0))
        obj.endo_weak_wall_sec = float(data.get("endo_weak_wall_sec", 0.0))
        obj.endo_prune_wall_sec = float(data.get("endo_prune_wall_sec", 0.0))
        obj.endo_conjectures_tested = int(data.get("endo_conjectures_tested", 0))
        obj.endo_conjectures_proved = int(data.get("endo_conjectures_proved", 0))
        obj.endo_conjectures_refuted = int(data.get("endo_conjectures_refuted", 0))
        obj.endo_conjectures_invalid = int(data.get("endo_conjectures_invalid", 0))
        obj.endo_conjectures_unresolved = int(data.get("endo_conjectures_unresolved", 0))
        obj.endo_repr_json_bytes = int(data.get("endo_repr_json_bytes", 0))
        obj.endo_state_json_bytes = int(data.get("endo_state_json_bytes", 0))
        obj.batch_verifier_calls = int(data.get("batch_verifier_calls", 0))
        obj.batch_verifier_db_steps = int(data.get("batch_verifier_db_steps", 0))
        obj.batch_verifier_db_ops = int(data.get("batch_verifier_db_ops", 0))
        obj.batch_probe_wall_sec = float(data.get("batch_probe_wall_sec", 0.0))
        obj.batch_verify_wall_sec = float(data.get("batch_verify_wall_sec", 0.0))
        obj.batch_weak_wall_sec = float(data.get("batch_weak_wall_sec", 0.0))
        obj.batch_prune_wall_sec = float(data.get("batch_prune_wall_sec", 0.0))
        obj.batch_repr_json_bytes = int(data.get("batch_repr_json_bytes", 0))
        if "policy_state" in data:
            obj._restore_policy_state(data["policy_state"])
        oes = data.get("online_endo_state")
        obj._online_endo_state = None if oes is None else PersistentEndoState.from_dict(oes)
        obj.online_theory = OnlineTheory.from_dict(cfg, data["online_theory"])
        obj.online_law_hit_counts = {str(k): int(v) for k, v in data.get("online_law_hit_counts", {}).items()}
        obj.revision_cycles_count = int(data.get("revision_cycles_count", 0))
        obj.revision_verifier_calls = int(data.get("revision_verifier_calls", 0))
        obj.revision_verifier_db_steps = int(data.get("revision_verifier_db_steps", 0))
        obj.revision_verifier_db_ops = int(data.get("revision_verifier_db_ops", 0))
        obj.revision_conjectures_tested = int(data.get("revision_conjectures_tested", 0))
        obj.revision_conjectures_proved = int(data.get("revision_conjectures_proved", 0))
        obj.revision_conjectures_refuted = int(data.get("revision_conjectures_refuted", 0))
        obj.revision_conjectures_invalid = int(data.get("revision_conjectures_invalid", 0))
        obj.revision_conjectures_unresolved = int(data.get("revision_conjectures_unresolved", 0))
        obj.revision_wall_sec = float(data.get("revision_wall_sec", 0.0))
        obj.online_law_snapshot = data["online_law_snapshot"]
        obj.online_law_snapshot_count = int(data["online_law_snapshot_count"])
        obj.online_law_hits = int(data.get("online_law_hits", 0))
        obj.online_law_evals_saved = int(data.get("online_law_evals_saved", 0))
        obj.online_uncached_rewrite_execs = int(data.get("online_uncached_rewrite_execs", 0))
        obj.online_uncached_rewrite_none = int(data.get("online_uncached_rewrite_none", 0))
        obj.online_uncached_rewrite_fallback_calls = int(data.get("online_uncached_rewrite_fallback_calls", 0))
        obj.online_rw_intermediate_evals = int(data.get("online_rw_intermediate_evals", 0))
        obj.online_rw_intermediate_new_bank = int(data.get("online_rw_intermediate_new_bank", 0))
        obj.online_law_hits_by_source = {
            str(k): int(v) for k, v in data.get("online_law_hits_by_source", {}).items()
        }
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
