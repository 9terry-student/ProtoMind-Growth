"""Phase B-0 — UnifiedInquiryCore for P18-M0: Unified Core Capability Accumulation.

ONE single Core instance executes ALL of:
  - Shared observe() numeric experience ledger (decay-rate & permutation agnostic)
  - Unified KnowledgeRecord memory (concept_id, rule_id, depends_on, revision_id,
    parent_revision, Live / Hold / Snapshot tiers, provenance, validity_scope, reuse_log)
  - Concurrent 1D (THRESHOLD_1D) and 2D (PARTITION_2D, PRODUCT_2D) discovery with
    union-budgeted sequential prospective e-processes (paired-W_k + dual t / de la Pena)
  - Unified lifecycle: PROPOSED -> LOCKED -> APPROVED -> CONTESTED -> REVISED / RESTORED / RETRACTED
  - 4-way error separation: observation noise vs local boundary imprecision vs param shift vs structural shift
  - Single prediction API (predict_next_state / predict_delta), single question generator,
    and single BFS goal planner.

STRICT INFORMATION ISOLATION:
  ZERO imports from any world, oracle, or evaluator module. Receives ONLY numeric obs,
  action count, numeric goal specs, and its own internal experience.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, log
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_M0 = "pm_p18_m0_unified_inquiry_core_v1"

HUMAN_PRIOR_GRAMMAR_DISCLOSURE = (
    "General compositional grammar over numeric sensors: "
    "(1) unary axis threshold split THRESHOLD_1D(s, cut) -> (m0, m1), "
    "(2) unconstrained 4-leaf 2-predicate residual partition PARTITION_2D(s1, cut1, s2, cut2) -> 4 leaves, "
    "(3) degree-2 multiplicative interaction basis PRODUCT_2D(s1, s2) -> b0 + b1*x1 + b2*x2 + b12*x1*x2. "
    "No world metadata, hidden sensor indices, shift kinds, shift times, or decay constants are supplied."
)

PROVENANCE_1D = "CORE_UNIFIED_1D_INQUIRY"
PROVENANCE_2D = "CORE_UNIFIED_2D_RESIDUAL_SYNTHESIS"

UNIFIED_MODES = (
    "U_FULL",
    "U_NO_STRUCTURAL_REVISION",
    "U_PARAM_ONLY",
    "U_NO_2D_SYNTHESIS",
    "U_QGEN_REUSE_OFF",
    "U_NO_MEMORY_REUSE",
)

CUTOFF_STRATEGIES = (
    "LOCAL_CALIB_ONLY",
    "FULL_STRUCTURAL",
    "CONSERVATIVE_PAIRED",
    "ADAPTIVE_BUDGET",
    "POWER_CONDITIONED_HOLD",
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj: Any) -> str:
    return sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def group_invariant_t_evalue(xs: Sequence[float], tau: float = 0.8) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    m = sum(xs) / n
    if m <= 0.0:
        return 0.0
    ss = sum((x - m) ** 2 for x in xs)
    var = max(ss / (n - 1), 1e-8)
    t_sq = (m * m) / (var / n)
    df = n - 1
    log_bf = -0.5 * log(1.0 + n * tau * tau) + 0.5 * n * log(
        (1.0 + t_sq / df) / (1.0 + t_sq / (df * (1.0 + n * tau * tau)))
    )
    return exp(min(log_bf, 50.0))


def delapena_evalue(xs: Sequence[float], scale: float = 0.25) -> float:
    """Distribution-free self-normalized supermartingale e-value (de la Pena 1999).
    Multi-scale convex mixture preserves E[E_t] <= 1 under conditional symmetry H0_locked
    across both small (0.06) and large (3.5) effect magnitudes."""
    if len(xs) == 0:
        return 1.0
    s_sum = sum(xs)
    v_sum = sum(x * x for x in xs)
    base_lam = 1.0 / max(abs(scale), 0.12)
    vals = []
    for mult in (0.08, 0.20, 0.45, 1.0, 2.2):
        lam = base_lam * mult
        vals.append(exp(min(50.0, lam * s_sum - 0.5 * (lam * lam) * v_sum)))
    return sum(vals) / len(vals)


def eval_model_delta(model: Dict[str, Any], obs: Sequence[float]) -> float:
    op = model["op"]
    if op == "CONSTANT":
        return float(model["mean"])
    if op == "THRESHOLD_1D":
        return float(model["m1"] if obs[model["s1"]] >= model["cut1"] else model["m0"])
    if op == "LINEAR_1D":
        return float(model["b0"] + model["b1"] * obs[model["s1"]])
    if op == "PARTITION_2D":
        q = ((1 if obs[model["s1"]] >= model["cut1"] else 0) << 1) | (
            1 if obs[model["s2"]] >= model["cut2"] else 0
        )
        return float(model["leaves"][q])
    if op == "PRODUCT_2D":
        x1 = float(obs[model["s1"]])
        x2 = float(obs[model["s2"]])
        c = model["coef"]
        return max(-1.5, min(1.5, float(c[0] + c[1] * x1 + c[2] * x2 + c[3] * x1 * x2)))
    raise ValueError(f"unknown op: {op}")


def _quad_index(obs: Sequence[float], s1: int, c1: float, s2: int, c2: float) -> int:
    return ((1 if obs[s1] >= c1 else 0) << 1) | (1 if obs[s2] >= c2 else 0)


def _fit_1d_threshold_loo(
    X: np.ndarray, y: np.ndarray, target: int, *, restrict_sensor: Optional[int] = None
) -> Tuple[Optional[Dict[str, Any]], int]:
    n, width = X.shape
    if n < 6:
        return None, 0
    best: Optional[Dict[str, Any]] = None
    best_loo = float("inf")
    evals = 0
    sensors = [restrict_sensor] if restrict_sensor is not None else [s for s in range(width) if s != target]
    for s in sensors:
        if s is None or s == target:
            continue
        xs = X[:, s]
        order = np.argsort(xs)
        xo = xs[order]
        yo = y[order]
        csum = np.cumsum(yo)
        csum2 = np.cumsum(yo * yo)
        tot_y = float(csum[-1])
        tot_y2 = float(csum2[-1])
        for i in range(2, n - 3):
            if xo[i] == xo[i + 1]:
                continue
            evals += 1
            n0 = i + 1
            n1 = n - n0
            s0 = float(csum[i])
            s1_sum = tot_y - s0
            sq0 = float(csum2[i])
            sq1 = tot_y2 - sq0
            sse0 = max(0.0, sq0 - (s0 * s0) / n0)
            sse1 = max(0.0, sq1 - (s1_sum * s1_sum) / n1)
            loo0 = sse0 * ((n0 / (n0 - 1.0)) ** 2)
            loo1 = sse1 * ((n1 / (n1 - 1.0)) ** 2)
            loo_mse = (loo0 + loo1) / n
            if loo_mse < best_loo - 1e-9 or (
                abs(loo_mse - best_loo) <= 1e-9 and best is not None and abs(0.5 * float(xo[i] + xo[i + 1])) < abs(best["cut1"])
            ):
                best_loo = loo_mse
                best = {
                    "op": "THRESHOLD_1D",
                    "s1": int(s),
                    "cut1": round(0.5 * float(xo[i] + xo[i + 1]), 5),
                    "cut_bracket": [round(float(xo[i]), 5), round(float(xo[i + 1]), 5)],
                    "m0": round(s0 / n0, 6),
                    "m1": round(s1_sum / n1, 6),
                    "train_mse": round((sse0 + sse1) / n, 6),
                    "loo_mse": round(loo_mse, 6),
                }
    return best, evals


def _fit_1d_linear_loo(X: np.ndarray, y: np.ndarray, target: int) -> Tuple[Optional[Dict[str, Any]], int]:
    n, width = X.shape
    if n < 6:
        return None, 0
    best: Optional[Dict[str, Any]] = None
    best_loo = float("inf")
    ones = np.ones(n, dtype=float)
    evals = 0
    for s in range(width):
        if s == target:
            continue
        evals += 1
        Phi = np.column_stack([ones, X[:, s]])
        A = Phi.T @ Phi + 0.01 * np.eye(2)
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue
        coef = Ainv @ (Phi.T @ y)
        res = y - Phi @ coef
        h = np.sum((Phi @ Ainv) * Phi, axis=1)
        loo_mse = float(np.mean((res / np.maximum(1.0 - h, 0.05)) ** 2))
        if loo_mse < best_loo:
            best_loo = loo_mse
            best = {
                "op": "LINEAR_1D",
                "s1": int(s),
                "b0": round(float(coef[0]), 6),
                "b1": round(float(coef[1]), 6),
                "train_mse": round(float(np.mean(res * res)), 6),
                "loo_mse": round(loo_mse, 6),
            }
    return best, evals


def _fit_2d_partition_loo(
    X: np.ndarray, y: np.ndarray, s1: int, s2: int, *, min_leaf: int = 2
) -> Tuple[Optional[Dict[str, Any]], int]:
    n = len(y)
    if n < 4 * min_leaf:
        return None, 0
    x1 = X[:, s1]
    x2 = X[:, s2]

    def _cand_cuts(v: np.ndarray) -> List[float]:
        qs = np.quantile(v, [0.30, 0.50, 0.70])
        raw = set([-0.32, 0.0, 0.32] + [round(float(q), 3) for q in qs])
        return sorted(raw, key=lambda c: (abs(c), c))

    cuts1 = _cand_cuts(x1)
    cuts2 = _cand_cuts(x2)
    best: Optional[Dict[str, Any]] = None
    best_loo = float("inf")
    evals = 0

    for c1 in cuts1:
        b1 = (x1 >= c1).astype(int)
        for c2 in cuts2:
            evals += 1
            b2 = (x2 >= c2).astype(int)
            q = (b1 << 1) | b2
            counts = [int(np.sum(q == k)) for k in range(4)]
            if min(counts) < min_leaf:
                continue
            leaves = []
            sse_tot = 0.0
            loo_tot = 0.0
            for k in range(4):
                yk = y[q == k]
                mk = float(np.mean(yk))
                leaves.append(round(mk, 6))
                ssek = float(np.sum((yk - mk) ** 2))
                sse_tot += ssek
                nk = counts[k]
                loo_tot += ssek * ((nk / (nk - 1.0)) ** 2) if nk > 1 else ssek * 4.0
            loo_mse = loo_tot / n
            if loo_mse < best_loo - 1e-9:
                best_loo = loo_mse
                best = {
                    "op": "PARTITION_2D",
                    "s1": int(s1),
                    "s2": int(s2),
                    "cut1": round(float(c1), 5),
                    "cut2": round(float(c2), 5),
                    "leaves": leaves,
                    "counts": counts,
                    "train_mse": round(sse_tot / n, 6),
                    "loo_mse": round(loo_mse, 6),
                }
    return best, evals


def _fit_2d_partition_param_only_loo(
    X: np.ndarray, y: np.ndarray, live_model: Dict[str, Any], *, min_leaf: int = 2
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Structure-preserving parameter refit for U_PARAM_ONLY: fixes (s1, s2) AND Boolean
    activation mask (which quadrants are active vs inactive), refitting only (cut1, cut2, v0, v1)."""
    n = len(y)
    if n < 4 * min_leaf or live_model.get("op") != "PARTITION_2D":
        return None, 0
    s1, s2 = int(live_model["s1"]), int(live_model["s2"])
    old_leaves = [float(v) for v in live_model["leaves"]]
    mid_val = 0.5 * (min(old_leaves) + max(old_leaves))
    mask = [1 if v >= mid_val else 0 for v in old_leaves]
    if len(set(mask)) < 2:
        return None, 0

    x1, x2 = X[:, s1], X[:, s2]

    def _cand_cuts(v: np.ndarray) -> List[float]:
        qs = np.quantile(v, [0.30, 0.50, 0.70])
        return sorted(set([-0.32, 0.0, 0.32] + [round(float(q), 3) for q in qs]), key=lambda c: (abs(c), c))

    best: Optional[Dict[str, Any]] = None
    best_loo = float("inf")
    evals = 0
    for c1 in _cand_cuts(x1):
        b1 = (x1 >= c1).astype(int)
        for c2 in _cand_cuts(x2):
            evals += 1
            b2 = (x2 >= c2).astype(int)
            q = (b1 << 1) | b2
            g = np.asarray([mask[int(qi)] for qi in q], dtype=int)
            n0, n1 = int(np.sum(g == 0)), int(np.sum(g == 1))
            if n0 < min_leaf or n1 < min_leaf:
                continue
            y0, y1 = y[g == 0], y[g == 1]
            m0, m1 = float(np.mean(y0)), float(np.mean(y1))
            sse0, sse1 = float(np.sum((y0 - m0) ** 2)), float(np.sum((y1 - m1) ** 2))
            loo = (sse0 * ((n0 / (n0 - 1.0)) ** 2) + sse1 * ((n1 / (n1 - 1.0)) ** 2)) / n
            if loo < best_loo - 1e-9:
                best_loo = loo
                leaves = [round(m1 if mask[k] == 1 else m0, 6) for k in range(4)]
                best = {
                    "op": "PARTITION_2D",
                    "s1": s1,
                    "s2": s2,
                    "cut1": round(float(c1), 5),
                    "cut2": round(float(c2), 5),
                    "leaves": leaves,
                    "train_mse": round((sse0 + sse1) / n, 6),
                    "loo_mse": round(loo, 6),
                }
    return best, evals


def _fit_2d_product_loo(X: np.ndarray, y: np.ndarray, s1: int, s2: int) -> Tuple[Optional[Dict[str, Any]], int]:
    n = len(y)
    if n < 10:
        return None, 0
    x1 = X[:, s1]
    x2 = X[:, s2]
    Phi = np.column_stack([np.ones(n, dtype=float), x1, x2, x1 * x2])
    A = Phi.T @ Phi + 0.02 * np.eye(4)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None, 1
    coef = Ainv @ (Phi.T @ y)
    res = y - Phi @ coef
    h = np.sum((Phi @ Ainv) * Phi, axis=1)
    loo_mse = float(np.mean((res / np.maximum(1.0 - h, 0.05)) ** 2))
    if abs(float(coef[3])) < 0.25:
        return None, 1
    return (
        {
            "op": "PRODUCT_2D",
            "s1": int(s1),
            "s2": int(s2),
            "cut1": 0.0,
            "cut2": 0.0,
            "coef": [round(float(v), 6) for v in coef],
            "train_mse": round(float(np.mean(res * res)), 6),
            "loo_mse": round(loo_mse, 6),
        },
        1,
    )


def choose_region_from_question(q: Dict[str, Any], width: int) -> Tuple[int, float]:
    """Select target side/quadrant/octant dynamically from competing_hypotheses or least-visited."""
    if q.get("target_quadrant_override") is not None:
        return int(q["target_quadrant_override"]), 0.0
    comp = q.get("competing_hypotheses")
    sensors = q["condition_sensors"]
    cuts = q["cuts"]
    visits = q.get("quadrant_visits", [0] * (1 << len(sensors)))

    if comp is None:
        n_reg = 1 << len(sensors)
        v = visits if len(visits) == n_reg else [0] * n_reg
        return int(min(range(n_reg), key=lambda idx: (v[idx], idx))), 0.0

    inc = comp["incumbent"]
    chal = comp["challenger"]
    k = len(sensors)
    n_reg = 1 << k
    v = visits if len(visits) == n_reg else [0] * n_reg
    best_r = 0
    best_sc = -1e9
    best_dis = 0.0
    for ridx in range(n_reg):
        probe = [0.0] * width
        for bit_pos in range(k):
            s_cur = int(sensors[bit_pos])
            c_cur = float(cuts[bit_pos])
            is_hi = bool(ridx & (1 << (k - 1 - bit_pos)))
            probe[s_cur] = c_cur + 0.55 if is_hi else c_cur - 0.55
        dis = abs(eval_model_delta(chal, probe) - eval_model_delta(inc, probe))
        sc = (dis + 0.025) / (1.0 + v[ridx])
        if sc > best_sc:
            best_sc = sc
            best_r = ridx
            best_dis = dis
    return int(best_r), round(best_dis, 5)


class UnifiedInquiryCore:
    """Single unified ProtoMind Core accumulating 1D discovery, 2D synthesis,
    selective counterexample revision, functional preservation, and goal planning."""

    LOCAL_CALIB_BAND = 0.22
    LOCAL_CALIB_MAX_SHIFT = 0.24
    LOCAL_CALIB_MAX_FULL_MSE = 0.028

    def __init__(
        self,
        width: int,
        actions: int,
        *,
        mode: str = "U_FULL",
        cutoff_strategy: str = "ADAPTIVE_BUDGET",
    ) -> None:
        if mode not in UNIFIED_MODES:
            raise ValueError(f"unknown mode: {mode}")
        if cutoff_strategy not in CUTOFF_STRATEGIES:
            raise ValueError(f"unknown cutoff_strategy: {cutoff_strategy}")
        self.width = int(width)
        self.actions = int(actions)
        self.mode = str(mode)
        self.cutoff_strategy = str(cutoff_strategy)

        # Behavior flags
        self.allow_2d = mode != "U_NO_2D_SYNTHESIS"
        self.enable_ce_detect = mode != "U_NO_STRUCTURAL_REVISION"
        self.enable_revision = mode != "U_NO_STRUCTURAL_REVISION"
        self.param_only = mode == "U_PARAM_ONLY"
        self.allow_qgen_reuse = mode != "U_QGEN_REUSE_OFF"
        self.allow_memory_reuse = mode != "U_NO_MEMORY_REUSE"

        # 1. Single shared numeric experience ledger (decay-agnostic!)
        self.dyn_n = [[0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sx = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sxx = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sxy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_syy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.transitions: Dict[int, List[Tuple[int, List[float], List[float]]]] = {a: [] for a in range(self.actions)}
        self.action_counts: List[int] = [0 for _ in range(self.actions)]

        # 2. Unified Relational Memory (KnowledgeRecord registry with Live / Hold / Snapshot tiers)
        self.memory: Dict[str, Dict[str, Any]] = {}
        self.locked_discovery: Dict[str, Dict[str, Any]] = {}
        self.claim_recent_errs: Dict[str, List[Tuple[int, float, bool]]] = {}
        self.claim_ce_start: Dict[str, int] = {}
        self.claim_reject_counts: Dict[str, int] = {}

        # Explicit error-budget & ID counters
        self.next_concept_num: int = 1
        self.next_rule_num: int = 1
        self.total_1d_locks_used: int = 0
        self.total_2d_locks_used: int = 0
        self.total_rev_locks_used: int = 0
        self.max_1d_locks: int = 10
        self.max_2d_locks: int = 16
        self.local_calibrations: int = 0

        # Audit traces
        self.lifecycle_trace: List[Dict[str, Any]] = []
        self.qgen_trace: List[Dict[str, Any]] = []
        self.compute_costs: Dict[str, int] = {
            "candidate_evaluations": 0,
            "model_fits_count": 0,
            "planning_steps": 0,
            "questions_generated": 0,
            "qgen_prior_law_refs": 0,
            "steering_actions_taken": 0,
            "prospective_samples_collected": 0,
            "false_or_rejected_locks": 0,
        }

        self._last_obs: Optional[List[float]] = None
        self._last_action: Optional[int] = None
        self._last_step: int = -1

    # -----------------------------------------------------------------
    # Checkpoint / Restore (Bit-Exact Determinism)
    # -----------------------------------------------------------------
    def checkpoint(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_M0,
            "width": self.width,
            "actions": self.actions,
            "mode": self.mode,
            "cutoff_strategy": self.cutoff_strategy,
            "dyn_n": copy.deepcopy(self.dyn_n),
            "dyn_sx": copy.deepcopy(self.dyn_sx),
            "dyn_sy": copy.deepcopy(self.dyn_sy),
            "dyn_sxx": copy.deepcopy(self.dyn_sxx),
            "dyn_sxy": copy.deepcopy(self.dyn_sxy),
            "dyn_syy": copy.deepcopy(self.dyn_syy),
            "transitions": {str(a): copy.deepcopy(rows) for a, rows in self.transitions.items()},
            "action_counts": list(self.action_counts),
            "memory": copy.deepcopy(self.memory),
            "locked_discovery": copy.deepcopy(self.locked_discovery),
            "claim_recent_errs": copy.deepcopy(self.claim_recent_errs),
            "claim_ce_start": copy.deepcopy(self.claim_ce_start),
            "claim_reject_counts": copy.deepcopy(self.claim_reject_counts),
            "next_concept_num": self.next_concept_num,
            "next_rule_num": self.next_rule_num,
            "total_1d_locks_used": self.total_1d_locks_used,
            "total_2d_locks_used": self.total_2d_locks_used,
            "total_rev_locks_used": self.total_rev_locks_used,
            "local_calibrations": self.local_calibrations,
            "lifecycle_trace": copy.deepcopy(self.lifecycle_trace),
            "compute_costs": copy.deepcopy(self.compute_costs),
            "_last_step": self._last_step,
        }

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "UnifiedInquiryCore":
        if ckpt.get("schema") != SCHEMA_M0:
            raise ValueError("checkpoint schema mismatch")
        c = cls(ckpt["width"], ckpt["actions"], mode=ckpt["mode"], cutoff_strategy=ckpt.get("cutoff_strategy", "ADAPTIVE_BUDGET"))
        for k in (
            "dyn_n", "dyn_sx", "dyn_sy", "dyn_sxx", "dyn_sxy", "dyn_syy",
            "action_counts", "memory", "locked_discovery", "claim_recent_errs",
            "claim_ce_start", "claim_reject_counts", "next_concept_num", "next_rule_num",
            "total_1d_locks_used", "total_2d_locks_used", "total_rev_locks_used",
            "local_calibrations", "lifecycle_trace", "compute_costs", "_last_step",
        ):
            setattr(c, k, copy.deepcopy(ckpt[k]))
        c.transitions = {int(a): copy.deepcopy(rows) for a, rows in ckpt["transitions"].items()}
        return c

    # -----------------------------------------------------------------
    # Memory Record Helpers (Live / Hold / Snapshot)
    # -----------------------------------------------------------------
    def active_live_model(self, cid: str) -> Optional[Dict[str, Any]]:
        rec = self.memory.get(cid)
        if rec is None or rec["status"] == "RETRACTED" or rec["live_model"] is None:
            return None
        return rec["live_model"]

    def _new_concept_id(self, a: int, t: int) -> str:
        cid = f"concept_a{a}_t{t}_{self.next_concept_num:04d}"
        self.next_concept_num += 1
        return cid

    def _new_rule_id(self) -> str:
        rid = f"rule_{self.next_rule_num:04d}"
        self.next_rule_num += 1
        return rid

    def _build_model_descriptor(self, model: Dict[str, Any], alpha: float) -> Dict[str, Any]:
        m = copy.deepcopy(model)
        m["decay_alpha"] = round(float(alpha), 6)
        m["human_prior_operator"] = m["op"]
        if m["op"] == "THRESHOLD_1D":
            m["core_determined_elements"] = {"sensor": m["s1"], "cut": m["cut1"], "m0": m["m0"], "m1": m["m1"]}
        elif m["op"] == "PARTITION_2D":
            m["core_determined_elements"] = {"sensors": [m["s1"], m["s2"]], "cuts": [m["cut1"], m["cut2"]], "leaves": list(m["leaves"])}
        elif m["op"] == "PRODUCT_2D":
            m["core_determined_elements"] = {"sensors": [m["s1"], m["s2"]], "coef": list(m["coef"])}
        return m

    def _commit_discovery_record(
        self,
        cid: str,
        a: int,
        t: int,
        model: Dict[str, Any],
        alpha: float,
        step: int,
        evidence: Dict[str, Any],
        provenance: str,
    ) -> Dict[str, Any]:
        desc = self._build_model_descriptor(model, alpha)
        rid = self._new_rule_id()
        if cid in self.memory:
            rec = self.memory[cid]
            if rec["live_model"] is not None:
                rec["snapshot_history"].append({
                    "rule_id": rec["rule_id"],
                    "revision_id": rec["revision_id"],
                    "retired_at_step": step,
                    "reason": "SUPERSEDED_BY_NEW_DISCOVERY",
                    "model": copy.deepcopy(rec["live_model"]),
                })
            parent_rev = rec["revision_id"]
            rec["revision_id"] = int(parent_rev) + 1
            rec["parent_revision"] = parent_rev
            rec["rule_id"] = rid
            rec["status"] = "APPROVED"
            rec["live_model"] = desc
            rec["hold_candidates"] = []
            rec["prospective_evidence"] = evidence
            rec["provenance"] = provenance
            rec["validity_scope"] = {"mode": "GLOBAL", "sensors": [desc["s1"]] if desc["op"] == "THRESHOLD_1D" else [desc["s1"], desc["s2"]]}
            rec["approval_step"] = step
        else:
            rec = {
                "concept_id": self._new_concept_id(a, t),
                "rule_id": rid,
                "claim": cid,
                "action": a,
                "target": t,
                "status": "APPROVED",
                "revision_id": 1,
                "parent_revision": None,
                "revision_kind": "INITIAL_DISCOVERY",
                "provenance": provenance,
                "human_prior_grammar": HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
                "validity_scope": {"mode": "GLOBAL", "sensors": [desc["s1"]] if desc["op"] == "THRESHOLD_1D" else [desc["s1"], desc["s2"]]},
                "depends_on": [],
                "live_model": desc,
                "hold_candidates": [],
                "snapshot_history": [],
                "prospective_evidence": evidence,
                "reuse_log": [],
                "approval_step": step,
            }
            self.memory[cid] = rec
        self.lifecycle_trace.append({
            "step": step, "claim": cid, "concept_id": rec["concept_id"],
            "rule_id": rid, "from": "LOCKED", "to": "APPROVED", "op": desc["op"],
        })
        return rec

    def _commit_revision_from_hold(
        self,
        cid: str,
        hold_cand: Dict[str, Any],
        refined_model: Dict[str, Any],
        alpha: float,
        step: int,
        evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        rec = self.memory[cid]
        prev_rev = int(rec["revision_id"])
        rec["snapshot_history"].append({
            "rule_id": rec["rule_id"],
            "revision_id": prev_rev,
            "retired_at_step": step,
            "reason": hold_cand["revision_kind"],
            "model": copy.deepcopy(rec["live_model"]),
        })
        desc = self._build_model_descriptor(refined_model, alpha)
        rid = self._new_rule_id()
        rec["rule_id"] = rid
        rec["parent_revision"] = prev_rev
        rec["revision_id"] = prev_rev + 1
        rec["revision_kind"] = hold_cand["revision_kind"]
        rec["status"] = "REVISED"
        rec["live_model"] = desc
        rec["hold_candidates"] = []
        rec["prospective_evidence"] = evidence
        rec["provenance"] = PROVENANCE_1D if desc["op"] == "THRESHOLD_1D" else PROVENANCE_2D
        rec["validity_scope"] = {"mode": "GLOBAL", "sensors": [desc["s1"]] if desc["op"] == "THRESHOLD_1D" else [desc["s1"], desc["s2"]]}
        rec["approval_step"] = step
        self.claim_recent_errs[cid] = []
        self.lifecycle_trace.append({
            "step": step, "claim": cid, "concept_id": rec["concept_id"],
            "rule_id": rid, "from": "CONTESTED", "to": "REVISED",
            "revision_id": rec["revision_id"], "revision_kind": hold_cand["revision_kind"], "op": desc["op"],
        })
        return rec

    # -----------------------------------------------------------------
    # Decay-Agnostic Dynamics & Learned Direct Steering
    # -----------------------------------------------------------------
    def _dyn_fit(self, a: int, j: int) -> Tuple[float, float, float]:
        n = self.dyn_n[a][j]
        if n == 0:
            return 0.80, 0.0, 0.0
        mx = self.dyn_sx[a][j] / n
        my = self.dyn_sy[a][j] / n
        if n < 3:
            return 0.80, my - 0.80 * mx, 0.0
        sxx = max(0.0, self.dyn_sxx[a][j] - n * mx * mx)
        sxy = self.dyn_sxy[a][j] - n * mx * my
        # Mild uninformative shrinkage only when sxx ~ 0; adapts freely to ANY true alpha in [0.5, 1.0]!
        alpha = 0.80 if sxx < 1e-6 else max(0.2, min(1.2, (sxy + 0.005 * 0.80) / (sxx + 0.005)))
        beta = my - alpha * mx
        sse = max(
            0.0,
            self.dyn_syy[a][j]
            + alpha * alpha * self.dyn_sxx[a][j]
            + n * beta * beta
            - 2.0 * alpha * self.dyn_sxy[a][j]
            - 2.0 * beta * self.dyn_sy[a][j]
            + 2.0 * alpha * beta * self.dyn_sx[a][j],
        )
        return alpha, beta, sse / max(1, n - 1)

    def _median_sensor_var(self, a: int) -> float:
        vs = sorted(self._dyn_fit(a, j)[2] for j in range(self.width))
        m = len(vs) // 2
        return vs[m] if len(vs) % 2 == 1 else 0.5 * (vs[m - 1] + vs[m])

    def is_noise_trap(self, a: int) -> bool:
        return self.action_counts[a] >= 3 and self._median_sensor_var(a) > 0.08

    def learned_steering_map(self) -> Dict[int, Dict[int, Tuple[int, float]]]:
        smap: Dict[int, Dict[int, Tuple[int, float]]] = {}
        for a in range(self.actions):
            if self.action_counts[a] < 2 or self.is_noise_trap(a):
                continue
            for j in range(self.width):
                _, beta, var = self._dyn_fit(a, j)
                if abs(beta) >= 0.45 and var < 0.05:
                    sgn = 1 if beta > 0.0 else -1
                    cur = smap.setdefault(j, {}).get(sgn)
                    if cur is None or abs(beta) > abs(cur[1]):
                        smap[j][sgn] = (a, beta)
        # Keep only true bidirectional steerable sensors (never mistake a single-action conditional law for steering!)
        bidir = {j: d for j, d in smap.items() if 1 in d and -1 in d}
        return bidir if bidir else smap

    def direct_controllable_sensors(self) -> List[int]:
        smap = self.learned_steering_map()
        both = [s for s, d in smap.items() if 1 in d and -1 in d]
        return sorted(both) if both else sorted(smap.keys())

    def _claim_xy(self, a: int, t: int, *, min_step: int = -1) -> Tuple[np.ndarray, np.ndarray, float]:
        rows = [r for r in self.transitions[a] if r[0] > min_step]
        if not rows:
            return np.zeros((0, self.width)), np.zeros(0), 0.80
        alpha, _, _ = self._dyn_fit(a, t)
        quiet_alphas = []
        for aa in range(self.actions):
            if self.action_counts[aa] >= 3 and not self.is_noise_trap(aa):
                al, be, vr = self._dyn_fit(aa, t)
                if abs(be) < 0.20 and vr < 0.015:
                    quiet_alphas.append(al)
        if quiet_alphas:
            quiet_alphas.sort()
            alpha = quiet_alphas[len(quiet_alphas) // 2]
        X = np.asarray([obs for _, obs, _ in rows], dtype=float)
        y = np.asarray([nxt[t] - alpha * obs[t] for _, obs, nxt in rows], dtype=float)
        return X, y, float(alpha)

    # -----------------------------------------------------------------
    # Unified Prediction API (Single path for ALL 1D + 2D knowledge!)
    # -----------------------------------------------------------------
    def predict_next_state(
        self,
        obs: Sequence[float],
        action: int,
        *,
        override_models: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        record_reuse_step: Optional[int] = None,
    ) -> List[float]:
        out: List[float] = []
        for j in range(self.width):
            cid = f"{action}:{j}"
            if override_models is not None and cid in override_models:
                model = override_models[cid]
            elif self.allow_memory_reuse:
                model = self.active_live_model(cid)
                if model is not None and record_reuse_step is not None and cid in self.memory:
                    self.memory[cid]["reuse_log"].append({"step": int(record_reuse_step), "context": "PLAN"})
            else:
                model = None

            if model is not None:
                alpha = float(model.get("decay_alpha", 0.80))
                val = alpha * float(obs[j]) + eval_model_delta(model, obs)
            else:
                alpha, beta, _ = self._dyn_fit(action, j)
                val = alpha * float(obs[j]) + beta
            out.append(max(-2.5, min(2.5, float(val))))
        return out

    def predict_delta(
        self,
        obs: Sequence[float],
        action: int,
        target: int,
        *,
        override_models: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    ) -> float:
        cid = f"{action}:{target}"
        if override_models is not None and cid in override_models:
            model = override_models[cid]
        elif self.allow_memory_reuse:
            model = self.active_live_model(cid)
        else:
            model = None
        if model is not None:
            return eval_model_delta(model, obs)
        _, beta, _ = self._dyn_fit(action, target)
        return float(beta)

    # -----------------------------------------------------------------
    # 4-Way Counterexample Detection & Local Cut Calibration
    # -----------------------------------------------------------------
    def _try_local_cut_calibration(self, cid: str, rec: Dict[str, Any], step: int, obs: Sequence[float], a: int, nxt: Sequence[float]) -> bool:
        live = rec["live_model"]
        if live is None or live["op"] not in ("THRESHOLD_1D", "PARTITION_2D"):
            return False
        t = int(rec["target"])
        X, y, alpha = self._claim_xy(a, t, min_step=-1)
        if len(y) < 10:
            return False
        X_all = np.vstack([X, np.asarray([obs], dtype=float)])
        y_all = np.append(y, float(nxt[t]) - alpha * float(obs[t]))

        if live["op"] == "THRESHOLD_1D":
            refit, ev = _fit_1d_threshold_loo(X_all, y_all, t, restrict_sensor=int(live["s1"]))
            self.compute_costs["candidate_evaluations"] += ev
            if refit is None or abs(refit["cut1"] - float(live["cut1"])) > self.LOCAL_CALIB_MAX_SHIFT:
                return False
        else:
            refit, ev = _fit_2d_partition_loo(X_all, y_all, int(live["s1"]), int(live["s2"]), min_leaf=2)
            self.compute_costs["candidate_evaluations"] += ev
            if (
                refit is None
                or abs(refit["cut1"] - float(live["cut1"])) > self.LOCAL_CALIB_MAX_SHIFT
                or abs(refit["cut2"] - float(live["cut2"])) > self.LOCAL_CALIB_MAX_SHIFT
            ):
                return False

        preds = np.asarray([eval_model_delta(refit, x) for x in X_all], dtype=float)
        errs = (y_all - preds) ** 2
        if float(np.mean(errs)) < self.LOCAL_CALIB_MAX_FULL_MSE and float(np.max(errs[-3:])) < 0.08:
            rec["live_model"] = self._build_model_descriptor(refit, alpha)
            self.local_calibrations += 1
            return True
        return False

    def _check_counterexamples(self, step: int, obs: Sequence[float], a: int, nxt: Sequence[float]) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []
        if not self.enable_ce_detect:
            return updates

        for cid, rec in list(self.memory.items()):
            if rec["action"] != a or rec["status"] == "RETRACTED" or rec["live_model"] is None:
                continue
            live = rec["live_model"]
            t = int(rec["target"])
            alpha = float(live.get("decay_alpha", 0.80))
            y_true = float(nxt[t]) - alpha * float(obs[t])
            pred = eval_model_delta(live, obs)
            err_sq = (y_true - pred) ** 2

            near_boundary = abs(float(nxt[t])) >= 2.40
            if live["op"] == "THRESHOLD_1D":
                if abs(obs[live["s1"]] - live["cut1"]) < self.LOCAL_CALIB_BAND:
                    near_boundary = True
            elif live["op"] == "PARTITION_2D":
                if abs(obs[live["s1"]] - live["cut1"]) < self.LOCAL_CALIB_BAND or abs(obs[live["s2"]] - live["cut2"]) < self.LOCAL_CALIB_BAND:
                    near_boundary = True

            # Selective local calibration when error is inside cut band with zero regime conflict!
            if err_sq >= 0.14 and near_boundary and rec["status"] in ("APPROVED", "REVISED", "RESTORED"):
                if self._try_local_cut_calibration(cid, rec, step, obs, a, nxt):
                    err_sq = 0.0

            hist = self.claim_recent_errs.setdefault(cid, [])
            hist.append((step, round(err_sq, 6), near_boundary))
            if len(hist) > 12:
                del hist[:-12]

            if rec["status"] in ("APPROVED", "REVISED", "RESTORED"):
                if self.cutoff_strategy == "LOCAL_CALIB_ONLY":
                    continue
                recent8 = hist[-8:]
                deep_bad = [h for h in recent8 if h[1] >= 0.22 and not h[2]]
                any_bad = [h for h in recent8 if h[1] >= 0.14]
                if len(deep_bad) >= 2 or len(any_bad) >= 4:
                    first_bad = (deep_bad[0][0] if deep_bad else any_bad[0][0]) - 1
                    prev_st = rec["status"]
                    rec["status"] = "CONTESTED"
                    rec["validity_scope"]["mode"] = "CONTESTED_PARTIAL"
                    self.claim_ce_start[cid] = first_bad
                    self.lifecycle_trace.append({
                        "step": step, "claim": cid, "concept_id": rec["concept_id"],
                        "from": prev_st, "to": "CONTESTED", "ce_start_step": first_bad,
                    })
                    updates.append({"event": "CONTESTED", "claim": cid, "step": step})

            elif rec["status"] == "CONTESTED" and not rec["hold_candidates"]:
                ce_st = self.claim_ce_start.get(cid, step - 10)
                post_errs = [e for st_i, e, _ in hist if st_i > ce_st]
                if len(post_errs) >= 10 and (sum(post_errs[-10:]) / 10.0) < 0.045:
                    rec["status"] = "RESTORED"
                    rec["validity_scope"]["mode"] = "GLOBAL"
                    self.claim_ce_start.pop(cid, None)
                    self.lifecycle_trace.append({
                        "step": step, "claim": cid, "concept_id": rec["concept_id"],
                        "from": "CONTESTED", "to": "RESTORED",
                    })
                    updates.append({"event": "RESTORED", "claim": cid, "step": step})

        return updates

    # -----------------------------------------------------------------
    # Claim Priority Scanner, Candidate Synthesis & Hold Revision Locking
    # -----------------------------------------------------------------
    def _candidate_claims_by_priority(self) -> List[Tuple[float, int, int, str]]:
        ranked: List[Tuple[float, int, int, str]] = []
        smap = self.learned_steering_map()
        direct_actions = {pair[0] for d in smap.values() for pair in d.values()}
        direct_set = set(self.direct_controllable_sensors())

        for a in range(self.actions):
            if self.action_counts[a] < 3 or self.is_noise_trap(a):
                continue
            med_v = self._median_sensor_var(a)
            added_for_action = False
            best_unknown_t: Optional[Tuple[float, int]] = None
            for t in range(self.width):
                cid = f"{a}:{t}"
                if cid in self.memory:
                    rec = self.memory[cid]
                    if rec["status"] == "CONTESTED" and self.enable_revision:
                        ranked.append((500.0, a, t, "CONTESTED"))
                        added_for_action = True
                    elif rec["status"] in ("APPROVED", "REVISED", "RESTORED") and rec["live_model"] is not None:
                        if rec["live_model"]["op"] == "THRESHOLD_1D" and self.allow_2d:
                            X_c, y_c, _ = self._claim_xy(a, t)
                            if len(y_c) >= 12:
                                pr = np.asarray([eval_model_delta(rec["live_model"], x) for x in X_c], dtype=float)
                                if float(np.mean((y_c - pr) ** 2)) >= 0.045:
                                    ranked.append((45.0, a, t, "UPGRADE_1D_TO_2D"))
                                    added_for_action = True
                    continue
                if self.claim_reject_counts.get(cid, 0) >= 6:
                    continue
                _, beta, var = self._dyn_fit(a, t)
                if var < 0.020:
                    if a not in direct_actions and t not in direct_set and self.action_counts[a] < 18:
                        if best_unknown_t is None or (var + abs(beta)) > best_unknown_t[0]:
                            best_unknown_t = (var + abs(beta), t)
                    if (abs(beta) >= 0.04 or var >= 0.003) and med_v < 0.018 and t not in direct_set:
                        X_c, _, _ = self._claim_xy(a, t)
                        d_elig = [s for s in sorted(direct_set) if s != t]
                        if len(d_elig) >= 2 and len(X_c) < 22:
                            s0, s1 = d_elig[0], d_elig[1]
                            qc = [0, 0, 0, 0]
                            for row in X_c:
                                qc[_quad_index(row, s0, 0.0, s1, 0.0)] += 1
                            if min(qc) < 2:
                                ranked.append((22.0 + abs(beta), a, t, "UNEXPLAINED_VAR"))
                                added_for_action = True
                                continue
                    continue
                selectivity = var / max(med_v, 0.002)
                if selectivity >= 3.0 or var >= 0.05:
                    ranked.append((var * min(selectivity, 10.0), a, t, "UNEXPLAINED_VAR"))
                    added_for_action = True
            if not added_for_action and best_unknown_t is not None and med_v < 0.018:
                ranked.append((16.0 + best_unknown_t[0], a, best_unknown_t[1], "UNEXPLAINED_VAR"))

        ranked.sort(key=lambda z: (-z[0], z[1], z[2]))
        return ranked

    def _fit_best_2d(
        self, X: np.ndarray, y: np.ndarray, target: int, *, restrict_model: Optional[Dict[str, Any]] = None, min_leaf: int = 2
    ) -> Optional[Dict[str, Any]]:
        if restrict_model is not None:
            if restrict_model["op"] not in ("PARTITION_2D", "PRODUCT_2D"):
                return None
            s1, s2 = int(restrict_model["s1"]), int(restrict_model["s2"])
            if restrict_model["op"] == "PARTITION_2D":
                if self.param_only:
                    c, ev = _fit_2d_partition_param_only_loo(X, y, restrict_model, min_leaf=min_leaf)
                else:
                    c, ev = _fit_2d_partition_loo(X, y, s1, s2, min_leaf=min_leaf)
            else:
                c, ev = _fit_2d_product_loo(X, y, s1, s2)
            self.compute_costs["candidate_evaluations"] += ev
            return c

        best_2d: Optional[Dict[str, Any]] = None
        best_loo = float("inf")
        cand_s = [s for s in range(self.width) if s != target]
        for i in range(len(cand_s)):
            for j in range(i + 1, len(cand_s)):
                s1, s2 = cand_s[i], cand_s[j]
                p2, ep = _fit_2d_partition_loo(X, y, s1, s2, min_leaf=min_leaf)
                m2, em = _fit_2d_product_loo(X, y, s1, s2)
                self.compute_costs["candidate_evaluations"] += ep + em
                for c in (p2, m2):
                    if c is not None and c["loo_mse"] < best_loo:
                        best_loo = c["loo_mse"]
                        best_2d = c
        return best_2d

    def _maybe_propose_and_lock(self, step: int) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []
        ranked = self._candidate_claims_by_priority()
        if not ranked:
            return updates

        for _, a, t, reason in ranked[:3]:
            cid = f"{a}:{t}"

            # --- Case A: CONTESTED record -> lock revision candidate into HOLD (NEVER overwrites Live!) ---
            if reason == "CONTESTED" and cid in self.memory:
                rec = self.memory[cid]
                if rec["hold_candidates"] or rec["live_model"] is None:
                    continue
                live = rec["live_model"]
                ce_st = self.claim_ce_start.get(cid, step - 20)
                X, y, alpha = self._claim_xy(a, t, min_step=ce_st)
                if len(y) < 10:
                    continue
                self.compute_costs["model_fits_count"] += 1
                live_preds = np.asarray([eval_model_delta(live, x) for x in X], dtype=float)
                live_post_mse = float(np.mean((y - live_preds) ** 2))
                if live_post_mse < 0.05:
                    continue

                cand: Optional[Dict[str, Any]] = None
                rev_kind = "PARAM_REFIT"
                if live["op"] == "THRESHOLD_1D":
                    c_param, evp = _fit_1d_threshold_loo(X, y, t, restrict_sensor=int(live["s1"]))
                    self.compute_costs["candidate_evaluations"] += evp
                    if self.param_only:
                        cand = c_param
                        rev_kind = "PARAM_REFIT_1D"
                    else:
                        c_struct, evs = _fit_1d_threshold_loo(X, y, t, restrict_sensor=None)
                        self.compute_costs["candidate_evaluations"] += evs
                        c_2d = self._fit_best_2d(X, y, t, restrict_model=None, min_leaf=2) if (self.allow_2d and len(y) >= 14) else None
                        best_all = c_struct
                        rk = "STRUCTURAL_SENSOR_1D" if (c_struct is not None and c_struct["s1"] != live["s1"]) else "PARAM_REFIT_1D"
                        if c_2d is not None and (best_all is None or c_2d["loo_mse"] < 0.60 * best_all["loo_mse"]):
                            best_all = c_2d
                            rk = "STRUCTURAL_UPGRADE_2D"
                        if c_param is not None and (best_all is None or c_param["loo_mse"] <= best_all["loo_mse"] + 0.015):
                            cand = c_param
                            rev_kind = "PARAM_REFIT_1D"
                        else:
                            cand = best_all
                            rev_kind = rk
                else:
                    if len(y) < 12:
                        continue
                    c_param = self._fit_best_2d(X, y, t, restrict_model=live, min_leaf=2)
                    if self.param_only:
                        cand = c_param
                        rev_kind = "PARAM_REFIT_2D"
                    else:
                        c_struct = self._fit_best_2d(X, y, t, restrict_model=None, min_leaf=2)
                        if c_param is not None and (c_struct is None or c_param["loo_mse"] <= c_struct["loo_mse"] + 0.015):
                            cand = c_param
                            rev_kind = "PARAM_REFIT_2D"
                        else:
                            cand = c_struct
                            rev_kind = "STRUCTURAL_REPLACE_2D"

                if cand is not None and cand["loo_mse"] < 0.50 * live_post_mse and (live_post_mse - cand["loo_mse"]) >= 0.05:
                    self.total_rev_locks_used += 1
                    hold_obj = {
                        "kind": "HOLD_REVISION",
                        "revision_kind": rev_kind,
                        "claim": cid,
                        "action": a,
                        "target": t,
                        "decay_alpha": round(alpha, 6),
                        "lock_step": step,
                        "baseline": copy.deepcopy(live),
                        "candidate": copy.deepcopy(cand),
                        "prospective_diffs": [],
                        "prospective_base_sq": [],
                        "prospective_cand_sq": [],
                        "prospective_visits": [0] * (2 if cand["op"] == "THRESHOLD_1D" else 4),
                        "prospective_octants": [0] * 8,
                        "prospective_total_seen": 0,
                    }
                    rec["hold_candidates"].append(hold_obj)
                    self.lifecycle_trace.append({
                        "step": step, "claim": cid, "concept_id": rec["concept_id"],
                        "from": "CONTESTED", "to": "HOLD_LOCKED", "revision_kind": rev_kind, "op": cand["op"],
                    })
                    updates.append({"event": "HOLD_LOCKED_REVISION", "claim": cid, "step": step, "rev_kind": rev_kind, "op": cand["op"]})
                elif len(y) >= 34 and live_post_mse >= 0.25 and self.claim_reject_counts.get(f"rev:{cid}", 0) >= 2:
                    rec["snapshot_history"].append({
                        "rule_id": rec["rule_id"], "revision_id": rec["revision_id"],
                        "retired_at_step": step, "reason": "RETRACTED_NO_REPLACEMENT", "model": copy.deepcopy(rec["live_model"]),
                    })
                    rec["status"] = "RETRACTED"
                    rec["live_model"] = None
                    rec["validity_scope"]["mode"] = "RETRACTED"
                    self.lifecycle_trace.append({
                        "step": step, "claim": cid, "concept_id": rec["concept_id"],
                        "from": "CONTESTED", "to": "RETRACTED",
                    })
                    updates.append({"event": "RETRACTED", "claim": cid, "step": step})
                continue

            # --- Case B: Fresh discovery (1D or 2D) or 1D->2D upgrade ---
            if cid in self.locked_discovery:
                continue
            X, y, alpha = self._claim_xy(a, t, min_step=-1)
            n = len(y)
            if n < 10:
                continue
            self.compute_costs["model_fits_count"] += 1
            const_mean = float(np.mean(y))
            const_mse = float(np.mean((y - const_mean) ** 2))
            if const_mse < 0.020:
                continue

            best_1d_step, ev1 = _fit_1d_threshold_loo(X, y, t)
            best_1d_lin, ev2 = _fit_1d_linear_loo(X, y, t)
            self.compute_costs["candidate_evaluations"] += ev1 + ev2

            best_1d = best_1d_step
            if best_1d_lin is not None and (best_1d is None or best_1d_lin["loo_mse"] < best_1d["loo_mse"]):
                best_1d = best_1d_lin
            inc_1d = best_1d if (best_1d is not None and best_1d["loo_mse"] < const_mse) else {
                "op": "CONSTANT", "mean": round(const_mean, 6), "loo_mse": round(const_mse, 6),
            }
            base_1d_loo = float(inc_1d["loo_mse"])
            has_live_1d = cid in self.memory and self.memory[cid]["live_model"] is not None and self.memory[cid]["live_model"]["op"] == "THRESHOLD_1D"

            # Clean 1D law (e.g., Law A!) -> lock 1D discovery
            if (
                not has_live_1d
                and cid not in self.memory
                and best_1d_step is not None
                and best_1d_step["loo_mse"] < 0.25 * const_mse
                and best_1d_step["loo_mse"] < 0.032
                and self.total_1d_locks_used < self.max_1d_locks
            ):
                self.total_1d_locks_used += 1
                self.locked_discovery[cid] = {
                    "kind": "1D",
                    "claim": cid,
                    "action": a,
                    "target": t,
                    "decay_alpha": round(alpha, 6),
                    "lock_step": step,
                    "baseline": {"op": "CONSTANT", "mean": round(const_mean, 6)},
                    "candidate": copy.deepcopy(best_1d_step),
                    "prospective_y_lo": [],
                    "prospective_y_hi": [],
                    "prospective_cand_all_sq": [],
                    "prospective_sides": [0, 0],
                    "prospective_total_seen": 0,
                }
                self.lifecycle_trace.append({"step": step, "claim": cid, "from": "PROPOSED", "to": "LOCKED", "op": "THRESHOLD_1D"})
                updates.append({"event": "LOCKED_1D", "claim": cid, "step": step})
                continue

            if not self.allow_2d:
                if (
                    not has_live_1d
                    and cid not in self.memory
                    and best_1d_step is not None
                    and best_1d_step["loo_mse"] < 0.72 * const_mse
                    and (const_mse - best_1d_step["loo_mse"]) >= 0.025
                    and self.total_1d_locks_used < self.max_1d_locks
                ):
                    self.total_1d_locks_used += 1
                    self.locked_discovery[cid] = {
                        "kind": "1D", "claim": cid, "action": a, "target": t,
                        "decay_alpha": round(alpha, 6), "lock_step": step,
                        "baseline": {"op": "CONSTANT", "mean": round(const_mean, 6)},
                        "candidate": copy.deepcopy(best_1d_step),
                        "prospective_y_lo": [], "prospective_y_hi": [],
                        "prospective_cand_all_sq": [], "prospective_sides": [0, 0],
                        "prospective_total_seen": 0,
                    }
                    self.lifecycle_trace.append({"step": step, "claim": cid, "from": "PROPOSED", "to": "LOCKED", "op": "THRESHOLD_1D"})
                    updates.append({"event": "LOCKED_1D", "claim": cid, "step": step})
                continue

            # 2D residual synthesis when 1D leaves substantial unexplained error!
            if n < 14 or base_1d_loo < 0.020 or self.total_2d_locks_used >= self.max_2d_locks:
                continue
            best_2d = self._fit_best_2d(X, y, t, restrict_model=None, min_leaf=2)
            if best_2d is not None and best_2d["loo_mse"] < 0.62 * base_1d_loo and (base_1d_loo - best_2d["loo_mse"]) >= 0.030:
                self.total_2d_locks_used += 1
                self.locked_discovery[cid] = {
                    "kind": "2D",
                    "claim": cid,
                    "action": a,
                    "target": t,
                    "decay_alpha": round(alpha, 6),
                    "lock_step": step,
                    "baseline": copy.deepcopy(inc_1d),
                    "candidate": copy.deepcopy(best_2d),
                    "prospective_diffs": [],
                    "prospective_base_sq": [],
                    "prospective_cand_sq": [],
                    "prospective_quads": [0, 0, 0, 0],
                    "prospective_total_seen": 0,
                }
                self.lifecycle_trace.append({"step": step, "claim": cid, "from": "PROPOSED", "to": "LOCKED", "op": best_2d["op"]})
                updates.append({"event": "LOCKED_2D", "claim": cid, "step": step, "op": best_2d["op"]})

        return updates

    def _refine_model_in_place(self, model: Dict[str, Any], a: int, t: int, *, min_step: int = -1) -> Dict[str, Any]:
        X, y, alpha = self._claim_xy(a, t, min_step=min_step)
        if len(y) < 10:
            return model
        out = copy.deepcopy(model)
        if out["op"] == "THRESHOLD_1D":
            refit, _ = _fit_1d_threshold_loo(X, y, t, restrict_sensor=int(out["s1"]))
            if refit is not None:
                out.update(refit)
        elif out["op"] == "PARTITION_2D":
            if self.param_only and min_step >= 0:
                refit, _ = _fit_2d_partition_param_only_loo(X, y, out, min_leaf=2)
            else:
                refit, _ = _fit_2d_partition_loo(X, y, int(out["s1"]), int(out["s2"]), min_leaf=2)
            if refit is not None:
                out.update(refit)
        elif out["op"] == "PRODUCT_2D":
            refit, _ = _fit_2d_product_loo(X, y, int(out["s1"]), int(out["s2"]))
            if refit is not None:
                out.update(refit)
        out["decay_alpha"] = round(alpha, 6)
        return out

    # -----------------------------------------------------------------
    # Prospective Verification (Discovery Locks + Hold Revision Pool)
    # -----------------------------------------------------------------
    def _update_prospective(self, step: int, obs: Sequence[float], a: int, nxt: Sequence[float]) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []

        # 1. Discovery locks (PROPOSED -> LOCKED -> APPROVED)
        rm_disc: List[str] = []
        for cid, lock in list(self.locked_discovery.items()):
            if lock["action"] != a or step <= lock["lock_step"]:
                continue
            t = int(lock["target"])
            alpha = float(lock["decay_alpha"])
            y_true = float(nxt[t]) - alpha * float(obs[t])
            base_pred = eval_model_delta(lock["baseline"], obs)
            cand_pred = eval_model_delta(lock["candidate"], obs)

            lock["prospective_total_seen"] += 1
            self.compute_costs["prospective_samples_collected"] += 1
            base_sq = (y_true - base_pred) ** 2
            cand_sq = (y_true - cand_pred) ** 2

            if lock["kind"] == "1D":
                side = 1 if obs[lock["candidate"]["s1"]] >= lock["candidate"]["cut1"] else 0
                lock["prospective_sides"][side] += 1
                (lock["prospective_y_hi"] if side == 1 else lock["prospective_y_lo"]).append(round(y_true, 6))
                lock["prospective_cand_all_sq"].append(round(cand_sq, 6))
                n_pairs = min(len(lock["prospective_y_lo"]), len(lock["prospective_y_hi"]))
                sgn = 1.0 if lock["candidate"]["m1"] >= lock["candidate"]["m0"] else -1.0
                if n_pairs >= 5:
                    ws = [sgn * (lock["prospective_y_hi"][k] - lock["prospective_y_lo"][k]) for k in range(n_pairs)]
                    et = group_invariant_t_evalue(ws, tau=0.8)
                    gap = max(0.25, abs(lock["candidate"]["m1"] - lock["candidate"]["m0"]))
                    ed = delapena_evalue(ws, scale=gap)
                    all_y = lock["prospective_y_lo"] + lock["prospective_y_hi"]
                    my_p = sum(all_y) / len(all_y)
                    p_var = sum((v - my_p) ** 2 for v in all_y) / len(all_y)
                    p_cand_mse = sum(lock["prospective_cand_all_sq"]) / len(lock["prospective_cand_all_sq"])
                    if et >= 1600.0 and ed >= 20.0 and p_var > 1e-6 and p_cand_mse < 0.55 * p_var and p_cand_mse < 0.16:
                        refined = self._refine_model_in_place(lock["candidate"], a, t, min_step=-1)
                        self._commit_discovery_record(
                            cid, a, t, refined, float(refined.get("decay_alpha", alpha)), step,
                            {"n_pairs": n_pairs, "e_val_t": round(et, 3), "e_val_dp": round(ed, 3), "cand_mse": round(p_cand_mse, 6)},
                            PROVENANCE_1D,
                        )
                        rm_disc.append(cid)
                        updates.append({"event": "APPROVED_1D", "claim": cid, "step": step})
                        continue
                if lock["prospective_total_seen"] >= 28 or (
                    n_pairs >= 5 and sum(sgn * (lock["prospective_y_hi"][k] - lock["prospective_y_lo"][k]) for k in range(n_pairs)) <= 0.0
                ):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.compute_costs["false_or_rejected_locks"] += 1
                    rm_disc.append(cid)
                    updates.append({"event": "REJECTED_1D", "claim": cid, "step": step})
            else:
                cand = lock["candidate"]
                q = _quad_index(obs, cand["s1"], cand["cut1"], cand["s2"], cand["cut2"])
                lock["prospective_quads"][q] += 1
                if abs(cand_pred - base_pred) >= 0.10:
                    diff = base_sq - cand_sq - 0.025
                    lock["prospective_diffs"].append(round(diff, 6))
                    lock["prospective_base_sq"].append(round(base_sq, 6))
                    lock["prospective_cand_sq"].append(round(cand_sq, 6))
                m = len(lock["prospective_diffs"])
                quads_cov = sum(1 for c in lock["prospective_quads"] if c >= 1)
                if m >= 10 and quads_cov >= 2:
                    et = group_invariant_t_evalue(lock["prospective_diffs"], tau=0.8)
                    ed = delapena_evalue(lock["prospective_diffs"], scale=0.25)
                    p_base = sum(lock["prospective_base_sq"]) / m
                    p_cand = sum(lock["prospective_cand_sq"]) / m
                    if et >= 2400.0 and ed >= 25.0 and p_cand < 0.40 * p_base and p_cand < 0.16:
                        refined = self._refine_model_in_place(cand, a, t, min_step=-1)
                        self._commit_discovery_record(
                            cid, a, t, refined, float(refined.get("decay_alpha", alpha)), step,
                            {"n_prospective": m, "e_val_t": round(et, 3), "e_val_dp": round(ed, 3), "base_mse": round(p_base, 6), "cand_mse": round(p_cand, 6)},
                            PROVENANCE_2D,
                        )
                        rm_disc.append(cid)
                        updates.append({"event": "APPROVED_2D", "claim": cid, "step": step, "op": refined["op"]})
                        continue
                if lock["prospective_total_seen"] >= 32 or (m >= 10 and sum(lock["prospective_diffs"]) <= 0.0):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.compute_costs["false_or_rejected_locks"] += 1
                    rm_disc.append(cid)
                    updates.append({"event": "REJECTED_2D", "claim": cid, "step": step})

        for cid in rm_disc:
            self.locked_discovery.pop(cid, None)

        # 2. Hold revision candidates (CONTESTED -> REVISED without premature overwrite of Live!)
        for cid, rec in list(self.memory.items()):
            if rec["action"] != a or not rec["hold_candidates"]:
                continue
            kept_hold = []
            revised_now = False
            for hold in rec["hold_candidates"]:
                if step <= hold["lock_step"]:
                    kept_hold.append(hold)
                    continue
                t = int(hold["target"])
                alpha = float(hold["decay_alpha"])
                y_true = float(nxt[t]) - alpha * float(obs[t])
                base_pred = eval_model_delta(hold["baseline"], obs)
                cand_pred = eval_model_delta(hold["candidate"], obs)
                base_sq = (y_true - base_pred) ** 2
                cand_sq = (y_true - cand_pred) ** 2
                hold["prospective_total_seen"] += 1
                self.compute_costs["prospective_samples_collected"] += 1

                cand = hold["candidate"]
                base = hold["baseline"]
                if cand["op"] == "THRESHOLD_1D":
                    v_idx = 1 if obs[cand["s1"]] >= cand["cut1"] else 0
                else:
                    v_idx = _quad_index(obs, cand["s1"], cand["cut1"], cand["s2"], cand["cut2"])
                hold["prospective_visits"][v_idx] += 1

                if abs(cand_pred - base_pred) >= 0.12:
                    diff = base_sq - cand_sq - 0.030
                    hold["prospective_diffs"].append(round(diff, 6))
                    hold["prospective_base_sq"].append(round(base_sq, 6))
                    hold["prospective_cand_sq"].append(round(cand_sq, 6))

                m = len(hold["prospective_diffs"])
                min_m = 6 if self.cutoff_strategy == "FULL_STRUCTURAL" else 8
                max_seen = 34 if self.cutoff_strategy == "ADAPTIVE_BUDGET" else 26
                if m >= min_m:
                    ed = delapena_evalue(hold["prospective_diffs"], scale=0.30)
                    p_base = sum(hold["prospective_base_sq"]) / m
                    p_cand = sum(hold["prospective_cand_sq"]) / m
                    mean_gain = p_base - p_cand

                    pass_gate = False
                    if self.cutoff_strategy == "FULL_STRUCTURAL":
                        pass_gate = ed >= 15.0 and p_cand < 0.42 * p_base and mean_gain >= 0.06
                    elif self.cutoff_strategy == "CONSERVATIVE_PAIRED":
                        strict_wins = sum(1 for bs, cs in zip(hold["prospective_base_sq"], hold["prospective_cand_sq"]) if bs > cs + 0.14)
                        pass_gate = ed >= 30.0 and mean_gain >= 0.16 and strict_wins >= max(4, m // 2) and p_cand < 0.30 * p_base
                    elif self.cutoff_strategy == "POWER_CONDITIONED_HOLD":
                        arr = np.asarray(hold["prospective_diffs"], dtype=float)
                        sd = max(float(np.std(arr, ddof=1)), 0.05) if m > 1 else 1.0
                        t_stat = float(np.mean(arr)) * (m ** 0.5) / sd
                        pass_gate = ed >= 25.0 and t_stat >= 3.5 and p_cand < 0.35 * p_base and mean_gain >= 0.08
                    else:
                        # ADAPTIVE_BUDGET (default in U_FULL)
                        pass_gate = ed >= 20.0 and p_cand < 0.38 * p_base and mean_gain >= 0.08 and p_cand < 0.22

                    if pass_gate:
                        ce_st = self.claim_ce_start.get(cid, hold["lock_step"] - 20)
                        refined = self._refine_model_in_place(cand, a, t, min_step=ce_st)
                        self._commit_revision_from_hold(
                            cid, hold, refined, float(refined.get("decay_alpha", alpha)), step,
                            {"n_prospective": m, "e_val_dp": round(ed, 3), "base_mse": round(p_base, 6), "cand_mse": round(p_cand, 6), "mean_gain": round(mean_gain, 6)},
                        )
                        updates.append({"event": "REVISED", "claim": cid, "step": step, "revision_kind": hold["revision_kind"], "op": refined["op"]})
                        revised_now = True
                        break

                # Adaptive extension: if trending strongly positive under ADAPTIVE_BUDGET, allow up to max_seen
                trending_neg = m >= 8 and sum(hold["prospective_diffs"]) <= 0.0
                if hold["prospective_total_seen"] >= max_seen or trending_neg:
                    self.claim_reject_counts[f"rev:{cid}"] = self.claim_reject_counts.get(f"rev:{cid}", 0) + 1
                    self.compute_costs["false_or_rejected_locks"] += 1
                    updates.append({"event": "REJECTED_HOLD_REVISION", "claim": cid, "step": step})
                else:
                    kept_hold.append(hold)
            if not revised_now:
                rec["hold_candidates"] = kept_hold

        return updates

    # -----------------------------------------------------------------
    # Unified Question Generation & Active Steering
    # -----------------------------------------------------------------
    def _build_question_candidates(self, obs: Sequence[float], step: int) -> List[Dict[str, Any]]:
        cands: List[Dict[str, Any]] = []
        direct_ctrl = self.direct_controllable_sensors()

        # Priority 1: Hold revision discrimination (highest priority -> fast recovery without starving!)
        for cid, rec in sorted(self.memory.items()):
            for hold in rec["hold_candidates"]:
                a, t = int(hold["action"]), int(hold["target"])
                cand = hold["candidate"]
                base = hold["baseline"]
                cut_band: Optional[List[Optional[Tuple[float, float]]]] = None
                if cand["op"] == "THRESHOLD_1D":
                    s1, c1 = int(cand["s1"]), float(cand["cut1"])
                    cond_s = [s1]
                    cond_c = [round(c1, 4)]
                    visits = list(hold["prospective_visits"])
                    t_margin = 0.35
                    if base["op"] == "THRESHOLD_1D" and int(base["s1"]) != s1:
                        # 1D sensor swap: steer BOTH old and new sensor into peak disagreement!
                        bs1, bc1 = int(base["s1"]), float(base["cut1"])
                        u2 = sorted({s1, bs1})
                        cm = {bs1: bc1, s1: c1}
                        cond_s = u2
                        cond_c = [round(cm[s], 4) for s in u2]
                        visits = [0, 0, 0, 0]
                    elif base["op"] == "THRESHOLD_1D" and int(base["s1"]) == s1 and self.cutoff_strategy != "CONSERVATIVE_PAIRED":
                        bc1 = float(base["cut1"])
                        # Pure 1D cutoff shift: outer sides agree, disagreement lives strictly between bc1 and c1!
                        pr_lo = [0.0] * self.width
                        pr_hi = [0.0] * self.width
                        pr_lo[s1] = -0.85
                        pr_hi[s1] = 0.85
                        outer_dis = max(
                            abs(eval_model_delta(cand, pr_lo) - eval_model_delta(base, pr_lo)),
                            abs(eval_model_delta(cand, pr_hi) - eval_model_delta(base, pr_hi)),
                        )
                        if outer_dis < 0.25 and abs(c1 - bc1) >= 0.18:
                            mid = 0.5 * (c1 + bc1)
                            half = max(0.36, 0.5 * abs(c1 - bc1))
                            cut_band = [(round(mid - half, 4), round(mid + half, 4))]
                else:
                    s1, s2 = int(cand["s1"]), int(cand["s2"])
                    c1, c2 = float(cand["cut1"]), float(cand["cut2"])
                    cond_s = [s1, s2]
                    cond_c = [round(c1, 4), round(c2, 4)]
                    visits = list(hold["prospective_visits"])
                    t_margin = 0.42
                    if base.get("op") == "PARTITION_2D" and cand["op"] == "PARTITION_2D" and int(base["s1"]) == s1 and int(base["s2"]) == s2:
                        bc1, bc2 = float(base["cut1"]), float(base["cut2"])
                        max_outer = 0.0
                        for qidx in range(4):
                            pr = [0.0] * self.width
                            pr[s1] = 0.75 if (qidx & 2) else -0.75
                            pr[s2] = 0.75 if (qidx & 1) else -0.75
                            max_outer = max(max_outer, abs(eval_model_delta(cand, pr) - eval_model_delta(base, pr)))
                        if max_outer < 0.25 and self.cutoff_strategy != "CONSERVATIVE_PAIRED" and (abs(c1 - bc1) >= 0.18 or abs(c2 - bc2) >= 0.18):
                            def _sb(ac: float, bc: float) -> Optional[Tuple[float, float]]:
                                if abs(ac - bc) < 0.18:
                                    return None
                                md = 0.5 * (ac + bc)
                                hf = max(0.36, 0.5 * abs(ac - bc))
                                return (round(md - hf, 4), round(md + hf, 4))
                            cut_band = [_sb(c1, bc1), _sb(c2, bc2)]

                cands.append({
                    "priority": 125.0,
                    "question_id": f"q_holdrev_{step}_{cid}",
                    "trigger_type": "HOLD_REVISION_DISCRIMINATION",
                    "target_action": a,
                    "target_sensor": t,
                    "condition_sensors": cond_s,
                    "cuts": cond_c,
                    "competing_hypotheses": {"incumbent": copy.deepcopy(base), "challenger": copy.deepcopy(cand)},
                    "quadrant_visits": visits,
                    "target_margin": t_margin,
                    "target_cut_band": cut_band,
                    "target_quadrant_override": None,
                    "uses_prior_memory": True,
                })

        # Priority 2: Discovery locks (1D and 2D)
        for cid, lock in sorted(self.locked_discovery.items()):
            a, t = int(lock["action"]), int(lock["target"])
            cand = lock["candidate"]
            base = lock["baseline"]
            if lock["kind"] == "2D":
                cands.append({
                    "priority": 100.0,
                    "question_id": f"q_disc2d_{step}_{cid}",
                    "trigger_type": "DISCOVERY_2D_DISCRIMINATION",
                    "target_action": a,
                    "target_sensor": t,
                    "condition_sensors": [int(cand["s1"]), int(cand["s2"])],
                    "cuts": [round(float(cand["cut1"]), 4), round(float(cand["cut2"]), 4)],
                    "competing_hypotheses": {"incumbent": copy.deepcopy(base), "challenger": copy.deepcopy(cand)},
                    "quadrant_visits": list(lock["prospective_quads"]),
                    "target_margin": 0.45,
                    "target_cut_band": None,
                    "target_quadrant_override": None,
                    "uses_prior_memory": False,
                })
            else:
                cands.append({
                    "priority": 95.0,
                    "question_id": f"q_disc1d_{step}_{cid}",
                    "trigger_type": "DISCOVERY_1D_CONFIRM",
                    "target_action": a,
                    "target_sensor": t,
                    "condition_sensors": [int(cand["s1"])],
                    "cuts": [round(float(cand["cut1"]), 4)],
                    "competing_hypotheses": {"incumbent": copy.deepcopy(base), "challenger": copy.deepcopy(cand)},
                    "quadrant_visits": list(lock["prospective_sides"]),
                    "target_margin": 0.30,
                    "target_cut_band": None,
                    "target_quadrant_override": None,
                    "uses_prior_memory": False,
                })

        # Priority 3.5: v8-style in-place CUT_REFINE (priority 30 < discovery 65 so it NEVER starves Law B!)
        for cid, rec in sorted(self.memory.items()):
            if rec["status"] == "APPROVED" and rec["live_model"] is not None and rec["live_model"]["op"] == "THRESHOLD_1D":
                br = rec["live_model"].get("cut_bracket")
                if br and (br[1] - br[0]) > 0.16 and rec.get("cut_refine_steps", 0) < 3:
                    mid = 0.5 * (br[0] + br[1])
                    cands.append({
                        "priority": 30.0,
                        "question_id": f"q_cutref1d_{step}_{cid}",
                        "trigger_type": "CUT_REFINE_1D",
                        "target_action": int(rec["action"]),
                        "target_sensor": int(rec["target"]),
                        "condition_sensors": [int(rec["live_model"]["s1"])],
                        "cuts": [round(mid, 4)],
                        "competing_hypotheses": None,
                        "quadrant_visits": [0, 0],
                        "target_margin": 0.10,
                        "target_cut_band": [(round(mid - 0.36, 4), round(mid + 0.36, 4))],
                        "target_quadrant_override": 0,
                        "uses_prior_memory": True,
                    })

        # Priority 3: Contested / Unexplained variance probes
        ranked = self._candidate_claims_by_priority()
        for score, a, t, reason in ranked[:2]:
            cid = f"{a}:{t}"
            if cid in self.locked_discovery or (cid in self.memory and self.memory[cid]["hold_candidates"]):
                continue
            min_st = self.claim_ce_start.get(cid, -1) if reason == "CONTESTED" else -1
            X, y_post_q, _ = self._claim_xy(a, t, min_step=min_st)
            d_elig = [s for s in direct_ctrl if s != t]

            # Middle-band cut-shift probe ONLY when post-CE outer-corner errors are low (< 0.14),
            # i.e., the exact signature of a pure cutoff shift — never diluting structural shifts!
            if (
                reason == "CONTESTED"
                and self.allow_qgen_reuse
                and self.cutoff_strategy != "CONSERVATIVE_PAIRED"
                and cid in self.memory
                and self.memory[cid]["live_model"] is not None
                and self.memory[cid]["live_model"]["op"] in ("THRESHOLD_1D", "PARTITION_2D")
                and len(X) >= 4
                and (len(X) % 3 == 0)
            ):
                lm = self.memory[cid]["live_model"]
                if lm["op"] == "THRESHOLD_1D":
                    outer_m = np.abs(X[:, int(lm["s1"])]) >= 0.42
                else:
                    outer_m = (np.abs(X[:, int(lm["s1"])]) >= 0.42) & (np.abs(X[:, int(lm["s2"])]) >= 0.42)
                outer_ok = False
                if int(np.sum(outer_m)) >= 2:
                    pr_o = np.asarray([eval_model_delta(lm, row) for row in X[outer_m]], dtype=float)
                    outer_ok = float(np.mean((y_post_q[outer_m] - pr_o) ** 2)) < 0.14
                if outer_ok:
                    self.memory[cid]["reuse_log"].append({"step": step, "context": "QGEN"})
                    self.compute_costs["qgen_prior_law_refs"] += 1
                    if lm["op"] == "THRESHOLD_1D":
                        cands.append({
                            "priority": 89.0 + min(score, 10.0),
                            "question_id": f"q_mid1d_{step}_{cid}",
                            "trigger_type": "REFUTATION_CUT_BAND_1D",
                            "target_action": a,
                            "target_sensor": t,
                            "condition_sensors": [int(lm["s1"])],
                            "cuts": [0.0],
                            "competing_hypotheses": None,
                            "quadrant_visits": [0, 0],
                            "target_margin": 0.12,
                            "target_cut_band": [(-0.36, 0.36)],
                            "target_quadrant_override": int((len(X) // 3) % 2),
                            "uses_prior_memory": True,
                        })
                        continue
                    else:
                        cands.append({
                            "priority": 89.0 + min(score, 10.0),
                            "question_id": f"q_mid2d_{step}_{cid}",
                            "trigger_type": "REFUTATION_CUT_BAND_2D",
                            "target_action": a,
                            "target_sensor": t,
                            "condition_sensors": [int(lm["s1"]), int(lm["s2"])],
                            "cuts": [0.0, 0.0],
                            "competing_hypotheses": None,
                            "quadrant_visits": [0, 0, 0, 0],
                            "target_margin": 0.12,
                            "target_cut_band": [(-0.36, 0.36), (-0.36, 0.36)],
                            "target_quadrant_override": int((len(X) // 3) % 4),
                            "uses_prior_memory": True,
                        })
                        continue

            if len(d_elig) >= 2:
                s1, s2 = d_elig[0], d_elig[1]
                qc = [0, 0, 0, 0]
                for row in X:
                    qc[_quad_index(row, s1, 0.0, s2, 0.0)] += 1
                cands.append({
                    "priority": (85.0 if reason == "CONTESTED" else 65.0) + min(score, 10.0),
                    "question_id": f"q_probe2d_{step}_{cid}",
                    "trigger_type": "REFUTATION_2D_PROBE" if reason == "CONTESTED" else "UNEXPLAINED_VAR_2D_PROBE",
                    "target_action": a,
                    "target_sensor": t,
                    "condition_sensors": [s1, s2],
                    "cuts": [0.0, 0.0],
                    "competing_hypotheses": None,
                    "quadrant_visits": qc,
                    "target_margin": 0.44,
                    "target_cut_band": None,
                    "target_quadrant_override": None,
                    "uses_prior_memory": False,
                })

        # Priority 4: Periodic active verification of APPROVED/REVISED/RESTORED rules (catches Phase-2 shifts rapidly!)
        if not cands and self.enable_ce_detect:
            active_recs = [
                (cid, rec) for cid, rec in sorted(self.memory.items())
                if rec["status"] in ("APPROVED", "REVISED", "RESTORED") and rec["live_model"] is not None
            ]
            if active_recs:
                r_idx = (step // 5) % len(active_recs)
                cid, rec = active_recs[r_idx]
                lm = rec["live_model"]
                slot = (step // (5 * len(active_recs))) % 5
                if self.allow_qgen_reuse:
                    rec["reuse_log"].append({"step": step, "context": "QGEN"})
                    self.compute_costs["qgen_prior_law_refs"] += 1
                    if lm["op"] == "THRESHOLD_1D":
                        s1 = int(lm["s1"])
                        other_ctrl = [s for s in direct_ctrl if s not in (s1, int(rec["target"]))]
                        if slot == 4 and self.cutoff_strategy != "CONSERVATIVE_PAIRED":
                            cands.append({
                                "priority": 15.0, "question_id": f"q_mon_mid1d_{step}_{cid}",
                                "trigger_type": "MONITOR_MIDBAND_1D",
                                "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                                "condition_sensors": [s1], "cuts": [0.0], "competing_hypotheses": None,
                                "quadrant_visits": [0, 0], "target_margin": 0.12,
                                "target_cut_band": [(-0.36, 0.36)], "target_quadrant_override": int((step // 10) % 2),
                                "uses_prior_memory": True,
                            })
                        elif other_ctrl:
                            # Steer BOTH s1 and other steerable sensor -> catches 1D SHIFT_SENSOR_SWAP immediately!
                            cands.append({
                                "priority": 15.0, "question_id": f"q_mon_1d_{step}_{cid}_q{slot % 4}",
                                "trigger_type": "MONITOR_ACTIVE_1D",
                                "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                                "condition_sensors": [s1, other_ctrl[0]], "cuts": [round(float(lm["cut1"]), 4), 0.0],
                                "competing_hypotheses": None, "quadrant_visits": [0, 0, 0, 0],
                                "target_margin": 0.40, "target_cut_band": None, "target_quadrant_override": int(slot % 4),
                                "uses_prior_memory": True,
                            })
                        else:
                            cands.append({
                                "priority": 15.0, "question_id": f"q_mon_1d_{step}_{cid}_s{slot % 2}",
                                "trigger_type": "MONITOR_ACTIVE_1D",
                                "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                                "condition_sensors": [s1], "cuts": [round(float(lm["cut1"]), 4)],
                                "competing_hypotheses": None, "quadrant_visits": [0, 0],
                                "target_margin": 0.40, "target_cut_band": None, "target_quadrant_override": int(slot % 2),
                                "uses_prior_memory": True,
                            })
                    else:
                        s1, s2 = int(lm["s1"]), int(lm["s2"])
                        if slot == 4 and lm["op"] == "PARTITION_2D" and self.cutoff_strategy != "CONSERVATIVE_PAIRED":
                            cands.append({
                                "priority": 15.0, "question_id": f"q_mon_mid2d_{step}_{cid}",
                                "trigger_type": "MONITOR_MIDBAND_2D",
                                "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                                "condition_sensors": [s1, s2], "cuts": [0.0, 0.0], "competing_hypotheses": None,
                                "quadrant_visits": [0, 0, 0, 0], "target_margin": 0.12,
                                "target_cut_band": [(-0.36, 0.36), (-0.36, 0.36)], "target_quadrant_override": int((step // 10) % 4),
                                "uses_prior_memory": True,
                            })
                        else:
                            cands.append({
                                "priority": 15.0, "question_id": f"q_mon_2d_{step}_{cid}_q{slot % 4}",
                                "trigger_type": "MONITOR_ACTIVE_2D",
                                "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                                "condition_sensors": [s1, s2], "cuts": [round(float(lm["cut1"]), 4), round(float(lm["cut2"]), 4)],
                                "competing_hypotheses": None, "quadrant_visits": [0, 0, 0, 0],
                                "target_margin": 0.40, "target_cut_band": None, "target_quadrant_override": int(slot % 4),
                                "uses_prior_memory": True,
                            })
                else:
                    # U_QGEN_REUSE_OFF: monitor actions blindly without reading prior rule's sensors/cuts!
                    if len(direct_ctrl) >= 2:
                        cands.append({
                            "priority": 15.0, "question_id": f"q_mon_blind_{step}_{cid}",
                            "trigger_type": "MONITOR_BLIND_ACTION",
                            "target_action": int(rec["action"]), "target_sensor": int(rec["target"]),
                            "condition_sensors": [direct_ctrl[0], direct_ctrl[1]], "cuts": [0.0, 0.0],
                            "competing_hypotheses": None, "quadrant_visits": [0, 0, 0, 0],
                            "target_margin": 0.40, "target_cut_band": None, "target_quadrant_override": int(slot % 4),
                            "uses_prior_memory": False,
                        })

        cands.sort(key=lambda q: (-q["priority"], q["question_id"]))
        return cands

    def _steer_for_question(self, obs: Sequence[float], q: Dict[str, Any], step: int) -> Tuple[int, str]:
        target_act = int(q["target_action"])
        smap = self.learned_steering_map()
        sensors = q["condition_sensors"]
        cuts = q["cuts"]
        margin = float(q.get("target_margin", 0.35))
        cut_band = q.get("target_cut_band")

        # Real-state-conditioned disagreement steering when competing_hypotheses involves a
        # non-steerable sensor (e.g. SHIFT_SENSOR_SWAP to passively varying s_c):
        # keep non-steerable sensors fixed at actual obs[s] and steer directly controllable sensors to peak disagreement!
        comp = q.get("competing_hypotheses")
        if comp is not None and cut_band is None and q.get("target_quadrant_override") is None:
            inc, chal = comp["incumbent"], comp["challenger"]
            involved = set()
            for m in (inc, chal):
                if "s1" in m and m["s1"] is not None:
                    involved.add(int(m["s1"]))
                if "s2" in m and m["s2"] is not None:
                    involved.add(int(m["s2"]))
            if any(s not in smap for s in involved):
                steer_s = [s for s in sorted(smap.keys()) if s != int(q["target_sensor"])][:2]
                if steer_s:
                    k_st = len(steer_s)
                    best_r = 0
                    best_dis = -1.0
                    for ridx in range(1 << k_st):
                        probe = list(obs)
                        for bp, sc in enumerate(steer_s):
                            probe[sc] = 0.55 if (ridx & (1 << (k_st - 1 - bp))) else -0.55
                        dis = abs(eval_model_delta(chal, probe) - eval_model_delta(inc, probe))
                        if dis > best_dis:
                            best_dis = dis
                            best_r = ridx
                    if best_dis >= 0.12:
                        deficits_rs = []
                        for bp, sc in enumerate(steer_s):
                            w_cur = 1 if (best_r & (1 << (k_st - 1 - bp))) else -1
                            if w_cur not in smap[sc]:
                                continue
                            ok = (obs[sc] >= 0.42) if w_cur == 1 else (obs[sc] <= -0.42)
                            if not ok:
                                gap = (0.42 - obs[sc]) if w_cur == 1 else (obs[sc] + 0.42)
                                deficits_rs.append((gap, smap[sc][w_cur][0]))
                        if deficits_rs:
                            deficits_rs.sort(key=lambda z: -z[0])
                            self.compute_costs["steering_actions_taken"] += 1
                            self.compute_costs["planning_steps"] += 1
                            return int(deficits_rs[0][1]), "STEER_REALSTATE_DISAGREE"
                        return target_act, "TEST_REALSTATE_DISAGREE"

        tq, _ = choose_region_from_question(q, self.width)
        k = len(sensors)
        deficits = []
        for bit_pos in range(k):
            s_cur = int(sensors[bit_pos])
            c_cur = float(cuts[bit_pos])
            if s_cur not in smap:
                continue
            if cut_band is not None and bit_pos < len(cut_band) and cut_band[bit_pos] is not None:
                lo_b, hi_b = cut_band[bit_pos]
                if obs[s_cur] < lo_b and 1 in smap[s_cur]:
                    deficits.append((lo_b - obs[s_cur] + 0.15, smap[s_cur][1][0]))
                elif obs[s_cur] > hi_b and -1 in smap[s_cur]:
                    deficits.append((obs[s_cur] - hi_b + 0.15, smap[s_cur][-1][0]))
                continue
            want_cur = 1 if (tq & (1 << (k - 1 - bit_pos))) else -1
            if want_cur not in smap[s_cur]:
                continue
            ok = (obs[s_cur] >= c_cur + margin) if want_cur == 1 else (obs[s_cur] <= c_cur - margin)
            if not ok:
                gap = (c_cur + margin - obs[s_cur]) if want_cur == 1 else (obs[s_cur] - (c_cur - margin))
                deficits.append((gap, smap[s_cur][want_cur][0]))

        if deficits:
            deficits.sort(key=lambda z: -z[0])
            self.compute_costs["steering_actions_taken"] += 1
            self.compute_costs["planning_steps"] += 1
            return int(deficits[0][1]), f"STEER_{k}D"
        return target_act, f"TEST_{k}D"

    # -----------------------------------------------------------------
    # Public Core Loop: prepare() -> act() -> observe()
    # -----------------------------------------------------------------
    def prepare(self, obs: Sequence[float], *, step: int) -> Dict[str, Any]:
        self._last_obs = [float(x) for x in obs]
        self._last_step = int(step)
        if any(c < 3 for c in self.action_counts):
            return {"selected": None, "alternatives": []}
        cands = self._build_question_candidates(self._last_obs, self._last_step)
        sel = cands[0] if cands else None
        if sel is not None:
            self.compute_costs["questions_generated"] += 1
            self.qgen_trace.append({
                "step": int(step),
                "trigger_type": sel["trigger_type"],
                "target_action": sel["target_action"],
                "target_sensor": sel["target_sensor"],
                "uses_prior_memory": bool(sel.get("uses_prior_memory", False)),
            })
        return {"selected": sel, "alternatives": cands[1:4]}

    def act(self, *, draw: int, effective_question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        assert self._last_obs is not None
        for a in range(self.actions):
            if self.action_counts[a] < 3:
                self._last_action = a
                return {"action": a, "decision_mode": "WARMUP_SWEEP"}

        if effective_question is not None:
            act_chosen, dmode = self._steer_for_question(self._last_obs, effective_question, self._last_step)
            self._last_action = act_chosen
            return {"action": act_chosen, "decision_mode": dmode}

        non_noise = [a for a in range(self.actions) if not self.is_noise_trap(a)]
        pool = non_noise if non_noise else list(range(self.actions))
        act_chosen = pool[int(draw) % len(pool)]
        self._last_action = act_chosen
        return {"action": act_chosen, "decision_mode": "FALLBACK_EXPLORE"}

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        assert self._last_obs is not None and self._last_action is not None
        obs = self._last_obs
        a = self._last_action
        step = self._last_step
        nxt = [float(x) for x in next_obs]

        # 1. Single shared ledger update
        self.action_counts[a] += 1
        self.transitions[a].append((step, list(obs), list(nxt)))
        for j in range(self.width):
            x, y = obs[j], nxt[j]
            self.dyn_n[a][j] += 1
            self.dyn_sx[a][j] += x
            self.dyn_sy[a][j] += y
            self.dyn_sxx[a][j] += x * x
            self.dyn_sxy[a][j] += x * y
            self.dyn_syy[a][j] += y * y

        updates: List[Dict[str, Any]] = []
        # In-place 1D cut bracket refinement when a newly approved THRESHOLD_1D has a wide bracket
        for cid, rec in list(self.memory.items()):
            if rec["action"] == a and rec["status"] == "APPROVED" and rec["live_model"] is not None and rec["live_model"]["op"] == "THRESHOLD_1D":
                br = rec["live_model"].get("cut_bracket")
                if br and (br[1] - br[0]) > 0.16 and rec.get("cut_refine_steps", 0) < 3:
                    rec["cut_refine_steps"] = rec.get("cut_refine_steps", 0) + 1
                    if br[0] <= obs[rec["live_model"]["s1"]] <= br[1]:
                        refined = self._refine_model_in_place(rec["live_model"], a, int(rec["target"]), min_step=-1)
                        rec["live_model"] = self._build_model_descriptor(refined, float(refined.get("decay_alpha", 0.80)))
                        self.local_calibrations += 1
        updates.extend(self._check_counterexamples(step, obs, a, nxt))
        updates.extend(self._update_prospective(step, obs, a, nxt))
        if step >= 18 and (step % 6 == 0):
            updates.extend(self._maybe_propose_and_lock(step))

        return {"step": step, "action": a, "updates": updates}

    # -----------------------------------------------------------------
    # Unified Depth-Bounded BFS Goal Planner (Single path for 1D + 2D!)
    # -----------------------------------------------------------------
    def plan_goal_action(
        self,
        obs: Sequence[float],
        target_sensor: int,
        desired_sign: int,
        min_delta: float,
        horizon: int = 5,
        *,
        override_models: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        record_reuse_step: Optional[int] = None,
    ) -> int:
        """Depth-bounded BFS using unified predict_next_state() (supports causal reuse interventions!)."""
        non_noise = [a for a in range(self.actions) if not self.is_noise_trap(a)]
        acts = non_noise if non_noise else list(range(self.actions))
        max_d = min(int(horizon), 4)
        best_a = acts[0]
        best_sc = -1e9

        frontier: List[Tuple[List[float], Optional[int]]] = [(list(obs), None)]
        for depth in range(1, max_d + 1):
            next_front: List[Tuple[float, List[float], int]] = []
            for st, first_a in frontier:
                for a in acts:
                    fa = a if first_a is None else first_a
                    nxt = self.predict_next_state(st, a, override_models=override_models, record_reuse_step=record_reuse_step if depth == 1 else None)
                    # Estimate delta using learned/live decay alpha
                    cid = f"{a}:{target_sensor}"
                    lm = override_models.get(cid) if (override_models is not None and cid in override_models) else (self.active_live_model(cid) if self.allow_memory_reuse else None)
                    alpha = float(lm.get("decay_alpha", 0.80)) if lm is not None else self._dyn_fit(a, target_sensor)[0]
                    delta = nxt[target_sensor] - alpha * st[target_sensor]
                    signed = desired_sign * delta
                    if signed >= min_delta:
                        sc = 100.0 - 5.0 * depth + signed
                    else:
                        sc = signed - 0.1 * depth
                    if sc > best_sc:
                        best_sc = sc
                        best_a = fa
                    next_front.append((sc, nxt, fa))
            if best_sc >= 50.0:
                break
            next_front.sort(key=lambda z: -z[0])
            frontier = [(st, fa) for _, st, fa in next_front[:28]]
        self.compute_costs["planning_steps"] += 1
        return int(best_a)
