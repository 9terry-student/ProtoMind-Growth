"""ProtoMind Core E2 — Autonomous Relational Representation Synthesis from Residual Failures.

EXPLICIT HUMAN PRIOR DISCLOSURE:
  This Core receives ONLY numeric observations, action count, numeric goal specifications,
  and a general compositional grammar over numeric sensors:
    - Unary axis predicate: THRESHOLD_1D(s, cut) -> (mu_lo, mu_hi)
    - General 2-predicate residual partition: PARTITION_2D(s1, cut1, s2, cut2) -> (mu_00, mu_01, mu_10, mu_11)
      (represents ANY 4-quadrant piecewise-constant relation — NOT an AND/XOR template menu!)
    - General multiplicative interaction basis: PRODUCT_2D(s1, s2) -> b0 + b1*x1 + b2*x2 + b12*x1*x2
      (represents ANY degree-2 affine+product interaction)
  Concrete sensor pairs, thresholds, operator composition, active quadrant-disagreement questions,
  and prospective approval are determined 100% by Core's own experience. ZERO world metadata,
  law kind names, or oracle hints are ever passed to this module.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, log, sqrt
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_E2 = "pm_p18_v9_e2_synthesis_core_v1"

HUMAN_PRIOR_GRAMMAR_DISCLOSURE = (
    "General compositional grammar over numeric sensors: "
    "(1) unary axis threshold split THRESHOLD_1D, "
    "(2) unconstrained 4-leaf 2-predicate residual partition PARTITION_2D (covers all 16 2-var Boolean patterns), "
    "(3) degree-2 multiplicative interaction basis PRODUCT_2D. "
    "No AND/XOR/BILINEAR world-kind labels or sensor indices are supplied."
)

PROVENANCE_1D_PRIOR = "HUMAN_PREDEFINED_1D_PRIOR"
PROVENANCE_CORE_SYNTHESIS = "CORE_RESIDUAL_COMPOSITE_SYNTHESIS"

E2_ARMS = (
    "E2_A0_FIXED_1D",
    "E2_A1_EXPANDED_NO_Q",
    "E2_A2_CORE_SYNTHESIS",
    "E2_A3_STRONG_QFREE_MODEL_SELECT",
    "E2_A2_NO_STEER",
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj: Any) -> str:
    return sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def group_invariant_t_evalue(xs: Sequence[float], tau: float = 0.8) -> float:
    """Anytime-valid scale-invariant one-sided sequential t-e-value (H0: mu <= 0)."""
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
    num = 1.0 + t_sq / df
    den = 1.0 + t_sq / (df * (1.0 + n * tau * tau))
    log_bf = -0.5 * log(1.0 + n * tau * tau) + 0.5 * n * log(num / den)
    return exp(min(log_bf, 50.0))


def delapena_evalue(xs: Sequence[float], scale: float = 0.25) -> float:
    """Distribution-free self-normalized supermartingale e-value (de la Pena 1999).
    Convex mixture over lambda scales preserves exact E[E_t] <= 1 under symmetry/sub-Gaussian H0."""
    if not xs:
        return 1.0
    s_sum = sum(xs)
    v_sum = sum(x * x for x in xs)
    base_lam = 1.0 / max(abs(scale), 0.12)
    vals = []
    for mult in (0.35, 0.75, 1.4, 2.5, 4.5):
        lam = base_lam * mult
        vals.append(exp(min(50.0, lam * s_sum - 0.5 * (lam * lam) * v_sum)))
    return sum(vals) / len(vals)


def eval_model_delta(model: Dict[str, Any], obs: Sequence[float]) -> float:
    """Predict target delta (x'_t - alpha * x_t) for any 1D or composite 2D model."""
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
        val = c[0] + c[1] * x1 + c[2] * x2 + c[3] * (x1 * x2)
        return max(-1.5, min(1.5, float(val)))
    raise ValueError(f"unknown model op: {op}")


def _quad_index(obs: Sequence[float], s1: int, c1: float, s2: int, c2: float) -> int:
    return ((1 if obs[s1] >= c1 else 0) << 1) | (1 if obs[s2] >= c2 else 0)


def _fit_1d_threshold_loo(
    X: np.ndarray, y: np.ndarray, target: int
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Exact all-midpoint 1D threshold search with exact analytical LOO-CV MSE."""
    n, width = X.shape
    evals = 0
    if n < 6:
        return None, 0
    best: Optional[Dict[str, Any]] = None
    best_loo = float("inf")
    for s in range(width):
        if s == target:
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
            s1 = tot_y - s0
            sq0 = float(csum2[i])
            sq1 = tot_y2 - sq0
            sse0 = max(0.0, sq0 - (s0 * s0) / n0)
            sse1 = max(0.0, sq1 - (s1 * s1) / n1)
            # Exact analytical LOO SSE for group mean: sse_g * (n_g / (n_g - 1))^2
            loo0 = sse0 * ((n0 / (n0 - 1.0)) ** 2)
            loo1 = sse1 * ((n1 / (n1 - 1.0)) ** 2)
            loo_mse = (loo0 + loo1) / n
            if loo_mse < best_loo:
                best_loo = loo_mse
                best = {
                    "op": "THRESHOLD_1D",
                    "s1": int(s),
                    "cut1": round(0.5 * float(xo[i] + xo[i + 1]), 5),
                    "m0": round(s0 / n0, 6),
                    "m1": round(s1 / n1, 6),
                    "train_mse": round((sse0 + sse1) / n, 6),
                    "loo_mse": round(loo_mse, 6),
                }
    return best, evals


def _fit_1d_linear_loo(
    X: np.ndarray, y: np.ndarray, target: int
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Best 1D linear model across sensors s != target with exact hat-matrix LOO-CV."""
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
        pred = Phi @ coef
        res = y - pred
        h = np.sum((Phi @ Ainv) * Phi, axis=1)
        denom = np.maximum(1.0 - h, 0.05)
        loo_mse = float(np.mean((res / denom) ** 2))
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
    X: np.ndarray, y: np.ndarray, target: int, s1: int, s2: int
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Fit unconstrained 4-leaf PARTITION_2D on pair (s1, s2) using data-derived quantile cuts."""
    n = len(y)
    if n < 10:
        return None, 0
    x1 = X[:, s1]
    x2 = X[:, s2]

    def _cand_cuts(v: np.ndarray) -> List[float]:
        qs = np.quantile(v, [0.30, 0.45, 0.55, 0.70])
        cands = sorted(set([0.0] + [round(float(q), 4) for q in qs]))
        return cands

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
            if min(counts) < 2:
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
                loo_tot += ssek * ((nk / (nk - 1.0)) ** 2)
            loo_mse = loo_tot / n
            if loo_mse < best_loo:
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


def _fit_2d_product_loo(
    X: np.ndarray, y: np.ndarray, s1: int, s2: int
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Fit degree-2 multiplicative interaction basis [1, x1, x2, x1*x2] with exact LOO-CV."""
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
    pred = Phi @ coef
    res = y - pred
    h = np.sum((Phi @ Ainv) * Phi, axis=1)
    denom = np.maximum(1.0 - h, 0.05)
    loo_mse = float(np.mean((res / denom) ** 2))
    # Require meaningful interaction coefficient so PRODUCT_2D doesn't merely mimic linear 1D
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


def deliver_question_e2(
    mode: str,
    prep: Dict[str, Any],
    step: int,
    width: int,
    actions: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Question delivery channel supporting H2 causal interventions (A2, A2_FORM, A2_C2_SWAP)."""
    sel = prep.get("selected")
    if sel is None:
        return None, "NO_QUESTION"

    if mode == "A2_FORM":
        # Semantic-preserving surface reformatting: identical semantic content, altered cosmetic formatting
        reformatted = {
            "question_id": f"reformatted_{step}_{sel['trigger_type']}",
            "source": sel["source"],
            "trigger_type": sel["trigger_type"],
            "target_action": sel["target_action"],
            "target_sensor": sel["target_sensor"],
            "condition_sensors": list(sel["condition_sensors"]),
            "cuts": list(sel["cuts"]),
            "target_quadrant": int(sel["target_quadrant"]),
            "target_margin": float(sel.get("target_margin", 0.25)),
            "cosmetic_label": f"surface_variant_{(step * 7) % 13}",
        }
        return reformatted, "FORM_REFORMATTED"

    if mode == "A2_C2_SWAP":
        # Pure semantic content substitution: change target_quadrant / condition_sensors to an alternative
        # valid hypothesis target (ZERO directive action keys!).
        alts = prep.get("alternatives", [])
        if alts:
            alt = alts[step % len(alts)]
            swapped = copy.deepcopy(alt)
            swapped["source"] = "HYPOTHESIS_CONTENT_INTERVENTION_C2"
            return swapped, "CONTENT_SWAPPED"
        # Fallback: flip target quadrant within same sensors (pure semantic flip)
        flipped = copy.deepcopy(sel)
        flipped["target_quadrant"] = (int(sel["target_quadrant"]) + 1 + (step % 3)) % 4
        flipped["source"] = "HYPOTHESIS_CONTENT_INTERVENTION_C2"
        return flipped, "QUADRANT_CONTENT_FLIPPED"

    return copy.deepcopy(sel), "ORIGINAL"


class E2SynthesisCore:
    """Autonomous Relational Representation Synthesis Core for P18-v9 / E2."""

    def __init__(self, width: int, actions: int, *, arm: str = "E2_A2_CORE_SYNTHESIS") -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.arm = str(arm)
        self.allow_2d = arm != "E2_A0_FIXED_1D"
        self.use_questions = arm in ("E2_A2_CORE_SYNTHESIS", "E2_A0_FIXED_1D", "E2_A2_NO_STEER")
        self.allow_steering = arm != "E2_A2_NO_STEER"

        # Online linear dynamics sufficient statistics per (action, sensor)
        self.dyn_n = [[0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sx = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sxx = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_sxy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]
        self.dyn_syy = [[0.0 for _ in range(self.width)] for _ in range(self.actions)]

        # Experience buffer per action: list of (step, obs, nxt)
        self.transitions: Dict[int, List[Tuple[int, List[float], List[float]]]] = {
            a: [] for a in range(self.actions)
        }
        self.action_counts: List[int] = [0 for _ in range(self.actions)]

        # Knowledge store keyed by "a:t" -> approved 1D or 2D rule dict
        self.knowledge: Dict[str, Dict[str, Any]] = {}
        # Active locked candidate per claim "a:t" awaiting prospective e-process confirmation
        self.locked_candidates: Dict[str, Dict[str, Any]] = {}
        # Track lock attempts (union bound budget) & rejections
        self.total_1d_locks_used: int = 0
        self.total_2d_locks_used: int = 0
        self.max_1d_locks: int = 8
        self.max_2d_locks: int = 12
        self.claim_reject_counts: Dict[str, int] = {}
        self.rejected_candidates: List[Dict[str, Any]] = []
        self.synthesis_log: List[Dict[str, Any]] = []

        # Compute & exploration cost counters (reported separately for every arm!)
        self.compute_costs: Dict[str, int] = {
            "candidate_evaluations": 0,
            "model_fits_count": 0,
            "planning_steps": 0,
            "questions_generated": 0,
            "steering_actions_taken": 0,
            "prospective_samples_collected": 0,
        }

        # State-space visitation bins for A3 question-free strong exploration
        self._a3_bin_counts: Dict[str, int] = {}
        self._a3_last_action_step: int = -1

        # Transient per-step state
        self._last_obs: Optional[List[float]] = None
        self._last_action: Optional[int] = None
        self._last_step: int = -1
        self._last_question: Optional[Dict[str, Any]] = None
        self._last_prep: Optional[Dict[str, Any]] = None

    # -----------------------------------------------------------------
    # Checkpoint / Restore (Bit-Exact Determinism)
    # -----------------------------------------------------------------
    def checkpoint(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA_E2,
            "width": self.width,
            "actions": self.actions,
            "arm": self.arm,
            "dyn_n": copy.deepcopy(self.dyn_n),
            "dyn_sx": copy.deepcopy(self.dyn_sx),
            "dyn_sy": copy.deepcopy(self.dyn_sy),
            "dyn_sxx": copy.deepcopy(self.dyn_sxx),
            "dyn_sxy": copy.deepcopy(self.dyn_sxy),
            "dyn_syy": copy.deepcopy(self.dyn_syy),
            "transitions": {str(a): copy.deepcopy(rows) for a, rows in self.transitions.items()},
            "action_counts": list(self.action_counts),
            "knowledge": copy.deepcopy(self.knowledge),
            "locked_candidates": copy.deepcopy(self.locked_candidates),
            "total_1d_locks_used": self.total_1d_locks_used,
            "total_2d_locks_used": self.total_2d_locks_used,
            "claim_reject_counts": copy.deepcopy(self.claim_reject_counts),
            "rejected_candidates": copy.deepcopy(self.rejected_candidates),
            "synthesis_log": copy.deepcopy(self.synthesis_log),
            "compute_costs": copy.deepcopy(self.compute_costs),
            "_a3_bin_counts": copy.deepcopy(self._a3_bin_counts),
            "_last_step": self._last_step,
        }

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "E2SynthesisCore":
        core = cls(ckpt["width"], ckpt["actions"], arm=ckpt["arm"])
        core.dyn_n = copy.deepcopy(ckpt["dyn_n"])
        core.dyn_sx = copy.deepcopy(ckpt["dyn_sx"])
        core.dyn_sy = copy.deepcopy(ckpt["dyn_sy"])
        core.dyn_sxx = copy.deepcopy(ckpt["dyn_sxx"])
        core.dyn_sxy = copy.deepcopy(ckpt["dyn_sxy"])
        core.dyn_syy = copy.deepcopy(ckpt["dyn_syy"])
        core.transitions = {int(a): copy.deepcopy(rows) for a, rows in ckpt["transitions"].items()}
        core.action_counts = list(ckpt["action_counts"])
        core.knowledge = copy.deepcopy(ckpt["knowledge"])
        core.locked_candidates = copy.deepcopy(ckpt["locked_candidates"])
        core.total_1d_locks_used = int(ckpt["total_1d_locks_used"])
        core.total_2d_locks_used = int(ckpt["total_2d_locks_used"])
        core.claim_reject_counts = copy.deepcopy(ckpt.get("claim_reject_counts", {}))
        core.rejected_candidates = copy.deepcopy(ckpt["rejected_candidates"])
        core.synthesis_log = copy.deepcopy(ckpt["synthesis_log"])
        core.compute_costs = copy.deepcopy(ckpt["compute_costs"])
        core._a3_bin_counts = copy.deepcopy(ckpt["_a3_bin_counts"])
        core._last_step = int(ckpt["_last_step"])
        return core

    # -----------------------------------------------------------------
    # Learned Linear Dynamics & Sensor Control Discovery
    # -----------------------------------------------------------------
    def _dyn_fit(self, a: int, j: int) -> Tuple[float, float, float]:
        """Return (alpha, beta, resid_var) for x'_j ~ alpha * x_j + beta under action a."""
        n = self.dyn_n[a][j]
        if n == 0:
            return 0.85, 0.0, 0.0
        mx = self.dyn_sx[a][j] / n
        my = self.dyn_sy[a][j] / n
        if n < 3:
            beta = my - 0.85 * mx
            return 0.85, beta, 0.0
        sxx = max(0.0, self.dyn_sxx[a][j] - n * mx * mx)
        sxy = self.dyn_sxy[a][j] - n * mx * my
        syy = max(0.0, self.dyn_syy[a][j] - n * my * my)
        if sxx < 1e-6:
            alpha = 0.85
        else:
            # Mild prior shrinkage toward 0.85 when sxx is small
            alpha = max(-1.5, min(1.5, (sxy + 0.02 * 0.85) / (sxx + 0.02)))
        beta = my - alpha * mx
        # Compute exact residual variance from sufficient statistics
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

    def learned_steering_map(self) -> Dict[int, Dict[int, Tuple[int, float]]]:
        """Return {sensor: {+1: (act_hi, beta), -1: (act_lo, beta)}} learned purely from experience."""
        smap: Dict[int, Dict[int, Tuple[int, float]]] = {}
        for a in range(self.actions):
            if self.action_counts[a] < 2:
                continue
            if self.action_counts[a] >= 3 and self._median_sensor_var(a) > 0.08:
                continue  # Noise action — never use for deterministic steering
            for j in range(self.width):
                _, beta, var = self._dyn_fit(a, j)
                if abs(beta) >= 0.30 and var < 0.05:
                    sgn = 1 if beta > 0.0 else -1
                    cur = smap.setdefault(j, {}).get(sgn)
                    if cur is None or abs(beta) > abs(cur[1]):
                        smap[j][sgn] = (a, beta)
        return smap

    def controllable_sensors(self) -> List[int]:
        smap = self.learned_steering_map()
        both = [s for s, d in smap.items() if 1 in d and -1 in d]
        return sorted(both) if both else sorted(smap.keys())

    def is_noise_trap(self, a: int) -> bool:
        return self.action_counts[a] >= 3 and self._median_sensor_var(a) > 0.08

    def _claim_xy(self, a: int, t: int, *, min_step: int = -1) -> Tuple[np.ndarray, np.ndarray, float]:
        rows = [r for r in self.transitions[a] if r[0] > min_step]
        if not rows:
            return np.zeros((0, self.width)), np.zeros(0), 0.85
        # Estimate decay alpha from non-law / quiet transitions or this action's own dynamics
        alpha, _, _ = self._dyn_fit(a, t)
        # Better decay estimate: median alpha across quiet (low-variance) actions for sensor t
        quiet_alphas = []
        for aa in range(self.actions):
            if self.action_counts[aa] >= 3 and not self.is_noise_trap(aa):
                al, be, vr = self._dyn_fit(aa, t)
                if abs(be) < 0.20 and vr < 0.01:
                    quiet_alphas.append(al)
        if quiet_alphas:
            quiet_alphas.sort()
            alpha = quiet_alphas[len(quiet_alphas) // 2]
        X = np.asarray([obs for _, obs, _ in rows], dtype=float)
        y = np.asarray([nxt[t] - alpha * obs[t] for _, obs, nxt in rows], dtype=float)
        return X, y, float(alpha)

    def _candidate_claims_by_unexplained_var(self) -> List[Tuple[float, int, int]]:
        """Rank (action, target) pairs by selective unexplained residual variance."""
        ranked: List[Tuple[float, int, int]] = []
        for a in range(self.actions):
            if self.action_counts[a] < 3 or self.is_noise_trap(a):
                continue
            med_v = self._median_sensor_var(a)
            for t in range(self.width):
                _, beta, var = self._dyn_fit(a, t)
                # Ignore pure deterministic steering actions (high |beta|, low var)
                if var < 0.020:
                    continue
                # Check if already cleanly explained by an approved rule or exhausted by repeated rejections
                cid = f"{a}:{t}"
                if self.claim_reject_counts.get(cid, 0) >= 5:
                    continue
                if cid in self.knowledge:
                    rule = self.knowledge[cid]
                    X, y, _ = self._claim_xy(a, t)
                    if len(y) >= 4:
                        preds = np.asarray([eval_model_delta(rule, x) for x in X], dtype=float)
                        rem_mse = float(np.mean((y - preds) ** 2))
                        if rem_mse < 0.022:
                            continue
                        # Approved 1D rule still has high unexplained residual!
                        if rule["op"] == "THRESHOLD_1D" and self.allow_2d:
                            ranked.append((rem_mse * 2.0, a, t))
                    continue
                # Prioritize selective single-target variance over uniform noise
                selectivity = var / max(med_v, 0.002)
                if selectivity >= 3.0 or var >= 0.05:
                    ranked.append((var * min(selectivity, 10.0), a, t))
        ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        return ranked

    def predict_next_state(self, obs: Sequence[float], action: int) -> List[float]:
        """Predict next state using learned dynamics + approved 1D/2D knowledge."""
        out: List[float] = []
        for j in range(self.width):
            cid = f"{action}:{j}"
            if cid in self.knowledge:
                rule = self.knowledge[cid]
                alpha = float(rule.get("decay_alpha", 0.85))
                delta = eval_model_delta(rule, obs)
                val = alpha * float(obs[j]) + delta
            else:
                alpha, beta, _ = self._dyn_fit(action, j)
                val = alpha * float(obs[j]) + beta
            out.append(max(-2.5, min(2.5, float(val))))
        return out

    def predict_delta(self, obs: Sequence[float], action: int, target: int) -> float:
        cid = f"{action}:{target}"
        if cid in self.knowledge:
            return eval_model_delta(self.knowledge[cid], obs)
        _, beta, _ = self._dyn_fit(action, target)
        return float(beta)

    # -----------------------------------------------------------------
    # Residual-Driven 1D & 2D Candidate Synthesis + Lock Management
    # -----------------------------------------------------------------
    def _maybe_synthesize_and_lock(self, step: int) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []
        ranked = self._candidate_claims_by_unexplained_var()
        if not ranked:
            return updates

        for _, a, t in ranked[:2]:
            cid = f"{a}:{t}"
            if cid in self.locked_candidates:
                continue
            X, y, alpha = self._claim_xy(a, t)
            n = len(y)
            if n < 10:
                continue

            self.compute_costs["model_fits_count"] += 1
            const_mean = float(np.mean(y))
            const_mse = float(np.mean((y - const_mean) ** 2))
            if const_mse < 0.020:
                continue

            # Step 1: Fit best 1D models (exact all-midpoint step + 1D linear)
            best_1d_step, ev1 = _fit_1d_threshold_loo(X, y, t)
            best_1d_lin, ev2 = _fit_1d_linear_loo(X, y, t)
            self.compute_costs["candidate_evaluations"] += ev1 + ev2

            best_1d: Optional[Dict[str, Any]] = best_1d_step
            if best_1d_lin is not None and (best_1d is None or best_1d_lin["loo_mse"] < best_1d["loo_mse"]):
                best_1d = best_1d_lin

            # Incumbent 1D baseline for nested 2D comparison (always strongest 1D or constant!)
            incumbent_1d = best_1d if (best_1d is not None and best_1d["loo_mse"] < const_mse) else {
                "op": "CONSTANT", "mean": round(const_mean, 6), "loo_mse": round(const_mse, 6), "train_mse": round(const_mse, 6),
            }
            base_1d_loo = float(incumbent_1d["loo_mse"])

            # Check if a clean 1D threshold rule ALREADY explains the data (e.g., SIMPLE_1D!)
            has_1d_rule = cid in self.knowledge and self.knowledge[cid]["op"] == "THRESHOLD_1D"
            if (
                not has_1d_rule
                and best_1d_step is not None
                and best_1d_step["loo_mse"] < 0.25 * const_mse
                and best_1d_step["loo_mse"] < 0.030
                and self.total_1d_locks_used < self.max_1d_locks
            ):
                self.total_1d_locks_used += 1
                self.locked_candidates[cid] = {
                    "kind": "1D",
                    "claim": cid,
                    "action": a,
                    "target": t,
                    "decay_alpha": round(alpha, 6),
                    "lock_step": step,
                    "baseline": {"op": "CONSTANT", "mean": round(const_mean, 6)},
                    "candidate": copy.deepcopy(best_1d_step),
                    "origin_trigger": "1D_RESIDUAL_DISCOVERY",
                    "prospective_diffs": [],
                    "prospective_base_sq": [],
                    "prospective_cand_sq": [],
                    "prospective_sides": [0, 0],
                    "prospective_total_seen": 0,
                }
                updates.append({"event": "LOCKED_1D", "claim": cid, "step": step, "op": "THRESHOLD_1D"})
                continue

            # If arm is FIXED_1D, try locking best 1D threshold if it meaningfully improves over constant
            if not self.allow_2d:
                if (
                    not has_1d_rule
                    and best_1d_step is not None
                    and best_1d_step["loo_mse"] < 0.72 * const_mse
                    and (const_mse - best_1d_step["loo_mse"]) >= 0.025
                    and self.total_1d_locks_used < self.max_1d_locks
                ):
                    self.total_1d_locks_used += 1
                    self.locked_candidates[cid] = {
                        "kind": "1D",
                        "claim": cid,
                        "action": a,
                        "target": t,
                        "decay_alpha": round(alpha, 6),
                        "lock_step": step,
                        "baseline": {"op": "CONSTANT", "mean": round(const_mean, 6)},
                        "candidate": copy.deepcopy(best_1d_step),
                        "origin_trigger": "1D_RESIDUAL_DISCOVERY",
                        "prospective_diffs": [],
                        "prospective_base_sq": [],
                        "prospective_cand_sq": [],
                        "prospective_sides": [0, 0],
                        "prospective_total_seen": 0,
                    }
                    updates.append({"event": "LOCKED_1D", "claim": cid, "step": step, "op": "THRESHOLD_1D"})
                continue

            # Step 2: Bottom-up 2D composite synthesis when 1D leaves substantial unexplained residual!
            if n < 16 or base_1d_loo < 0.020 or self.total_2d_locks_used >= self.max_2d_locks:
                continue

            best_2d: Optional[Dict[str, Any]] = None
            best_2d_loo = float("inf")
            cand_sensors = [s for s in range(self.width) if s != t]
            for i_s in range(len(cand_sensors)):
                for j_s in range(i_s + 1, len(cand_sensors)):
                    s1, s2 = cand_sensors[i_s], cand_sensors[j_s]
                    p2, e_p = _fit_2d_partition_loo(X, y, t, s1, s2)
                    m2, e_m = _fit_2d_product_loo(X, y, s1, s2)
                    self.compute_costs["candidate_evaluations"] += e_p + e_m
                    for cand in (p2, m2):
                        if cand is not None and cand["loo_mse"] < best_2d_loo:
                            best_2d_loo = cand["loo_mse"]
                            best_2d = cand

            # Strict LOO-CV improvement gate BEFORE locking a 2D candidate (prevents 1D/Null overfitting!)
            if (
                best_2d is not None
                and best_2d_loo < 0.62 * base_1d_loo
                and (base_1d_loo - best_2d_loo) >= 0.030
            ):
                self.total_2d_locks_used += 1
                origin = "RESIDUAL_SUBSPACE_SPLIT_FROM_1D" if has_1d_rule else "UNEXPLAINED_VARIANCE_2D_COLD_START"
                lock_obj = {
                    "kind": "2D",
                    "claim": cid,
                    "action": a,
                    "target": t,
                    "decay_alpha": round(alpha, 6),
                    "lock_step": step,
                    "baseline": copy.deepcopy(incumbent_1d),
                    "candidate": copy.deepcopy(best_2d),
                    "origin_trigger": origin,
                    "base_1d_loo_at_lock": round(base_1d_loo, 6),
                    "cand_2d_loo_at_lock": round(best_2d_loo, 6),
                    "prospective_diffs": [],
                    "prospective_base_sq": [],
                    "prospective_cand_sq": [],
                    "prospective_quads": [0, 0, 0, 0],
                    "prospective_total_seen": 0,
                }
                self.locked_candidates[cid] = lock_obj
                self.synthesis_log.append({
                    "step": step,
                    "event": "SYNTHESIZED_AND_LOCKED_2D",
                    "claim": cid,
                    "op": best_2d["op"],
                    "sensors": [best_2d["s1"], best_2d["s2"]],
                    "origin_trigger": origin,
                    "base_1d_loo": round(base_1d_loo, 6),
                    "cand_2d_loo": round(best_2d_loo, 6),
                    "provenance_tag": PROVENANCE_CORE_SYNTHESIS,
                })
                updates.append({"event": "LOCKED_2D", "claim": cid, "step": step, "op": best_2d["op"]})
            elif (
                not has_1d_rule
                and n >= 28
                and best_1d_step is not None
                and best_1d_step["loo_mse"] < 0.72 * const_mse
                and (const_mse - best_1d_step["loo_mse"]) >= 0.030
                and self.total_1d_locks_used < self.max_1d_locks
            ):
                # Partial 1D rule (e.g., AND before all 4 quadrants are dense) -> lock 1D first,
                # and later residual failure will trigger 2D upgrade!
                self.total_1d_locks_used += 1
                self.locked_candidates[cid] = {
                    "kind": "1D",
                    "claim": cid,
                    "action": a,
                    "target": t,
                    "decay_alpha": round(alpha, 6),
                    "lock_step": step,
                    "baseline": {"op": "CONSTANT", "mean": round(const_mean, 6)},
                    "candidate": copy.deepcopy(best_1d_step),
                    "origin_trigger": "1D_RESIDUAL_DISCOVERY",
                    "prospective_diffs": [],
                    "prospective_base_sq": [],
                    "prospective_cand_sq": [],
                    "prospective_sides": [0, 0],
                    "prospective_total_seen": 0,
                }
                updates.append({"event": "LOCKED_1D", "claim": cid, "step": step, "op": "THRESHOLD_1D"})

        return updates

    def _update_prospective_locks(self, step: int, obs: Sequence[float], action: int, nxt: Sequence[float]) -> List[Dict[str, Any]]:
        """Update strictly prospective e-process for any locked candidate matching `action`."""
        updates: List[Dict[str, Any]] = []
        to_remove: List[str] = []

        for cid, lock in list(self.locked_candidates.items()):
            if lock["action"] != action or step <= lock["lock_step"]:
                continue
            t = lock["target"]
            alpha = float(lock["decay_alpha"])
            y_true = float(nxt[t]) - alpha * float(obs[t])
            base_pred = eval_model_delta(lock["baseline"], obs)
            cand_pred = eval_model_delta(lock["candidate"], obs)

            lock["prospective_total_seen"] += 1
            self.compute_costs["prospective_samples_collected"] += 1

            # F_{t-1}-measurable disagreement condition: evaluate prospective e-process
            # on observations where locked candidate actually disagrees with locked baseline!
            disagreement = abs(cand_pred - base_pred)
            base_sq = (y_true - base_pred) ** 2
            cand_sq = (y_true - cand_pred) ** 2

            if lock["kind"] == "1D":
                side = 1 if obs[lock["candidate"]["s1"]] >= lock["candidate"]["cut1"] else 0
                lock["prospective_sides"][side] += 1
                lock.setdefault("prospective_y_lo", [])
                lock.setdefault("prospective_y_hi", [])
                lock.setdefault("prospective_cand_all_sq", [])
                if side == 0:
                    lock["prospective_y_lo"].append(round(y_true, 6))
                else:
                    lock["prospective_y_hi"].append(round(y_true, 6))
                lock["prospective_cand_all_sq"].append(round(cand_sq, 6))

                # Matched-time paired differences W_k = sign(m1-m0) * (y_hi - y_lo):
                # cancels any constant exploratory mean bias identically (robust to ADV_SELECTION_BIAS!)
                n_pairs = min(len(lock["prospective_y_lo"]), len(lock["prospective_y_hi"]))
                sgn = 1.0 if (lock["candidate"]["m1"] >= lock["candidate"]["m0"]) else -1.0
                if n_pairs >= 5:
                    ws = [
                        sgn * (lock["prospective_y_hi"][k] - lock["prospective_y_lo"][k])
                        for k in range(n_pairs)
                    ]
                    et = group_invariant_t_evalue(ws, tau=0.8)
                    gap = max(0.25, abs(lock["candidate"]["m1"] - lock["candidate"]["m0"]))
                    ed = delapena_evalue(ws, scale=gap)
                    thresh = self.max_1d_locks / 0.005  # 1600.0
                    all_y = lock["prospective_y_lo"] + lock["prospective_y_hi"]
                    my_p = sum(all_y) / len(all_y)
                    p_var = sum((v - my_p) ** 2 for v in all_y) / len(all_y)
                    p_cand_mse = sum(lock["prospective_cand_all_sq"]) / len(lock["prospective_cand_all_sq"])
                    if et >= thresh and ed >= 50.0 and p_var > 1e-6 and p_cand_mse < 0.55 * p_var:
                        approved = copy.deepcopy(lock["candidate"])
                        approved.update({
                            "claim": cid,
                            "action": action,
                            "target": t,
                            "decay_alpha": alpha,
                            "provenance_tag": PROVENANCE_1D_PRIOR,
                            "human_prior_grammar": HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
                            "approval_step": step,
                            "lock_step": lock["lock_step"],
                            "prospective_n": len(all_y),
                            "prospective_pairs": n_pairs,
                            "prospective_t_evalue": round(et, 3),
                            "prospective_dp_evalue": round(ed, 3),
                            "prospective_base_mse": round(p_var, 6),
                            "prospective_cand_mse": round(p_cand_mse, 6),
                            "reused_in_goals": 0,
                        })
                        self.knowledge[cid] = approved
                        to_remove.append(cid)
                        updates.append({"event": "APPROVED_1D", "claim": cid, "step": step, "op": approved["op"]})
                        continue

                if lock["prospective_total_seen"] >= 22 or (
                    n_pairs >= 5 and sum(sgn * (lock["prospective_y_hi"][k] - lock["prospective_y_lo"][k]) for k in range(n_pairs)) <= 0.0
                ):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.rejected_candidates.append({
                        "claim": cid, "kind": "1D", "op": lock["candidate"]["op"],
                        "lock_step": lock["lock_step"], "reject_step": step, "prospective_pairs": n_pairs,
                    })
                    to_remove.append(cid)
                    updates.append({"event": "REJECTED_1D", "claim": cid, "step": step})

            else:
                # 2D COMPOSITE PROSPECTIVE NESTED-NULL E-PROCESS
                cand = lock["candidate"]
                q = _quad_index(obs, cand["s1"], cand["cut1"], cand["s2"], cand["cut2"])
                lock["prospective_quads"][q] += 1

                if disagreement >= 0.10:
                    # Explicit complexity parsimony penalty delta_2d = 0.025
                    diff = base_sq - cand_sq - 0.025
                    lock["prospective_diffs"].append(round(diff, 6))
                    lock["prospective_base_sq"].append(round(base_sq, 6))
                    lock["prospective_cand_sq"].append(round(cand_sq, 6))

                m = len(lock["prospective_diffs"])
                quads_covered = sum(1 for c in lock["prospective_quads"] if c >= 1)
                if m >= 10 and quads_covered >= 2:
                    et = group_invariant_t_evalue(lock["prospective_diffs"], tau=0.8)
                    ed = delapena_evalue(lock["prospective_diffs"], scale=0.25)
                    thresh = self.max_2d_locks / 0.005  # 2400.0
                    p_base_mse = sum(lock["prospective_base_sq"]) / m
                    p_cand_mse = sum(lock["prospective_cand_sq"]) / m
                    if (
                        et >= thresh
                        and ed >= 50.0
                        and p_cand_mse < 0.62 * p_base_mse
                        and p_cand_mse < 0.14
                    ):
                        # Approved! Record locked params AND structure-preserving MLE refinement
                        approved = copy.deepcopy(cand)
                        approved["locked_params"] = copy.deepcopy(cand)
                        # Structure-preserving parameter refinement on all collected transitions
                        self._refine_approved_2d_in_place(approved, action, t)
                        approved.update({
                            "claim": cid,
                            "action": action,
                            "target": t,
                            "decay_alpha": alpha,
                            "provenance_tag": PROVENANCE_CORE_SYNTHESIS,
                            "human_prior_grammar": HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
                            "origin_trigger": lock["origin_trigger"],
                            "approval_step": step,
                            "lock_step": lock["lock_step"],
                            "base_1d_loo_at_lock": lock["base_1d_loo_at_lock"],
                            "cand_2d_loo_at_lock": lock["cand_2d_loo_at_lock"],
                            "prospective_n": m,
                            "prospective_quads": list(lock["prospective_quads"]),
                            "prospective_t_evalue": round(et, 3),
                            "prospective_dp_evalue": round(ed, 3),
                            "prospective_base_mse": round(p_base_mse, 6),
                            "prospective_cand_mse": round(p_cand_mse, 6),
                            "reused_in_goals": 0,
                        })
                        self.knowledge[cid] = approved
                        self.synthesis_log.append({
                            "step": step,
                            "event": "APPROVED_2D_COMPOSITE",
                            "claim": cid,
                            "op": approved["op"],
                            "sensors": [approved["s1"], approved["s2"]],
                            "prospective_n": m,
                            "prospective_t_evalue": round(et, 3),
                            "prospective_base_mse": round(p_base_mse, 6),
                            "prospective_cand_mse": round(p_cand_mse, 6),
                            "provenance_tag": PROVENANCE_CORE_SYNTHESIS,
                        })
                        to_remove.append(cid)
                        updates.append({"event": "APPROVED_2D", "claim": cid, "step": step, "op": approved["op"]})
                        continue

                if lock["prospective_total_seen"] >= 32 or (
                    m >= 10 and (sum(lock["prospective_diffs"]) / m) < 0.0
                ):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.rejected_candidates.append({
                        "claim": cid, "kind": "2D", "op": lock["candidate"]["op"],
                        "sensors": [lock["candidate"]["s1"], lock["candidate"]["s2"]],
                        "lock_step": lock["lock_step"], "reject_step": step, "prospective_n": m,
                    })
                    to_remove.append(cid)
                    updates.append({"event": "REJECTED_2D", "claim": cid, "step": step})

        for cid in to_remove:
            self.locked_candidates.pop(cid, None)
        return updates

    def _refine_approved_2d_in_place(self, rule: Dict[str, Any], a: int, t: int) -> None:
        """Refit parameters of an ALREADY APPROVED 2D structure on accumulated experience."""
        X, y, alpha = self._claim_xy(a, t)
        if len(y) < 12:
            return
        s1, s2 = int(rule["s1"]), int(rule["s2"])
        rule["decay_alpha"] = round(alpha, 6)
        if rule["op"] == "PARTITION_2D":
            refit, _ = _fit_2d_partition_loo(X, y, t, s1, s2)
            if refit is not None:
                rule["cut1"] = refit["cut1"]
                rule["cut2"] = refit["cut2"]
                rule["leaves"] = refit["leaves"]
        elif rule["op"] == "PRODUCT_2D":
            refit, _ = _fit_2d_product_loo(X, y, s1, s2)
            if refit is not None:
                rule["coef"] = refit["coef"]

    # -----------------------------------------------------------------
    # Question Generation (H2 + H3: Active Multi-Sensor Quadrant Probes)
    # -----------------------------------------------------------------
    def _build_question_candidates(self, obs: Sequence[float], step: int) -> List[Dict[str, Any]]:
        """Generate structured relational inquiry questions from internal experience only."""
        cands: List[Dict[str, Any]] = []
        ctrl = self.controllable_sensors()

        # Priority 1: Active discriminating questions for locked 2D or 1D candidates!
        for cid, lock in sorted(self.locked_candidates.items()):
            a = lock["action"]
            t = lock["target"]
            if lock["kind"] == "2D":
                cand = lock["candidate"]
                base = lock["baseline"]
                s1, s2 = int(cand["s1"]), int(cand["s2"])
                c1, c2 = float(cand["cut1"]), float(cand["cut2"])
                q_counts = lock["prospective_quads"]
                # Score each quadrant by disagreement / (1 + prospective_visits)
                q_scores = []
                for q in range(4):
                    probe_st = [0.0] * self.width
                    probe_st[s1] = c1 + 0.55 if (q & 2) else c1 - 0.55
                    probe_st[s2] = c2 + 0.55 if (q & 1) else c2 - 0.55
                    dis = abs(eval_model_delta(cand, probe_st) - eval_model_delta(base, probe_st))
                    score = (dis + 0.05) / (1.0 + q_counts[q])
                    q_scores.append((score, q, dis))
                q_scores.sort(key=lambda z: (-z[0], z[1]))
                t_margin = 0.46
                for rank_idx, (sc, q, dis) in enumerate(q_scores[:2]):
                    cands.append({
                        "priority": 100.0 + sc - 0.5 * rank_idx,
                        "question_id": f"q_disc2d_{step}_{cid}_q{q}",
                        "source": "PROTOMIND_CORE_GENERATED",
                        "trigger_type": "COMPOSITE_2D_DISCRIMINATION",
                        "target_action": a,
                        "target_sensor": t,
                        "condition_sensors": [s1, s2],
                        "cuts": [round(c1, 4), round(c2, 4)],
                        "target_quadrant": int(q),
                        "target_margin": t_margin,
                        "expected_disagreement": round(dis, 4),
                    })
            else:
                cand = lock["candidate"]
                s1, c1 = int(cand["s1"]), float(cand["cut1"])
                sides = lock["prospective_sides"]
                for side in (0, 1) if sides[0] <= sides[1] else (1, 0):
                    cands.append({
                        "priority": 90.0 - 0.5 * sides[side],
                        "question_id": f"q_conf1d_{step}_{cid}_s{side}",
                        "source": "PROTOMIND_CORE_GENERATED",
                        "trigger_type": "CONFIRM_1D_HYPOTHESIS",
                        "target_action": a,
                        "target_sensor": t,
                        "condition_sensors": [s1],
                        "cuts": [round(c1, 4)],
                        "target_quadrant": int(side),
                    })

        # Priority 2: Unexplained variance 2D quadrant coverage probe (solves XOR cold-start!)
        ranked = self._candidate_claims_by_unexplained_var()
        for var_score, a, t in ranked[:2]:
            cid = f"{a}:{t}"
            if cid in self.locked_candidates:
                continue
            X, _, _ = self._claim_xy(a, t)
            # Choose condition sensors from controllable sensors (excluding target)
            cs = [s for s in ctrl if s != t]
            if len(cs) >= 2 and self.allow_2d:
                s1, s2 = cs[0], cs[1]
                q_counts = [0, 0, 0, 0]
                for row in X:
                    q_counts[_quad_index(row, s1, 0.0, s2, 0.0)] += 1
                # Prefer least-visited quadrant to defeat biased-reset skew!
                q_order = sorted(range(4), key=lambda q: (q_counts[q], q))
                for r_idx, q in enumerate(q_order[:2]):
                    cands.append({
                        "priority": 60.0 + min(var_score, 10.0) - 2.0 * q_counts[q] - 0.5 * r_idx,
                        "question_id": f"q_var2d_{step}_{cid}_q{q}",
                        "source": "PROTOMIND_CORE_GENERATED",
                        "trigger_type": "UNEXPLAINED_VARIANCE_2D_PROBE",
                        "target_action": a,
                        "target_sensor": t,
                        "condition_sensors": [s1, s2],
                        "cuts": [0.0, 0.0],
                        "target_quadrant": int(q),
                    })
            elif cs:
                s1 = cs[0]
                s_counts = [0, 0]
                for row in X:
                    s_counts[1 if row[s1] >= 0.0 else 0] += 1
                side = 0 if s_counts[0] <= s_counts[1] else 1
                cands.append({
                    "priority": 55.0 + min(var_score, 10.0),
                    "question_id": f"q_var1d_{step}_{cid}_s{side}",
                    "source": "PROTOMIND_CORE_GENERATED",
                    "trigger_type": "UNEXPLAINED_VARIANCE_1D_PROBE",
                    "target_action": a,
                    "target_sensor": t,
                    "condition_sensors": [s1],
                    "cuts": [0.0],
                    "target_quadrant": int(side),
                })

        cands.sort(key=lambda q: (-q["priority"], q["question_id"]))
        return cands

    # -----------------------------------------------------------------
    # Prepare / Act / Observe Interface (IPC-Compatible)
    # -----------------------------------------------------------------
    def prepare(self, obs: Sequence[float], *, step: int, generate: Optional[bool] = None) -> Dict[str, Any]:
        self._last_obs = [float(x) for x in obs]
        self._last_step = int(step)
        do_gen = self.use_questions if generate is None else bool(generate)

        selected = None
        alternatives: List[Dict[str, Any]] = []
        if do_gen and min(self.action_counts) >= 2:
            cands = self._build_question_candidates(self._last_obs, step)
            if cands:
                selected = cands[0]
                alternatives = cands[1:5]
                self.compute_costs["questions_generated"] += 1

        prep = {
            "step": int(step),
            "selected": selected,
            "alternatives": alternatives,
            "n_candidates": len(alternatives) + (1 if selected else 0),
        }
        self._last_prep = prep
        return prep

    def _steer_toward_question(self, obs: Sequence[float], q: Dict[str, Any]) -> Tuple[int, str]:
        """Use learned dynamics to steer 1 or 2 sensors into question's target quadrant, then test."""
        target_act = int(q["target_action"])
        if not self.allow_steering:
            return target_act, "DIRECT_NO_STEER"

        smap = self.learned_steering_map()
        sensors = q["condition_sensors"]
        cuts = q["cuts"]
        tq = int(q["target_quadrant"])
        margin = float(q.get("target_margin", 0.25))

        if len(sensors) == 2:
            s1, s2 = int(sensors[0]), int(sensors[1])
            c1, c2 = float(cuts[0]), float(cuts[1])
            want1 = 1 if (tq & 2) else -1
            want2 = 1 if (tq & 1) else -1
            ok1 = (obs[s1] >= c1 + margin) if want1 == 1 else (obs[s1] <= c1 - margin)
            ok2 = (obs[s2] >= c2 + margin) if want2 == 1 else (obs[s2] <= c2 - margin)

            # Check deficits; steer whichever sensor is further from its target region
            deficits = []
            if not ok1 and s1 in smap and want1 in smap[s1]:
                gap1 = (c1 + margin - obs[s1]) if want1 == 1 else (obs[s1] - (c1 - margin))
                deficits.append((gap1, smap[s1][want1][0]))
            if not ok2 and s2 in smap and want2 in smap[s2]:
                gap2 = (c2 + margin - obs[s2]) if want2 == 1 else (obs[s2] - (c2 - margin))
                deficits.append((gap2, smap[s2][want2][0]))
            if deficits:
                deficits.sort(key=lambda z: -z[0])
                self.compute_costs["steering_actions_taken"] += 1
                self.compute_costs["planning_steps"] += 1
                return int(deficits[0][1]), "STEER_2D_QUADRANT"
            return target_act, "TEST_2D_QUADRANT"

        if len(sensors) == 1:
            s1, c1 = int(sensors[0]), float(cuts[0])
            want1 = 1 if tq == 1 else -1
            ok1 = (obs[s1] >= c1 + margin) if want1 == 1 else (obs[s1] <= c1 - margin)
            if not ok1 and s1 in smap and want1 in smap[s1]:
                self.compute_costs["steering_actions_taken"] += 1
                self.compute_costs["planning_steps"] += 1
                return int(smap[s1][want1][0]), "STEER_1D_SIDE"
            return target_act, "TEST_1D_SIDE"

        return target_act, "DIRECT_TEST"

    def _act_a3_strong_qfree(self, obs: Sequence[float], draw: int) -> Tuple[int, str]:
        """Genuinely strong question-free model-selection & exploration baseline.

        Has identical dynamics learning, noise-trap avoidance, and full 1D+2D LOO-CV model
        selection + prospective e-process approval, WITHOUT generating relational questions
        or targeting specific 2D-vs-1D disagreement regions. Uses count-based state dispersion
        + periodic execution of high-variance non-noise actions across state quadrants.
        """
        for a in range(self.actions):
            if self.action_counts[a] < 3:
                return a, "A3_WARMUP"

        ctrl = self.controllable_sensors()
        smap = self.learned_steering_map()
        key_sensors = ctrl[:2] if len(ctrl) >= 2 else [0, 1]
        cur_bin = tuple(1 if obs[s] >= 0.0 else 0 for s in key_sensors)
        cur_deep = all(abs(obs[s]) >= 0.30 for s in key_sensors)

        ranked = self._candidate_claims_by_unexplained_var()
        high_var_act = ranked[0][1] if ranked else None

        # Question-free cadence: execute high-variance action when current quadrant is under-sampled
        # and away from the origin (still zero relational questions or locked disagreement targeting!).
        if high_var_act is not None:
            bin_counts = [
                self._a3_bin_counts.get(f"hv:{high_var_act}:{(b0, b1)}", 0)
                for b0 in (0, 1) for b1 in (0, 1)
            ]
            cur_hv = self._a3_bin_counts.get(f"hv:{high_var_act}:{cur_bin}", 0)
            min_hv = min(bin_counts)
            if (cur_deep and cur_hv <= min_hv + 1) or (self._last_step % 4 == 0 and cur_hv <= min_hv + 3):
                bkey = f"hv:{high_var_act}:{cur_bin}"
                self._a3_bin_counts[bkey] = cur_hv + 1
                self.compute_costs["planning_steps"] += 1
                return int(high_var_act), "A3_QFREE_HV_SAMPLE"

        # Disperse state via non-noise steering actions toward least-sampled state quadrant
        steer_acts = sorted({a for d in smap.values() for a, _ in d.values()})
        if steer_acts:
            # Find least-sampled quadrant for high_var_act (pure state-coverage dispersion)
            target_q = min(
                ((0, 0), (0, 1), (1, 0), (1, 1)),
                key=lambda b: (self._a3_bin_counts.get(f"hv:{high_var_act}:{b}", 0), b),
            )
            best_a = steer_acts[draw % len(steer_acts)]
            best_sc = -1e9
            for sa in steer_acts:
                pn = self.predict_next_state(obs, sa)
                # Score progress toward target quadrant center (+0.55 / -0.55)
                dist = sum(abs(pn[s] - (0.55 if tb == 1 else -0.55)) for s, tb in zip(key_sensors, target_q))
                sc = -dist + 0.02 * (((sa + draw) % len(steer_acts)) / max(1, len(steer_acts)))
                if sc > best_sc:
                    best_sc = sc
                    best_a = sa
            self.compute_costs["planning_steps"] += 1
            return int(best_a), "A3_QFREE_DISPERSE"

        non_noise = [a for a in range(self.actions) if not self.is_noise_trap(a)]
        pool = non_noise if non_noise else list(range(self.actions))
        self.compute_costs["planning_steps"] += 1
        return int(pool[draw % len(pool)]), "A3_QFREE_FALLBACK"

    def act(
        self,
        *,
        draw: int,
        effective_question: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        assert self._last_obs is not None
        obs = self._last_obs
        self._last_question = effective_question

        # All arms get identical minimal warmup (2 visits per action) so dynamics exist
        if min(self.action_counts) < 2:
            for a in range(self.actions):
                if self.action_counts[a] < 2:
                    action, mode = a, "WARMUP"
                    break
        elif self.arm == "E2_A1_EXPANDED_NO_Q":
            action, mode = int(draw % self.actions), "A1_UNIFORM_NO_Q"
        elif self.arm == "E2_A3_STRONG_QFREE_MODEL_SELECT":
            action, mode = self._act_a3_strong_qfree(obs, draw)
        elif effective_question is not None:
            action, mode = self._steer_toward_question(obs, effective_question)
        else:
            # No active unexplained variance / all confirmed -> mild exploration avoiding noise traps
            non_noise = [a for a in range(self.actions) if not self.is_noise_trap(a)]
            pool = non_noise if non_noise else list(range(self.actions))
            action = int(pool[draw % len(pool)])
            mode = "QUIET_EXPLORE"

        self._last_action = int(action)
        return {
            "action": int(action),
            "decision_mode": mode,
            "question_id": effective_question["question_id"] if effective_question else None,
            "question_trigger": effective_question["trigger_type"] if effective_question else None,
        }

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        assert self._last_obs is not None and self._last_action is not None
        obs = self._last_obs
        a = self._last_action
        step = self._last_step
        nxt = [float(x) for x in next_obs]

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

        # 1. Update strictly prospective e-processes on existing locked candidates
        updates = self._update_prospective_locks(step, obs, a, nxt)

        # 2. Periodically refine already-approved 2D rule parameters (same structure only!)
        if step % 15 == 0:
            for cid, rule in self.knowledge.items():
                if rule["op"] in ("PARTITION_2D", "PRODUCT_2D") and rule["action"] == a:
                    self._refine_approved_2d_in_place(rule, rule["action"], rule["target"])

        # 3. Synthesize & lock new candidate representations from unexplained residuals
        if step >= 18 and step % 4 == 0:
            updates.extend(self._maybe_synthesize_and_lock(step))

        return {"step": step, "updates": updates}

    # -----------------------------------------------------------------
    # Multi-Step Goal Planning & Reuse Interventions (H4)
    # -----------------------------------------------------------------
    def plan_goal_action(
        self,
        obs: Sequence[float],
        *,
        target_sensor: int,
        desired_sign: int,
        min_delta: float,
        remaining_steps: int,
        reuse_mode: str = "ALLOW",
        draw: int = 0,
    ) -> int:
        """Multi-step forward search over learned dynamics + approved knowledge rules.

        Supports causal reuse interventions:
          - ALLOW: use full approved knowledge (1D + synthesized 2D)
          - DENY: hide all approved knowledge
          - SHUFFLE: permute sensors/leaves across knowledge rules
          - DROP_2D_KEEP_1D: strip synthesized 2D rules, keeping only 1D rules
          - REPLACE_WRONG_2D: invert signs of synthesized 2D rule predictions
        """
        if reuse_mode == "DENY":
            return int(draw % self.actions)

        # Build effective knowledge map under the requested intervention
        eff_rules: List[Dict[str, Any]] = []
        for cid, r in self.knowledge.items():
            if int(r["target"]) != int(target_sensor):
                continue
            if reuse_mode == "DROP_2D_KEEP_1D" and r["op"] in ("PARTITION_2D", "PRODUCT_2D"):
                continue
            rc = copy.deepcopy(r)
            if reuse_mode == "SHUFFLE":
                if "s1" in rc:
                    rc["s1"] = (rc["s1"] + 1) % self.width
                if "s2" in rc:
                    rc["s2"] = (rc["s2"] + 2) % self.width
                if "leaves" in rc:
                    rc["leaves"] = list(reversed(rc["leaves"]))
                if "coef" in rc:
                    rc["coef"] = [-v for v in rc["coef"]]
            elif reuse_mode == "REPLACE_WRONG_2D" and rc["op"] in ("PARTITION_2D", "PRODUCT_2D"):
                if "leaves" in rc:
                    rc["leaves"] = [-v for v in rc["leaves"]]
                if "coef" in rc:
                    rc["coef"] = [-v for v in rc["coef"]]
            eff_rules.append(rc)

        if not eff_rules:
            return int(draw % self.actions)

        # Pick strongest rule for target_sensor (prefer approved 2D composite if present)
        eff_rules.sort(key=lambda r: (1 if r["op"] in ("PARTITION_2D", "PRODUCT_2D") else 0), reverse=True)
        rule = eff_rules[0]
        law_act = int(rule["action"])
        if reuse_mode == "ALLOW":
            orig = self.knowledge.get(rule["claim"])
            if orig is not None:
                orig["reused_in_goals"] = int(orig.get("reused_in_goals", 0)) + 1

        # If firing law_act RIGHT NOW satisfies goal margin, fire it!
        cur_delta = eval_model_delta(rule, obs)
        if cur_delta * desired_sign >= min_delta + 0.05:
            return law_act
        if remaining_steps <= 1:
            return law_act

        # Depth-bounded BFS over learned steering actions to reach a state satisfying rule*desired_sign >= min_delta
        smap = self.learned_steering_map()
        steer_acts = sorted({a for d in smap.values() for a, _ in d.values()})
        if not steer_acts:
            return law_act

        # BFS queue: (state, first_action, depth)
        best_first = law_act
        best_score = cur_delta * desired_sign
        queue: List[Tuple[List[float], Optional[int], int]] = [(list(obs), None, 0)]
        max_depth = min(remaining_steps - 1, 4)
        visited = set()

        while queue:
            st, first_a, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for sa in steer_acts:
                nxt = self.predict_next_state(st, sa)
                fa = sa if first_a is None else first_a
                d_pred = eval_model_delta(rule, nxt) * desired_sign
                # Prefer earliest step that clears threshold with comfortable margin
                score = d_pred - 0.03 * (depth + 1)
                if d_pred >= min_delta + 0.08:
                    return int(fa)
                if score > best_score:
                    best_score = score
                    best_first = int(fa)
                sig = tuple(round(nxt[s], 1) for s in sorted(smap.keys()))
                if (sig, depth + 1) not in visited and len(visited) < 80:
                    visited.add((sig, depth + 1))
                    queue.append((nxt, fa, depth + 1))

        return int(best_first)
