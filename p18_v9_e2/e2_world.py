"""Leak-free E2 Multi-Variable / Non-Linear Worlds, Exact 3-Way 1D Oracle Baselines,
Adversarial Null Regimes, and Unseen Multi-Step Goal Tasks for P18-v9 / E2.

STRICT INFORMATION ISOLATION:
  - Hidden law specifications (kind, sensors, cuts, magnitude, action roles) NEVER cross
    into any Core. Core receives ONLY:
      * numeric obs: List[float]
      * allowed action count: int (0..ACTIONS-1)
      * legitimate numeric goals: (target_sensor, desired_sign, min_delta, horizon)
      * its own internal experience & memory.
  - All oracle / 1D-ceiling functions are strictly Evaluator-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

E2_WORLD_KINDS = (
    "E2_CONJUNCTION_AND",
    "E2_XOR_INTERACTION",
    "E2_BILINEAR_PRODUCT",
    "E2_SIMPLE_1D_CONTROL",
    "E2_NULL_NOISE_CONTROL",
)

E2_NONLINEAR_KINDS = (
    "E2_CONJUNCTION_AND",
    "E2_XOR_INTERACTION",
    "E2_BILINEAR_PRODUCT",
)

E2_ADVERSARIAL_REGIMES = (
    "ADV_HETEROSCEDASTIC",
    "ADV_AUTOCORRELATED",
    "ADV_HEAVY_TAIL",
    "ADV_NONSTATIONARY",
    "ADV_CONFOUNDED_LIN",
    "ADV_SELECTION_BIAS",
)


def canonical_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class E2HiddenSpec:
    kind: str
    action: int
    target: int
    sensor_a: int
    sensor_b: int
    cut_a: float
    cut_b: float
    magnitude: float


class E2World:
    """Leak-free E2 multi-variable environment with clone() & deterministic stepping."""

    WIDTH = 6
    ACTIONS = 6
    DECAY = 0.85
    STEER_STEP = 0.65

    def __init__(
        self,
        seed: int,
        kind: str,
        *,
        obs_noise_std: float = 0.015,
        include_noise_trap: bool = True,
    ) -> None:
        if kind not in E2_WORLD_KINDS:
            raise ValueError(f"unknown E2 world kind: {kind}")
        self.seed = int(seed)
        self.kind = kind
        self.obs_noise_std = float(obs_noise_std)
        self.include_noise_trap = bool(include_noise_trap)
        self.rng = random.Random(self.seed)
        self.state: List[float] = [0.0] * self.WIDTH

        perm_s = list(range(self.WIDTH))
        perm_a = list(range(self.ACTIONS))
        self.rng.shuffle(perm_s)
        self.rng.shuffle(perm_a)

        self.s_a, self.s_b, self.s_target = perm_s[0], perm_s[1], perm_s[2]
        self.act_sa_lo, self.act_sa_hi = perm_a[0], perm_a[1]
        self.act_sb_lo, self.act_sb_hi = perm_a[2], perm_a[3]
        self.act_law = perm_a[4]
        self.act_noise = perm_a[5]

        sgn = 1.0 if self.rng.random() < 0.5 else -1.0
        self._spec = E2HiddenSpec(
            kind=kind,
            action=self.act_law,
            target=self.s_target,
            sensor_a=self.s_a,
            sensor_b=self.s_b,
            cut_a=round(self.rng.uniform(-0.15, 0.15), 4),
            cut_b=round(self.rng.uniform(-0.15, 0.15), 4),
            magnitude=round(sgn * self.rng.uniform(0.55, 0.70), 4),
        )

    def clone(self) -> "E2World":
        dup = E2World.__new__(E2World)
        dup.seed = self.seed
        dup.kind = self.kind
        dup.obs_noise_std = self.obs_noise_std
        dup.include_noise_trap = self.include_noise_trap
        dup.rng = random.Random()
        dup.rng.setstate(self.rng.getstate())
        dup.state = list(self.state)
        dup.s_a = self.s_a
        dup.s_b = self.s_b
        dup.s_target = self.s_target
        dup.act_sa_lo = self.act_sa_lo
        dup.act_sa_hi = self.act_sa_hi
        dup.act_sb_lo = self.act_sb_lo
        dup.act_sb_hi = self.act_sb_hi
        dup.act_law = self.act_law
        dup.act_noise = self.act_noise
        dup._spec = self._spec
        return dup

    def evaluator_spec(self) -> Dict[str, Any]:
        """Evaluator-only metadata. NEVER exposed to any Core."""
        return {
            "seed": self.seed,
            "kind": self.kind,
            "action": self._spec.action,
            "target": self._spec.target,
            "sensor_a": self._spec.sensor_a,
            "sensor_b": self._spec.sensor_b,
            "cut_a": self._spec.cut_a,
            "cut_b": self._spec.cut_b,
            "magnitude": self._spec.magnitude,
            "act_sa_lo": self.act_sa_lo,
            "act_sa_hi": self.act_sa_hi,
            "act_sb_lo": self.act_sb_lo,
            "act_sb_hi": self.act_sb_hi,
            "act_noise": self.act_noise,
        }

    def law_delta(self, st: Sequence[float]) -> float:
        sp = self._spec
        if sp.kind == "E2_NULL_NOISE_CONTROL":
            return 0.0
        if sp.kind == "E2_SIMPLE_1D_CONTROL":
            return sp.magnitude if st[sp.sensor_a] >= sp.cut_a else -sp.magnitude
        if sp.kind == "E2_CONJUNCTION_AND":
            cond = (st[sp.sensor_a] >= sp.cut_a) and (st[sp.sensor_b] >= sp.cut_b)
            return sp.magnitude if cond else -0.35 * sp.magnitude
        if sp.kind == "E2_XOR_INTERACTION":
            a_hi = st[sp.sensor_a] >= sp.cut_a
            b_hi = st[sp.sensor_b] >= sp.cut_b
            return sp.magnitude if (a_hi ^ b_hi) else -sp.magnitude
        if sp.kind == "E2_BILINEAR_PRODUCT":
            return max(-1.2, min(1.2, 1.85 * sp.magnitude * st[sp.sensor_a] * st[sp.sensor_b]))
        raise ValueError(sp.kind)

    def quadrant_of(self, st: Sequence[float]) -> int:
        """Evaluator-only quadrant index in {0:(--), 1:(-+), 2:(+-), 3:(++)}."""
        a_hi = 1 if st[self.s_a] >= self._spec.cut_a else 0
        b_hi = 1 if st[self.s_b] >= self._spec.cut_b else 0
        return (a_hi << 1) | b_hi

    def reset(self, *, unbiased: bool = False) -> List[float]:
        if unbiased:
            self.state = [self.rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
        else:
            self.state = [self.rng.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
            self.state[self.s_a] = self.rng.uniform(-0.90, -0.25)
            self.state[self.s_b] = self.rng.uniform(-0.90, -0.25)
        return [float(round(x, 6)) for x in self.state]

    def deterministic_next_state(self, st: Sequence[float], action: int) -> List[float]:
        nxt = [self.DECAY * st[j] for j in range(self.WIDTH)]
        if action == self.act_sa_lo:
            nxt[self.s_a] = self.DECAY * st[self.s_a] - self.STEER_STEP
        elif action == self.act_sa_hi:
            nxt[self.s_a] = self.DECAY * st[self.s_a] + self.STEER_STEP
        elif action == self.act_sb_lo:
            nxt[self.s_b] = self.DECAY * st[self.s_b] - self.STEER_STEP
        elif action == self.act_sb_hi:
            nxt[self.s_b] = self.DECAY * st[self.s_b] + self.STEER_STEP
        elif action == self.act_law:
            nxt[self.s_target] = self.DECAY * st[self.s_target] + self.law_delta(st)
        return [max(-2.5, min(2.5, float(v))) for v in nxt]

    def step(self, action: int) -> List[float]:
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action: {action}")
        nxt = self.deterministic_next_state(self.state, action)
        if self.kind == "E2_NULL_NOISE_CONTROL":
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, 0.55))) for v in nxt]
        elif self.include_noise_trap and action == self.act_noise:
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, 0.55))) for v in nxt]
        elif self.obs_noise_std > 0.0:
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, self.obs_noise_std))) for v in nxt]
        self.state = nxt
        return [float(round(x, 6)) for x in self.state]

    def generate_heldout_splits(
        self,
        *,
        n_uniform_train: int = 600,
        n_uniform_eval: int = 400,
        n_balanced_eval: int = 200,
    ) -> Dict[str, List[Tuple[List[float], int, List[float]]]]:
        """Generate strictly disjoint evaluator splits:
          - uniform_train: for fitting exact empirical 1D oracle models
          - uniform_eval: independent uniform [-0.95, 0.95]^W (includes boundary strip)
          - balanced_eval: independent 4-quadrant balanced around true (cut_a, cut_b)
        """
        rng_tr = random.Random(self.seed ^ 0x1111AAAA)
        rng_ev = random.Random(self.seed ^ 0x2222BBBB)
        rng_ba = random.Random(self.seed ^ 0x3333CCCC)

        def _make_uniform(rng: random.Random, n: int) -> List[Tuple[List[float], int, List[float]]]:
            out = []
            for _ in range(n):
                st = [rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
                tr = self.deterministic_next_state(st, self.act_law)
                out.append(([float(round(x, 6)) for x in st], self.act_law, [float(round(x, 6)) for x in tr]))
            return out

        bal = []
        ca, cb = self._spec.cut_a, self._spec.cut_b
        for i in range(n_balanced_eval):
            st = [rng_ba.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
            q = i % 4
            st[self.s_a] = rng_ba.uniform(-0.95, ca - 0.05) if q in (0, 1) else rng_ba.uniform(ca + 0.05, 0.95)
            st[self.s_b] = rng_ba.uniform(-0.95, cb - 0.05) if q in (0, 2) else rng_ba.uniform(cb + 0.05, 0.95)
            tr = self.deterministic_next_state(st, self.act_law)
            bal.append(([float(round(x, 6)) for x in st], self.act_law, [float(round(x, 6)) for x in tr]))

        return {
            "uniform_train": _make_uniform(rng_tr, n_uniform_train),
            "uniform_eval": _make_uniform(rng_ev, n_uniform_eval),
            "balanced_eval": bal,
        }

    def generate_unseen_goal_tasks(self, n_tasks: int = 16) -> List[Dict[str, Any]]:
        """Generate multi-step unseen goal tasks requiring 1D or 2D quadrant positioning.

        Core receives ONLY: init_state, target_sensor, desired_sign (+1/-1), min_delta, horizon.
        Start states are deliberately placed in quadrants whose immediate act_law delta has
        the OPPOSITE sign to desired_sign (so passive/no-steer fails!).
        """
        if self.kind == "E2_NULL_NOISE_CONTROL":
            return []
        rng_g = random.Random(self.seed ^ 0x7777EEEE)
        tasks: List[Dict[str, Any]] = []
        ca, cb = self._spec.cut_a, self._spec.cut_b
        for idx in range(n_tasks):
            desired_sign = 1 if (idx % 2 == 0) else -1
            # Sample a starting state where immediate act_law yields opposite sign (or low magnitude)
            chosen_st = None
            for _ in range(40):
                st = [rng_g.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
                # Avoid exact boundary
                if abs(st[self.s_a] - ca) < 0.15 or abs(st[self.s_b] - cb) < 0.15:
                    continue
                d0 = self.law_delta(st)
                if d0 * desired_sign < 0.0:
                    chosen_st = [float(round(x, 6)) for x in st]
                    break
            if chosen_st is None:
                chosen_st = [float(round(rng_g.uniform(-0.85, 0.85), 6)) for _ in range(self.WIDTH)]
            tasks.append({
                "goal_id": f"e2_goal_{idx:02d}",
                "init_state": chosen_st,
                "target_sensor": int(self.s_target),
                "desired_sign": int(desired_sign),
                "min_delta": 0.25 if self.kind != "E2_BILINEAR_PRODUCT" else 0.20,
                "horizon": 7,
            })
        return tasks


class E2AdversarialNullWorld:
    """6-regime Adversarial Null environment (zero true conditional 1D or 2D law) for E2 H5."""

    WIDTH = 6
    ACTIONS = 6
    DECAY = 0.85
    STEER_STEP = 0.65

    def __init__(self, seed: int, regime: str) -> None:
        if regime not in E2_ADVERSARIAL_REGIMES:
            raise ValueError(f"unknown adversarial regime: {regime}")
        self.seed = int(seed)
        self.regime = regime
        self.rng = random.Random(self.seed)
        self.state: List[float] = [0.0] * self.WIDTH
        self._step_idx = 0
        self._prev_eps = [0.0] * self.WIDTH

        perm_s = list(range(self.WIDTH))
        perm_a = list(range(self.ACTIONS))
        self.rng.shuffle(perm_s)
        self.rng.shuffle(perm_a)
        self.s_a, self.s_b = perm_s[0], perm_s[1]
        self.act_sa_lo, self.act_sa_hi = perm_a[0], perm_a[1]
        self.act_sb_lo, self.act_sb_hi = perm_a[2], perm_a[3]
        self.act_conf = perm_a[4]
        self.conf_target = perm_s[2]
        self._lin_w = [self.rng.uniform(-0.35, 0.35) for _ in range(self.WIDTH)]

    def reset(self, *, unbiased: bool = False) -> List[float]:
        self._prev_eps = [0.0] * self.WIDTH
        if unbiased:
            self.state = [self.rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
        else:
            self.state = [self.rng.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
            self.state[self.s_a] = self.rng.uniform(-0.90, -0.25)
            self.state[self.s_b] = self.rng.uniform(-0.90, -0.25)
        return [float(round(x, 6)) for x in self.state]

    def _draw_noise(self, st: Sequence[float], j: int) -> float:
        if self.regime == "ADV_HETEROSCEDASTIC":
            scale = 0.12 + 0.65 * abs(st[self.s_a]) + 0.40 * abs(st[self.s_b])
            return self.rng.gauss(0.0, scale)
        if self.regime == "ADV_AUTOCORRELATED":
            e = 0.72 * self._prev_eps[j] + self.rng.gauss(0.0, 0.35)
            self._prev_eps[j] = e
            return e
        if self.regime == "ADV_HEAVY_TAIL":
            # Student-t(df=3) scaled heavy tail
            g = self.rng.gauss(0.0, 1.0)
            chi2 = sum(self.rng.gauss(0.0, 1.0) ** 2 for _ in range(3))
            return 0.32 * g / math.sqrt(max(1e-6, chi2 / 3.0))
        if self.regime == "ADV_NONSTATIONARY":
            drift = 0.45 * math.sin(2.0 * math.pi * self._step_idx / 45.0)
            return drift + self.rng.gauss(0.0, 0.35)
        if self.regime == "ADV_CONFOUNDED_LIN":
            # Pure linear confounding without ANY threshold or interaction!
            base = 0.28 * st[self.s_a] - 0.22 * st[self.s_b] if j == self.conf_target else 0.0
            return base + self.rng.gauss(0.0, 0.42)
        if self.regime == "ADV_SELECTION_BIAS":
            # Variance spikes specifically in positive quadrant (诱发 false selection!)
            scale = 0.75 if (st[self.s_a] >= 0.0 and st[self.s_b] >= 0.0) else 0.15
            return self.rng.gauss(0.0, scale)
        raise ValueError(self.regime)

    def step(self, action: int) -> List[float]:
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action: {action}")
        self._step_idx += 1
        st = self.state
        nxt = [self.DECAY * st[j] for j in range(self.WIDTH)]
        if action == self.act_sa_lo:
            nxt[self.s_a] = self.DECAY * st[self.s_a] - self.STEER_STEP
        elif action == self.act_sa_hi:
            nxt[self.s_a] = self.DECAY * st[self.s_a] + self.STEER_STEP
        elif action == self.act_sb_lo:
            nxt[self.s_b] = self.DECAY * st[self.s_b] - self.STEER_STEP
        elif action == self.act_sb_hi:
            nxt[self.s_b] = self.DECAY * st[self.s_b] + self.STEER_STEP
        nxt = [max(-2.5, min(2.5, nxt[j] + self._draw_noise(st, j))) for j in range(self.WIDTH)]
        self.state = nxt
        return [float(round(x, 6)) for x in self.state]


# =====================================================================
# EXACT 3-WAY 1D ORACLE BASELINES (STRICTLY EVALUATOR-ONLY)
# =====================================================================

def _fit_exact_1d_step_all_midpoints(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """O(N log N) exact search over EVERY unique midpoint threshold of sensor x.

    Returns (best_mse, cut, mean_lo, mean_hi).
    """
    n = len(x)
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]

    tot_y = float(np.sum(ys))
    tot_y2 = float(np.sum(ys * ys))
    best_mse = float(np.mean((ys - tot_y / n) ** 2))
    best_cut = 0.0
    best_m0 = tot_y / n
    best_m1 = tot_y / n

    csum = np.cumsum(ys)
    csum2 = np.cumsum(ys * ys)

    for i in range(n - 1):
        if xs[i] == xs[i + 1]:
            continue
        n0 = i + 1
        n1 = n - n0
        s0 = float(csum[i])
        s1 = tot_y - s0
        sq0 = float(csum2[i])
        sq1 = tot_y2 - sq0
        sse0 = max(0.0, sq0 - (s0 * s0) / n0)
        sse1 = max(0.0, sq1 - (s1 * s1) / n1)
        mse = (sse0 + sse1) / n
        if mse < best_mse:
            best_mse = mse
            best_cut = 0.5 * float(xs[i] + xs[i + 1])
            best_m0 = s0 / n0
            best_m1 = s1 / n1
    return best_mse, best_cut, best_m0, best_m1


def _fit_exact_1d_pwlin_all_midpoints(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """O(N log N) exact search over EVERY unique midpoint for 1D piecewise-linear model."""
    n = len(x)
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]

    # Prefix sums for exact O(1) OLS on left & right partitions
    px = np.cumsum(xs)
    px2 = np.cumsum(xs * xs)
    py = np.cumsum(ys)
    py2 = np.cumsum(ys * ys)
    pxy = np.cumsum(xs * ys)

    tx, tx2, ty, ty2, txy = float(px[-1]), float(px2[-1]), float(py[-1]), float(py2[-1]), float(pxy[-1])

    def _ols(cnt: int, sx: float, sx2: float, sy: float, sy2: float, sxy: float) -> Tuple[float, float, float]:
        mx = sx / cnt
        my = sy / cnt
        vx = sx2 - cnt * mx * mx
        if vx < 1e-10 or cnt < 3:
            sse = max(0.0, sy2 - cnt * my * my)
            return sse, 0.0, my
        cov = sxy - cnt * mx * my
        slope = cov / vx
        intercept = my - slope * mx
        # Exact residual sum of squares
        sse = max(0.0, sy2 - cnt * my * my - slope * cov)
        return sse, slope, intercept

    tot_sse, g_sl, g_in = _ols(n, tx, tx2, ty, ty2, txy)
    best_mse = tot_sse / n
    best_cut = 0.0
    best_lo = (g_sl, g_in)
    best_hi = (g_sl, g_in)

    for i in range(2, n - 3):
        if xs[i] == xs[i + 1]:
            continue
        n0 = i + 1
        n1 = n - n0
        sse0, sl0, in0 = _ols(n0, float(px[i]), float(px2[i]), float(py[i]), float(py2[i]), float(pxy[i]))
        sse1, sl1, in1 = _ols(
            n1, tx - float(px[i]), tx2 - float(px2[i]), ty - float(py[i]), ty2 - float(py2[i]), txy - float(pxy[i])
        )
        mse = (sse0 + sse1) / n
        if mse < best_mse:
            best_mse = mse
            best_cut = 0.5 * float(xs[i] + xs[i + 1])
            best_lo = (sl0, in0)
            best_hi = (sl1, in1)
    return best_mse, best_cut, best_lo, best_hi


def _fit_1d_poly3(x: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    X = np.column_stack([np.ones_like(x), x, x * x, x * x * x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    return float(np.mean((y - pred) ** 2)), coef


def _eval_1d_model(model: Dict[str, Any], X: np.ndarray, y: np.ndarray) -> float:
    xs = X[:, model["sensor"]]
    kind = model["family"]
    if kind == "step_1d":
        pred = np.where(xs >= model["cut"], model["m1"], model["m0"])
    elif kind == "pwlin_1d":
        sl0, in0 = model["lo"]
        sl1, in1 = model["hi"]
        pred = np.where(xs >= model["cut"], sl1 * xs + in1, sl0 * xs + in0)
    elif kind == "poly3_1d":
        c = np.asarray(model["coef"], dtype=float)
        pred = c[0] + c[1] * xs + c[2] * (xs ** 2) + c[3] * (xs ** 3)
    else:
        raise ValueError(kind)
    return float(np.mean((y - pred) ** 2))


def fit_best_exact_1d_model(
    transitions: Sequence[Tuple[List[float], int, List[float]]],
    target_sensor: int,
    *,
    decay: float = 0.85,
) -> Dict[str, Any]:
    """Fit exact empirical best 1D model across ALL sensors (s != target) and ALL midpoints
    across {step_1d, pwlin_1d, poly3_1d}."""
    X = np.asarray([obs for obs, _, _ in transitions], dtype=float)
    y = np.asarray([nxt[target_sensor] - decay * obs[target_sensor] for obs, _, nxt in transitions], dtype=float)
    width = X.shape[1]

    best: Dict[str, Any] = {"train_mse": float("inf")}
    best_step: Dict[str, Any] = {"train_mse": float("inf")}

    for s in range(width):
        if s == target_sensor:
            continue
        xs = X[:, s]
        m_step, cut_s, m0, m1 = _fit_exact_1d_step_all_midpoints(xs, y)
        cand_step = {
            "family": "step_1d", "sensor": s, "cut": cut_s, "m0": m0, "m1": m1, "train_mse": m_step,
        }
        if m_step < best_step["train_mse"]:
            best_step = cand_step
        if m_step < best["train_mse"]:
            best = cand_step

        m_pw, cut_p, lo_p, hi_p = _fit_exact_1d_pwlin_all_midpoints(xs, y)
        if m_pw < best["train_mse"]:
            best = {
                "family": "pwlin_1d", "sensor": s, "cut": cut_p, "lo": lo_p, "hi": hi_p, "train_mse": m_pw,
            }

        m_poly, coef = _fit_1d_poly3(xs, y)
        if m_poly < best["train_mse"]:
            best = {
                "family": "poly3_1d", "sensor": s, "coef": coef.tolist(), "train_mse": m_poly,
            }

    return {"best_overall_1d": best, "best_step_1d": best_step}


def compute_theoretical_oracle_1d_bayes_mse(world: E2World, *, distribution: str = "balanced") -> float:
    """Analytical Bayes-optimal 1D MSE = min_{s != t} E[Var(delta_y | x_s)] using evaluator hidden spec.

    This is the exact theoretical floor achievable by ANY measurable 1D function g(x_s)
    under the specified state distribution ('balanced' or 'uniform').
    """
    sp = world._spec
    m = sp.magnitude
    if sp.kind in ("E2_NULL_NOISE_CONTROL", "E2_SIMPLE_1D_CONTROL"):
        return 0.0

    if distribution == "balanced":
        # Both x_a and x_b are 50/50 below/above cut_a, cut_b independently.
        # On balanced_eval: x_a in [-0.95, ca-0.05] (prob 0.5) or [ca+0.05, 0.95] (prob 0.5)
        if sp.kind == "E2_CONJUNCTION_AND":
            # Given x_a < ca: delta = -0.35m (Var=0). Given x_a >= ca: 50/50 between -0.35m and +m -> Var = (0.675m)^2
            return round(0.5 * ((0.675 * m) ** 2), 6)
        if sp.kind == "E2_XOR_INTERACTION":
            # Given any x_a, b_hi is 50/50 -> E[delta|x_a] = 0, Var = m^2
            return round(m * m, 6)
        if sp.kind == "E2_BILINEAR_PRODUCT":
            # Exact numerical integration over the 2D balanced density (200x200 midpoint rule)
            grid_a = np.concatenate([
                np.linspace(-0.95, sp.cut_a - 0.05, 100),
                np.linspace(sp.cut_a + 0.05, 0.95, 100),
            ])
            grid_b = np.concatenate([
                np.linspace(-0.95, sp.cut_b - 0.05, 100),
                np.linspace(sp.cut_b + 0.05, 0.95, 100),
            ])
            # Equal probability per half-interval (each has 100 points -> uniform weight!)
            AA, BB = np.meshgrid(grid_a, grid_b, indexing="ij")
            D = np.clip(1.85 * m * AA * BB, -1.2, 1.2)
            mse_given_a = float(np.mean(np.var(D, axis=1)))
            mse_given_b = float(np.mean(np.var(D, axis=0)))
            return round(min(mse_given_a, mse_given_b), 6)
        raise ValueError(sp.kind)

    if distribution == "uniform":
        # x_a, x_b ~ iid U[-0.95, 0.95]
        pa = (0.95 - sp.cut_a) / 1.90
        pb = (0.95 - sp.cut_b) / 1.90
        if sp.kind == "E2_CONJUNCTION_AND":
            # Conditioning on x_a: if x_a >= ca (prob pa), delta in {-0.35m, m} with prob (1-pb, pb)
            mse_a = pa * pb * (1.0 - pb) * ((1.35 * m) ** 2)
            mse_b = pb * pa * (1.0 - pa) * ((1.35 * m) ** 2)
            return round(min(mse_a, mse_b), 6)
        if sp.kind == "E2_XOR_INTERACTION":
            # Conditioning on x_a: delta in {-m, +m} with prob (1-pb, pb) -> Var = 4*pb*(1-pb)*m^2
            mse_a = 4.0 * pb * (1.0 - pb) * (m * m)
            mse_b = 4.0 * pa * (1.0 - pa) * (m * m)
            return round(min(mse_a, mse_b), 6)
        if sp.kind == "E2_BILINEAR_PRODUCT":
            g = np.linspace(-0.95, 0.95, 200)
            AA, BB = np.meshgrid(g, g, indexing="ij")
            D = np.clip(1.85 * m * AA * BB, -1.2, 1.2)
            return round(float(np.mean(np.var(D, axis=1))), 6)
        raise ValueError(sp.kind)

    raise ValueError(f"unknown distribution: {distribution}")


def compute_three_way_1d_baselines(
    world: E2World,
    splits: Dict[str, List[Tuple[List[float], int, List[float]]]],
) -> Dict[str, Any]:
    """Compute all 3 strictly separated 1D baselines on both balanced_eval and uniform_eval."""
    t = world.evaluator_spec()["target"]
    X_u_ev = np.asarray([o for o, _, _ in splits["uniform_eval"]], dtype=float)
    y_u_ev = np.asarray([n[t] - world.DECAY * o[t] for o, _, n in splits["uniform_eval"]], dtype=float)
    X_b_ev = np.asarray([o for o, _, _ in splits["balanced_eval"]], dtype=float)
    y_b_ev = np.asarray([n[t] - world.DECAY * o[t] for o, _, n in splits["balanced_eval"]], dtype=float)

    # 1. Exact empirical 1D fitted on disjoint uniform_train -> evaluated out-of-sample
    fit_tr = fit_best_exact_1d_model(splits["uniform_train"], t, decay=world.DECAY)
    oos_overall_uniform = _eval_1d_model(fit_tr["best_overall_1d"], X_u_ev, y_u_ev)
    oos_step_uniform = _eval_1d_model(fit_tr["best_step_1d"], X_u_ev, y_u_ev)
    oos_overall_balanced = _eval_1d_model(fit_tr["best_overall_1d"], X_b_ev, y_b_ev)
    oos_step_balanced = _eval_1d_model(fit_tr["best_step_1d"], X_b_ev, y_b_ev)

    # 2. Exact empirical 1D fitted IN-SAMPLE on eval splits (strictest empirical lower bound!)
    fit_u_in = fit_best_exact_1d_model(splits["uniform_eval"], t, decay=world.DECAY)
    fit_b_in = fit_best_exact_1d_model(splits["balanced_eval"], t, decay=world.DECAY)

    # 3. Theoretical Bayes-optimal 1D ceiling (analytical / evaluator hidden law)
    bayes_uniform = compute_theoretical_oracle_1d_bayes_mse(world, distribution="uniform")
    bayes_balanced = compute_theoretical_oracle_1d_bayes_mse(world, distribution="balanced")

    const_var_uniform = float(np.var(y_u_ev))
    const_var_balanced = float(np.var(y_b_ev))

    return {
        "constant_variance": {
            "uniform_eval": round(const_var_uniform, 6),
            "balanced_eval": round(const_var_balanced, 6),
        },
        "1_empirical_exact_1d_in_sample": {
            "uniform_eval_best_any_1d": round(fit_u_in["best_overall_1d"]["train_mse"], 6),
            "uniform_eval_best_step_1d": round(fit_u_in["best_step_1d"]["train_mse"], 6),
            "balanced_eval_best_any_1d": round(fit_b_in["best_overall_1d"]["train_mse"], 6),
            "balanced_eval_best_step_1d": round(fit_b_in["best_step_1d"]["train_mse"], 6),
        },
        "2_empirical_exact_1d_out_of_sample": {
            "selected_family": fit_tr["best_overall_1d"]["family"],
            "selected_sensor": fit_tr["best_overall_1d"]["sensor"],
            "uniform_eval_best_any_1d": round(oos_overall_uniform, 6),
            "uniform_eval_best_step_1d": round(oos_step_uniform, 6),
            "balanced_eval_best_any_1d": round(oos_overall_balanced, 6),
            "balanced_eval_best_step_1d": round(oos_step_balanced, 6),
        },
        "3_theoretical_oracle_1d_bayes": {
            "uniform_dist": bayes_uniform,
            "balanced_dist": bayes_balanced,
        },
    }
