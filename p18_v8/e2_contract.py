"""P18-E2 Research & Measurement Contract Prototype (CONTRACT_AND_DEV_ONLY — NOT FROZEN CONFIRMATION).

Defines leak-free multi-variable / non-linear world generators, representation-provenance
contracts, 4 required experimental control arms, and primary outcome metrics for future
E2 autonomous representation-synthesis research beyond human-designed 1D thresholds.

STRICT SEPARATION:
  - Human world-generation specs (law kind, sensors, cuts, interaction weights) live exclusively
    inside E2MultiVarWorld and are NEVER passed to any Core.
  - Core receives ONLY numeric obs: List[float], action count, and numeric goal specs.
  - Provenance schema explicitly separates HUMAN_PREDEFINED_LIBRARY vs CORE_RESIDUAL_SYNTHESIS.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple

E2_STATUS = "CONTRACT_AND_DEV_ONLY_NOT_FROZEN_CONFIRMATION"

E2_WORLD_KINDS = (
    "E2_CONJUNCTION_AND",     # 2-sensor conjunction: I(x[s1] >= c1 AND x[s2] >= c2)
    "E2_XOR_INTERACTION",     # Pure 2-sensor XOR: zero 1D marginal signal on s1 or s2 alone!
    "E2_BILINEAR_PRODUCT",    # Continuous non-linear multiplicative term: gamma * x[s1] * x[s2]
    "E2_SIMPLE_1D_CONTROL",   # True 1D law only -> tests false-complexity suppression!
    "E2_NULL_NOISE_CONTROL",  # Pure noise -> tests zero false-positive synthesis!
)

E2_CONTROL_ARMS = (
    "E2_A0_FIXED_1D",                  # Fixed 1D axis-aligned threshold Core (v8 baseline)
    "E2_A1_EXPANDED_NO_Q",             # Expanded representation space provided, ZERO question generation
    "E2_A2_CORE_SYNTHESIS",            # Core residual-driven representation synthesis + active inquiry
    "E2_A3_STRONG_QFREE_MODEL_SELECT", # Strong question-free model-selection / structure-search baseline
)

E2_PROVENANCE_TAGS = (
    "HUMAN_PREDEFINED_1D_PRIOR",
    "HUMAN_PREDEFINED_MULTIVAR_LIBRARY",
    "CORE_RESIDUAL_COMPOSITE_SYNTHESIS",
)


@dataclass(frozen=True)
class E2HiddenInteractionSpec:
    kind: str
    action: int
    target: int
    sensor_a: int
    sensor_b: int
    cut_a: float
    cut_b: float
    magnitude: float


class E2MultiVarWorld:
    """Leak-free synthetic E2 world for testing multi-variable and non-linear discovery contracts."""

    WIDTH = 6
    ACTIONS = 6

    def __init__(self, seed: int, kind: str, *, obs_noise_std: float = 0.015) -> None:
        if kind not in E2_WORLD_KINDS:
            raise ValueError(f"unknown E2 world kind: {kind}")
        self.seed = int(seed)
        self.kind = kind
        self.obs_noise_std = float(obs_noise_std)
        self.rng = random.Random(self.seed)
        self.state: List[float] = [0.0] * self.WIDTH

        # Permute sensors/actions deterministically per seed so Core cannot hardcode indices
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
        self._spec = E2HiddenInteractionSpec(
            kind=kind,
            action=self.act_law,
            target=self.s_target,
            sensor_a=self.s_a,
            sensor_b=self.s_b,
            cut_a=round(self.rng.uniform(-0.15, 0.15), 4),
            cut_b=round(self.rng.uniform(-0.15, 0.15), 4),
            magnitude=round(sgn * self.rng.uniform(0.55, 0.70), 4),
        )

    def evaluator_spec(self) -> Dict[str, Any]:
        """Evaluator-only metadata. NEVER passed to any Core."""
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
        }

    def _law_delta(self, st: Sequence[float]) -> float:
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
            # Smooth continuous non-linear multiplicative term (zero linear marginals around 0!)
            return max(-1.2, min(1.2, 1.85 * sp.magnitude * st[sp.sensor_a] * st[sp.sensor_b]))
        raise ValueError(sp.kind)

    def reset(self, *, unbiased: bool = False) -> List[float]:
        if unbiased:
            self.state = [self.rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
        else:
            # Realistic biased reset: starts in one quadrant (requires active 2-sensor steering!)
            self.state = [self.rng.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
            self.state[self.s_a] = self.rng.uniform(-0.90, -0.25)
            self.state[self.s_b] = self.rng.uniform(-0.90, -0.25)
        return [float(round(x, 6)) for x in self.state]

    def deterministic_next_state(self, st: Sequence[float], action: int) -> List[float]:
        nxt = [0.85 * st[j] for j in range(self.WIDTH)]
        if action == self.act_sa_lo:
            nxt[self.s_a] = 0.85 * st[self.s_a] - 0.65
        elif action == self.act_sa_hi:
            nxt[self.s_a] = 0.85 * st[self.s_a] + 0.65
        elif action == self.act_sb_lo:
            nxt[self.s_b] = 0.85 * st[self.s_b] - 0.65
        elif action == self.act_sb_hi:
            nxt[self.s_b] = 0.85 * st[self.s_b] + 0.65
        elif action == self.act_law:
            nxt[self.s_target] = 0.85 * st[self.s_target] + self._law_delta(st)
        return [max(-2.5, min(2.5, float(v))) for v in nxt]

    def step(self, action: int) -> List[float]:
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action: {action}")
        nxt = self.deterministic_next_state(self.state, action)
        if action == self.act_noise or self.kind == "E2_NULL_NOISE_CONTROL":
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, 0.55))) for v in nxt]
        elif self.obs_noise_std > 0.0:
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, self.obs_noise_std))) for v in nxt]
        self.state = nxt
        return [float(round(x, 6)) for x in self.state]

    def generate_balanced_heldout(self, n_states: int = 80) -> List[Tuple[List[float], int, List[float]]]:
        """Independent quadrant-balanced heldout transitions (strictly evaluator-only)."""
        ev_rng = random.Random(self.seed ^ 0x5A5A5A5A)
        rows = []
        for i in range(n_states):
            st = [ev_rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
            # Balance all 4 quadrants of (sensor_a, sensor_b)
            q = i % 4
            st[self.s_a] = ev_rng.uniform(-0.95, -0.20) if (q in (0, 1)) else ev_rng.uniform(0.20, 0.95)
            st[self.s_b] = ev_rng.uniform(-0.95, -0.20) if (q in (0, 2)) else ev_rng.uniform(0.20, 0.95)
            truth = self.deterministic_next_state(st, self.act_law)
            rows.append(([float(round(x, 6)) for x in st], self.act_law, [float(round(x, 6)) for x in truth]))
        return rows


def compute_best_oracle_1d_ceiling(world: E2MultiVarWorld, heldout: Sequence[Tuple[List[float], int, List[float]]]) -> float:
    """Compute the theoretical best 1D threshold MSE ceiling on heldout data.

    Used strictly by the Evaluator to define the E2 primary metric:
      e2_gain_over_best_1d = best_oracle_1d_mse - core_heldout_mse.
    Any E2 representation must strictly beat the best possible 1D threshold on independent heldout data!
    """
    t = world.evaluator_spec()["target"]
    res = [truth[t] - 0.85 * obs[t] for obs, _, truth in heldout]
    best_mse = mean((r - mean(res)) ** 2 for r in res)
    for s in range(world.WIDTH):
        if s == t:
            continue
        xs = [obs[s] for obs, _, _ in heldout]
        cuts = sorted(set(round(x, 2) for x in xs))[2:-2:3]
        for c in cuts:
            lo = [r for x, r in zip(xs, res) if x < c]
            hi = [r for x, r in zip(xs, res) if x >= c]
            if not lo or not hi:
                continue
            m0, m1 = mean(lo), mean(hi)
            mse = mean((r - (m1 if x >= c else m0)) ** 2 for x, r in zip(xs, res))
            if mse < best_mse:
                best_mse = mse
    return round(best_mse, 6)


def get_e2_measurement_contract() -> Dict[str, Any]:
    """Machine-readable E2 research & pre-freeze readiness contract."""
    return {
        "schema": "pm_p18_e2_research_contract_v1",
        "status": E2_STATUS,
        "research_question": (
            "Can ProtoMind Core move beyond human-supplied 1D axis-aligned threshold rules and "
            "autonomously synthesize multi-variable or non-linear relational representations from "
            "residual failures, improving independent heldout prediction, causal intervention, and "
            "unseen goal generalization while suppressing false complexity on 1D and Null worlds?"
        ),
        "world_kinds": list(E2_WORLD_KINDS),
        "control_arms": list(E2_CONTROL_ARMS),
        "provenance_separation": {
            "required_tags": list(E2_PROVENANCE_TAGS),
            "rule": (
                "Any candidate pulled from a human-enumerated 2D template list MUST be tagged "
                "HUMAN_PREDEFINED_MULTIVAR_LIBRARY and CANNOT be reported as autonomous synthesis. "
                "Only representations composed bottom-up from 1D residual-subspace failures without "
                "access to world specs qualify for CORE_RESIDUAL_COMPOSITE_SYNTHESIS."
            ),
        },
        "primary_metrics": [
            "heldout_mse_gain_over_best_1d_ceiling (NOT count of generated expressions!)",
            "ood_quadrant_intervention_accuracy",
            "downstream_unseen_goal_success_gain (ALLOW vs DENY vs FIXED_1D)",
            "false_complexity_rate_on_simple_1d_worlds (must NOT invent 2D rules when 1D explains data)",
            "false_positive_rate_on_null_and_adversarial_null_worlds (Clopper-Pearson 95% upper <= 0.01)",
        ],
        "pre_freeze_readiness_gates_for_future_e2": [
            "v8 functional knowledge preservation confirmed >= 90% with lower CI >= 80%",
            "Zero-leakage AST + subprocess-IPC audit passing for all E2 Core modules",
            "Verified zero 1D marginal signal on E2_XOR_INTERACTION and E2_BILINEAR_PRODUCT",
            "A priori conservative-shrinkage power >= 80% after Holm FWER 0.05 against E2_A0, E2_A1, E2_A3",
            "Separate cryptographic disjoint seed range [5*10^12, 6*10^12) locked prior to one-shot E2 run",
        ],
    }
