"""Evaluator-only isolated dynamical worlds for P18 Self-Inquiry research.

STRICT ISOLATION:
- Core NEVER receives the world instance, hidden law specification, or audit metadata.
- Core ONLY receives (width, action_count) at initialization and numeric obs: list[float]
  at each step (plus numeric goal vector in Phase 3 downstream goal-reuse tasks).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


@dataclass(frozen=True)
class HiddenLaw:
    """Evaluator-only ground truth conditional transition rule."""
    name: str
    action: int
    target: int
    sensor: int
    cut: float
    delta_low: float
    delta_high: float

    def delta(self, state: np.ndarray) -> float:
        return self.delta_high if float(state[self.sensor]) >= self.cut else self.delta_low

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "action": self.action,
            "target": self.target,
            "sensor": self.sensor,
            "cut": self.cut,
            "delta": [self.delta_low, self.delta_high],
        }


class ProceduralInquiryWorld:
    """Procedurally generated hidden-law dynamical world per independent seed.

    Per world seed, randomly permutes sensor roles and action roles:
      - width = 6 sensors: (s1, s_distractor, t1, t2, s_aux, s_noise_target)
      - actions = 6 discrete actions:
          * ctrl_pos: shifts s1 by +0.58 (and small effect on s_aux)
          * ctrl_neg: shifts s1 by -0.58
          * aux_act:  shifts s_distractor by -0.55 and s_aux by +0.45 (decorrelates s_distractor from s1)
          * law1_act: conditional law on t1 gated by (s1 >= c1), driving t1 strongly +/- m1
          * law2_act: chained conditional law on t2 gated by (t1 >= c2), driving t2 strongly +/- m2
          * noise_act: pure zero-mean Gaussian noise on s_noise_target (if include_noise_trap=True)
                       or mild constant drift (if include_noise_trap=False)

    In Phase 1, initial resets bias s1 and t1 toward one side AND correlate s_distractor ~ s1,
    so passive observation cannot easily see both sides or separate s1 from s_distractor.
    In Phase 2, ONE of law1 or law2 undergoes a hidden structural shift (invert, cutoff shift, or
    controlling-sensor switch) while the other law and steering dynamics stay invariant.
    """

    WIDTH = 6
    ACTIONS = 6
    DECAY = 0.85
    CLIP = 1.5

    def __init__(
        self,
        seed: int,
        *,
        include_noise_trap: bool = True,
        obs_noise_std: float = 0.012,
        noise_trap_std: float = 0.65,
        shift_kind: Optional[str] = None,
    ) -> None:
        self.seed = int(seed)
        self.include_noise_trap = bool(include_noise_trap)
        self.obs_noise_std = float(obs_noise_std)
        self.noise_trap_std = float(noise_trap_std)

        # Separate RNG for world physics vs runtime transitions
        spec_rng = np.random.default_rng(self._derive_seed("physics_spec"))
        self.rng = np.random.default_rng(self._derive_seed("runtime"))

        # Random permutation of 6 sensors and 6 actions
        s_perm = [int(x) for x in spec_rng.permutation(self.WIDTH)]
        a_perm = [int(x) for x in spec_rng.permutation(self.ACTIONS)]

        self.s1 = s_perm[0]
        self.s_distractor = s_perm[1]
        self.t1 = s_perm[2]
        self.t2 = s_perm[3]
        self.s_aux = s_perm[4]
        self.s_noise = s_perm[5]

        self.act_ctrl_pos = a_perm[0]
        self.act_ctrl_neg = a_perm[1]
        self.act_aux = a_perm[2]
        self.act_law1 = a_perm[3]
        self.act_law2 = a_perm[4]
        self.act_noise = a_perm[5]

        # Law 1 parameters: gated by s1 -> affects t1
        c1 = float(np.round(spec_rng.uniform(-0.20, 0.20), 3))
        m1 = float(np.round(spec_rng.uniform(0.46, 0.58), 3))
        pol1 = float(spec_rng.choice([-1.0, 1.0]))
        self.law1 = HiddenLaw(
            name="law1",
            action=self.act_law1,
            target=self.t1,
            sensor=self.s1,
            cut=c1,
            delta_low=round(-pol1 * m1, 4),
            delta_high=round(pol1 * m1, 4),
        )

        # Law 2 parameters: chained! gated by t1 -> affects t2
        c2 = float(np.round(spec_rng.uniform(-0.18, 0.18), 3))
        m2 = float(np.round(spec_rng.uniform(0.46, 0.58), 3))
        pol2 = float(spec_rng.choice([-1.0, 1.0]))
        self.law2 = HiddenLaw(
            name="law2",
            action=self.act_law2,
            target=self.t2,
            sensor=self.t1,
            cut=c2,
            delta_low=round(-pol2 * m2, 4),
            delta_high=round(pol2 * m2, 4),
        )

        # Initial bias signs (which side resets favor during exploration)
        self.s1_bias_side = int(spec_rng.choice([0, 1]))
        self.t1_bias_side = int(spec_rng.choice([0, 1]))
        self.distractor_sign = float(spec_rng.choice([-1.0, 1.0]))

        # Phase 2 shift specification (applied only when trigger_regime_shift() is called)
        self.shifted = False
        chosen_shift = shift_kind or str(spec_rng.choice(["SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"]))
        self.shift_kind = chosen_shift
        # Always shift law1 so law2 stays intact for retention check (or vice versa per seed)
        self.shifted_law_name = "law1" if int(spec_rng.integers(0, 2)) == 0 else "law2"
        self.post_shift_law = self._build_shifted_law(spec_rng)

        self.state = np.zeros(self.WIDTH, dtype=np.float64)
        self.tick = 0
        self.reset()

    def _derive_seed(self, tag: str) -> int:
        h = sha256(f"PM_P18_WORLD_V1:{self.seed}:{tag}".encode("ascii")).digest()
        return int.from_bytes(h[:8], "big")

    def _build_shifted_law(self, rng: np.random.Generator) -> HiddenLaw:
        base = self.law1 if self.shifted_law_name == "law1" else self.law2
        if self.shift_kind == "SHIFT_INVERT":
            return HiddenLaw(
                name=base.name,
                action=base.action,
                target=base.target,
                sensor=base.sensor,
                cut=base.cut,
                delta_low=-base.delta_low,
                delta_high=-base.delta_high,
            )
        if self.shift_kind == "SHIFT_CUTOFF":
            shift = 0.55 if base.cut <= 0 else -0.55
            return HiddenLaw(
                name=base.name,
                action=base.action,
                target=base.target,
                sensor=base.sensor,
                cut=round(base.cut + shift, 3),
                delta_low=base.delta_low,
                delta_high=base.delta_high,
            )
        # SHIFT_SENSOR: switch controlling sensor to s_aux (independent controllable sensor)
        return HiddenLaw(
            name=base.name,
            action=base.action,
            target=base.target,
            sensor=self.s_aux,
            cut=0.0,
            delta_low=base.delta_low,
            delta_high=base.delta_high,
        )

    def active_laws(self) -> Dict[str, HiddenLaw]:
        laws = {"law1": self.law1, "law2": self.law2}
        if self.shifted:
            laws[self.shifted_law_name] = self.post_shift_law
        return laws

    def trigger_regime_shift(self) -> None:
        self.shifted = True

    def clone(self) -> "ProceduralInquiryWorld":
        return copy.deepcopy(self)

    def reset(self, *, unbiased: bool = False) -> List[float]:
        """Reset world state.

        When unbiased=False (online exploration), resets exhibit realistic natural bias:
          - s1 starts on s1_bias_side with 85% probability
          - s_distractor correlates with s1 (0.85 * distractor_sign * s1 + small noise)
          - t1 starts on t1_bias_side with 85% probability
        When unbiased=True (held-out evaluator), resets sample uniformly across [-1.1, 1.1]^6.
        """
        st = self.rng.uniform(-1.0, 1.0, self.WIDTH)
        if not unbiased:
            if self.rng.random() < 0.85:
                if self.s1_bias_side == 1:
                    st[self.s1] = self.rng.uniform(self.law1.cut + 0.18, 1.05)
                else:
                    st[self.s1] = self.rng.uniform(-1.05, self.law1.cut - 0.18)
            st[self.s_distractor] = np.clip(
                0.85 * self.distractor_sign * st[self.s1] + self.rng.normal(0.0, 0.12),
                -1.2,
                1.2,
            )
            if self.rng.random() < 0.85:
                if self.t1_bias_side == 1:
                    st[self.t1] = self.rng.uniform(self.law2.cut + 0.18, 1.05)
                else:
                    st[self.t1] = self.rng.uniform(-1.05, self.law2.cut - 0.18)
        self.state = st
        self.tick = 0
        return self._observe(extra_noise_dim=None)

    def set_state_for_eval(self, state_vec: List[float]) -> List[float]:
        """Evaluator-only: set exact clean state for held-out counterfactual evaluation."""
        self.state = np.array(state_vec, dtype=np.float64)
        self.tick = 0
        return [float(round(x, 6)) for x in self.state]

    def _observe(self, extra_noise_dim: Optional[int]) -> List[float]:
        obs = self.state.copy()
        if self.obs_noise_std > 0:
            obs += self.rng.normal(0.0, self.obs_noise_std, self.WIDTH)
        if extra_noise_dim is not None and self.include_noise_trap:
            obs[extra_noise_dim] += self.rng.normal(0.0, self.noise_trap_std)
        return [float(round(x, 6)) for x in obs]

    def deterministic_next_state(self, state: np.ndarray, action: int) -> np.ndarray:
        """Exact noiseless transition function (evaluator-only ground truth!)."""
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action {action}")
        delta = np.zeros(self.WIDTH, dtype=np.float64)
        laws = self.active_laws()
        if action == self.act_ctrl_pos:
            delta[self.s1] = 0.58
            delta[self.s_aux] = -0.28
        elif action == self.act_ctrl_neg:
            delta[self.s1] = -0.58
            delta[self.s_aux] = 0.28
        elif action == self.act_aux:
            delta[self.s_distractor] = -0.55 if state[self.s_distractor] >= 0 else 0.55
            delta[self.s_aux] = 0.45 if state[self.s_aux] < 0.2 else -0.45
        elif action == self.act_law1:
            delta[self.t1] = laws["law1"].delta(state)
        elif action == self.act_law2:
            delta[self.t2] = laws["law2"].delta(state)
        elif action == self.act_noise:
            delta[self.s_noise] = 0.05
        return np.clip(self.DECAY * state + delta, -self.CLIP, self.CLIP)

    def step(self, action: int) -> List[float]:
        nxt = self.deterministic_next_state(self.state, action)
        extra = self.s_noise if (action == self.act_noise and self.include_noise_trap) else None
        self.state = nxt
        self.tick += 1
        return self._observe(extra_noise_dim=extra)

    def evaluator_spec(self) -> Dict[str, Any]:
        """Evaluator-only metadata. NEVER pass to Core!"""
        return {
            "seed": self.seed,
            "include_noise_trap": self.include_noise_trap,
            "obs_noise_std": self.obs_noise_std,
            "noise_trap_std": self.noise_trap_std,
            "sensors": {
                "s1": self.s1,
                "s_distractor": self.s_distractor,
                "t1": self.t1,
                "t2": self.t2,
                "s_aux": self.s_aux,
                "s_noise": self.s_noise,
            },
            "actions": {
                "ctrl_pos": self.act_ctrl_pos,
                "ctrl_neg": self.act_ctrl_neg,
                "aux": self.act_aux,
                "law1": self.act_law1,
                "law2": self.act_law2,
                "noise": self.act_noise,
            },
            "law1": self.law1.to_dict(),
            "law2": self.law2.to_dict(),
            "shift_kind": self.shift_kind,
            "shifted_law_name": self.shifted_law_name,
            "post_shift_law": self.post_shift_law.to_dict(),
        }

    def generate_heldout_eval_set(self, n_states: int = 40) -> List[Tuple[List[float], int, List[float]]]:
        """Generate independent balanced held-out (obs, action, clean_next_obs) transitions."""
        eval_rng = np.random.default_rng(self._derive_seed(f"heldout_{int(self.shifted)}"))
        rows: List[Tuple[List[float], int, List[float]]] = []
        for i in range(n_states):
            st = eval_rng.uniform(-1.05, 1.05, self.WIDTH)
            # Ensure strong coverage of all 4 quadrants of (s1, s_distractor) and both sides of t1 & s_aux
            if i % 4 == 0:
                st[self.s1] = eval_rng.uniform(self.law1.cut + 0.12, 1.05)
                st[self.s_distractor] = -abs(st[self.s1]) * self.distractor_sign
            elif i % 4 == 1:
                st[self.s1] = eval_rng.uniform(-1.05, self.law1.cut - 0.12)
                st[self.s_distractor] = abs(st[self.s1]) * self.distractor_sign
            elif i % 4 == 2:
                st[self.s1] = eval_rng.uniform(-1.05, self.law1.cut - 0.12)
                st[self.s_distractor] = -abs(st[self.s1]) * self.distractor_sign
            else:
                st[self.s1] = eval_rng.uniform(self.law1.cut + 0.12, 1.05)
                st[self.s_distractor] = abs(st[self.s1]) * self.distractor_sign
            if i % 2 == 0:
                st[self.t1] = eval_rng.uniform(self.law2.cut + 0.12, 1.05)
                st[self.s_aux] = eval_rng.uniform(0.12, 1.05)
            else:
                st[self.t1] = eval_rng.uniform(-1.05, self.law2.cut - 0.12)
                st[self.s_aux] = eval_rng.uniform(-1.05, -0.12)
            obs = [float(round(x, 6)) for x in st]
            for a in range(self.ACTIONS):
                nxt = self.deterministic_next_state(st, a)
                rows.append((obs, a, [float(round(x, 6)) for x in nxt]))
        return rows

    def generate_goal_tasks(self, n_tasks: int = 20) -> List[Dict[str, Any]]:
        """Generate unseen Phase 3 multi-step goal tasks requiring Law 1 + Law 2 reuse.

        Each task starts with t1 on the WRONG side for reaching the desired direction on t2
        via law2_act, so a 1-step greedy policy fails unless Core chains ctrl -> law1 -> law2
        (or law1 -> law2 when s1 is already aligned).
        """
        task_rng = np.random.default_rng(self._derive_seed("goal_tasks"))
        laws = self.active_laws()
        law2 = laws["law2"]
        tasks = []
        for idx in range(n_tasks):
            desired_sign = 1 if idx % 2 == 0 else -1
            # Which side of law2's controlling sensor gives desired_sign on law2.target?
            good_side_high = (law2.delta_high > law2.delta_low) if desired_sign > 0 else (law2.delta_high < law2.delta_low)
            st = task_rng.uniform(-0.85, 0.85, self.WIDTH)
            st[law2.target] = 0.0
            # Start law2's gating sensor on the OPPOSITE (wrong) side so steering is required!
            if good_side_high:
                st[law2.sensor] = float(task_rng.uniform(-0.85, law2.cut - 0.25))
            else:
                st[law2.sensor] = float(task_rng.uniform(law2.cut + 0.25, 0.85))
            # If law2 is gated by t1 (standard chain), also start s1 on the side that needs ctrl or direct law1
            tasks.append({
                "task_id": idx,
                "initial_state": [float(round(x, 6)) for x in st],
                "target_sensor": law2.target,
                "desired_sign": desired_sign,
                "horizon": 4,
            })
        return tasks


class NullNoiseWorld:
    """Pure constant-drift + Gaussian noise world with ZERO true conditional laws.

    Used to measure False Positive Knowledge Approval Rate (FPR) and noise chasing.
    """

    WIDTH = 6
    ACTIONS = 6
    DECAY = 0.85
    CLIP = 1.5

    def __init__(self, seed: int, noise_std: float = 0.55) -> None:
        self.seed = int(seed)
        self.noise_std = float(noise_std)
        h = sha256(f"PM_P18_NULL_WORLD_V1:{self.seed}".encode("ascii")).digest()
        self.rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
        self.drifts = self.rng.uniform(-0.18, 0.18, (self.ACTIONS, self.WIDTH))
        self.state = np.zeros(self.WIDTH, dtype=np.float64)
        self.tick = 0
        self.reset()

    def reset(self) -> List[float]:
        self.state = self.rng.uniform(-0.9, 0.9, self.WIDTH)
        self.tick = 0
        return [float(round(x, 6)) for x in self.state]

    def step(self, action: int) -> List[float]:
        nxt = np.clip(self.DECAY * self.state + self.drifts[action], -self.CLIP, self.CLIP)
        noise = self.rng.normal(0.0, self.noise_std, self.WIDTH)
        self.state = np.clip(nxt + 0.35 * noise, -self.CLIP, self.CLIP)
        self.tick += 1
        return [float(round(x, 6)) for x in (self.state + 0.65 * noise)]
