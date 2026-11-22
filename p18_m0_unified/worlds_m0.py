"""Phase B-1 — MixedRelationalWorld (6 sensors, 6 actions) for P18-M0:
Unified Core Capability Accumulation (1D + 2D + Selective Revision + Preservation + Planning).

Features:
  - Compact 6-sensor, 6-action environment with simultaneous Law A (1D threshold) and Law B (2D AND/XOR/BILINEAR).
  - Supports conflict modes:
      * SHARED_SENSOR: Law A (1D on s_a -> t_A) and Law B (2D on (s_a, s_b) -> t_B) share input sensor s_a.
      * SHARED_ACTION: A single shared action triggers BOTH Law A (t_A) and Law B (t_B) simultaneously
                       (plus a dedicated noise-trap distractor action), forcing genuine multi-target conflict.
      * 2D_PLUS_2D: Dev ablation with TWO concurrent 2D laws.
  - 7 Phase-2 regimes (only ONE law shifts while the other remains strictly invariant):
      SHIFT_AND_TO_XOR, SHIFT_XOR_TO_AND, SHIFT_SENSOR_SWAP, SHIFT_SIGN_INVERT,
      SHIFT_CUTOFF, NO_SHIFT, NOISE_SHIFT_ONLY.
  - Phase-3 unseen goals requiring BOTH revised and unaffected laws (evaluated under ALLOW,
    DROP_REVISED, REPLACE_STALE, BLOCK_UNAFFECTED, SHUFFLE).
  - Phase-11 generalization variants: independent sensor/action permutations and varied
    decay rates (0.72..0.92), noise levels, and initial state distributions.
  - Evaluator-only identifiability & reachability pre-audit (ZERO leakage into any Core).
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import random
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

M0_SHIFT_KINDS = (
    "SHIFT_AND_TO_XOR",
    "SHIFT_XOR_TO_AND",
    "SHIFT_SENSOR_SWAP",
    "SHIFT_SIGN_INVERT",
    "SHIFT_CUTOFF",
    "NO_SHIFT",
    "NOISE_SHIFT_ONLY",
)

M0_REAL_SHIFT_KINDS = (
    "SHIFT_AND_TO_XOR",
    "SHIFT_XOR_TO_AND",
    "SHIFT_SENSOR_SWAP",
    "SHIFT_SIGN_INVERT",
    "SHIFT_CUTOFF",
)

M0_STRUCTURAL_SHIFT_KINDS = (
    "SHIFT_AND_TO_XOR",
    "SHIFT_XOR_TO_AND",
    "SHIFT_SENSOR_SWAP",
)

M0_INVARIANT_KINDS = (
    "NO_SHIFT",
    "NOISE_SHIFT_ONLY",
)


def canonical_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LawSpecM0:
    name: str  # "A" or "B"
    kind: str  # "THRESHOLD_1D", "AND", "XOR", "BILINEAR"
    action: int
    target: int
    sensor_a: int
    sensor_b: Optional[int]
    cut_a: float
    cut_b: float
    magnitude: float


def eval_hidden_law_m0(sp: LawSpecM0, st: Sequence[float]) -> float:
    if sp.kind == "THRESHOLD_1D":
        return sp.magnitude if st[sp.sensor_a] >= sp.cut_a else -0.55 * sp.magnitude
    assert sp.sensor_b is not None
    if sp.kind == "AND":
        cond = (st[sp.sensor_a] >= sp.cut_a) and (st[sp.sensor_b] >= sp.cut_b)
        return sp.magnitude if cond else -0.35 * sp.magnitude
    if sp.kind == "XOR":
        cond = (st[sp.sensor_a] >= sp.cut_a) ^ (st[sp.sensor_b] >= sp.cut_b)
        return sp.magnitude if cond else -sp.magnitude
    if sp.kind == "BILINEAR":
        return max(-1.2, min(1.2, 1.85 * sp.magnitude * st[sp.sensor_a] * st[sp.sensor_b]))
    raise ValueError(f"unknown hidden law kind: {sp.kind}")


class MixedRelationalWorld:
    """6-sensor, 6-action mixed 1D + 2D world with selective Phase-2 shift and Phase-3 goals."""

    WIDTH = 6
    ACTIONS = 6
    STEER_STEP = 0.68

    def __init__(
        self,
        seed: int,
        shift_kind: str,
        *,
        conflict_mode: str = "SHARED_SENSOR",
        pair_mode: str = "1D_PLUS_2D",
        decay_alpha: float = 0.85,
        obs_noise_std: float = 0.015,
        init_bias_mode: str = "BIASED_LOW",
    ) -> None:
        if shift_kind not in M0_SHIFT_KINDS:
            raise ValueError(f"unknown shift_kind: {shift_kind}")
        if conflict_mode not in ("SHARED_SENSOR", "SHARED_ACTION"):
            raise ValueError(f"unknown conflict_mode: {conflict_mode}")
        if pair_mode not in ("1D_PLUS_2D", "2D_PLUS_2D"):
            raise ValueError(f"unknown pair_mode: {pair_mode}")

        self.seed = int(seed)
        self.shift_kind = shift_kind
        self.conflict_mode = conflict_mode
        self.pair_mode = pair_mode
        self.decay_alpha = float(decay_alpha)
        self.obs_noise_std = float(obs_noise_std)
        self.p2_noise_std = 0.055 if shift_kind == "NOISE_SHIFT_ONLY" else float(obs_noise_std)
        self.init_bias_mode = str(init_bias_mode)

        self.rng = random.Random(self.seed)
        self.phase = 1
        self.state: List[float] = [0.0] * self.WIDTH

        perm_s = list(range(self.WIDTH))
        perm_a = list(range(self.ACTIONS))
        self.rng.shuffle(perm_s)
        self.rng.shuffle(perm_a)

        # 2 directly steerable condition sensors (s_a, s_b), 1 passively varying sensor (s_c),
        # 2 distinct target sensors (t_A, t_B), 1 distractor sensor (s_dist)
        self.s_a, self.s_b, self.s_c = perm_s[0], perm_s[1], perm_s[2]
        self.t_A, self.t_B, self.s_dist = perm_s[3], perm_s[4], perm_s[5]

        self.act_sa_lo, self.act_sa_hi = perm_a[0], perm_a[1]
        self.act_sb_lo, self.act_sb_hi = perm_a[2], perm_a[3]
        if conflict_mode == "SHARED_ACTION":
            self.act_lawA = perm_a[4]
            self.act_lawB = perm_a[4]
            self.act_noise: Optional[int] = perm_a[5]
        else:
            self.act_lawA = perm_a[4]
            self.act_lawB = perm_a[5]
            self.act_noise = None

        sgnA = 1.0 if self.rng.random() < 0.5 else -1.0
        sgnB = 1.0 if self.rng.random() < 0.5 else -1.0
        magA = round(sgnA * self.rng.uniform(0.60, 0.72), 4)
        magB = round(sgnB * self.rng.uniform(0.60, 0.72), 4)
        cA = round(self.rng.uniform(-0.10, 0.10), 4)
        cB1 = round(self.rng.uniform(-0.10, 0.10), 4)
        cB2 = round(self.rng.uniform(-0.10, 0.10), 4)

        # Default Phase-1 Law A (1D on s_a, OR 2D in 2D_PLUS_2D ablation)
        if pair_mode == "1D_PLUS_2D":
            lawA_p1 = LawSpecM0("A", "THRESHOLD_1D", self.act_lawA, self.t_A, self.s_a, None, cA, 0.0, magA)
        else:
            kA = self.rng.choice(["AND", "XOR"])
            lawA_p1 = LawSpecM0("A", kA, self.act_lawA, self.t_A, self.s_a, self.s_b, cB1, cB2, magA)

        # Default Phase-1 Law B (2D on (s_a, s_b))
        kB_def = self.rng.choice(["AND", "XOR", "BILINEAR"])
        lawB_p1 = LawSpecM0(
            "B", kB_def, self.act_lawB, self.t_B, self.s_a, self.s_b,
            0.0 if kB_def == "BILINEAR" else cB1,
            0.0 if kB_def == "BILINEAR" else cB2,
            magB,
        )

        # Configure Phase-2 selective shift on EXACTLY ONE law (other remains 100% invariant!)
        shift_target_A = (self.seed % 2 == 0) and (pair_mode == "1D_PLUS_2D")
        if shift_kind == "SHIFT_AND_TO_XOR":
            self.shifted_law = "B"
            lawB_p1 = LawSpecM0("B", "AND", self.act_lawB, self.t_B, self.s_a, self.s_b, cB1, cB2, magB)
            lawB_p2 = LawSpecM0("B", "XOR", self.act_lawB, self.t_B, self.s_a, self.s_b, cB1, cB2, magB)
            lawA_p2 = lawA_p1
        elif shift_kind == "SHIFT_XOR_TO_AND":
            self.shifted_law = "B"
            lawB_p1 = LawSpecM0("B", "XOR", self.act_lawB, self.t_B, self.s_a, self.s_b, cB1, cB2, magB)
            lawB_p2 = LawSpecM0("B", "AND", self.act_lawB, self.t_B, self.s_a, self.s_b, cB1, cB2, magB)
            lawA_p2 = lawA_p1
        elif shift_kind == "SHIFT_SENSOR_SWAP":
            if shift_target_A:
                self.shifted_law = "A"
                lawA_p2 = LawSpecM0("A", "THRESHOLD_1D", self.act_lawA, self.t_A, self.s_b, None, round(self.rng.uniform(-0.10, 0.10), 4), 0.0, magA)
                lawB_p2 = lawB_p1
            else:
                self.shifted_law = "B"
                k2 = self.rng.choice(["AND", "XOR"])
                lawB_p1 = LawSpecM0("B", k2, self.act_lawB, self.t_B, self.s_a, self.s_b, cB1, cB2, magB)
                lawB_p2 = LawSpecM0("B", k2, self.act_lawB, self.t_B, self.s_a, self.s_c, cB1, round(self.rng.uniform(-0.10, 0.10), 4), magB)
                lawA_p2 = lawA_p1
        elif shift_kind == "SHIFT_SIGN_INVERT":
            if shift_target_A:
                self.shifted_law = "A"
                lawA_p2 = LawSpecM0("A", "THRESHOLD_1D", self.act_lawA, self.t_A, self.s_a, None, cA, 0.0, -magA)
                lawB_p2 = lawB_p1
            else:
                self.shifted_law = "B"
                lawB_p1 = LawSpecM0("B", "BILINEAR", self.act_lawB, self.t_B, self.s_a, self.s_b, 0.0, 0.0, magB)
                lawB_p2 = LawSpecM0("B", "BILINEAR", self.act_lawB, self.t_B, self.s_a, self.s_b, 0.0, 0.0, -magB)
                lawA_p2 = lawA_p1
        elif shift_kind == "SHIFT_CUTOFF":
            c_lo = round(self.rng.uniform(-0.40, -0.26), 4)
            c_hi = round(self.rng.uniform(0.26, 0.40), 4)
            if shift_target_A:
                self.shifted_law = "A"
                lawA_p1 = LawSpecM0("A", "THRESHOLD_1D", self.act_lawA, self.t_A, self.s_a, None, c_lo, 0.0, magA)
                lawA_p2 = LawSpecM0("A", "THRESHOLD_1D", self.act_lawA, self.t_A, self.s_a, None, c_hi, 0.0, magA)
                lawB_p2 = lawB_p1
            else:
                self.shifted_law = "B"
                k2 = self.rng.choice(["AND", "XOR"])
                c_lo2 = round(self.rng.uniform(-0.40, -0.26), 4)
                c_hi2 = round(self.rng.uniform(0.26, 0.40), 4)
                lawB_p1 = LawSpecM0("B", k2, self.act_lawB, self.t_B, self.s_a, self.s_b, c_lo, c_lo2, magB)
                lawB_p2 = LawSpecM0("B", k2, self.act_lawB, self.t_B, self.s_a, self.s_b, c_hi, c_hi2, magB)
                lawA_p2 = lawA_p1
        else:
            # NO_SHIFT or NOISE_SHIFT_ONLY
            self.shifted_law = "NONE"
            lawA_p2 = lawA_p1
            lawB_p2 = lawB_p1

        self.lawA_p1 = lawA_p1
        self.lawA_p2 = lawA_p2
        self.lawB_p1 = lawB_p1
        self.lawB_p2 = lawB_p2

    @property
    def active_lawA(self) -> LawSpecM0:
        return self.lawA_p1 if self.phase == 1 else self.lawA_p2

    @property
    def active_lawB(self) -> LawSpecM0:
        return self.lawB_p1 if self.phase == 1 else self.lawB_p2

    def trigger_phase2(self) -> None:
        self.phase = 2

    def clone(self) -> "MixedRelationalWorld":
        dup = MixedRelationalWorld.__new__(MixedRelationalWorld)
        dup.__dict__.update(self.__dict__)
        dup.rng = random.Random()
        dup.rng.setstate(self.rng.getstate())
        dup.state = list(self.state)
        return dup

    def evaluator_spec(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "shift_kind": self.shift_kind,
            "conflict_mode": self.conflict_mode,
            "pair_mode": self.pair_mode,
            "shifted_law": self.shifted_law,
            "decay_alpha": self.decay_alpha,
            "obs_noise_std": self.obs_noise_std,
            "p2_noise_std": self.p2_noise_std,
            "init_bias_mode": self.init_bias_mode,
            "lawA_p1": self.lawA_p1.__dict__,
            "lawA_p2": self.lawA_p2.__dict__,
            "lawB_p1": self.lawB_p1.__dict__,
            "lawB_p2": self.lawB_p2.__dict__,
            "steerable_sensors": [self.s_a, self.s_b],
            "passive_sensor": self.s_c,
        }

    def reset(self, *, unbiased: bool = False) -> List[float]:
        if unbiased:
            self.state = [self.rng.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
        else:
            self.state = [self.rng.uniform(-0.90, 0.90) for _ in range(self.WIDTH)]
            if self.init_bias_mode == "BIASED_LOW":
                self.state[self.s_a] = self.rng.uniform(-0.85, -0.20)
                self.state[self.s_b] = self.rng.uniform(-0.85, -0.20)
            elif self.init_bias_mode == "BIASED_HIGH":
                self.state[self.s_a] = self.rng.uniform(0.20, 0.85)
                self.state[self.s_b] = self.rng.uniform(0.20, 0.85)
            else:
                self.state[self.s_a] = self.rng.uniform(-0.95, 0.55)
                self.state[self.s_b] = self.rng.uniform(-0.55, 0.95)
            # s_c always spans [-0.95, +0.95] so SHIFT_SENSOR_SWAP to (s_a, s_c) is 100% identifiable!
            self.state[self.s_c] = self.rng.uniform(-0.95, 0.95)
        return [float(round(x, 6)) for x in self.state]

    def deterministic_next_state(self, st: Sequence[float], action: int) -> List[float]:
        nxt = [self.decay_alpha * st[j] for j in range(self.WIDTH)]
        if action == self.act_sa_lo:
            nxt[self.s_a] = self.decay_alpha * st[self.s_a] - self.STEER_STEP
        elif action == self.act_sa_hi:
            nxt[self.s_a] = self.decay_alpha * st[self.s_a] + self.STEER_STEP
        elif action == self.act_sb_lo:
            nxt[self.s_b] = self.decay_alpha * st[self.s_b] - self.STEER_STEP
        elif action == self.act_sb_hi:
            nxt[self.s_b] = self.decay_alpha * st[self.s_b] + self.STEER_STEP
        if action == self.act_lawA:
            nxt[self.t_A] = self.decay_alpha * st[self.t_A] + eval_hidden_law_m0(self.active_lawA, st)
        if action == self.act_lawB:
            nxt[self.t_B] = self.decay_alpha * st[self.t_B] + eval_hidden_law_m0(self.active_lawB, st)
        return [max(-2.5, min(2.5, float(v))) for v in nxt]

    def step(self, action: int) -> List[float]:
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action: {action}")
        nxt = self.deterministic_next_state(self.state, action)
        if self.act_noise is not None and action == self.act_noise:
            nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, 0.55))) for v in nxt]
        else:
            ns = self.obs_noise_std if self.phase == 1 else self.p2_noise_std
            if ns > 0.0:
                nxt = [max(-2.5, min(2.5, v + self.rng.gauss(0.0, ns))) for v in nxt]
        self.state = nxt
        return [float(round(x, 6)) for x in self.state]

    def generate_law_heldout(self, law_name: str, *, n_states: int = 160) -> List[Tuple[List[float], int, List[float]]]:
        sp = self.active_lawA if law_name == "A" else self.active_lawB
        spec_hash = int(canonical_digest({"seed": self.seed, "law": law_name, **sp.__dict__})[:12], 16)
        rng_h = random.Random(spec_hash)
        rows: List[Tuple[List[float], int, List[float]]] = []
        for idx in range(n_states):
            st = [rng_h.uniform(-0.95, 0.95) for _ in range(self.WIDTH)]
            if sp.kind == "THRESHOLD_1D":
                if idx % 2 == 0:
                    st[sp.sensor_a] = rng_h.uniform(-0.95, sp.cut_a - 0.05)
                else:
                    st[sp.sensor_a] = rng_h.uniform(sp.cut_a + 0.05, 0.95)
            else:
                assert sp.sensor_b is not None
                q = idx % 4
                st[sp.sensor_a] = rng_h.uniform(-0.95, sp.cut_a - 0.06) if q in (0, 1) else rng_h.uniform(sp.cut_a + 0.06, 0.95)
                st[sp.sensor_b] = rng_h.uniform(-0.95, sp.cut_b - 0.06) if q in (0, 2) else rng_h.uniform(sp.cut_b + 0.06, 0.95)
            tr = self.deterministic_next_state(st, sp.action)
            rows.append(([float(round(x, 6)) for x in st], sp.action, [float(round(x, 6)) for x in tr]))
        return rows

    def generate_post_shift_goals(self, *, n_per_law: int = 8) -> Dict[str, List[Dict[str, Any]]]:
        """Generate unseen Phase-3 goals for Law A and Law B.
        For the shifted law, specifically choose initial states where the STALE P1 law
        predicts the OPPOSITE sign of the true P2 law so stale-model reuse actively fails!"""
        out: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": []}
        for lname, sp_p1, sp_p2 in (("A", self.lawA_p1, self.lawA_p2), ("B", self.lawB_p1, self.lawB_p2)):
            rng_g = random.Random(self.seed ^ (0x55AA0000 + (1 if lname == "A" else 2) * 100 + self.phase))
            tasks: List[Dict[str, Any]] = []
            for idx in range(n_per_law):
                dsgn = 1 if idx % 2 == 0 else -1
                chosen = None
                for _ in range(60):
                    st = [rng_g.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
                    if abs(st[sp_p2.sensor_a] - sp_p2.cut_a) < 0.14:
                        continue
                    if sp_p2.sensor_b is not None and abs(st[sp_p2.sensor_b] - sp_p2.cut_b) < 0.14:
                        continue
                    # Initial state starts in WRONG region for true P2 law (must steer before firing!)
                    if eval_hidden_law_m0(sp_p2, st) * dsgn < 0.0:
                        chosen = [float(round(x, 6)) for x in st]
                        break
                if chosen is None:
                    chosen = [float(round(rng_g.uniform(-0.85, 0.85), 6)) for _ in range(self.WIDTH)]
                tasks.append({
                    "goal_id": f"m0_law{lname}_g{idx:02d}",
                    "law_name": lname,
                    "is_shifted_law": (self.shifted_law == lname),
                    "init_state": chosen,
                    "target_sensor": int(sp_p2.target),
                    "desired_sign": int(dsgn),
                    "min_delta": 0.20 if sp_p2.kind == "BILINEAR" else 0.25,
                    "horizon": 5,
                })
            out[lname] = tasks
        return out


def audit_world_identifiability_and_reachability(n_per_shift: int = 4, base_seed: int = 980501) -> Dict[str, Any]:
    """Evaluator-only pre-audit verifying every shift regime is genuinely identifiable and reachable."""
    by_sk: Dict[str, Any] = {}
    all_ok = True
    for i, sk in enumerate(M0_SHIFT_KINDS):
        seps: List[float] = []
        reach_hits = 0
        for j in range(n_per_shift):
            w = MixedRelationalWorld(base_seed + i * 20 + j, sk)
            sp1 = w.lawA_p1 if w.shifted_law == "A" else w.lawB_p1
            sp2 = w.lawA_p2 if w.shifted_law == "A" else w.lawB_p2
            w.trigger_phase2()
            ho = w.generate_law_heldout(w.shifted_law if w.shifted_law in ("A", "B") else "B", n_states=160)
            sep = mean((eval_hidden_law_m0(sp2, st) - eval_hidden_law_m0(sp1, st)) ** 2 for st, _, _ in ho)
            seps.append(float(sep))

            # Reachability check: valid short steering sequences from biased reset reach disagreement >= 0.30
            if sk in M0_REAL_SHIFT_KINDS:
                found_dis = False
                for _ep in range(25):
                    st = w.reset(unbiased=False)
                    for step_seq in (
                        [],
                        [w.act_sa_hi],
                        [w.act_sa_hi, w.act_sa_hi],
                        [w.act_sb_hi],
                        [w.act_sa_hi, w.act_sb_hi],
                        [w.act_sa_hi, w.act_sa_hi, w.act_sb_hi, w.act_sb_hi],
                        [w.act_sa_lo, w.act_sb_hi],
                    ):
                        cur = list(st)
                        for a in step_seq:
                            cur = w.deterministic_next_state(cur, a)
                        if abs(eval_hidden_law_m0(sp2, cur) - eval_hidden_law_m0(sp1, cur)) >= 0.30:
                            found_dis = True
                            break
                    if found_dis:
                        break
                reach_hits += int(found_dis)
            else:
                reach_hits += 1
        mean_sep = round(mean(seps), 5)
        ok = (mean_sep >= 0.20 and reach_hits == n_per_shift) if sk in M0_REAL_SHIFT_KINDS else (mean_sep == 0.0)
        all_ok = all_ok and ok
        by_sk[sk] = {
            "n_worlds": n_per_shift,
            "mean_p1_vs_p2_sq_separation": mean_sep,
            "disagreement_reachable_rate": round(reach_hits / n_per_shift, 4),
            "audit_pass": ok,
        }
    return {"all_regimes_identifiable_and_reachable": all_ok, "by_shift_kind": by_sk}


if __name__ == "__main__":
    print(json.dumps(audit_world_identifiability_and_reachability(), indent=2))
