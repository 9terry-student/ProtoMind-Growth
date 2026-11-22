"""Paired Baseline Adapters for P18-M0:
  - V8_ONLY: wraps the actual frozen p18_v8.core_v8_1.SelfInquiryCoreV8
  - V9_E2_ONLY: wraps the actual frozen p18_v9_e2.core_e2.E2SynthesisCore
  - U_DUAL_EXPERT: non-unified external ensemble combining SelfInquiryCoreV8 + E2SynthesisCore
                   on the exact same observation stream and action budget, routing per-claim
                   predictions by lowest recent sliding-window squared error.

ZERO modifications to protected p18_v8/ or p18_v9_e2/ source files.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

from p18_v8.core_v8_1 import SelfInquiryCoreV8, deliver_question_v8
from p18_v9_e2.core_e2 import E2SynthesisCore, deliver_question_e2, eval_model_delta as eval_e2_delta


def _bfs_plan_with_predictor(
    obs: Sequence[float],
    actions: int,
    target_sensor: int,
    desired_sign: int,
    min_delta: float,
    predict_fn,
    alpha_fn,
    horizon: int = 5,
    noise_check_fn=None,
) -> int:
    acts = [a for a in range(actions) if not (noise_check_fn and noise_check_fn(a))]
    if not acts:
        acts = list(range(actions))
    max_d = min(int(horizon), 4)
    best_a = acts[0]
    best_sc = -1e9
    frontier: List[Tuple[List[float], Optional[int]]] = [(list(obs), None)]
    for depth in range(1, max_d + 1):
        nf: List[Tuple[float, List[float], int]] = []
        for st, fa0 in frontier:
            for a in acts:
                fa = a if fa0 is None else fa0
                nxt = predict_fn(st, a)
                al = float(alpha_fn(a, target_sensor))
                delta = nxt[target_sensor] - al * st[target_sensor]
                signed = desired_sign * delta
                sc = (100.0 - 5.0 * depth + signed) if signed >= min_delta else (signed - 0.1 * depth)
                if sc > best_sc:
                    best_sc = sc
                    best_a = fa
                nf.append((sc, nxt, fa))
        if best_sc >= 50.0:
            break
        nf.sort(key=lambda z: -z[0])
        frontier = [(st, fa) for _, st, fa in nf[:24]]
    return int(best_a)


class V8OnlyAdapter:
    """Adapter around frozen SelfInquiryCoreV8 exposing the unified M0 runner interface."""

    def __init__(self, width: int, actions: int) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.core = SelfInquiryCoreV8(width, actions)
        self._last_prep: Optional[Dict[str, Any]] = None
        self._last_step: int = -1
        self.questions_generated: int = 0

    def step_select_action(self, obs: Sequence[float], step: int, draw: int) -> int:
        self._last_step = int(step)
        prep = self.core.prepare(obs, step, generate=True)
        self._last_prep = prep
        eq, _ = deliver_question_v8("A", prep, step, self.width, self.actions)
        if eq is not None:
            self.questions_generated += 1
        dec = self.core.act("A", draw, effective=eq)
        return int(dec["action"])

    def step_observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        return self.core.observe(next_obs)

    def predict_next_state(self, obs: Sequence[float], action: int, *, use_knowledge: bool = True, knowledge_override: Optional[Dict[str, Any]] = None) -> List[float]:
        pr = self.core.predict(obs, use_knowledge=use_knowledge, knowledge_override=knowledge_override)
        return [float(x) for x in pr["routed"][action]]

    def get_claim_summary(self, cid: str) -> Optional[Dict[str, Any]]:
        r = self.core.knowledge.get(cid)
        if r is None or r.get("status") == "RETRACTED":
            return None
        return {
            "op": "THRESHOLD_1D",
            "s1": int(r["sensor"]),
            "s2": None,
            "cut1": float(r["cut"]),
            "status": r.get("status", "ACTIVE"),
            "revision_id": int(r.get("revision", 1)),
            "raw": r,
        }

    def plan_goal_action(self, obs: Sequence[float], target_sensor: int, desired_sign: int, min_delta: float, horizon: int = 5, *, knowledge_override: Optional[Dict[str, Any]] = None, use_knowledge: bool = True) -> int:
        def _pred(st: Sequence[float], a: int) -> List[float]:
            return self.predict_next_state(st, a, use_knowledge=use_knowledge, knowledge_override=knowledge_override)
        return _bfs_plan_with_predictor(
            obs, self.actions, target_sensor, desired_sign, min_delta,
            _pred, lambda a, t: 0.85, horizon=horizon,
        )

    def cost_summary(self) -> Dict[str, Any]:
        return {
            "candidate_evaluations": len(self.core.locked_tests) * 30,
            "questions_generated": self.questions_generated,
            "memory_records": len(self.core.knowledge),
            "locks_total": len(self.core.locked_tests),
        }


class V9E2OnlyAdapter:
    """Adapter around frozen E2SynthesisCore exposing the unified M0 runner interface."""

    def __init__(self, width: int, actions: int) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.core = E2SynthesisCore(width, actions, arm="E2_A2_CORE_SYNTHESIS")

    def step_select_action(self, obs: Sequence[float], step: int, draw: int) -> int:
        prep = self.core.prepare(obs, step=step)
        eq, _ = deliver_question_e2("A2", prep, step, self.width, self.actions)
        dec = self.core.act(draw=draw, effective_question=eq)
        return int(dec["action"])

    def step_observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        return self.core.observe(next_obs)

    def predict_next_state(self, obs: Sequence[float], action: int, *, override_models: Optional[Dict[str, Optional[Dict[str, Any]]]] = None) -> List[float]:
        if override_models is None:
            return self.core.predict_next_state(obs, action)
        out: List[float] = []
        for j in range(self.width):
            cid = f"{action}:{j}"
            if cid in override_models:
                m = override_models[cid]
            else:
                m = self.core.knowledge.get(cid)
            if m is not None:
                al = float(m.get("decay_alpha", 0.85))
                val = al * float(obs[j]) + eval_e2_delta(m, obs)
            else:
                al, be, _ = self.core._dyn_fit(action, j)
                val = al * float(obs[j]) + be
            out.append(max(-2.5, min(2.5, float(val))))
        return out

    def get_claim_summary(self, cid: str) -> Optional[Dict[str, Any]]:
        r = self.core.knowledge.get(cid)
        if r is None:
            return None
        return {
            "op": r["op"],
            "s1": int(r["s1"]),
            "s2": int(r["s2"]) if "s2" in r and r["s2"] is not None else None,
            "cut1": float(r.get("cut1", 0.0)),
            "status": "APPROVED",
            "revision_id": 1,
            "raw": r,
        }

    def plan_goal_action(self, obs: Sequence[float], target_sensor: int, desired_sign: int, min_delta: float, horizon: int = 5, *, override_models: Optional[Dict[str, Optional[Dict[str, Any]]]] = None) -> int:
        def _pred(st: Sequence[float], a: int) -> List[float]:
            return self.predict_next_state(st, a, override_models=override_models)
        def _al(a: int, t: int) -> float:
            cid = f"{a}:{t}"
            r = self.core.knowledge.get(cid)
            return float(r.get("decay_alpha", 0.85)) if r else self.core._dyn_fit(a, t)[0]
        return _bfs_plan_with_predictor(
            obs, self.actions, target_sensor, desired_sign, min_delta,
            _pred, _al, horizon=horizon, noise_check_fn=self.core.is_noise_trap,
        )

    def cost_summary(self) -> Dict[str, Any]:
        return {
            "candidate_evaluations": int(self.core.compute_costs["candidate_evaluations"]),
            "questions_generated": int(self.core.compute_costs["questions_generated"]),
            "memory_records": len(self.core.knowledge),
            "locks_total": int(self.core.total_1d_locks_used + self.core.total_2d_locks_used),
        }


class DualExpertAdapter:
    """External non-unified U_DUAL_EXPERT rival: runs BOTH frozen SelfInquiryCoreV8 and
    frozen E2SynthesisCore on the identical experience stream, arbitrates action choice,
    and routes per-claim predictions to whichever expert has lower recent sliding-window MSE."""

    def __init__(self, width: int, actions: int) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.v8 = SelfInquiryCoreV8(width, actions)
        self.v9 = E2SynthesisCore(width, actions, arm="E2_A2_CORE_SYNTHESIS")
        self.recent_v8_err: Dict[str, List[float]] = {}
        self.recent_v9_err: Dict[str, List[float]] = {}
        self._last_obs: Optional[List[float]] = None
        self._last_action: int = 0
        self.v8_questions: int = 0

    def step_select_action(self, obs: Sequence[float], step: int, draw: int) -> int:
        self._last_obs = [float(x) for x in obs]
        p8 = self.v8.prepare(obs, step, generate=True)
        q8, _ = deliver_question_v8("A", p8, step, self.width, self.actions)
        if q8 is not None:
            self.v8_questions += 1
        d8 = self.v8.act("A", draw, effective=q8)

        p9 = self.v9.prepare(obs, step=step)
        q9, _ = deliver_question_e2("A2", p9, step, self.width, self.actions)
        d9 = self.v9.act(draw=draw, effective_question=q9)

        # Fair arbitration: give v8 priority whenever v8 has a CONTESTED rule or active refutation,
        # otherwise alternate cleanly between v9 (2D discovery) and v8 (1D discovery) by episode!
        v8_has_contested = any(r.get("status") == "CONTESTED" for r in self.v8.knowledge.values())
        if v8_has_contested:
            chosen = int(d8["action"])
        elif (step // 12) % 2 == 0:
            chosen = int(d9["action"])
        else:
            chosen = int(d8["action"])

        # Synchronize both experts to the EXACT executed action so both observe the identical transition!
        self._last_action = chosen
        if self.v8.pending is not None:
            self.v8.pending["receipt"]["action"] = chosen
        self.v9._last_action = chosen
        return chosen

    def step_observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        assert self._last_obs is not None
        a = self._last_action
        # Record pre-update per-claim squared error of each expert for online routing
        pred8 = self.v8.predict(self._last_obs)["routed"][a]
        pred9 = self.v9.predict_next_state(self._last_obs, a)
        for j in range(self.width):
            cid = f"{a}:{j}"
            e8 = (float(next_obs[j]) - float(pred8[j])) ** 2
            e9 = (float(next_obs[j]) - float(pred9[j])) ** 2
            h8 = self.recent_v8_err.setdefault(cid, [])
            h9 = self.recent_v9_err.setdefault(cid, [])
            h8.append(e8)
            h9.append(e9)
            if len(h8) > 10:
                del h8[:-10]
                del h9[:-10]

        u8 = self.v8.observe(next_obs)
        u9 = self.v9.observe(next_obs)
        return {"v8": u8, "v9": u9}

    def _choose_expert(self, cid: str) -> str:
        has8 = cid in self.v8.knowledge and self.v8.knowledge[cid].get("status") != "RETRACTED"
        has9 = cid in self.v9.knowledge
        if has8 and not has9:
            return "v8"
        if has9 and not has8:
            return "v9"
        if not has8 and not has9:
            return "v9"
        h8 = self.recent_v8_err.get(cid, [])
        h9 = self.recent_v9_err.get(cid, [])
        if h8 and h9:
            m8 = sum(h8) / len(h8)
            m9 = sum(h9) / len(h9)
            return "v8" if m8 <= m9 else "v9"
        return "v9"

    def predict_next_state(self, obs: Sequence[float], action: int) -> List[float]:
        p8 = self.v8.predict(obs)["routed"][action]
        p9 = self.v9.predict_next_state(obs, action)
        return [float(p8[j]) if self._choose_expert(f"{action}:{j}") == "v8" else float(p9[j]) for j in range(self.width)]

    def get_claim_summary(self, cid: str) -> Optional[Dict[str, Any]]:
        ex = self._choose_expert(cid)
        if ex == "v8":
            r = self.v8.knowledge.get(cid)
            if r is None or r.get("status") == "RETRACTED":
                return None
            return {"op": "THRESHOLD_1D", "s1": int(r["sensor"]), "s2": None, "status": r.get("status", "ACTIVE"), "revision_id": int(r.get("revision", 1)), "expert": "v8"}
        r = self.v9.knowledge.get(cid)
        if r is None:
            return None
        return {"op": r["op"], "s1": int(r["s1"]), "s2": int(r["s2"]) if "s2" in r and r["s2"] is not None else None, "status": "APPROVED", "revision_id": 1, "expert": "v9"}

    def plan_goal_action(self, obs: Sequence[float], target_sensor: int, desired_sign: int, min_delta: float, horizon: int = 5) -> int:
        return _bfs_plan_with_predictor(
            obs, self.actions, target_sensor, desired_sign, min_delta,
            self.predict_next_state, lambda a, t: 0.85, horizon=horizon,
            noise_check_fn=self.v9.is_noise_trap,
        )

    def cost_summary(self) -> Dict[str, Any]:
        return {
            "candidate_evaluations": int(self.v9.compute_costs["candidate_evaluations"]) + len(self.v8.locked_tests) * 30,
            "questions_generated": int(self.v9.compute_costs["questions_generated"]) + self.v8_questions,
            "memory_records": len(self.v8.knowledge) + len(self.v9.knowledge),
            "locks_total": int(self.v9.total_1d_locks_used + self.v9.total_2d_locks_used + len(self.v8.locked_tests)),
        }
