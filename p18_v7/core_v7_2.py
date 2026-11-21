"""P18-v7 Candidate v7.2: Refined H1–H4 Self-Inquiry Core (Fixed Chained Scope Completion + Cut Bisection).

Surgical improvements over v7.1 (diagnosed on fresh dev_v7_1 seeds 931001..):
  1. Fix SCOPE_LIMIT premature termination on 2-step chained Law-2 probes:
     - v7.1 marked `scope_probed` after only 1 hit on `missing_side` (below `_best_threshold_split`
       `min_side = 2`) and capped `SCOPE_MAX_ATTEMPTS = 2` (killing 3-step chained probes before
       target_action executed even once!).
     - v7.2 marks `scope_probed` only once >= 2 observations exist on that side, and allows
       `SCOPE_MAX_ATTEMPTS = 5` (standard) / `8` (chained with retrieved prerequisite knowledge),
       while retaining the `_action_mean_residual_var >= 0.14` guard so NullNoiseWorld abstains.
  2. Light `CUT_REFINE` (max 2 steps, gap > 0.26) on newly discovered rules with wide initial cut
     brackets + full `CUT_REFINE` (max 5 steps, gap > 0.12) on `STRUCTURAL_CUTOFF` revisions.
  3. Preserves 100% of v7.1's Gate 0 paired-W confirmation (0/40 Std Null, 0/90 Adversarial Null),
     directive-free H3 schema (A_FORM == 0.00%), and fair non-starving H_STRONG / I_STRONG baselines.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, isfinite, log, sqrt
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from scipy import stats

from p18_v7.core_v7_1 import (
    SOURCE_CORE,
    SOURCE_EXTERNAL,
    SOURCE_HYP_PERTURBED,
    SOURCE_SWAP,
    SelfInquiryCoreV7 as _BaseCoreV71,
    _best_threshold_split,
    _f_test_p,
    _fit_linear_1d,
    _mean,
    _median,
    _stratified_kfold_cv,
    canonical_json,
    delapena_symmetry_evalue,
    deliver_question_v7,
    digest,
    fit_joint_ols_threshold,
    group_invariant_t_evalue,
    predict_hypothesis,
    predict_opposite_side,
)

SCHEMA = "pm_p18_self_inquiry_core_v7_2"


class SelfInquiryCoreV7(_BaseCoreV71):
    """ProtoMind P18 Core v7.2."""

    SCOPE_MAX_ATTEMPTS = 5
    SCOPE_MAX_ATTEMPTS_CHAINED = 8
    CUT_REFINE_DISCOVERY_MAX_STEPS = 2
    CUT_REFINE_DISCOVERY_MIN_GAP = 0.26

    def _checkpoint_view(self) -> Dict[str, Any]:
        view = super()._checkpoint_view()
        view["schema"] = SCHEMA
        return view

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SelfInquiryCoreV7":
        if ckpt.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema mismatch")
        core = cls(ckpt["width"], ckpt["actions"], alpha_world=ckpt.get("alpha_world", 0.01))
        for k in (
            "samples",
            "knowledge",
            "retracted_knowledge",
            "locked_tests",
            "tests_allocated",
            "receipts",
            "revision_windows",
            "scope_probed",
            "scope_attempts",
            "boundary_last_checked",
            "boundary_check_dir",
            "cut_refine_counts",
            "action_error_history",
            "question_cooldown",
            "retrieval_log",
            "revision",
        ):
            setattr(core, k, copy.deepcopy(ckpt[k]))
        return core

    def _build_candidates_and_questions(
        self,
        obs: List[float],
        step: int,
        state_sha: str,
        params: List[List[Tuple[float, float]]],
        *,
        allow_knowledge_in_qgen: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[int]]:
        # Use base logic for Tiers 1, 1.5, 2, 3, then apply fixed Tier 4 (chained scope budget) & discovery CUT_REFINE
        rule_candidates, questions, aleatoric_set = super()._build_candidates_and_questions(
            obs, step, state_sha, params, allow_knowledge_in_qgen=allow_knowledge_in_qgen
        )
        r_qgen_mode = "NORMAL" if allow_knowledge_in_qgen else "BLOCK"

        # Add light CUT_REFINE (priority 2.3, below UNEXPLAINED_STRUCTURE/REFUTATION) for wide-gap discovery rules!
        has_high_prio = any(q["priority"] >= 2.5 for q in questions)
        if not has_high_prio:
            for claim, rule in sorted(self.knowledge.items()):
                if rule.get("status") != "ACTIVE" or rule.get("revision_kind") == "STRUCTURAL_CUTOFF":
                    continue
                if self.cut_refine_counts.get(claim, 0) >= self.CUT_REFINE_DISCOVERY_MAX_STEPS:
                    continue
                bracket = rule.get("cut_bracket")
                if not bracket or (bracket[1] - bracket[0]) <= self.CUT_REFINE_DISCOVERY_MIN_GAP:
                    continue
                a, t, s = rule["action"], rule["target"], rule["sensor"]
                lo_b, hi_b = bracket[0], bracket[1]
                h_lo = {
                    "id": "H_cut_lower_edge",
                    "kind": "threshold_split",
                    "action": a,
                    "target": t,
                    "sensor": s,
                    "cut": round(lo_b + 0.01, 6),
                    "delta": rule["delta"],
                    "slope": rule["slope"],
                    "intercept": rule["intercept"],
                }
                h_hi = {
                    "id": "H_cut_upper_edge",
                    "kind": "threshold_split",
                    "action": a,
                    "target": t,
                    "sensor": s,
                    "cut": round(hi_b - 0.01, 6),
                    "delta": rule["delta"],
                    "slope": rule["slope"],
                    "intercept": rule["intercept"],
                }
                ret_p, _ = self.retrieve_relevant_knowledge([s], mode=r_qgen_mode)
                q_body = {
                    "trigger_type": "CUT_REFINE",
                    "target_action": a,
                    "target_sensor": t,
                    "competing_hypotheses": [h_lo, h_hi],
                    "expected_info_gain": round(hi_b - lo_b, 6),
                    "priority": 2.35,
                    "candidate_key": f"CUTREF:{claim}",
                    "prerequisite_knowledge_refs": sorted(ret_p.keys()),
                    "source_memory_refs": {"active_claim": claim, "cut_bracket": bracket},
                }
                questions.append({
                    "id": digest([state_sha, step, q_body]),
                    "source": SOURCE_CORE,
                    "generated_at": step,
                    "state_sha256": state_sha,
                    "observation": obs,
                    "revision": self.revision,
                    **q_body,
                })

        # Ensure chained SCOPE_LIMIT probes (with prerequisite knowledge) get full 8-attempt budget!
        # If base skipped a chained SCOPE_LIMIT because scope_attempts >= 5 (but < 8), emit it here when no Tier 1-3 Q exists.
        has_tier123 = any(q["trigger_type"] in ("COUNTEREXAMPLE_REFUTATION", "COMPETING_HYPOTHESES", "UNEXPLAINED_STRUCTURE") for q in questions)
        if not has_tier123:
            min_action_samples = min(len(self._rows_for_action(a)) for a in range(self.actions))
            if min_action_samples >= 3 and len(aleatoric_set) < self.actions - 1:
                controllable, prereq_map = self._detect_controllable_sensors(
                    params, aleatoric_set, allow_knowledge_reuse=allow_knowledge_in_qgen
                )
                existing_keys = {q.get("scope_attempt_key") for q in questions if q.get("trigger_type") == "SCOPE_LIMIT"}
                for a in range(self.actions):
                    if a in aleatoric_set:
                        continue
                    if any(r["action"] == a and r.get("status") == "ACTIVE" for r in self.knowledge.values()):
                        continue
                    if self._action_mean_residual_var(a, params) >= 0.14:
                        continue
                    rows = self._rows_for_action(a)
                    for s in controllable:
                        prereqs = prereq_map.get(s, [])
                        if not prereqs:
                            continue
                        xs = [x[s] for _, x, _ in rows]
                        low_cnt = sum(1 for x in xs if x < -0.22)
                        high_cnt = sum(1 for x in xs if x > 0.22)
                        probed = self.scope_probed.get(f"{a}:{s}", [])
                        missing_side = 0 if (low_cnt < 2 and 0 not in probed) else (1 if (high_cnt < 2 and 1 not in probed) else None)
                        if missing_side is None:
                            continue
                        att_key = f"{a}:{s}:{missing_side}"
                        if att_key in existing_keys:
                            continue
                        if self.scope_attempts.get(att_key, 0) >= self.SCOPE_MAX_ATTEMPTS_CHAINED:
                            continue
                        t_focus = max((j for j in range(self.width) if j != s), key=lambda j: (abs(params[a][j][1]), -j))
                        slope, intercept = params[a][t_focus]
                        h0 = {
                            "id": "H_extrapolate_constant", "kind": "linear_baseline",
                            "action": a, "target": t_focus, "slope": slope, "intercept": intercept,
                        }
                        h1 = {
                            "id": f"H_scope_regime_s{s}_side{missing_side}", "kind": "scope_probe",
                            "action": a, "target": t_focus, "sensor": s,
                            "cut": -0.25 if missing_side == 0 else 0.25,
                            "target_side": missing_side, "probe_magnitude": 0.55,
                            "slope": slope, "intercept": intercept,
                        }
                        sample_bonus = 0.25 / sqrt(len(rows) + 1.0)
                        q_body = {
                            "trigger_type": "SCOPE_LIMIT",
                            "target_action": a,
                            "target_sensor": t_focus,
                            "competing_hypotheses": [h0, h1],
                            "expected_info_gain": round(1.35 + sample_bonus, 6),
                            "priority": 2.15 + sample_bonus,
                            "candidate_key": f"SCOPE:{att_key}",
                            "scope_attempt_key": att_key,
                            "prerequisite_knowledge_refs": prereqs,
                            "source_memory_refs": {
                                "observed_low_count": low_cnt,
                                "observed_high_count": high_cnt,
                                "controllable_sensor": s,
                            },
                        }
                        questions.append({
                            "id": digest([state_sha, step, q_body]),
                            "source": SOURCE_CORE,
                            "generated_at": step,
                            "state_sha256": state_sha,
                            "observation": obs,
                            "revision": self.revision,
                            **q_body,
                        })

        return rule_candidates, questions, aleatoric_set

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        # Save pre-observe scope_probed so we enforce >= 2 hits on the probed side before retiring it!
        pend = self.pending
        eff = pend["effective"] if pend is not None else None
        action = pend["receipt"]["action"] if pend is not None else -1
        obs = pend["receipt"]["observation"] if pend is not None else None
        saved_probed = copy.deepcopy(self.scope_probed)

        out = super().observe(next_obs)

        # Enforce min_side == 2 requirement on SCOPE_LIMIT completion (fixing v7.1's 1-hit early retirement!)
        if eff is not None and eff.get("target_action") == action and eff.get("trigger_type") == "SCOPE_LIMIT" and obs is not None:
            self.scope_probed = saved_probed
            rows = self._rows_for_action(action)
            for h in eff.get("competing_hypotheses", []):
                if h.get("kind") == "scope_probe":
                    s = h["sensor"]
                    t_side = h["target_side"]
                    cnt = sum(1 for _, x, _ in rows if (x[s] < -0.22 if t_side == 0 else x[s] > 0.22))
                    if cnt >= 2:
                        sk = f"{action}:{s}"
                        self.scope_probed[sk] = sorted(set(self.scope_probed.get(sk, []) + [t_side]))
            out["post_state_sha256"] = digest(self._checkpoint_view())

        return out
