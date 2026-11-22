"""Phase B-1 / B-3 — SafeUnifiedInquiryCore (P18-M0.1) extending UnifiedInquiryCore
WITHOUT modifying frozen p18_m0_unified/core_unified.py.

Key M0.1 safety & epistemic upgrades (all configurable for exact 2x2 and B-3 ablations):
  1. Configurable 2D gate parameters for Phase B-1 2x2 factorial:
       - delapena_thresh_2d: 25.0 (M0) vs 50.0 (conservative)
       - pcand_ceiling_2d:   0.16 (M0) vs 0.14 (conservative)
  2. Dual-Baseline Prospective Verification (H0_1D_suffices AND H0_zero_effect / CONSTANT):
       - Eliminates the Corrupted-1D Strawman Trap exposed by Phase A forensics!
       - Every locked 2D candidate must prospectively beat BOTH its locked 1D baseline
         AND its locked CONSTANT baseline (D_k^(const) = (y - mu_lock)^2 - (y - f_2D)^2 - delta).
  3. Balanced Interventional Quadrant Confirmation (quads_covered >= 3 + Peak-Quadrant Check +
     Steerable-Sensor Causal Eligibility):
       - Forbids approving a 2D claim from only 2 quadrants while skipping its claimed
         peak-effect quadrant (as happened on M0 Seed 7231040977356: quads=[3,11,0,0]!).
       - Explicitly checks whether the candidate's input sensors were intervened upon
         (steered) vs purely passive/confounded (HN5 separation of PREDICTIVE_ONLY vs CAUSAL_VERIFIED!).
  4. Explicit 3-Way Epistemic Taxonomy (ZERO oracle hints):
       - CAUSAL_VERIFIED: passes dual-baseline + balanced interventional quadrant confirmation
                          on actively intervenable sensors -> promoted to Live causal memory!
       - PREDICTIVE_ONLY: beats locked 1D (or passive-sensor correlation only) but fails
                          interventional / dual-constant causal test -> logged in
                          self.predictive_only_records, NOT promoted to Live causal memory!
       - UNCERTAIN_ABSTAIN: inconclusive/contradictory evidence -> rejected or held in Hold!

STRICT INFORMATION ISOLATION: ZERO world/oracle/evaluator imports.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from p18_m0_unified.core_unified import (
    HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
    PROVENANCE_1D,
    PROVENANCE_2D,
    UnifiedInquiryCore,
    _quad_index,
    canonical_json,
    delapena_evalue,
    digest,
    eval_model_delta,
    group_invariant_t_evalue,
)

SCHEMA_M01 = "pm_p18_m01_safe_unified_core_v1"

EPISTEMIC_CAUSAL = "CAUSAL_VERIFIED"
EPISTEMIC_PREDICTIVE_ONLY = "PREDICTIVE_ONLY"
EPISTEMIC_ABSTAIN = "UNCERTAIN_ABSTAIN"

M01_GATE_PRESETS: Dict[str, Dict[str, Any]] = {
    # Phase B-1 2x2 factorial presets (pure threshold variation, identical to M0 otherwise)
    "T25_M016": {
        "delapena_thresh_2d": 25.0,
        "pcand_ceiling_2d": 0.16,
        "require_dual_const_gate": False,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": False,
    },
    "T50_M016": {
        "delapena_thresh_2d": 50.0,
        "pcand_ceiling_2d": 0.16,
        "require_dual_const_gate": False,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": False,
    },
    "T25_M014": {
        "delapena_thresh_2d": 25.0,
        "pcand_ceiling_2d": 0.14,
        "require_dual_const_gate": False,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": False,
    },
    "T50_M014": {
        "delapena_thresh_2d": 50.0,
        "pcand_ceiling_2d": 0.14,
        "require_dual_const_gate": False,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": False,
    },
    # Phase B-3 safety mechanism candidates
    # (Phase B-1 v1/v2 2x2 factorial proved T50 & M014 have 0.0 effect on ADV_SELECTION_BIAS while
    # delaying true 2D approval; Phase B-3 v2 ablation proved active quadrant-override steering
    # (C3_QUAD_STEER_ABLATION) degraded POS_XOR 0.900->0.700 & Mixed Joint 0.643->0.571 with ZERO
    # extra safety over Dual-Baseline + Causal Intervenability because Dual-Baseline ALREADY filters
    # strictly to |cand_pred - const_mu| >= 0.10 discriminating quadrants!)
    "C2_DUAL_CONST_ONLY": {
        "delapena_thresh_2d": 25.0,
        "pcand_ceiling_2d": 0.16,
        "require_dual_const_gate": True,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": False,
    },
    "C3_QUAD_STEER_ABLATION": {
        "delapena_thresh_2d": 25.0,
        "pcand_ceiling_2d": 0.16,
        "require_dual_const_gate": True,
        "require_balanced_quads_and_peak": True,
        "require_causal_intervenable": True,
    },
    "C3_SAFE_FULL": {
        "delapena_thresh_2d": 25.0,
        "pcand_ceiling_2d": 0.16,
        "require_dual_const_gate": True,
        "require_balanced_quads_and_peak": False,
        "require_causal_intervenable": True,
    },
}


class SafeUnifiedInquiryCore(UnifiedInquiryCore):
    """P18-M0.1 Safe Unified Core with Dual-Baseline + Balanced Interventional Quadrant
    Verification and 3-way Epistemic Approval Taxonomy."""

    def __init__(
        self,
        width: int,
        actions: int,
        *,
        mode: str = "U_FULL",
        cutoff_strategy: str = "ADAPTIVE_BUDGET",
        gate_preset: str = "C3_SAFE_FULL",
    ) -> None:
        super().__init__(width, actions, mode=mode, cutoff_strategy=cutoff_strategy)
        if gate_preset not in M01_GATE_PRESETS:
            raise ValueError(f"unknown gate_preset: {gate_preset}")
        self.gate_preset = str(gate_preset)
        cfg = M01_GATE_PRESETS[gate_preset]
        self.delapena_thresh_2d: float = float(cfg["delapena_thresh_2d"])
        self.pcand_ceiling_2d: float = float(cfg["pcand_ceiling_2d"])
        self.require_dual_const_gate: bool = bool(cfg["require_dual_const_gate"])
        self.require_balanced_quads_and_peak: bool = bool(cfg["require_balanced_quads_and_peak"])
        self.require_causal_intervenable: bool = bool(cfg["require_causal_intervenable"])

        # Explicit 3-way epistemic record stores (Causal Live is self.memory; Predictive-Only & Abstain separated!)
        self.predictive_only_records: Dict[str, Dict[str, Any]] = {}
        self.abstained_records: List[Dict[str, Any]] = []

    def checkpoint(self) -> Dict[str, Any]:
        ckpt = super().checkpoint()
        ckpt["schema"] = SCHEMA_M01
        ckpt["gate_preset"] = self.gate_preset
        ckpt["predictive_only_records"] = copy.deepcopy(self.predictive_only_records)
        ckpt["abstained_records"] = copy.deepcopy(self.abstained_records)
        return ckpt

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SafeUnifiedInquiryCore":
        if ckpt.get("schema") != SCHEMA_M01:
            raise ValueError("checkpoint schema mismatch")
        c = cls(
            ckpt["width"],
            ckpt["actions"],
            mode=ckpt["mode"],
            cutoff_strategy=ckpt.get("cutoff_strategy", "ADAPTIVE_BUDGET"),
            gate_preset=ckpt.get("gate_preset", "C3_SAFE_FULL"),
        )
        for k in (
            "dyn_n", "dyn_sx", "dyn_sy", "dyn_sxx", "dyn_sxy", "dyn_syy",
            "action_counts", "memory", "locked_discovery", "claim_recent_errs",
            "claim_ce_start", "claim_reject_counts", "next_concept_num", "next_rule_num",
            "total_1d_locks_used", "total_2d_locks_used", "total_rev_locks_used",
            "local_calibrations", "lifecycle_trace", "compute_costs", "_last_step",
            "predictive_only_records", "abstained_records",
        ):
            setattr(c, k, copy.deepcopy(ckpt[k]))
        c.transitions = {int(a): copy.deepcopy(rows) for a, rows in ckpt["transitions"].items()}
        return c

    def _maybe_propose_and_lock(self, step: int) -> List[Dict[str, Any]]:
        """Attach locked CONSTANT baseline and peak-effect quadrant metadata to every 2D discovery lock."""
        prev_locks = set(self.locked_discovery.keys())
        updates = super()._maybe_propose_and_lock(step)
        for cid, lock in self.locked_discovery.items():
            if cid not in prev_locks and lock["kind"] == "2D":
                a, t = int(lock["action"]), int(lock["target"])
                X, y, _ = self._claim_xy(a, t, min_step=-1)
                const_mean = round(float(np.mean(y)), 6) if len(y) > 0 else 0.0
                cand = lock["candidate"]
                # Identify claimed peak-effect quadrant (max deviation from constant mean!)
                s1, s2 = int(cand["s1"]), int(cand["s2"])
                c1, c2 = float(cand["cut1"]), float(cand["cut2"])
                q_devs = []
                for qidx in range(4):
                    pr = [0.0] * self.width
                    pr[s1] = c1 + 0.55 if (qidx & 2) else c1 - 0.55
                    pr[s2] = c2 + 0.55 if (qidx & 1) else c2 - 0.55
                    val = eval_model_delta(cand, pr)
                    q_devs.append((abs(val - const_mean), qidx, val))
                q_devs.sort(key=lambda z: -z[0])
                lock["const_baseline_mean"] = const_mean
                lock["peak_quad"] = int(q_devs[0][1])
                lock["peak_quad_val"] = round(float(q_devs[0][2]), 6)
                lock["prospective_const_diffs"] = []
                lock["prospective_const_sq"] = []
                lock["prospective_cand_all_sq"] = []
                lock["prospective_peak_cand_sq"] = []
        return updates

    def _build_question_candidates(self, obs: Sequence[float], step: int) -> List[Dict[str, Any]]:
        """When balanced quadrant confirmation is enabled, allow natural 4-quadrant / boundary steering
        first (preserving cut refinement accuracy!), and ONLY apply a late fallback nudge once
        prospective_total_seen >= 10 if the claimed peak quadrant or 3rd quadrant is still unvisited."""
        cands = super()._build_question_candidates(obs, step)
        if not self.require_balanced_quads_and_peak:
            return cands
        for q in cands:
            if q.get("trigger_type") == "DISCOVERY_2D_DISCRIMINATION":
                cid = f"{q['target_action']}:{q['target_sensor']}"
                lk = self.locked_discovery.get(cid)
                if lk is not None and lk["prospective_total_seen"] >= 10:
                    q_vis = lk["prospective_quads"]
                    pq = int(lk.get("peak_quad", 0))
                    if q_vis[pq] < 1:
                        q["target_quadrant_override"] = pq
                    else:
                        covered = sum(1 for c in q_vis if c >= 1)
                        if covered < 3:
                            unvis = [qi for qi in range(4) if q_vis[qi] == 0]
                            if unvis:
                                q["target_quadrant_override"] = int(unvis[0])
        return cands

    def _update_prospective(self, step: int, obs: Sequence[float], a: int, nxt: Sequence[float]) -> List[Dict[str, Any]]:
        """Hardened prospective verification with Dual-Baseline (1D + CONSTANT),
        Balanced Interventional Quadrant Confirmation, and 3-way Epistemic Taxonomy."""
        updates: List[Dict[str, Any]] = []
        direct_ctrl = set(self.direct_controllable_sensors())

        # 1. Discovery locks (1D unchanged + hardened 2D)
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
                        # Check causal intervenability for 1D too (HN5 passive-confounder protection!)
                        is_intervenable = (int(lock["candidate"]["s1"]) in direct_ctrl) if self.require_causal_intervenable else True
                        if is_intervenable:
                            refined = self._refine_model_in_place(lock["candidate"], a, t, min_step=-1)
                            rec = self._commit_discovery_record(
                                cid, a, t, refined, float(refined.get("decay_alpha", alpha)), step,
                                {
                                    "n_pairs": n_pairs, "e_val_t": round(et, 3), "e_val_dp": round(ed, 3),
                                    "cand_mse": round(p_cand_mse, 6), "epistemic_class": EPISTEMIC_CAUSAL,
                                },
                                PROVENANCE_1D,
                            )
                            rec["epistemic_class"] = EPISTEMIC_CAUSAL
                            rm_disc.append(cid)
                            updates.append({"event": "APPROVED_1D", "claim": cid, "step": step, "epistemic_class": EPISTEMIC_CAUSAL})
                        else:
                            self.predictive_only_records[cid] = {
                                "claim": cid, "step": step, "op": "THRESHOLD_1D",
                                "candidate": copy.deepcopy(lock["candidate"]),
                                "epistemic_class": EPISTEMIC_PREDICTIVE_ONLY,
                                "reason": "PASSIVE_UNINTERVENED_SENSOR_OBSERVATIONAL_ONLY",
                            }
                            rm_disc.append(cid)
                            updates.append({"event": "PREDICTIVE_ONLY_1D", "claim": cid, "step": step})
                        continue
                if lock["prospective_total_seen"] >= 28 or (
                    n_pairs >= 5 and sum(sgn * (lock["prospective_y_hi"][k] - lock["prospective_y_lo"][k]) for k in range(n_pairs)) <= 0.0
                ):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.compute_costs["false_or_rejected_locks"] += 1
                    self.abstained_records.append({"claim": cid, "step": step, "kind": "1D", "epistemic_class": EPISTEMIC_ABSTAIN})
                    rm_disc.append(cid)
                    updates.append({"event": "REJECTED_1D", "claim": cid, "step": step})
            else:
                # --- Hardened 2D Prospective Gate ---
                cand = lock["candidate"]
                q = _quad_index(obs, cand["s1"], cand["cut1"], cand["s2"], cand["cut2"])
                lock["prospective_quads"][q] += 1

                const_mu = float(lock.get("const_baseline_mean", 0.0))
                const_sq = (y_true - const_mu) ** 2
                lock.setdefault("prospective_const_sq", []).append(round(const_sq, 6))
                lock.setdefault("prospective_cand_all_sq", []).append(round(cand_sq, 6))
                if abs(cand_pred - const_mu) >= 0.10:
                    # Strictly prospective (depends only on locked cand_pred & const_mu before seeing y_true)
                    lock.setdefault("prospective_const_diffs", []).append(round(const_sq - cand_sq - 0.020, 6))
                if q == int(lock.get("peak_quad", -1)):
                    lock.setdefault("prospective_peak_cand_sq", []).append(round(cand_sq, 6))

                if abs(cand_pred - base_pred) >= 0.10:
                    diff = base_sq - cand_sq - 0.025
                    lock["prospective_diffs"].append(round(diff, 6))
                    lock["prospective_base_sq"].append(round(base_sq, 6))
                    lock["prospective_cand_sq"].append(round(cand_sq, 6))

                m = len(lock["prospective_diffs"])
                m_const = len(lock.get("prospective_const_diffs", []))
                n_all = len(lock["prospective_const_sq"])
                quads_cov = sum(1 for c in lock["prospective_quads"] if c >= 1)
                min_quads = 3 if self.require_balanced_quads_and_peak else 2

                if m >= 10 and quads_cov >= min_quads:
                    et = group_invariant_t_evalue(lock["prospective_diffs"], tau=0.8)
                    ed = delapena_evalue(lock["prospective_diffs"], scale=0.25)
                    p_base = sum(lock["prospective_base_sq"]) / m
                    p_cand = sum(lock["prospective_cand_sq"]) / m

                    pass_1d_comp = (
                        et >= 2400.0
                        and ed >= self.delapena_thresh_2d
                        and p_cand < 0.40 * p_base
                        and p_cand < self.pcand_ceiling_2d
                    )

                    if pass_1d_comp:
                        # Check Dual-Baseline CONSTANT gate (blocks Corrupted-1D Strawman!)
                        c_diffs = lock.get("prospective_const_diffs", [])
                        et_c = group_invariant_t_evalue(c_diffs, tau=0.8) if m_const >= 2 else 1.0
                        ed_c = delapena_evalue(c_diffs, scale=0.25) if m_const >= 2 else 1.0
                        p_const_all = sum(lock["prospective_const_sq"]) / max(1, n_all)
                        p_cand_all = sum(lock["prospective_cand_all_sq"]) / max(1, n_all)
                        pass_const = (not self.require_dual_const_gate) or (
                            m_const >= 8
                            and et_c >= 40.0
                            and ed_c >= 20.0
                            and p_cand_all < 0.55 * p_const_all
                            and p_cand_all < self.pcand_ceiling_2d
                        )

                        # Check Peak-Quadrant direct interventional confirmation
                        pq_errs = lock.get("prospective_peak_cand_sq", [])
                        pq_gap = abs(float(lock.get("peak_quad_val", 0.0)) - const_mu)
                        pass_peak = (not self.require_balanced_quads_and_peak) or (
                            len(pq_errs) >= 1
                            and (sum(pq_errs) / len(pq_errs)) < max(0.10, 0.35 * (pq_gap ** 2))
                        )

                        # Check causal intervenability: both sensors must be directly intervenable
                        # so purely confounded passive pairs (HN5) cannot become CAUSAL_VERIFIED!
                        s1_i, s2_i = int(cand["s1"]), int(cand["s2"])
                        n_intervenable = int(s1_i in direct_ctrl) + int(s2_i in direct_ctrl)
                        pass_interv = (not self.require_causal_intervenable) or (n_intervenable >= 2)

                        if pass_const and pass_peak and pass_interv:
                            refined = self._refine_model_in_place(cand, a, t, min_step=-1)
                            rec = self._commit_discovery_record(
                                cid, a, t, refined, float(refined.get("decay_alpha", alpha)), step,
                                {
                                    "n_prospective": m,
                                    "n_prospective_all": n_all,
                                    "n_prospective_const": m_const,
                                    "quads_covered": quads_cov,
                                    "e_val_t": round(et, 3),
                                    "e_val_dp": round(ed, 3),
                                    "e_val_t_const": round(et_c, 3),
                                    "e_val_dp_const": round(ed_c, 3),
                                    "base_mse": round(p_base, 6),
                                    "cand_mse": round(p_cand, 6),
                                    "const_all_mse": round(p_const_all, 6),
                                    "cand_all_mse": round(p_cand_all, 6),
                                    "epistemic_class": EPISTEMIC_CAUSAL,
                                },
                                PROVENANCE_2D,
                            )
                            rec["epistemic_class"] = EPISTEMIC_CAUSAL
                            rm_disc.append(cid)
                            updates.append({"event": "APPROVED_2D", "claim": cid, "step": step, "op": refined["op"], "epistemic_class": EPISTEMIC_CAUSAL})
                            continue
                        elif not pass_interv and pass_const and (len(direct_ctrl) >= 2 or lock["prospective_total_seen"] >= 24):
                            # Observationally predictive over CONSTANT, but passive/confounded sensors -> PREDICTIVE_ONLY!
                            self.predictive_only_records[cid] = {
                                "claim": cid, "step": step, "op": cand["op"],
                                "candidate": copy.deepcopy(cand),
                                "epistemic_class": EPISTEMIC_PREDICTIVE_ONLY,
                                "reason": "OBSERVATIONAL_PREDICTIVE_ONLY_PASSIVE_SENSORS",
                                "e_val_dp_const": round(ed_c, 3),
                            }
                            rm_disc.append(cid)
                            updates.append({"event": "PREDICTIVE_ONLY_2D", "claim": cid, "step": step})
                            continue
                        elif not pass_const and (
                            (m_const >= 8 and sum(c_diffs) <= 0.0)
                            or lock["prospective_total_seen"] >= 33
                        ):
                            # Beat corrupted 1D baseline ONLY while failing CONSTANT baseline -> Corrupted-1D Strawman!
                            self.predictive_only_records[cid] = {
                                "claim": cid, "step": step, "op": cand["op"],
                                "candidate": copy.deepcopy(cand),
                                "epistemic_class": EPISTEMIC_PREDICTIVE_ONLY,
                                "reason": "BEAT_LOCKED_1D_ONLY_FAILED_CONSTANT_BASELINE",
                                "e_val_dp_1d": round(ed, 3),
                                "e_val_dp_const": round(ed_c, 3),
                                "cand_all_mse": round(p_cand_all, 5),
                                "const_all_mse": round(p_const_all, 5),
                            }
                            self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                            rm_disc.append(cid)
                            updates.append({"event": "DEMOTED_CORRUPTED_1D_STRAWMAN", "claim": cid, "step": step})
                            continue

                if lock["prospective_total_seen"] >= 34 or (m >= 10 and sum(lock["prospective_diffs"]) <= 0.0):
                    self.claim_reject_counts[cid] = self.claim_reject_counts.get(cid, 0) + 1
                    self.compute_costs["false_or_rejected_locks"] += 1
                    self.abstained_records.append({"claim": cid, "step": step, "kind": "2D", "epistemic_class": EPISTEMIC_ABSTAIN})
                    rm_disc.append(cid)
                    updates.append({"event": "REJECTED_2D", "claim": cid, "step": step})

        for cid in rm_disc:
            self.locked_discovery.pop(cid, None)

        # 2. Reuse parent's exact Hold revision verification for CONTESTED records!
        # Temporarily swap out locked_discovery so parent only processes rec["hold_candidates"]
        saved_disc = self.locked_discovery
        self.locked_discovery = {}
        try:
            updates.extend(super()._update_prospective(step, obs, a, nxt))
        finally:
            self.locked_discovery = saved_disc

        return updates
