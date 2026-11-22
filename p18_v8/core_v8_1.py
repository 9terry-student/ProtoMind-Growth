"""P18-v8 Candidate v8.1: Selective Refutation Stabilization & Functional Knowledge Preservation Core.

Builds directly on verified Core v7.2 (preserving 100% of Gate 0 paired-W confirmation, joint OLS,
directive-free H3 schema, fair non-starving H_STRONG/I_STRONG baselines, and 5-stage H4 natural reuse),
adding two minimal, empirically validated Phase-B mechanisms:
  1. Selective In-Place Local Cut Calibration vs Regime-Shift Refutation:
     - When an ACTIVE rule encounters an error inside its narrow cut-uncertainty zone
       (|obs[s] - cut| < 0.16 or inside cut_bracket of width <= 0.30), Core first tests whether
       a local joint-OLS cut refit on ALL accumulated rows of that law cleanly explains the full
       history (full-history mean sq err < 0.030, recent 3 errs < 0.10, |cut_shift| <= 0.26).
     - If YES (no regime conflict -> merely imprecise initial Phase-1 boundary), Core calibrates
       (cut, slope, intercept, delta) in-place WITHOUT entering CONTESTED, discarding history,
       or incrementing structural revision.
     - If NO (genuine regime conflict -> high pooled MSE), Core flags a true counterexample and
       enters CONTESTED -> full parametric/structural refutation.
  2. Phase-2 Paired-Improvement Prospective Revision Gate:
     - Any REVISED rule commit on a CONTESTED claim must additionally demonstrate prospective
       paired error reduction over old_rule (n_pairs >= 3, mean(old_errs) - mean(new_errs) >= 0.16,
       and strict win old_err > new_err + 0.12 on >= 2 prospective points), blocking wrongful
       overwrites of valid unaffected laws while preserving high recovery on INVERT/CUTOFF/SENSOR.

Strict P18 compliance: pure numeric I/O, zero oracle/world imports, bit-exact checkpoint/restore.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, isfinite, log, sqrt
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from p18_v7.core_v7_1 import (
    SOURCE_CORE,
    SOURCE_EXTERNAL,
    SOURCE_HYP_PERTURBED,
    SOURCE_SWAP,
    _best_threshold_split,
    _f_test_p,
    _fit_linear_1d,
    _mean,
    _median,
    _stratified_kfold_cv,
    canonical_json,
    delapena_symmetry_evalue,
    deliver_question_v7 as deliver_question_v8,
    digest,
    fit_joint_ols_threshold,
    group_invariant_t_evalue,
    predict_hypothesis,
    predict_opposite_side,
)
from p18_v7.core_v7_2 import SelfInquiryCoreV7 as _BaseCoreV72

SCHEMA = "pm_p18_self_inquiry_core_v8_1"


class SelfInquiryCoreV8(_BaseCoreV72):
    """ProtoMind P18 Core v8.1 with selective boundary calibration & paired Phase-2 revision gate."""

    LOCAL_CALIB_BAND = 0.16
    LOCAL_CALIB_MAX_BRACKET = 0.30
    LOCAL_CALIB_MAX_SHIFT = 0.26
    LOCAL_CALIB_MAX_FULL_MSE = 0.030
    P2_PAIRED_MIN_SAMPLES = 3
    P2_PAIRED_MIN_MEAN_GAIN = 0.16
    P2_PAIRED_MIN_STRICT_WINS = 2
    P2_PAIRED_WIN_MARGIN = 0.12

    def __init__(self, width: int, actions: int, *, alpha_world: float = 0.01) -> None:
        super().__init__(width, actions, alpha_world=alpha_world)
        self.local_calibrations = 0
        self.p2_paired_vetoes = 0

    def _checkpoint_view(self) -> Dict[str, Any]:
        view = super()._checkpoint_view()
        view["schema"] = SCHEMA
        view["local_calibrations"] = self.local_calibrations
        view["p2_paired_vetoes"] = self.p2_paired_vetoes
        return view

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SelfInquiryCoreV8":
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
            "local_calibrations",
            "p2_paired_vetoes",
        ):
            setattr(core, k, copy.deepcopy(ckpt[k]))
        return core

    def _try_local_cut_calibration(
        self,
        claim: str,
        rule: Dict[str, Any],
        step: int,
        obs: List[float],
        action: int,
        nxt: List[float],
    ) -> bool:
        """Attempt in-place local cut calibration on full law history; succeeds ONLY if zero regime conflict."""
        win_start = self.revision_windows.get(claim, -1)
        rows = self._rows_for_action(action, min_step=win_start) + [(step, obs, nxt)]
        if len(rows) < 8:
            return False
        t, s = rule["target"], rule["sensor"]
        self.samples.append([step, obs, action, nxt])
        refitted = self._refit_threshold_rule(action, t, s, rule, min_step=win_start)
        self.samples.pop()
        if abs(refitted["cut"] - rule["cut"]) > self.LOCAL_CALIB_MAX_SHIFT:
            return False
        errs = [(y[t] - predict_hypothesis(refitted, x)) ** 2 for _, x, y in rows]
        if _mean(errs) < self.LOCAL_CALIB_MAX_FULL_MSE and max(errs[-3:]) < 0.10:
            rule["cut"] = refitted["cut"]
            rule["cut_bracket"] = refitted.get("cut_bracket", rule.get("cut_bracket"))
            rule["slope"] = refitted["slope"]
            rule["intercept"] = refitted["intercept"]
            rule["delta"] = refitted["delta"]
            self.local_calibrations += 1
            return True
        return False

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        """Full Gate 0 + H1 + stabilized H2 observe() without any status-mutation hack."""
        if self.pending is None:
            raise ValueError("observe called without pending action")
        nxt = self._validate_obs(next_obs)
        pend = self.pending
        self.pending = None

        rec = pend["receipt"]
        obs = rec["observation"]
        action = rec["action"]
        step = rec["step"]
        policy = pend["policy"]
        pred_routed = rec["predictions"]["routed"][action]

        step_mse = _mean([(nxt[j] - pred_routed[j]) ** 2 for j in range(self.width)])
        self.action_error_history[action].append(round(step_mse, 6))

        eff = pend["effective"]
        if eff is not None and eff.get("target_action") == action:
            trig = eff.get("trigger_type")
            if trig == "BOUNDARY_CHECK":
                ac = eff.get("source_memory_refs", {}).get("active_claim")
                pdir = eff.get("source_memory_refs", {}).get("probe_dir", 1)
                if ac:
                    self.boundary_last_checked[ac] = step
                    self.boundary_check_dir[ac] = int(pdir)
            elif trig == "CUT_REFINE":
                ac = eff.get("source_memory_refs", {}).get("active_claim")
                if ac and ac in self.knowledge and self.knowledge[ac].get("status") == "ACTIVE":
                    self.cut_refine_counts[ac] = self.cut_refine_counts.get(ac, 0) + 1
                    rule = self.knowledge[ac]
                    win_start = self.revision_windows.get(ac, -1)
                    self.samples.append([step, obs, action, nxt])
                    refined = self._refit_threshold_rule(action, rule["target"], rule["sensor"], rule, min_step=win_start)
                    self.samples.pop()
                    rule["cut"] = refined["cut"]
                    rule["cut_bracket"] = refined.get("cut_bracket", rule.get("cut_bracket"))
                    rule["slope"] = refined["slope"]
                    rule["intercept"] = refined["intercept"]
                    rule["delta"] = refined["delta"]

        comparisons: List[Dict[str, Any]] = []
        counterexamples_logged: List[Dict[str, Any]] = []
        updates: List[Dict[str, Any]] = []

        # --- 1. H2 Selective Boundary Calibration vs Counterexample-Region Refutation ---
        for claim, rule in list(self.knowledge.items()):
            if rule["action"] != action or rule.get("status") == "RETRACTED":
                continue
            t = rule["target"]
            s = rule["sensor"]
            pred_r = predict_hypothesis(rule, obs)
            err_r = (nxt[t] - pred_r) ** 2
            is_ce = err_r > self.REFUTATION_ERR_THRESHOLD

            # Selective local calibration check for ACTIVE rules inside narrow boundary band!
            if is_ce and rule.get("status") == "ACTIVE":
                bracket = rule.get("cut_bracket")
                in_band = abs(obs[s] - rule["cut"]) < self.LOCAL_CALIB_BAND
                in_bracket = bool(
                    bracket
                    and (bracket[0] - 0.02) <= obs[s] <= (bracket[1] + 0.02)
                    and (bracket[1] - bracket[0]) <= self.LOCAL_CALIB_MAX_BRACKET
                )
                if (in_band or in_bracket) and self._try_local_cut_calibration(claim, rule, step, obs, action, nxt):
                    # Cleanly calibrated in-place with zero regime conflict -> not a regime counterexample!
                    is_ce = False

            hist = rule.setdefault("recent_flags", [])
            hist.append(1 if is_ce else 0)
            if len(hist) > self.REFUTATION_WINDOW:
                hist[:] = hist[-self.REFUTATION_WINDOW:]

            if is_ce:
                ce = {"step": step, "err_sq": round(err_r, 6), "obs_sensor": round(obs[s], 6)}
                rule.setdefault("counterexamples", []).append(ce)
                counterexamples_logged.append({"claim": claim, **ce})
                ce_vals = [x["obs_sensor"] for x in rule["counterexamples"][-6:]]
                rule["ce_band"] = [round(min(ce_vals) - 0.18, 6), round(max(ce_vals) + 0.18, 6)]
                rule["ce_band_clean_streak"] = 0
                if sum(hist) >= self.REFUTATION_TRIGGER_COUNT and rule["status"] == "ACTIVE":
                    rule["status"] = "CONTESTED"
                    rule["contested_at_step"] = step
                    recent_ces = rule["counterexamples"][-self.REFUTATION_TRIGGER_COUNT:]
                    self.revision_windows[claim] = max(recent_ces[0]["step"], step - 12)
                    for rk in [k for k in list(self.receipts) if k.startswith(f"REV:{claim}:")]:
                        del self.receipts[rk]
                    for lk, olt in self.locked_tests.items():
                        if olt["claim"] == claim:
                            olt["abandoned"] = True
            elif rule["status"] == "CONTESTED":
                band = rule.get("ce_band", [rule["cut"] - 0.2, rule["cut"] + 0.2])
                if band[0] <= obs[s] <= band[1]:
                    rule["ce_band_clean_streak"] = rule.get("ce_band_clean_streak", 0) + 1
                    if rule["ce_band_clean_streak"] >= self.DECONTEST_CE_BAND_HITS:
                        rule["status"] = "ACTIVE"
                        rule["ce_band_clean_streak"] = 0
                        self.revision_windows.pop(claim, None)
                if (
                    step - rule.get("contested_at_step", step) >= self.RETRACT_MAX_POST_STEPS
                    and sum(hist) >= 2
                    and policy != "A_PARAM_ONLY"
                ):
                    rule["status"] = "RETRACTED"
                    self.retracted_knowledge.append(copy.deepcopy(rule))
                    for lk, olt in self.locked_tests.items():
                        if olt["claim"] == claim:
                            olt["abandoned"] = True
                    updates.append({"event": "RETRACTED", "claim": claim, "revision": rule["revision"]})

        if policy == "A_PARAM_ONLY":
            for claim, rule in list(self.knowledge.items()):
                if rule["action"] == action and rule["status"] == "CONTESTED":
                    t = rule["target"]
                    side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                    actual_res = nxt[t] - (rule["slope"] * obs[t] + rule["intercept"])
                    rule["delta"][side] = round(0.40 * rule["delta"][side] + 0.60 * actual_res, 6)

        # --- 2. Gate 0 & H1: Matched-Time Paired W_k Sequential Confirmation (unchanged from v7.2) ---
        promoted_claims: Set[str] = set()
        for key, lt in list(self.locked_tests.items()):
            if lt["abandoned"]:
                continue
            rule = lt["rule"]
            claim = lt["claim"]
            if (claim in self.knowledge and self.knowledge[claim].get("status") != "RETRACTED") or claim in promoted_claims:
                continue
            if rule["action"] != action or step <= lt["locked_at_step"]:
                continue

            t, s = rule["target"], rule["sensor"]
            if abs(obs[s] - rule["cut"]) < self.CONFIRMATORY_CUT_MARGIN:
                continue

            side = 1 if obs[s] >= rule["cut"] else 0
            err_alt = (nxt[t] - predict_hypothesis(rule, obs)) ** 2
            err_opp = (nxt[t] - predict_opposite_side(rule, obs)) ** 2
            res_no_ic = nxt[t] - rule["slope"] * obs[t]
            sgn = 1.0 if (rule["delta"][1] - rule["delta"][0]) >= 0 else -1.0

            (lt["future_low_res"] if side == 0 else lt["future_high_res"]).append(res_no_ic)
            (lt["lo_errs"] if side == 0 else lt["hi_errs"]).append(round(err_alt, 6))
            (lt["lo_queue"] if side == 0 else lt["hi_queue"]).append([step, res_no_ic])

            while lt["lo_queue"] and lt["hi_queue"]:
                st_lo, r_lo = lt["lo_queue"][0]
                st_hi, r_hi = lt["hi_queue"][0]
                if abs(st_hi - st_lo) <= self.MAX_PAIR_STEP_GAP:
                    lt["lo_queue"].pop(0)
                    lt["hi_queue"].pop(0)
                    lt["future_paired_w"].append(sgn * (r_hi - r_lo))
                    lt["future_pair_steps"].append(max(st_lo, st_hi))
                elif st_lo < st_hi:
                    lt["lo_queue"].pop(0)
                else:
                    lt["hi_queue"].pop(0)

            hit = (err_alt <= self.PROSPECTIVE_ABS_ERR_MAX) and (err_alt <= self.PROSPECTIVE_OPP_RATIO * max(err_opp, 1e-6))
            if hit:
                lt["future_hits"] += 1
                lt["future_sides"] = sorted(set(lt["future_sides"] + [side]))
            else:
                lt["future_misses"] += 1

            ws = lt["future_paired_w"]
            e_val_t = group_invariant_t_evalue(ws, tau=self.EPROCESS_TAU)
            e_val_np = delapena_symmetry_evalue(ws, scale=abs(rule["delta"][1] - rule["delta"][0]))
            comparisons.append({
                "key": key,
                "is_revision": False,
                "side": side,
                "err_alt": round(err_alt, 6),
                "n_pairs": len(ws),
                "e_val_paired_t": round(e_val_t, 4),
                "e_val_delapena": round(e_val_np, 4),
                "threshold": round(lt["threshold"], 2),
                "confirmed": hit,
            })

            if lt["future_misses"] >= 4 and lt["future_hits"] < lt["future_misses"] and e_val_t < 2.0:
                lt["abandoned"] = True
                continue

            both_sides_tight = (
                len(lt["lo_errs"]) >= 2
                and len(lt["hi_errs"]) >= 2
                and _median(lt["lo_errs"]) < 0.055
                and _median(lt["hi_errs"]) < 0.055
            )
            p_steps = lt["future_pair_steps"]
            span_ok = (len(p_steps) >= self.MIN_PAIRS_CONFIRM) and ((max(p_steps) - min(p_steps)) >= self.MIN_PAIR_SPAN_STEPS)

            if (
                lt["future_sides"] == [0, 1]
                and both_sides_tight
                and span_ok
                and _median(ws) > 0.30
                and e_val_t >= lt["threshold"]
            ):
                rival_better = any(
                    ok != key and olt["claim"] == claim and not olt["abandoned"]
                    and group_invariant_t_evalue(olt["future_paired_w"], tau=self.EPROCESS_TAU) > e_val_t
                    for ok, olt in self.locked_tests.items()
                )
                if not rival_better:
                    self.samples.append([step, obs, action, nxt])
                    refitted = self._refit_threshold_rule(action, t, s, rule)
                    self.samples.pop()
                    self.revision += 1
                    new_entry = {
                        **refitted,
                        "claim": claim,
                        "revision": self.revision,
                        "parent_revision": None,
                        "revision_kind": "DISCOVERY_PAIRED_EPROCESS",
                        "approval_e_val_paired_t": round(e_val_t, 4),
                        "approval_e_val_delapena": round(e_val_np, 4),
                        "approval_n_pairs": len(ws),
                        "approval_alpha_k": lt["alpha_k"],
                        "origin_question_id": rec["selected_question_id"],
                        "provenance": SOURCE_CORE if rec["effective_question_source"] == SOURCE_CORE else rec["effective_question_source"],
                        "created_at_step": step,
                        "status": "ACTIVE",
                        "counterexamples": [],
                        "recent_flags": [],
                    }
                    self.knowledge[claim] = new_entry
                    promoted_claims.add(claim)
                    updates.append({
                        "event": "PROMOTED",
                        "claim": claim,
                        "candidate_key": key,
                        "revision": self.revision,
                        "e_val_paired_t": round(e_val_t, 4),
                        "n_pairs": len(ws),
                        "rule": new_entry,
                    })
                    self.question_cooldown.clear()
                    self.scope_attempts.clear()

        # --- 3. H2 Prospective Revision Competition + Paired-Improvement Gate ---
        rev_cands = [c for c in pend["rule_candidates"] if c.get("is_revision") and c["rule"]["action"] == action]
        by_claim_rev: Dict[str, List[Dict[str, Any]]] = {}
        for c in rev_cands:
            by_claim_rev.setdefault(c["claim"], []).append(c)

        for claim, cand_list in by_claim_rev.items():
            if policy == "A_PARAM_ONLY" or claim not in self.knowledge:
                continue
            old_rule = self.knowledge[claim]
            if old_rule.get("status") != "CONTESTED":
                continue
            for cand in cand_list:
                rule = cand["rule"]
                key = cand["key"]
                t = rule["target"]
                pred_alt = predict_hypothesis(rule, obs)
                pred_opp = predict_opposite_side(rule, obs)
                err_alt = (nxt[t] - pred_alt) ** 2
                err_opp = (nxt[t] - pred_opp) ** 2
                err_old = (nxt[t] - predict_hypothesis(old_rule, obs)) ** 2
                side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                bucket = self.receipts.setdefault(
                    key, {"recent_ok": [], "recent_side_log": [], "recent_sides": [], "errs": [], "old_errs": []}
                )
                ok_flag = 1 if (err_alt <= 0.060 and err_alt <= 0.28 * max(err_opp, 1e-6)) else 0
                bucket["recent_ok"].append(ok_flag)
                bucket["recent_side_log"].append(side if ok_flag else -1)
                bucket["errs"].append(round(err_alt, 6))
                bucket["old_errs"].append(round(err_old, 6))
                if len(bucket["recent_ok"]) > 6:
                    bucket["recent_ok"] = bucket["recent_ok"][-6:]
                    bucket["recent_side_log"] = bucket["recent_side_log"][-6:]
                    bucket["errs"] = bucket["errs"][-6:]
                    bucket["old_errs"] = bucket["old_errs"][-6:]
                bucket["recent_sides"] = sorted({s for s in bucket["recent_side_log"] if s in (0, 1)})

                comparisons.append({
                    "key": key,
                    "is_revision": True,
                    "revision_kind": cand.get("revision_kind"),
                    "side": side,
                    "err_alt": round(err_alt, 6),
                    "err_old": round(err_old, 6),
                    "confirmed": bool(ok_flag),
                })

            eligible = []
            for cand in cand_list:
                key = cand["key"]
                b = self.receipts.get(key, {})
                rk = cand.get("revision_kind", "STRUCTURAL")
                rec_ok = b.get("recent_ok", [])
                n_ok = sum(rec_ok)
                acc = n_ok / len(rec_ok) if rec_ok else 0.0
                med_e = _median(b.get("errs", [1.0]))
                fit_mse = float(cand.get("fit_mse", 1.0))
                post_n = int(cand.get("post_samples", 0))
                both_sides = b.get("recent_sides") == [0, 1]

                # Phase-2 Paired-Improvement Gate: candidate must demonstrably beat old_rule prospectively!
                old_es = b.get("old_errs", [])
                new_es = b.get("errs", [])
                n_p = min(len(old_es), len(new_es))
                paired_ok = False
                if n_p >= self.P2_PAIRED_MIN_SAMPLES:
                    mean_gain = _mean(old_es[-n_p:]) - _mean(new_es[-n_p:])
                    strict_wins = sum(1 for oe, ne in zip(old_es[-n_p:], new_es[-n_p:]) if oe > ne + self.P2_PAIRED_WIN_MARGIN)
                    paired_ok = (mean_gain >= self.P2_PAIRED_MIN_MEAN_GAIN and strict_wins >= self.P2_PAIRED_MIN_STRICT_WINS)

                passed_base = False
                score_bonus = 0.0
                if rk == "PARAMETRIC":
                    passed_base = bool(both_sides and n_ok >= 3 and acc >= 0.72 and med_e < 0.045 and fit_mse < 0.050 and post_n >= 5)
                    score_bonus = 0.015
                elif rk == "STRUCTURAL_SENSOR":
                    passed_base = bool(both_sides and n_ok >= 3 and acc >= 0.72 and med_e < 0.050 and fit_mse < 0.055 and post_n >= 7)
                else:
                    sides_or_streak = (both_sides and n_ok >= 3) or (len(rec_ok) >= 4 and sum(rec_ok[-4:]) == 4)
                    passed_base = bool(sides_or_streak and acc >= 0.72 and med_e < 0.050 and fit_mse < 0.055 and post_n >= 6)
                    score_bonus = 0.012

                if passed_base and paired_ok:
                    eligible.append((-fit_mse - med_e + score_bonus, n_ok, cand))
                elif passed_base and not paired_ok:
                    self.p2_paired_vetoes += 1

            if eligible:
                eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
                if len(eligible) == 1 or (eligible[0][0] - eligible[1][0] > 0.010) or (eligible[0][1] > eligible[1][1]):
                    _, _, winner = eligible[0]
                    w_rule = winner["rule"]
                    win_start = self.revision_windows.get(claim, 0)
                    self.samples.append([step, obs, action, nxt])
                    final_rule = self._refit_threshold_rule(
                        action, w_rule["target"], w_rule["sensor"], w_rule, min_step=win_start
                    )
                    self.samples.pop()
                    parent_rev = old_rule["revision"]
                    self.revision += 1
                    new_entry = {
                        **final_rule,
                        "claim": claim,
                        "revision": self.revision,
                        "parent_revision": parent_rev,
                        "revision_kind": winner.get("revision_kind", "STRUCTURAL"),
                        "origin_question_id": rec["selected_question_id"],
                        "provenance": SOURCE_CORE if rec["effective_question_source"] == SOURCE_CORE else rec["effective_question_source"],
                        "created_at_step": step,
                        "status": "ACTIVE",
                        "counterexamples": [],
                        "recent_flags": [],
                        "ce_band_clean_streak": 0,
                    }
                    self.knowledge[claim] = new_entry
                    self.boundary_last_checked[claim] = step
                    self.cut_refine_counts[claim] = 0
                    updates.append({
                        "event": "REVISED",
                        "revision_kind": winner.get("revision_kind"),
                        "claim": claim,
                        "candidate_key": winner["key"],
                        "revision": self.revision,
                        "parent_revision": parent_rev,
                        "rule": new_entry,
                    })
                    self.question_cooldown.clear()
                    self.scope_attempts.clear()

        self.samples.append([step, obs, action, nxt])

        # Enforce min_side == 2 on SCOPE_LIMIT completion (exact v7.2 semantics)
        if eff is not None and eff.get("target_action") == action and eff.get("trigger_type") == "SCOPE_LIMIT":
            rows = self._rows_for_action(action)
            for h in eff.get("competing_hypotheses", []):
                if h.get("kind") == "scope_probe":
                    s = h["sensor"]
                    t_side = h["target_side"]
                    cnt = sum(1 for _, x, _ in rows if (x[s] < -0.22 if t_side == 0 else x[s] > 0.22))
                    if cnt >= 2:
                        sk = f"{action}:{s}"
                        self.scope_probed[sk] = sorted(set(self.scope_probed.get(sk, []) + [t_side]))

        post_sha = digest(self._checkpoint_view())
        return {
            "step": step,
            "observation": nxt,
            "step_mse": round(step_mse, 6),
            "comparisons": comparisons,
            "counterexamples": counterexamples_logged,
            "updates": updates,
            "revision": self.revision,
            "executed_question_id": rec["selected_question_id"] if rec["effective_question_source"] == SOURCE_CORE else None,
            "post_state_sha256": post_sha,
        }
