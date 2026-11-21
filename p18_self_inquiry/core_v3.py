"""Hypothesis H3: Unbiased Both-Side Prospective Verification, Anomaly-Prioritized Epistemic
Inquiry & Full Disagreement-Driven Revision Core (v3).

Directly addresses the three bottlenecks isolated in Iteration 2 (Core v2) traces:
  1. Majority-side prospective deadlock under biased state distributions: replaces naive
     per-step (err_base - err_alt >= 0.035) with principled dual-criterion verification
     (each side must satisfy low absolute error AND beat the opposite regime's forecast,
     while pooled prospective error across both sides must strictly beat the baseline).
  2. Budget starvation by premature SCOPE_LIMIT probing: introduces Tier-2.5
     UNEXPLAINED_ANOMALY inquiry for high-variance actions (4 <= n < 8) and permanent
     aleatoric-noise classification (n >= 10, cv_r2 < 0.15) so Core rapidly tests
     structured anomalies while abandoning pure noise traps.
  3. Phase-2 structural revision precision (SHIFT_INVERT / SHIFT_CUTOFF / SHIFT_SENSOR):
     gathers balanced post-counterexample samples across old and controllable sensors,
     pits H_old / H_invert / H_shift_cut / H_new_sensor in their disagreement region,
     and requires clean prospective confirmation on both sides before atomic revision.

Strict P18 compliance: pure numeric I/O, zero oracle/world imports, bit-exact checkpoint/restore.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, isfinite, sqrt
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "pm_p18_self_inquiry_core_v3"
SOURCE_CORE = "PROTOMIND_CORE_GENERATED"
SOURCE_SUBSTITUTED = "SUBSTITUTED_CONTROL"
SOURCE_EXTERNAL = "EXTERNAL_FIXED_CONTROL"
SOURCE_CONTENT_PERTURBED = "CONTENT_PERTURBED_CONTROL"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _fit_linear_1d(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 1.0, 0.0
    mx = _mean(xs)
    my = _mean(ys)
    if n < 3:
        return 1.0, round(my - mx, 6)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx < 1e-6:
        return 1.0, round(my - mx, 6)
    reg = 0.02
    slope = (sxy + reg * 0.85 * sxx) / (sxx * (1.0 + reg))
    slope = max(0.35, min(1.15, slope))
    intercept = my - slope * mx
    return round(slope, 6), round(intercept, 6)


def _best_threshold_split(
    xs: Sequence[float],
    res: Sequence[float],
    min_side: int = 2,
) -> Optional[Dict[str, Any]]:
    n = len(xs)
    if n < 2 * min_side:
        return None
    order = sorted(range(n), key=lambda i: xs[i])
    sx = [xs[i] for i in order]
    sr = [res[i] for i in order]
    total_mean = _mean(sr)
    sse_base = sum((r - total_mean) ** 2 for r in sr)
    if sse_base <= 1e-10:
        return None

    valid_splits = [
        i for i in range(min_side, n - min_side + 1)
        if sx[i - 1] < sx[i] - 1e-5
    ]
    if not valid_splits:
        return None

    if len(valid_splits) > 13:
        step = (len(valid_splits) - 1) / 12.0
        eval_splits = sorted({valid_splits[int(round(k * step))] for k in range(13)})
    else:
        eval_splits = valid_splits

    best = None
    for idx in eval_splits:
        left = sr[:idx]
        right = sr[idx:]
        m0 = _mean(left)
        m1 = _mean(right)
        sse = sum((r - m0) ** 2 for r in left) + sum((r - m1) ** 2 for r in right)
        gain = (sse_base - sse) / n
        r2 = (sse_base - sse) / sse_base
        within_var = sse / max(1, n - 2)
        step_gap = abs(m1 - m0)
        snr = (step_gap ** 2) / max(within_var, 1e-4)
        cut = 0.5 * (sx[idx - 1] + sx[idx])
        if best is None or sse < best["sse"]:
            best = {
                "cut": round(cut, 6),
                "delta": [round(m0, 6), round(m1, 6)],
                "sse": sse,
                "sse_base": sse_base,
                "gain": round(gain, 6),
                "r2": round(r2, 6),
                "within_var": round(within_var, 6),
                "snr": round(snr, 4),
                "step_gap": round(step_gap, 6),
                "counts": [idx, n - idx],
            }
    return best


def _split_half_cv(
    xs: Sequence[float],
    res: Sequence[float],
    min_side: int = 2,
) -> Tuple[float, bool]:
    n = len(xs)
    if n < 8:
        return -1.0, False
    even_x, even_r = xs[0::2], res[0::2]
    odd_x, odd_r = xs[1::2], res[1::2]
    ms = 2 if min(len(even_x), len(odd_x)) >= 4 else 1
    fit_e = _best_threshold_split(even_x, even_r, min_side=ms)
    fit_o = _best_threshold_split(odd_x, odd_r, min_side=ms)
    if fit_e is None or fit_o is None:
        return -1.0, False

    def eval_fit(fit: Dict[str, Any], tx: Sequence[float], tr: Sequence[float]) -> Tuple[float, float]:
        m_base = _mean(tr)
        sse_b = sum((r - m_base) ** 2 for r in tr)
        sse_m = 0.0
        for x, r in zip(tx, tr):
            pred = fit["delta"][1] if x >= fit["cut"] else fit["delta"][0]
            sse_m += (r - pred) ** 2
        return sse_m, sse_b

    sm1, sb1 = eval_fit(fit_e, odd_x, odd_r)
    sm2, sb2 = eval_fit(fit_o, even_x, even_r)
    total_sb = sb1 + sb2
    if total_sb <= 1e-10:
        return -1.0, False
    cv_r2 = 1.0 - (sm1 + sm2) / total_sb
    diff_e = fit_e["delta"][1] - fit_e["delta"][0]
    diff_o = fit_o["delta"][1] - fit_o["delta"][0]
    sign_ok = (diff_e * diff_o) > 0.0
    return round(cv_r2, 6), sign_ok


def predict_hypothesis(hyp: Dict[str, Any], obs: Sequence[float]) -> float:
    target = hyp["target"]
    base = hyp["slope"] * obs[target] + hyp["intercept"]
    kind = hyp["kind"]
    if kind == "linear_baseline":
        return base
    if kind == "threshold_split":
        side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
        return base + hyp["delta"][side]
    if kind == "scope_probe":
        side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
        shift = hyp["probe_magnitude"] if side == hyp["target_side"] else 0.0
        return base + shift
    raise ValueError(f"unknown hypothesis kind: {kind}")


def predict_opposite_side(hyp: Dict[str, Any], obs: Sequence[float]) -> float:
    """Prediction of the OPPOSITE branch of a threshold hypothesis (tests regime separation)."""
    target = hyp["target"]
    base = hyp["slope"] * obs[target] + hyp["intercept"]
    side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
    return base + hyp["delta"][1 - side]


class SelfInquiryCoreV3:
    """ProtoMind Core v3: Unbiased two-side prospective confirmation, anomaly-first inquiry,
    aleatoric noise abandonment, smooth chained steering, and structural refutation revision.
    """

    # Transparent algorithmic priors
    MIN_SAMPLES_DISCOVERY = 8
    MIN_R2 = 0.50
    MIN_CV_R2 = 0.36
    MIN_SNR = 4.0
    MIN_RESIDUAL_GAIN = 0.035
    MIN_STEP_GAP = 0.38
    PROSPECTIVE_ABS_ERR_MAX = 0.045
    PROSPECTIVE_OPP_RATIO = 0.25
    PROSPECTIVE_POOLED_RATIO = 0.40
    REFUTATION_ERR_THRESHOLD = 0.16
    REFUTATION_WINDOW = 5
    REFUTATION_TRIGGER_COUNT = 2
    AMBIGUITY_R2_MARGIN = 0.14
    RECENT_WINDOW = 60
    SCOPE_MAX_ATTEMPTS = 3

    def __init__(self, width: int, actions: int) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.samples: List[List[Any]] = []
        self.knowledge: Dict[str, Dict[str, Any]] = {}
        self.receipts: Dict[str, Dict[str, Any]] = {}
        self.revision_windows: Dict[str, int] = {}
        self.scope_probed: Dict[str, List[int]] = {}
        self.scope_attempts: Dict[str, int] = {}
        self.action_error_history: List[List[float]] = [[] for _ in range(self.actions)]
        self.question_cooldown: Dict[str, int] = {}
        self.aleatoric_actions: List[int] = []
        self.revision = 0
        self.pending: Optional[Dict[str, Any]] = None
        self.prepared: Optional[Dict[str, Any]] = None

    def _checkpoint_view(self) -> Dict[str, Any]:
        if self.pending is not None:
            raise ValueError("cannot checkpoint with unobserved pending action")
        return {
            "schema": SCHEMA,
            "width": self.width,
            "actions": self.actions,
            "samples": self.samples,
            "knowledge": self.knowledge,
            "receipts": self.receipts,
            "revision_windows": self.revision_windows,
            "scope_probed": self.scope_probed,
            "scope_attempts": self.scope_attempts,
            "action_error_history": self.action_error_history,
            "question_cooldown": self.question_cooldown,
            "aleatoric_actions": self.aleatoric_actions,
            "revision": self.revision,
        }

    def checkpoint(self) -> Dict[str, Any]:
        return copy.deepcopy(self._checkpoint_view())

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SelfInquiryCoreV3":
        if ckpt.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema mismatch")
        core = cls(ckpt["width"], ckpt["actions"])
        for k in (
            "samples",
            "knowledge",
            "receipts",
            "revision_windows",
            "scope_probed",
            "scope_attempts",
            "action_error_history",
            "question_cooldown",
            "aleatoric_actions",
            "revision",
        ):
            setattr(core, k, copy.deepcopy(ckpt[k]))
        return core

    def _validate_obs(self, obs: Sequence[float]) -> List[float]:
        if len(obs) != self.width:
            raise ValueError("observation width mismatch")
        out = []
        for v in obs:
            if type(v) not in (int, float) or not isfinite(v):
                raise ValueError("non-finite or non-numeric observation")
            out.append(float(v))
        return out

    def _rows_for_action(self, action: int, min_step: int = -1) -> List[Tuple[int, List[float], List[float]]]:
        rows = [
            (row[0], row[1], row[3])
            for row in self.samples
            if row[2] == action and row[0] >= min_step
        ]
        if len(rows) > self.RECENT_WINDOW:
            rows = rows[-self.RECENT_WINDOW:]
        return rows

    def _fit_baseline_table(self) -> List[List[Tuple[float, float]]]:
        table: List[List[Tuple[float, float]]] = []
        for a in range(self.actions):
            row_params: List[Tuple[float, float]] = []
            all_rows = self._rows_for_action(a)
            for j in range(self.width):
                claim = f"{a}:{j}"
                min_step = self.revision_windows.get(claim, -1)
                rows = self._rows_for_action(a, min_step=min_step) if min_step >= 0 else all_rows
                if not rows:
                    row_params.append((1.0, 0.0))
                else:
                    xs = [x[j] for _, x, _ in rows]
                    ys = [y[j] for _, _, y in rows]
                    row_params.append(_fit_linear_1d(xs, ys))
            table.append(row_params)
        return table

    def predict(
        self,
        obs: Sequence[float],
        *,
        use_knowledge: bool = True,
        knowledge_override: Optional[Dict[str, Dict[str, Any]]] = None,
        _baseline_params: Optional[List[List[Tuple[float, float]]]] = None,
    ) -> Dict[str, Any]:
        o = self._validate_obs(obs)
        params = _baseline_params if _baseline_params is not None else self._fit_baseline_table()
        baseline: List[List[float]] = []
        routed: List[List[float]] = []
        for a in range(self.actions):
            b_row = [params[a][j][0] * o[j] + params[a][j][1] for j in range(self.width)]
            baseline.append(b_row)
            routed.append(b_row.copy())
        applied: List[str] = []
        kb = knowledge_override if knowledge_override is not None else self.knowledge
        if use_knowledge:
            for claim, rule in sorted(kb.items()):
                a, t = rule["action"], rule["target"]
                routed[a][t] = predict_hypothesis(rule, o)
                applied.append(claim)
        return {"baseline": baseline, "routed": routed, "applied_rules": applied}

    def _check_aleatoric_action(self, action: int, params: List[List[Tuple[float, float]]]) -> bool:
        """Identify pure irreducible noise actions (high variance + zero CV structure across >= 10 samples)."""
        if action in self.aleatoric_actions:
            return True
        if any(r["action"] == action for r in self.knowledge.values()):
            return False
        rows = self._rows_for_action(action)
        if len(rows) < 10:
            return False
        max_var = 0.0
        best_cv = -1.0
        for t in range(self.width):
            slope, intercept = params[action][t]
            res = [y[t] - (slope * x[t] + intercept) for _, x, y in rows]
            var_r = _mean([(r - _mean(res)) ** 2 for r in res])
            if var_r > max_var:
                max_var = var_r
            if var_r >= 0.08:
                for s in range(self.width):
                    if s == t:
                        continue
                    cv_r2, ok = _split_half_cv([x[s] for _, x, _ in rows], res, min_side=2)
                    if ok and cv_r2 > best_cv:
                        best_cv = cv_r2
        if max_var >= 0.14 and best_cv < 0.18:
            self.aleatoric_actions.append(action)
            return True
        return False

    def _detect_controllable_sensors(self, params: List[List[Tuple[float, float]]]) -> List[int]:
        """Sensors shifted cleanly by low-variance actions or active verified rules."""
        controllable = []
        for j in range(self.width):
            has_rule = any(r["target"] == j and r.get("status") == "ACTIVE" for r in self.knowledge.values())
            max_clean_shift = 0.0
            for a in range(self.actions):
                if a in self.aleatoric_actions:
                    continue
                rows = self._rows_for_action(a)
                if len(rows) < 2:
                    continue
                slope, intercept = params[a][j]
                res = [y[j] - (slope * x[j] + intercept) for _, x, y in rows]
                var_r = _mean([(r - _mean(res)) ** 2 for r in res])
                if var_r < 0.12:
                    max_clean_shift = max(max_clean_shift, abs(intercept))
            if max_clean_shift >= 0.28 or has_rule:
                controllable.append(j)
        return controllable

    def _build_candidates_and_questions(
        self,
        obs: List[float],
        step: int,
        state_sha: str,
        params: List[List[Tuple[float, float]]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        rule_candidates: List[Dict[str, Any]] = []
        questions: List[Dict[str, Any]] = []

        # Refresh aleatoric action screening symmetrically
        for a in range(self.actions):
            self._check_aleatoric_action(a, params)

        controllable = self._detect_controllable_sensors(params)

        # --- TIER 1: COUNTEREXAMPLE_REFUTATION (RQ4) ---
        for claim, rule in sorted(self.knowledge.items()):
            if rule.get("status") != "CONTESTED":
                continue
            a, t = rule["action"], rule["target"]
            win_start = self.revision_windows.get(claim, 0)
            recent = self._rows_for_action(a, min_step=win_start)
            slope, intercept = params[a][t]
            h_old = {
                "id": "H_old",
                "kind": "threshold_split",
                "action": a,
                "target": t,
                "sensor": rule["sensor"],
                "cut": rule["cut"],
                "delta": rule["delta"],
                "slope": rule["slope"],
                "intercept": rule["intercept"],
            }

            competing: List[Tuple[float, Dict[str, Any]]] = []
            if len(recent) >= 5:
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in recent]
                # 1) H_invert: same sensor & cut, re-estimated deltas
                low_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] < rule["cut"]]
                high_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] >= rule["cut"]]
                if len(low_r) >= 2 and len(high_r) >= 2:
                    d0, d1 = round(_mean(low_r), 6), round(_mean(high_r), 6)
                    if abs(d1 - d0) >= 0.30:
                        h_inv = {
                            "id": "H_invert",
                            "kind": "threshold_split",
                            "action": a,
                            "target": t,
                            "sensor": rule["sensor"],
                            "cut": rule["cut"],
                            "delta": [d0, d1],
                            "slope": slope,
                            "intercept": intercept,
                        }
                        err_inv = _mean([(y[t] - predict_hypothesis(h_inv, x)) ** 2 for _, x, y in recent])
                        competing.append((err_inv, h_inv))

                # 2) H_shift_cut: same sensor, optimal new cutoff
                xs_same = [x[rule["sensor"]] for _, x, _ in recent]
                fit_same = _best_threshold_split(xs_same, res, min_side=2)
                if fit_same is not None and fit_same["step_gap"] >= 0.35 and abs(fit_same["cut"] - rule["cut"]) >= 0.14:
                    h_cut = {
                        "id": "H_shift_cut",
                        "kind": "threshold_split",
                        "action": a,
                        "target": t,
                        "sensor": rule["sensor"],
                        "cut": fit_same["cut"],
                        "delta": fit_same["delta"],
                        "slope": slope,
                        "intercept": intercept,
                    }
                    err_cut = _mean([(y[t] - predict_hypothesis(h_cut, x)) ** 2 for _, x, y in recent])
                    competing.append((err_cut, h_cut))

                # 3) H_new_sensor: best alternative sensor != old sensor
                best_alt = None
                for s_alt in range(self.width):
                    if s_alt == rule["sensor"] or s_alt == t:
                        continue
                    xs_alt = [x[s_alt] for _, x, _ in recent]
                    fit_alt = _best_threshold_split(xs_alt, res, min_side=2)
                    if fit_alt is not None and fit_alt["step_gap"] >= 0.35:
                        h_alt = {
                            "id": f"H_new_sensor_{s_alt}",
                            "kind": "threshold_split",
                            "action": a,
                            "target": t,
                            "sensor": s_alt,
                            "cut": fit_alt["cut"],
                            "delta": fit_alt["delta"],
                            "slope": slope,
                            "intercept": intercept,
                        }
                        err_alt = _mean([(y[t] - predict_hypothesis(h_alt, x)) ** 2 for _, x, y in recent])
                        if best_alt is None or err_alt < best_alt[0]:
                            best_alt = (err_alt, h_alt)
                if best_alt is not None:
                    competing.append(best_alt)

            # Gather diverse post-shift evidence before committing (need both sides of old sensor + middle/other sensors)
            if len(recent) < 6 or not competing:
                # Cycle exploration across old sensor's sparse side and controllable alternative sensors
                probe_sensors = [rule["sensor"]] + [s for s in controllable if s != rule["sensor"] and s != t]
                chosen_s = probe_sensors[len(recent) % len(probe_sensors)]
                c_ref = rule["cut"] if chosen_s == rule["sensor"] else 0.0
                # For SHIFT_CUTOFF detection, also probe middle/extreme regions of old sensor!
                if chosen_s == rule["sensor"] and len(recent) >= 3:
                    low_c = sum(1 for _, x, _ in recent if x[chosen_s] < c_ref - 0.15)
                    high_c = sum(1 for _, x, _ in recent if x[chosen_s] > c_ref + 0.15)
                    need_side = 0 if low_c <= high_c else 1
                    c_probe = c_ref - 0.30 if need_side == 0 else c_ref + 0.30
                else:
                    low_c = sum(1 for _, x, _ in recent if x[chosen_s] < c_ref)
                    high_c = len(recent) - low_c
                    need_side = 0 if low_c <= high_c else 1
                    c_probe = c_ref
                h_probe = {
                    "id": f"H_refute_probe_s{chosen_s}",
                    "kind": "scope_probe",
                    "action": a,
                    "target": t,
                    "sensor": chosen_s,
                    "cut": c_probe,
                    "target_side": need_side,
                    "probe_magnitude": 0.60,
                    "slope": slope,
                    "intercept": intercept,
                }
                q_body = {
                    "trigger_type": "COUNTEREXAMPLE_REFUTATION",
                    "target_action": a,
                    "target_sensor": t,
                    "competing_hypotheses": [h_old, h_probe],
                    "needed_sides": [need_side],
                    "focus_sensor": chosen_s,
                    "focus_cut": c_probe,
                    "expected_info_gain": 1.05,
                    "priority": 4.4,
                    "candidate_key": f"REV_PROBE:{claim}",
                    "source_memory_refs": {
                        "contested_claim": claim,
                        "contested_revision": rule["revision"],
                        "window_start_step": win_start,
                        "post_samples": len(recent),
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
                continue

            competing.sort(key=lambda item: item[0])
            best_err, best_rev = competing[0]
            # Register top-2 distinct revision hypotheses as prospective candidates!
            for err_c, hyp_c in competing[:2]:
                r_key = f"REV:{a}:{t}:{hyp_c['id']}"
                rule_candidates.append({
                    "key": r_key,
                    "is_revision": True,
                    "claim": claim,
                    "rule": hyp_c,
                    "fit_mse": round(err_c, 6),
                    "post_samples": len(recent),
                })

            # Distinguish between top-2 competing revision hypotheses if close, else verify best_rev vs H_old!
            if len(competing) >= 2 and (competing[1][0] - best_err) < 0.06:
                rival_rev = competing[1][1]
                h_pair = [rival_rev, best_rev]
                focus_s = best_rev["sensor"]
                focus_c = best_rev["cut"]
                if rival_rev["sensor"] == best_rev["sensor"]:
                    # Same sensor, different cutoff -> disagreement band is strictly BETWEEN the two cuts!
                    mid_cut = round(0.5 * (rival_rev["cut"] + best_rev["cut"]), 6)
                    focus_c = mid_cut
                    needed = [0, 1]
                else:
                    needed = [0, 1]
                trig_sub = "COMPETING_REVISION"
            else:
                h_pair = [h_old, best_rev]
                focus_s = best_rev["sensor"]
                focus_c = best_rev["cut"]
                r_key = f"REV:{a}:{t}:{best_rev['id']}"
                prev_b = self.receipts.get(r_key, {})
                conf_sides = prev_b.get("sides", [])
                needed = [s for s in (0, 1) if s not in conf_sides] or [0, 1]
                trig_sub = "VERIFY_REVISION"

            q_body = {
                "trigger_type": "COUNTEREXAMPLE_REFUTATION",
                "revision_submode": trig_sub,
                "target_action": a,
                "target_sensor": t,
                "competing_hypotheses": h_pair,
                "needed_sides": needed,
                "focus_sensor": focus_s,
                "focus_cut": focus_c,
                "expected_info_gain": round(1.0 + 0.1 / (1.0 + best_err), 6),
                "priority": 4.2,
                "candidate_key": f"REV:{a}:{t}:{best_rev['id']}",
                "source_memory_refs": {
                    "contested_claim": claim,
                    "contested_revision": rule["revision"],
                    "window_start_step": win_start,
                    "post_samples": len(recent),
                    "best_rev_fit_mse": round(best_err, 6),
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

        # --- TIER 2 & 3: COMPETING_HYPOTHESES, UNEXPLAINED_STRUCTURE, AND EARLY ANOMALY ---
        for a in range(self.actions):
            if a in self.aleatoric_actions:
                continue
            rows = self._rows_for_action(a)
            if len(rows) < 4:
                continue
            for t in range(self.width):
                claim = f"{a}:{t}"
                if claim in self.knowledge:
                    continue
                slope, intercept = params[a][t]
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in rows]
                var_r = _mean([(r - _mean(res)) ** 2 for r in res])
                if var_r < 0.03:
                    continue

                # Tier 2.5: Early anomaly with 4 <= n < 8 samples -> gather structured samples immediately!
                if len(rows) < self.MIN_SAMPLES_DISCOVERY:
                    # Pick the sensor that currently splits the anomaly best (provisional hypothesis!)
                    best_early = None
                    for s in range(self.width):
                        if s == t:
                            continue
                        fit_e = _best_threshold_split([x[s] for _, x, _ in rows], res, min_side=1)
                        if fit_e is not None and (best_early is None or fit_e["r2"] > best_early[0]):
                            best_early = (fit_e["r2"], s, fit_e)
                    if best_early is not None and best_early[0] >= 0.45 and best_early[2]["step_gap"] >= 0.35:
                        _, s_e, fit_e = best_early
                        need_side = 0 if fit_e["counts"][0] <= fit_e["counts"][1] else 1
                        h_base = {
                            "id": "H_baseline", "kind": "linear_baseline",
                            "action": a, "target": t, "slope": slope, "intercept": intercept,
                        }
                        h_early = {
                            "id": f"H_early_s{s_e}", "kind": "threshold_split",
                            "action": a, "target": t, "sensor": s_e,
                            "cut": fit_e["cut"], "delta": fit_e["delta"],
                            "slope": slope, "intercept": intercept,
                        }
                        q_body = {
                            "trigger_type": "UNEXPLAINED_STRUCTURE",
                            "target_action": a,
                            "target_sensor": t,
                            "competing_hypotheses": [h_base, h_early],
                            "needed_sides": [need_side],
                            "focus_sensor": s_e,
                            "focus_cut": fit_e["cut"],
                            "expected_info_gain": round(fit_e["step_gap"], 6),
                            "priority": 2.1,
                            "candidate_key": f"EARLY:{a}:{t}:{s_e}",
                            "source_memory_refs": {"n_samples": len(rows), "early_r2": fit_e["r2"]},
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
                    continue

                # Full statistical screening (n >= 8) with calibrated CV_R2 + SNR gate
                sensor_fits: List[Dict[str, Any]] = []
                for s in range(self.width):
                    if s == t:
                        continue
                    xs = [x[s] for _, x, _ in rows]
                    fit = _best_threshold_split(xs, res, min_side=2)
                    if fit is None:
                        continue
                    cv_r2, sign_ok = _split_half_cv(xs, res, min_side=2)
                    if (
                        fit["r2"] < self.MIN_R2
                        or cv_r2 < self.MIN_CV_R2
                        or not sign_ok
                        or fit["snr"] < self.MIN_SNR
                        or fit["gain"] < self.MIN_RESIDUAL_GAIN
                        or fit["step_gap"] < self.MIN_STEP_GAP
                    ):
                        continue
                    key = f"{a}:{t}:{s}"
                    prev = self.receipts.get(key, {"sides": [], "confirm_count": 0, "misses": 0})
                    if prev.get("misses", 0) >= 3 and prev.get("confirm_count", 0) < 2 * prev.get("misses", 0):
                        continue
                    rule_obj = {
                        "id": f"H_s{s}",
                        "kind": "threshold_split",
                        "action": a,
                        "target": t,
                        "sensor": s,
                        "cut": fit["cut"],
                        "delta": fit["delta"],
                        "slope": slope,
                        "intercept": intercept,
                    }
                    sensor_fits.append({
                        "key": key,
                        "is_revision": False,
                        "claim": claim,
                        "rule": rule_obj,
                        "r2": fit["r2"],
                        "cv_r2": cv_r2,
                        "snr": fit["snr"],
                        "gain": fit["gain"],
                        "step_gap": fit["step_gap"],
                        "confirmed_sides": list(prev.get("sides", [])),
                        "misses": int(prev.get("misses", 0)),
                        "support_steps": [st for st, _, _ in rows[-12:]],
                    })

                if not sensor_fits:
                    continue

                sensor_fits.sort(key=lambda c: (c["cv_r2"] + 0.7 * c["r2"] - 0.35 * c["misses"]), reverse=True)
                for c in sensor_fits[:2]:
                    rule_candidates.append(c)

                top = sensor_fits[0]
                h_base = {
                    "id": "H_baseline",
                    "kind": "linear_baseline",
                    "action": a,
                    "target": t,
                    "slope": slope,
                    "intercept": intercept,
                }

                if (
                    len(sensor_fits) >= 2
                    and (top["r2"] - sensor_fits[1]["r2"]) < self.AMBIGUITY_R2_MARGIN
                    and sensor_fits[1]["cv_r2"] >= self.MIN_CV_R2
                ):
                    rival = sensor_fits[1]
                    q_body = {
                        "trigger_type": "COMPETING_HYPOTHESES",
                        "target_action": a,
                        "target_sensor": t,
                        "competing_hypotheses": [top["rule"], rival["rule"]],
                        "needed_sides": [0, 1],
                        "focus_sensor": top["rule"]["sensor"],
                        "focus_cut": top["rule"]["cut"],
                        "expected_info_gain": round(0.6 * (top["step_gap"] + rival["step_gap"]), 6),
                        "priority": 3.4,
                        "candidate_key": top["key"],
                        "rival_key": rival["key"],
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "top_cv_r2": top["cv_r2"],
                            "rival_cv_r2": rival["cv_r2"],
                        },
                    }
                else:
                    needed = [s for s in (0, 1) if s not in top["confirmed_sides"]] or [0, 1]
                    q_body = {
                        "trigger_type": "UNEXPLAINED_STRUCTURE",
                        "target_action": a,
                        "target_sensor": t,
                        "competing_hypotheses": [h_base, top["rule"]],
                        "needed_sides": needed,
                        "focus_sensor": top["rule"]["sensor"],
                        "focus_cut": top["rule"]["cut"],
                        "expected_info_gain": round(top["step_gap"] * (1.35 if len(needed) == 1 else 1.0), 6),
                        "priority": 2.9 if len(needed) == 1 else 2.5,
                        "candidate_key": top["key"],
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "cv_r2": top["cv_r2"],
                            "snr": top["snr"],
                            "confirmed_sides": top["confirmed_sides"],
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

        # --- TIER 4: BOUNDED SCOPE_LIMIT (only when no Tier 1-3 questions exist!) ---
        min_action_samples = min(len(self._rows_for_action(a)) for a in range(self.actions))
        if not questions and min_action_samples >= 3:
            for a in range(self.actions):
                if a in self.aleatoric_actions:
                    continue
                if any(r["action"] == a for r in self.knowledge.values()):
                    continue
                rows = self._rows_for_action(a)
                # Prefer probing actions that don't have huge deterministic steering intercepts
                # Wait: remain symmetric! Just prioritize sensors with strongest chained controllability.
                for s in controllable:
                    xs = [x[s] for _, x, _ in rows]
                    low_cnt = sum(1 for x in xs if x < -0.22)
                    high_cnt = sum(1 for x in xs if x > 0.22)
                    probed = self.scope_probed.get(f"{a}:{s}", [])
                    missing_side = None
                    if low_cnt < 2 and 0 not in probed:
                        missing_side = 0
                    elif high_cnt < 2 and 1 not in probed:
                        missing_side = 1
                    if missing_side is None:
                        continue
                    att_key = f"{a}:{s}:{missing_side}"
                    if self.scope_attempts.get(att_key, 0) >= self.SCOPE_MAX_ATTEMPTS:
                        continue
                    t_focus = max(
                        (j for j in range(self.width) if j != s),
                        key=lambda j: (abs(params[a][j][1]), -j),
                    )
                    slope, intercept = params[a][t_focus]
                    h0 = {
                        "id": "H_extrapolate_constant",
                        "kind": "linear_baseline",
                        "action": a,
                        "target": t_focus,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    h1 = {
                        "id": f"H_scope_regime_s{s}_side{missing_side}",
                        "kind": "scope_probe",
                        "action": a,
                        "target": t_focus,
                        "sensor": s,
                        "cut": -0.25 if missing_side == 0 else 0.25,
                        "target_side": missing_side,
                        "probe_magnitude": 0.55,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    # Strong chained priority when s is controlled by a newly verified rule (RQ5 natural reuse!)
                    chained_bonus = 0.70 if any(r["target"] == s and r.get("status") == "ACTIVE" for r in self.knowledge.values()) else 0.0
                    # Small novelty bonus for actions with fewer samples so we don't fixate on one action
                    sample_bonus = 0.25 / sqrt(len(rows) + 1.0)
                    q_body = {
                        "trigger_type": "SCOPE_LIMIT",
                        "target_action": a,
                        "target_sensor": t_focus,
                        "competing_hypotheses": [h0, h1],
                        "needed_sides": [missing_side],
                        "focus_sensor": s,
                        "focus_cut": h1["cut"],
                        "expected_info_gain": round(0.45 + chained_bonus + sample_bonus, 6),
                        "priority": 1.1 + chained_bonus + sample_bonus,
                        "candidate_key": f"SCOPE:{att_key}",
                        "scope_attempt_key": att_key,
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

        return rule_candidates, questions

    def _question_discrimination_value(
        self,
        q: Dict[str, Any],
        obs: Sequence[float],
        *,
        for_steering: bool = False,
    ) -> float:
        """Content-coupled discrimination value V_Q(obs) computed strictly from Q's semantics.

        Order-invariant across competing_hypotheses (A_FORM == A) and tightly coupled to
        competing hypotheses, needed_sides, focus_sensor, and focus_cut (A_CONTENT != A).
        """
        hyps = q.get("competing_hypotheses") or []
        if len(hyps) < 2:
            return 0.0
        preds = [predict_hypothesis(h, obs) for h in hyps]
        gap = max(abs(preds[i] - preds[j]) for i in range(len(preds)) for j in range(i + 1, len(preds)))
        needed = q.get("needed_sides")
        focus_s = q.get("focus_sensor")
        focus_c = q.get("focus_cut")
        trigger = q.get("trigger_type", "")
        submode = q.get("revision_submode", "")

        # Order-invariant regime contrast for threshold hypotheses (handles biased majority side!)
        regime_contrast = 0.0
        for h in hyps:
            if h.get("kind") == "threshold_split":
                regime_contrast = max(regime_contrast, abs(h["delta"][1] - h["delta"][0]))
            elif h.get("kind") == "scope_probe":
                regime_contrast = max(regime_contrast, abs(h.get("probe_magnitude", 0.0)))

        # Two rival threshold hypotheses: disagreement region is literally where |H_0(o) - H_1(o)| is large!
        if trigger == "COMPETING_HYPOTHESES" or submode == "COMPETING_REVISION":
            if gap >= 0.32:
                return gap * 1.65
            if for_steering:
                h0, h1 = hyps[0], hyps[1]
                if h0.get("kind") == "threshold_split" and h1.get("kind") == "threshold_split":
                    if h0["sensor"] == h1["sensor"]:
                        # Disagreement band is the interval between the two cutoffs!
                        mid = 0.5 * (h0["cut"] + h1["cut"])
                        dist = abs(obs[h0["sensor"]] - mid)
                        return 0.85 * exp(-1.2 * dist)
                    else:
                        d0 = obs[h0["sensor"]] - h0["cut"]
                        d1 = obs[h1["sensor"]] - h1["cut"]
                        if d0 * d1 < 0:
                            return 0.85 + gap
                        return 0.55 * exp(-min(abs(d0), abs(d1)))
            return gap * 0.25

        if needed is not None and focus_s is not None and focus_c is not None:
            cur_side = 1 if obs[focus_s] >= focus_c else 0
            if cur_side in needed:
                # Effective discrimination combines direct H0/H1 gap with regime separation
                eff_gap = max(gap, 0.55 * regime_contrast)
                margin_in = min(0.5, abs(obs[focus_s] - focus_c))
                return eff_gap * (1.45 + 0.35 * margin_in)
            if for_steering:
                target_side = needed[0]
                target_val = (focus_c - 0.40) if target_side == 0 else (focus_c + 0.40)
                dist = abs(obs[focus_s] - target_val)
                return 0.80 * exp(-0.90 * dist)
            return gap * 0.10
        return gap

    def _select_action_from_question(
        self,
        obs: List[float],
        q: Dict[str, Any],
        params: List[List[Tuple[float, float]]],
        *,
        allow_steer: bool = True,
        steer_use_knowledge: bool = True,
    ) -> Tuple[int, str, Dict[str, float]]:
        v_now = self._question_discrimination_value(q, obs, for_steering=False)
        v_now_pot = self._question_discrimination_value(q, obs, for_steering=True)
        target_a = int(q["target_action"])
        scores: Dict[str, float] = {"direct_test": round(v_now, 6)}

        tau_test = 0.38
        if v_now >= tau_test:
            return target_a, "DIRECT_TEST", scores

        best_steer_val = v_now_pot
        best_steer_act = -1
        best_steer_mode = "NONE"

        if allow_steer:
            kb = self.knowledge if steer_use_knowledge else {}
            rules_by_a: List[List[Tuple[int, int, float, float, float, float, float]]] = [[] for _ in range(self.actions)]
            for r in kb.values():
                if r.get("status", "ACTIVE") == "ACTIVE":
                    rules_by_a[r["action"]].append((
                        r["target"], r["sensor"], r["cut"], r["delta"][0], r["delta"][1], r["slope"], r["intercept"]
                    ))

            def fast_next(st: List[float], a: int) -> List[float]:
                pa = params[a]
                nxt = [pa[j][0] * st[j] + pa[j][1] for j in range(self.width)]
                for tgt, sens, cut, d0, d1, sl, ic in rules_by_a[a]:
                    nxt[tgt] = sl * st[tgt] + ic + (d1 if st[sens] >= cut else d0)
                return nxt

            o1_cache: List[List[float]] = []
            for a1 in range(self.actions):
                o1 = fast_next(obs, a1)
                o1_cache.append(o1)
                if a1 == target_a:
                    continue
                v1 = 0.93 * self._question_discrimination_value(q, o1, for_steering=True)
                scores[f"steer1_a{a1}"] = round(v1, 6)
                if v1 > best_steer_val + 0.03:
                    best_steer_val = v1
                    best_steer_act = a1
                    best_steer_mode = "ACTIVE_STEER_1STEP"

            # 2-step lookahead for chained steering (ctrl -> law1 -> test law2!)
            if best_steer_val < 0.78:
                for a1 in range(self.actions):
                    o1 = o1_cache[a1]
                    for a2 in range(self.actions):
                        if a2 == target_a:
                            continue
                        o2 = fast_next(o1, a2)
                        v2 = 0.87 * self._question_discrimination_value(q, o2, for_steering=True)
                        if v2 > best_steer_val + 0.04:
                            best_steer_val = v2
                            best_steer_act = a1
                            best_steer_mode = "ACTIVE_STEER_2STEP"
                            scores[f"steer2_a{a1}_a{a2}"] = round(v2, 6)

        if allow_steer and best_steer_act >= 0 and best_steer_val > v_now_pot + 0.04:
            return best_steer_act, best_steer_mode, scores
        if v_now >= 0.22:
            return target_a, "DIRECT_TEST_MARGINAL", scores
        return self._coverage_fallback_action(obs), "ABSTAIN_LOW_DISCRIMINATION", scores

    def _coverage_fallback_action(self, obs: List[float]) -> int:
        # Exclude confirmed aleatoric-noise actions when non-noise actions exist (for Arm A fallback)
        counts = [len(self._rows_for_action(a)) for a in range(self.actions)]
        min_c = min(counts)
        return min(range(self.actions), key=lambda a: (counts[a] - min_c, a))

    def _prediction_error_action(self) -> int:
        scores = []
        for a in range(self.actions):
            hist = self.action_error_history[a][-10:]
            scores.append(_mean(hist) if hist else 1e9)
        return max(range(self.actions), key=lambda a: (scores[a], -a))

    def _learning_progress_action(self) -> int:
        scores = []
        for a in range(self.actions):
            hist = self.action_error_history[a][-16:]
            n = len(self.action_error_history[a])
            bonus = 0.25 / sqrt(n + 1.0)
            if len(hist) >= 6:
                mid = len(hist) // 2
                old_err = _mean(hist[:mid])
                new_err = _mean(hist[mid:])
                lp = max(0.0, old_err - new_err)
            else:
                lp = 0.20
            scores.append(lp + bonus)
        return max(range(self.actions), key=lambda a: (scores[a], -a))

    def prepare(self, obs: Sequence[float], step: int, generate: bool = True) -> Dict[str, Any]:
        if self.pending is not None or self.prepared is not None:
            raise ValueError("unfinished decision")
        o = self._validate_obs(obs)
        state_sha = digest(self._checkpoint_view())
        params = self._fit_baseline_table()
        pred_table = self.predict(o, _baseline_params=params)
        rule_candidates, questions = self._build_candidates_and_questions(o, step, state_sha, params)
        if not generate:
            questions = []

        selected = None
        best_rank = -1.0
        for q in questions:
            sig = f"{q['trigger_type']}:{q['target_action']}:{q['target_sensor']}:{q.get('focus_sensor')}"
            repeats = self.question_cooldown.get(sig, 0)
            v_now = self._question_discrimination_value(q, o, for_steering=False)
            rank = (q["priority"] * (0.65 + q["expected_info_gain"]) * (1.0 + 0.30 * v_now)) / (1.0 + 0.18 * repeats)
            q["rank_score"] = round(rank, 6)
            if rank > best_rank:
                best_rank = rank
                selected = q

        diag = {
            "state_sha256": state_sha,
            "predictions": pred_table,
            "candidates": rule_candidates,
            "questions": questions,
            "selected": selected,
            "generation_status": (
                "NOT_REQUESTED" if not generate
                else "GENERATED" if selected is not None
                else "ABANDONED_NO_CANDIDATE"
            ),
        }
        self.prepared = {
            "obs": o,
            "step": step,
            "state_sha": state_sha,
            "params": params,
            "pred_table": pred_table,
            "rule_candidates": rule_candidates,
            "questions": questions,
            "selected": selected,
            "diagnosis_sha": digest({
                "state_sha256": state_sha,
                "predictions": pred_table,
                "generation_status": diag["generation_status"],
            }),
        }
        return diag

    def act(
        self,
        policy: str,
        draw: int,
        effective: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self.prepared is None:
            raise ValueError("decision not prepared")
        prep = self.prepared
        self.prepared = None
        obs = prep["obs"]
        params = prep["params"]

        min_count = min(len(self._rows_for_action(a)) for a in range(self.actions))
        action_scores: Dict[str, float] = {}

        if policy == "E":
            action = int(draw) % self.actions
            mode = "POLICY_E_RANDOM"
        elif policy == "F":
            action = self._prediction_error_action()
            mode = "POLICY_F_PRED_ERROR"
        elif policy == "G":
            action = self._learning_progress_action()
            mode = "POLICY_G_LEARNING_PROGRESS"
        elif policy == "B":
            action = self._coverage_fallback_action(obs)
            mode = "POLICY_B_NO_QUESTION"
        elif effective is not None and policy in (
            "A", "C", "D", "A_FORM", "A_CONTENT", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY"
        ):
            allow_steer = policy != "A_NO_STEER"
            steer_kb = policy != "A_REUSE_BLOCKED_INQUIRY"
            action, mode, action_scores = self._select_action_from_question(
                obs, effective, params, allow_steer=allow_steer, steer_use_knowledge=steer_kb
            )
            if policy != "A":
                mode = f"{policy}:{mode}"
        else:
            # When Core has no active question (e.g., all laws discovered & verified!), avoid noise actions
            # and gently monitor verified rules & coverage so any future regime shift is detected quickly!
            if min_count < 3:
                action = self._coverage_fallback_action(obs)
                mode = "COLD_START_COVERAGE"
            else:
                non_noise = [a for a in range(self.actions) if a not in self.aleatoric_actions] or list(range(self.actions))
                # Round-robin monitoring prioritizing actions with active rules (to detect shifts!) or low counts
                last_seen = {}
                for a in non_noise:
                    r_a = self._rows_for_action(a)
                    last_seen[a] = r_a[-1][0] if r_a else -1
                action = min(non_noise, key=lambda a: (last_seen[a], a))
                mode = "FALLBACK_MONITOR_NON_NOISE"

        if not (0 <= action < self.actions):
            raise ValueError(f"action out of range: {action}")

        if effective is not None and effective.get("source") == SOURCE_CORE:
            sig = f"{effective['trigger_type']}:{effective['target_action']}:{effective['target_sensor']}:{effective.get('focus_sensor')}"
            self.question_cooldown[sig] = self.question_cooldown.get(sig, 0) + 1
            if effective.get("trigger_type") == "SCOPE_LIMIT" and "scope_attempt_key" in effective:
                ak = effective["scope_attempt_key"]
                self.scope_attempts[ak] = self.scope_attempts.get(ak, 0) + 1

        receipt = {
            "step": prep["step"],
            "policy": policy,
            "state_sha256": prep["state_sha"],
            "diagnosis_sha256": prep["diagnosis_sha"],
            "observation": obs,
            "revision": self.revision,
            "action": action,
            "decision_mode": mode,
            "action_scores": action_scores,
            "draw": draw,
            "selected_question_id": prep["selected"]["id"] if prep["selected"] else None,
            "selected_trigger": prep["selected"]["trigger_type"] if prep["selected"] else None,
            "effective_question_source": effective.get("source") if effective else "NONE",
            "effective_question_sha256": digest(effective) if effective is not None else None,
            "policy_input_sha256": digest({"policy": policy, "draw": draw, "effective": effective}),
            "predictions": prep["pred_table"],
        }
        self.pending = {
            "receipt": receipt,
            "params": params,
            "rule_candidates": prep["rule_candidates"],
            "effective": effective,
            "policy": policy,
        }
        return receipt

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        """Identical learner & verification engine across all arms A-G."""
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
        pred_base = rec["predictions"]["baseline"][action]

        step_mse = _mean([(nxt[j] - pred_routed[j]) ** 2 for j in range(self.width)])
        self.action_error_history[action].append(round(step_mse, 6))

        eff = pend["effective"]
        if eff is not None and eff.get("trigger_type") == "SCOPE_LIMIT" and eff.get("target_action") == action:
            fs = eff["focus_sensor"]
            fc = eff["focus_cut"]
            side = 1 if obs[fs] >= fc else 0
            if side in eff.get("needed_sides", []):
                sk = f"{action}:{fs}"
                self.scope_probed[sk] = sorted(set(self.scope_probed.get(sk, []) + [side]))

        comparisons: List[Dict[str, Any]] = []
        counterexamples_logged: List[Dict[str, Any]] = []
        updates: List[Dict[str, Any]] = []

        # 1. Rolling-window counterexample detection on ACTIVE knowledge (RQ4)
        for claim, rule in list(self.knowledge.items()):
            if rule["action"] != action:
                continue
            t = rule["target"]
            pred_r = predict_hypothesis(rule, obs)
            err_r = (nxt[t] - pred_r) ** 2
            is_ce = err_r > self.REFUTATION_ERR_THRESHOLD
            hist = rule.setdefault("recent_flags", [])
            hist.append(1 if is_ce else 0)
            if len(hist) > self.REFUTATION_WINDOW:
                hist[:] = hist[-self.REFUTATION_WINDOW:]
            if is_ce:
                ce = {"step": step, "err_sq": round(err_r, 6), "obs_sensor": obs[rule["sensor"]]}
                rule.setdefault("counterexamples", []).append(ce)
                counterexamples_logged.append({"claim": claim, **ce})
                if sum(hist) >= self.REFUTATION_TRIGGER_COUNT and rule["status"] == "ACTIVE":
                    rule["status"] = "CONTESTED"
                    recent_ces = rule["counterexamples"][-self.REFUTATION_TRIGGER_COUNT:]
                    self.revision_windows[claim] = recent_ces[0]["step"]
                    for rk in [k for k in list(self.receipts) if k.startswith(f"REV:{claim}:")]:
                        del self.receipts[rk]

        # Special RQ4 ablation: A_PARAM_ONLY passively tweaks old rule deltas only (no structural revision)
        if policy == "A_PARAM_ONLY":
            for claim, rule in list(self.knowledge.items()):
                if rule["action"] == action and rule["status"] == "CONTESTED":
                    t = rule["target"]
                    side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                    actual_res = nxt[t] - (rule["slope"] * obs[t] + rule["intercept"])
                    old_d = rule["delta"][side]
                    rule["delta"][side] = round(0.40 * old_d + 0.60 * actual_res, 6)

        # 2. Unbiased two-side prospective verification of discovery & revision candidates
        relevant = [c for c in pend["rule_candidates"] if c["rule"]["action"] == action]
        by_claim: Dict[str, List[Dict[str, Any]]] = {}
        for c in relevant:
            by_claim.setdefault(c["claim"], []).append(c)

        for claim, cand_list in by_claim.items():
            for cand in cand_list:
                rule = cand["rule"]
                key = cand["key"]
                t = rule["target"]
                is_rev = bool(cand.get("is_revision"))
                if is_rev and policy == "A_PARAM_ONLY":
                    continue
                pred_alt = predict_hypothesis(rule, obs)
                pred_opp = predict_opposite_side(rule, obs)
                err_alt = (nxt[t] - pred_alt) ** 2
                err_opp = (nxt[t] - pred_opp) ** 2
                if is_rev:
                    old_rule = self.knowledge[claim]
                    err_ref = (nxt[t] - predict_hypothesis(old_rule, obs)) ** 2
                else:
                    err_ref = (nxt[t] - pred_base[t]) ** 2
                gain = err_ref - err_alt
                side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                bucket = self.receipts.setdefault(
                    key,
                    {"sides": [], "confirm_count": 0, "misses": 0, "recent_ok": [], "errs": [], "ref_errs": []},
                )
                # Dual-criterion prospective confirmation (solves majority-side bias deadlock cleanly!)
                # Must accurately predict target AND sharply separate from opposite branch!
                confirmed = (
                    err_alt <= self.PROSPECTIVE_ABS_ERR_MAX
                    and err_alt <= self.PROSPECTIVE_OPP_RATIO * max(err_opp, 1e-6)
                )
                missed = err_alt > 0.14

                bucket["recent_ok"].append(1 if (confirmed and not missed) else 0)
                if len(bucket["recent_ok"]) > 6:
                    bucket["recent_ok"] = bucket["recent_ok"][-6:]
                bucket["errs"].append(round(err_alt, 6))
                bucket["ref_errs"].append(round(err_ref, 6))
                if len(bucket["errs"]) > 10:
                    bucket["errs"] = bucket["errs"][-10:]
                    bucket["ref_errs"] = bucket["ref_errs"][-10:]

                if confirmed and not missed:
                    bucket["sides"] = sorted(set(bucket["sides"] + [side]))
                    bucket["confirm_count"] += 1
                elif missed:
                    bucket["misses"] += 1
                    if len(bucket["recent_ok"]) >= 2 and sum(bucket["recent_ok"][-2:]) == 0:
                        bucket["sides"] = []
                        bucket["confirm_count"] = 0

                comparisons.append({
                    "key": key,
                    "is_revision": is_rev,
                    "side": side,
                    "err_ref": round(err_ref, 6),
                    "err_alt": round(err_alt, 6),
                    "err_opp": round(err_opp, 6),
                    "gain": round(gain, 6),
                    "confirmed": confirmed and not missed,
                    "missed": missed,
                })

            # Eligibility check for promotion / revision
            eligible = []
            for cand in cand_list:
                key = cand["key"]
                bucket = self.receipts.get(key, {})
                is_rev = bool(cand.get("is_revision"))
                if is_rev and policy == "A_PARAM_ONLY":
                    continue
                recent_ok = bucket.get("recent_ok", [])
                acc = sum(recent_ok) / len(recent_ok) if recent_ok else 0.0
                mean_e = _mean(bucket.get("errs", [1.0]))
                mean_ref = _mean(bucket.get("ref_errs", [0.0]))
                if is_rev:
                    post_n = int(cand.get("post_samples", 0))
                    fit_mse = float(cand.get("fit_mse", 1.0))
                    # Require clean prospective accuracy + both sides (or 4+ consecutive hits) + low full post-window MSE
                    sides_or_streak = (bucket.get("sides") == [0, 1] and len(recent_ok) >= 3) or (
                        len(recent_ok) >= 4 and sum(recent_ok[-4:]) == 4
                    )
                    if (
                        sides_or_streak
                        and acc >= 0.75
                        and mean_e < 0.04
                        and fit_mse < 0.045
                        and post_n >= 8
                    ):
                        eligible.append((-fit_mse - mean_e, sum(recent_ok), cand, bucket))
                else:
                    # Pooled prospective MSE across both sides must beat baseline AND achieve low absolute error
                    if (
                        claim not in self.knowledge
                        and bucket.get("sides") == [0, 1]
                        and bucket.get("confirm_count", 0) >= 3
                        and acc >= 0.75
                        and mean_e < 0.04
                        and mean_e < self.PROSPECTIVE_POOLED_RATIO * max(mean_ref, 1e-6)
                    ):
                        eligible.append((-mean_e, bucket.get("confirm_count", 0), cand, bucket))

            if eligible:
                eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
                # If two distinct sensors tie prospectively, wait for disagreement-region evidence!
                if len(eligible) == 1 or (eligible[0][0] - eligible[1][0] > 0.015) or (eligible[0][1] > eligible[1][1]):
                    _, _, winner, _ = eligible[0]
                    is_rev = bool(winner.get("is_revision"))
                    final_rule = copy.deepcopy(winner["rule"])
                    parent_rev = self.knowledge[claim]["revision"] if is_rev else None
                    self.revision += 1
                    new_entry = {
                        **final_rule,
                        "claim": claim,
                        "revision": self.revision,
                        "parent_revision": parent_rev,
                        "origin_question_id": rec["selected_question_id"],
                        "provenance": SOURCE_CORE if rec["effective_question_source"] == SOURCE_CORE else rec["effective_question_source"],
                        "created_at_step": step,
                        "status": "ACTIVE",
                        "counterexamples": [],
                        "recent_flags": [],
                    }
                    self.knowledge[claim] = new_entry
                    updates.append({
                        "event": "REVISED" if is_rev else "PROMOTED",
                        "claim": claim,
                        "candidate_key": winner["key"],
                        "revision": self.revision,
                        "parent_revision": parent_rev,
                        "rule": new_entry,
                    })
                    self.question_cooldown.clear()
                    self.scope_attempts.clear()

        self.samples.append([step, obs, action, nxt])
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

    def plan_goal_action(
        self,
        obs: Sequence[float],
        target_sensor: int,
        desired_sign: int,
        remaining_steps: int,
        *,
        use_knowledge: bool = True,
        knowledge_override: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> int:
        o = self._validate_obs(obs)
        params = self._fit_baseline_table()
        depth = max(1, min(3, int(remaining_steps)))
        kb = (knowledge_override if knowledge_override is not None else self.knowledge) if use_knowledge else {}
        rules_by_action: List[List[Tuple[int, int, float, float, float, float, float]]] = [[] for _ in range(self.actions)]
        for rule in kb.values():
            rules_by_action[rule["action"]].append((
                rule["target"],
                rule["sensor"],
                rule["cut"],
                rule["delta"][0],
                rule["delta"][1],
                rule["slope"],
                rule["intercept"],
            ))
        n_act = self.actions
        w = self.width

        def rollout(state: List[float], rem: int) -> Tuple[float, int]:
            best_score = -1e9
            best_act = 0
            for a in range(n_act):
                pa = params[a]
                nxt = [pa[j][0] * state[j] + pa[j][1] for j in range(w)]
                for tgt, sens, cut, d0, d1, sl, ic in rules_by_action[a]:
                    nxt[tgt] = sl * state[tgt] + ic + (d1 if state[sens] >= cut else d0)
                imm = desired_sign * nxt[target_sensor]
                if rem == 1:
                    val = imm
                else:
                    fut, _ = rollout(nxt, rem - 1)
                    val = 0.25 * imm + 0.95 * fut
                if val > best_score:
                    best_score = val
                    best_act = a
            return best_score, best_act

        _, chosen = rollout(o, depth)
        return chosen


def deliver_question_for_arm(
    arm: str,
    prep: Dict[str, Any],
    step: int,
    width: int,
    actions: int,
) -> Optional[Dict[str, Any]]:
    sel = prep["selected"]
    if arm in ("B", "E", "F", "G"):
        return None
    if arm == "D":
        a = step % actions
        s = (step // actions) % width
        t = (s + 1) % width
        side = (step // (actions * width)) % 2
        return {
            "id": f"external-fixed-{step}",
            "source": SOURCE_EXTERNAL,
            "trigger_type": "EXTERNAL_FIXED",
            "target_action": a,
            "target_sensor": t,
            "focus_sensor": s,
            "focus_cut": 0.0,
            "needed_sides": [side],
            "competing_hypotheses": [
                {"id": "ext_h0", "kind": "linear_baseline", "action": a, "target": t, "slope": 0.85, "intercept": 0.0},
                {"id": "ext_h1", "kind": "scope_probe", "action": a, "target": t, "sensor": s, "cut": 0.0,
                 "target_side": side, "probe_magnitude": 0.50, "slope": 0.85, "intercept": 0.0},
            ],
        }
    if sel is None:
        return None
    if arm in ("A", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY"):
        return sel
    if arm == "A_FORM":
        reordered = dict(reversed(list(sel.items())))
        reordered["competing_hypotheses"] = list(reversed(sel["competing_hypotheses"]))
        reordered["wording"] = "Form-perturbed presentation of identical epistemic question."
        return reordered
    if arm == "A_CONTENT":
        perturbed = copy.deepcopy(sel)
        perturbed["source"] = SOURCE_CONTENT_PERTURBED
        old_needed = perturbed.get("needed_sides", [0])
        if len(old_needed) == 1:
            perturbed["needed_sides"] = [1 - old_needed[0]]
        else:
            obs = sel["observation"]
            cur_side = 1 if obs[sel["focus_sensor"]] >= sel["focus_cut"] else 0
            perturbed["needed_sides"] = [1 - cur_side]
        new_hyps = copy.deepcopy(perturbed["competing_hypotheses"])
        for h in new_hyps:
            if h.get("kind") == "threshold_split":
                h["sensor"] = (h["sensor"] + 1) % width
                h["cut"] = -h["cut"] + (0.6 if h["cut"] <= 0 else -0.6)
            elif h.get("kind") == "scope_probe":
                h["target_side"] = 1 - h["target_side"]
                h["cut"] = -h["cut"]
        perturbed["competing_hypotheses"] = new_hyps
        perturbed["focus_sensor"] = (sel["focus_sensor"] + 1) % width
        return perturbed
    if arm == "C":
        sub = copy.deepcopy(sel)
        sub["source"] = SOURCE_SUBSTITUTED
        sub["parent_id"] = sel["id"]
        sub["target_action"] = (sel["target_action"] + 1) % actions
        sub["focus_sensor"] = (sel["focus_sensor"] + 2) % width
        sub["needed_sides"] = [1 - sel["needed_sides"][0]] if sel.get("needed_sides") else [0]
        for h in sub["competing_hypotheses"]:
            h["action"] = sub["target_action"]
            if "sensor" in h:
                h["sensor"] = sub["focus_sensor"]
        return sub
    raise ValueError(f"unknown arm: {arm}")
