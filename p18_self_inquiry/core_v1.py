"""Hypothesis H1: Epistemic Disagreement & Content-Coupled Self-Inquiry Core (v1).

Strict P18 compliance:
- Pure numeric sensor I/O (width, actions, obs: list[float]). Zero oracle or hidden law access.
- All arms (A, B, C, D, E, F, G, A_FORM, A_CONTENT, A_NO_STEER, A_REUSE_BLOCKED_INQUIRY,
  A_PARAM_ONLY) share the IDENTICAL world model, candidate evaluator, prospective verification
  gate, and knowledge store; ONLY the inquiry/action policy intervenes.
- Deterministic JSON checkpoint/restore with cryptographic SHA-256 provenance chain.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import isfinite, sqrt
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "pm_p18_self_inquiry_core_v1"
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
    """Fit y ~ slope * x + intercept with light ridge regularization toward slope=0.85."""
    n = len(xs)
    if n == 0:
        return 1.0, 0.0
    mx = _mean(xs)
    my = _mean(ys)
    if n < 3:
        return 1.0, my - mx
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx < 1e-6:
        return 1.0, my - mx
    # Mild regularization keeps slope well-behaved with tiny sample counts
    reg = 0.02
    slope = (sxy + reg * 0.9 * sxx) / (sxx * (1.0 + reg))
    slope = max(0.3, min(1.2, slope))
    intercept = my - slope * mx
    return round(slope, 6), round(intercept, 6)


def _best_threshold_split(
    xs: Sequence[float],
    res: Sequence[float],
    min_side: int = 2,
) -> Optional[Dict[str, Any]]:
    """Find best 1D threshold split on sensor x minimizing residual SSE."""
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

    # Candidate split indices where x strictly increases
    valid_splits = [
        i for i in range(min_side, n - min_side + 1)
        if sx[i - 1] < sx[i] - 1e-6
    ]
    if not valid_splits:
        return None

    # Evaluate up to 9 evenly spaced split points for speed & stability
    if len(valid_splits) > 9:
        step = (len(valid_splits) - 1) / 8.0
        eval_splits = sorted({valid_splits[int(round(k * step))] for k in range(9)})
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
        cut = 0.5 * (sx[idx - 1] + sx[idx])
        if best is None or sse < best["sse"]:
            best = {
                "cut": round(cut, 6),
                "delta": [round(m0, 6), round(m1, 6)],
                "sse": sse,
                "sse_base": sse_base,
                "gain": round(gain, 6),
                "r2": round(r2, 6),
                "step_gap": round(abs(m1 - m0), 6),
                "counts": [idx, n - idx],
            }
    return best


def _split_half_cv(
    xs: Sequence[float],
    res: Sequence[float],
    min_side: int = 2,
) -> Tuple[float, bool]:
    """Chronological odd/even split-half cross-validation to reject aleatoric noise."""
    n = len(xs)
    if n < 6:
        return -1.0, False
    even_x, even_r = xs[0::2], res[0::2]
    odd_x, odd_r = xs[1::2], res[1::2]
    ms = max(1, min_side - 1) if min(len(even_x), len(odd_x)) < 4 else min_side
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
    """Evaluate a non-linguistic hypothesis predictor H(obs) -> predicted next target value."""
    target = hyp["target"]
    base = hyp["slope"] * obs[target] + hyp["intercept"]
    kind = hyp["kind"]
    if kind == "linear_baseline":
        return base
    if kind == "threshold_split":
        side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
        return base + hyp["delta"][side]
    if kind == "scope_probe":
        # Hypothesizes a potential regime shift on the target_side beyond boundary
        side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
        shift = hyp["probe_magnitude"] if side == hyp["target_side"] else 0.0
        return base + shift
    raise ValueError(f"unknown hypothesis kind: {kind}")


class SelfInquiryCoreV1:
    """ProtoMind Core with autonomous non-linguistic question generation, content-coupled
    experimental action selection, refutation-driven revision, and knowledge reuse.
    """

    # Transparent algorithmic priors (documented in prior_knowledge_inventory)
    MIN_SAMPLES_DISCOVERY = 6
    MIN_R2 = 0.35
    MIN_CV_R2 = 0.22
    MIN_RESIDUAL_GAIN = 0.025
    MIN_STEP_GAP = 0.28
    PROSPECTIVE_GAIN_MIN = 0.025
    PROSPECTIVE_ERR_RATIO = 0.55
    REFUTATION_ERR_THRESHOLD = 0.09  # |err| > 0.30
    REFUTATION_TRIGGER_COUNT = 2
    AMBIGUITY_R2_MARGIN = 0.14
    RECENT_WINDOW = 48

    def __init__(self, width: int, actions: int) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.samples: List[List[Any]] = []  # [step, obs, action, next_obs]
        self.knowledge: Dict[str, Dict[str, Any]] = {}  # claim "a:t" -> verified rule
        self.receipts: Dict[str, Dict[str, Any]] = {}  # candidate key "a:t:s" -> prospective confirmations
        self.revision_windows: Dict[str, int] = {}  # claim "a:t" -> start step after shift/contest
        self.scope_probed: Dict[str, List[int]] = {}  # "a:s" -> probed sides [0/1]
        self.action_error_history: List[List[float]] = [[] for _ in range(self.actions)]
        self.question_cooldown: Dict[str, int] = {}  # signature -> count asked recently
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
            "action_error_history": self.action_error_history,
            "question_cooldown": self.question_cooldown,
            "revision": self.revision,
        }

    def checkpoint(self) -> Dict[str, Any]:
        return copy.deepcopy(self._checkpoint_view())

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SelfInquiryCoreV1":
        if ckpt.get("schema") != SCHEMA:
            raise ValueError("checkpoint schema mismatch")
        core = cls(ckpt["width"], ckpt["actions"])
        for k in (
            "samples",
            "knowledge",
            "receipts",
            "revision_windows",
            "scope_probed",
            "action_error_history",
            "question_cooldown",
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
        """Per (action, target) linear self-persistence baseline (slope, intercept)."""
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

    def _detect_controllable_sensors(self, params: List[List[Tuple[float, float]]]) -> List[int]:
        """Identify sensors that at least one action shifts appreciably (purely from own data)."""
        controllable = []
        for j in range(self.width):
            max_shift = max(abs(params[a][j][1]) for a in range(self.actions))
            # Also count sensors controlled by any discovered rule
            has_rule = any(r["target"] == j for r in self.knowledge.values())
            if max_shift >= 0.20 or has_rule:
                controllable.append(j)
        return controllable

    def _build_candidates_and_questions(
        self,
        obs: List[float],
        step: int,
        state_sha: str,
        params: List[List[Tuple[float, float]]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Generate structured non-linguistic questions strictly from Core's own experience."""
        rule_candidates: List[Dict[str, Any]] = []
        questions: List[Dict[str, Any]] = []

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
            # Build competing revision hypotheses from post-counterexample samples
            competing: List[Tuple[float, Dict[str, Any]]] = []
            if len(recent) >= 3:
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in recent]
                # H_invert: same sensor & cut, re-estimated deltas
                low_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] < rule["cut"]]
                high_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] >= rule["cut"]]
                if low_r or high_r:
                    d0 = round(_mean(low_r), 6) if low_r else round(-rule["delta"][0], 6)
                    d1 = round(_mean(high_r), 6) if high_r else round(-rule["delta"][1], 6)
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
                    competing.append((-err_inv, h_inv))
                # H_shift_cut: same sensor, new optimal cutoff
                xs_same = [x[rule["sensor"]] for _, x, _ in recent]
                fit_same = _best_threshold_split(xs_same, res, min_side=1)
                if fit_same is not None and abs(fit_same["cut"] - rule["cut"]) >= 0.12:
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
                    competing.append((-err_cut, h_cut))
                # H_new_sensor: best alternative sensor != old sensor
                best_alt = None
                for s_alt in range(self.width):
                    if s_alt == rule["sensor"] or s_alt == t:
                        continue
                    xs_alt = [x[s_alt] for _, x, _ in recent]
                    fit_alt = _best_threshold_split(xs_alt, res, min_side=1)
                    if fit_alt is not None and fit_alt["step_gap"] >= 0.25:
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
                    competing.append((-best_alt[0], best_alt[1]))

            # Fallback rival if very few post-shift samples so far: opposite polarity hypothesis
            if not competing:
                competing.append((
                    0.0,
                    {
                        "id": "H_invert_prior",
                        "kind": "threshold_split",
                        "action": a,
                        "target": t,
                        "sensor": rule["sensor"],
                        "cut": rule["cut"],
                        "delta": [-rule["delta"][0], -rule["delta"][1]],
                        "slope": slope,
                        "intercept": intercept,
                    },
                ))

            competing.sort(key=lambda item: item[0], reverse=True)
            best_rev = competing[0][1]
            # If we have 2 strong distinct revision hypotheses, pit them directly against each other!
            if len(competing) >= 2 and abs(competing[0][0] - competing[1][0]) < 0.08:
                h_pair = [competing[1][1], competing[0][1]]
            else:
                h_pair = [h_old, best_rev]

            # Determine untested sides for best_rev in recent window
            rev_key = f"REV:{a}:{t}:{best_rev['sensor']}"
            prev_rec = self.receipts.get(rev_key, {"sides": [], "refutations": 0})
            needed = [s for s in (0, 1) if s not in prev_rec["sides"]]
            if not needed:
                needed = [0, 1]

            rule_candidates.append({
                "key": rev_key,
                "is_revision": True,
                "claim": claim,
                "rule": best_rev,
                "competing_alternatives": [c[1] for c in competing[:3]],
                "r2": 1.0,
                "cv_r2": 1.0,
            })

            q_body = {
                "trigger_type": "COUNTEREXAMPLE_REFUTATION",
                "target_action": a,
                "target_sensor": t,
                "competing_hypotheses": h_pair,
                "needed_sides": needed,
                "focus_sensor": best_rev["sensor"],
                "focus_cut": best_rev["cut"],
                "expected_info_gain": round(0.95 + 0.05 * len(rule.get("counterexamples", [])), 6),
                "priority": 4.0,
                "candidate_key": rev_key,
                "source_memory_refs": {
                    "contested_claim": claim,
                    "contested_revision": rule["revision"],
                    "counterexample_steps": [ce["step"] for ce in rule.get("counterexamples", [])[-5:]],
                    "window_start_step": win_start,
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

        # --- TIER 2 & 3: COMPETING_HYPOTHESES & UNEXPLAINED_STRUCTURE ---
        for a in range(self.actions):
            rows = self._rows_for_action(a)
            if len(rows) < self.MIN_SAMPLES_DISCOVERY:
                continue
            for t in range(self.width):
                claim = f"{a}:{t}"
                if claim in self.knowledge:
                    continue
                slope, intercept = params[a][t]
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in rows]
                var_r = _mean([(r - _mean(res)) ** 2 for r in res])
                if var_r < 0.02:
                    continue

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
                        or fit["gain"] < self.MIN_RESIDUAL_GAIN
                        or fit["step_gap"] < self.MIN_STEP_GAP
                    ):
                        continue
                    key = f"{a}:{t}:{s}"
                    prev = self.receipts.get(key, {"sides": [], "refutations": 0})
                    if prev.get("refutations", 0) >= 3:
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
                    # Reuse locked rule if already prospectively confirmed on one side
                    if "locked_rule" in prev and prev.get("refutations", 0) == 0:
                        rule_obj = copy.deepcopy(prev["locked_rule"])
                    sensor_fits.append({
                        "key": key,
                        "is_revision": False,
                        "claim": claim,
                        "rule": rule_obj,
                        "r2": fit["r2"],
                        "cv_r2": cv_r2,
                        "gain": fit["gain"],
                        "step_gap": fit["step_gap"],
                        "confirmed_sides": list(prev.get("sides", [])),
                        "refutations": int(prev.get("refutations", 0)),
                        "support_steps": [st for st, _, _ in rows[-12:]],
                    })

                if not sensor_fits:
                    continue

                sensor_fits.sort(key=lambda c: (c["cv_r2"] + 0.5 * c["r2"] - 0.25 * c["refutations"]), reverse=True)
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

                # Check if top 2 sensors are genuinely ambiguous (COMPETING_HYPOTHESES!)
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
                        "expected_info_gain": round(0.5 * (top["step_gap"] + rival["step_gap"]), 6),
                        "priority": 3.0,
                        "candidate_key": top["key"],
                        "rival_key": rival["key"],
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "top_cv_r2": top["cv_r2"],
                            "rival_cv_r2": rival["cv_r2"],
                        },
                    }
                else:
                    needed = [s for s in (0, 1) if s not in top["confirmed_sides"]]
                    if not needed:
                        needed = [0, 1]
                    q_body = {
                        "trigger_type": "UNEXPLAINED_STRUCTURE",
                        "target_action": a,
                        "target_sensor": t,
                        "competing_hypotheses": [h_base, top["rule"]],
                        "needed_sides": needed,
                        "focus_sensor": top["rule"]["sensor"],
                        "focus_cut": top["rule"]["cut"],
                        "expected_info_gain": round(top["step_gap"] * (1.3 if len(needed) == 1 else 1.0), 6),
                        "priority": 2.5 if len(needed) == 1 else 2.2,
                        "candidate_key": top["key"],
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "cv_r2": top["cv_r2"],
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

        # --- TIER 4: SCOPE_LIMIT (Unexplored Sensor Regime Probing) ---
        # Only generated if we have enough initial coverage (2+ samples/action) and no urgent Tier 1-3 question
        min_action_samples = min(len(self._rows_for_action(a)) for a in range(self.actions))
        if not questions and min_action_samples >= 2:
            controllable = self._detect_controllable_sensors(params)
            for a in range(self.actions):
                rows = self._rows_for_action(a)
                # Skip actions that already have a verified conditional law or huge irreducible noise
                if any(r["action"] == a for r in self.knowledge.values()):
                    continue
                for s in controllable:
                    xs = [x[s] for _, x, _ in rows]
                    low_cnt = sum(1 for x in xs if x < -0.15)
                    high_cnt = sum(1 for x in xs if x > 0.15)
                    probed = self.scope_probed.get(f"{a}:{s}", [])
                    missing_side = None
                    if low_cnt < 2 and 0 not in probed:
                        missing_side = 0
                    elif high_cnt < 2 and 1 not in probed:
                        missing_side = 1
                    if missing_side is None:
                        continue
                    # Pick the target sensor that has largest absolute mean delta under a, or s_other
                    t_focus = max(range(self.width), key=lambda j: (abs(params[a][j][1]), -j))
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
                        "cut": -0.20 if missing_side == 0 else 0.20,
                        "target_side": missing_side,
                        "probe_magnitude": 0.45,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    # Prefer probing sensors that are themselves targets of verified rules (chained inquiry!)
                    chained_bonus = 0.25 if any(r["target"] == s for r in self.knowledge.values()) else 0.0
                    q_body = {
                        "trigger_type": "SCOPE_LIMIT",
                        "target_action": a,
                        "target_sensor": t_focus,
                        "competing_hypotheses": [h0, h1],
                        "needed_sides": [missing_side],
                        "focus_sensor": s,
                        "focus_cut": h1["cut"],
                        "expected_info_gain": round(0.45 + chained_bonus, 6),
                        "priority": 1.0 + chained_bonus,
                        "candidate_key": f"SCOPE:{a}:{s}:{missing_side}",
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

    def _question_discrimination_value(self, q: Dict[str, Any], obs: Sequence[float]) -> float:
        """Purely content-driven discrimination value V_Q(obs) from Q's competing hypotheses."""
        hyps = q.get("competing_hypotheses") or []
        if len(hyps) < 2:
            return 0.0
        # Pairwise max prediction disagreement across competing hypotheses (order-invariant for A_FORM!)
        preds = [predict_hypothesis(h, obs) for h in hyps]
        gap = max(abs(preds[i] - preds[j]) for i in range(len(preds)) for j in range(i + 1, len(preds)))
        needed = q.get("needed_sides")
        focus_s = q.get("focus_sensor")
        focus_c = q.get("focus_cut")
        if needed is not None and focus_s is not None and focus_c is not None:
            cur_side = 1 if obs[focus_s] >= focus_c else 0
            if cur_side in needed:
                # Extra credit for being cleanly past the cutoff (margin away from boundary noise)
                dist = min(0.5, abs(obs[focus_s] - focus_c))
                mult = 1.4 + 0.4 * dist
            else:
                mult = 0.15
        else:
            mult = 1.0
        return gap * mult

    def _select_action_from_question(
        self,
        obs: List[float],
        q: Dict[str, Any],
        params: List[List[Tuple[float, float]]],
        *,
        allow_steer: bool = True,
        steer_use_knowledge: bool = True,
    ) -> Tuple[int, str, Dict[str, float]]:
        """Content-coupled distinguishing action selection.

        Reads ONLY Q's semantic content (competing_hypotheses, needed_sides, focus_sensor/cut,
        target_action) and Core's own learned predictions. Never hardcodes world roles.
        """
        v_now = self._question_discrimination_value(q, obs)
        target_a = int(q["target_action"])
        scores: Dict[str, float] = {"direct_test": round(v_now, 6)}

        # Threshold for direct testing right now
        is_competing = q.get("trigger_type") in ("COMPETING_HYPOTHESES", "COUNTEREXAMPLE_REFUTATION")
        tau_test = 0.28 if is_competing else 0.24

        best_steer_val = -1.0
        best_steer_act = -1
        best_steer_mode = "NONE"

        if allow_steer:
            pred1 = self.predict(obs, use_knowledge=steer_use_knowledge, _baseline_params=params)["routed"]
            for a1 in range(self.actions):
                if a1 == target_a:
                    continue
                o1 = pred1[a1]
                v1 = 0.88 * self._question_discrimination_value(q, o1)
                scores[f"steer1_a{a1}"] = round(v1, 6)
                if v1 > best_steer_val:
                    best_steer_val = v1
                    best_steer_act = a1
                    best_steer_mode = "ACTIVE_STEER_1STEP"

            # 2-step lookahead for chained steering (e.g., ctrl -> law1 -> test law2!)
            if best_steer_val < 0.45 and v_now < tau_test:
                for a1 in range(self.actions):
                    o1 = pred1[a1]
                    pred2 = self.predict(o1, use_knowledge=steer_use_knowledge, _baseline_params=params)["routed"]
                    for a2 in range(self.actions):
                        if a2 == target_a:
                            continue
                        o2 = pred2[a2]
                        v2 = 0.78 * self._question_discrimination_value(q, o2)
                        if v2 > best_steer_val + 0.04:
                            best_steer_val = v2
                            best_steer_act = a1
                            best_steer_mode = "ACTIVE_STEER_2STEP"
                            scores[f"steer2_a{a1}_a{a2}"] = round(v2, 6)

        # Decide between testing NOW vs steering into higher-discrimination state vs abstaining
        if v_now >= tau_test and v_now >= best_steer_val - 0.05:
            return target_a, "DIRECT_TEST", scores
        if allow_steer and best_steer_act >= 0 and best_steer_val > max(v_now + 0.06, 0.22):
            return best_steer_act, best_steer_mode, scores
        if v_now >= 0.16:
            return target_a, "DIRECT_TEST_MARGINAL", scores
        # Abstain: neither direct test nor steering provides discrimination
        return self._coverage_fallback_action(obs), "ABSTAIN_LOW_DISCRIMINATION", scores

    def _coverage_fallback_action(self, obs: List[float]) -> int:
        """Non-question baseline action policy (Arm B): balanced action coverage."""
        counts = [len(self._rows_for_action(a)) for a in range(self.actions)]
        min_c = min(counts)
        return min(range(self.actions), key=lambda a: (counts[a] - min_c, a))

    def _prediction_error_action(self) -> int:
        """Arm F: pick action with highest recent rolling prediction MSE."""
        scores = []
        for a in range(self.actions):
            hist = self.action_error_history[a][-10:]
            scores.append(_mean(hist) if hist else 1e9)
        return max(range(self.actions), key=lambda a: (scores[a], -a))

    def _learning_progress_action(self) -> int:
        """Arm G: Oudeyer-style Learning Progress + count exploration bonus (no structured Q)."""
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

        # Score each generated question by priority * expected_info_gain * achievability / repetition_decay
        selected = None
        best_rank = -1.0
        for q in questions:
            sig = f"{q['trigger_type']}:{q['target_action']}:{q['target_sensor']}:{q.get('focus_sensor')}"
            repeats = self.question_cooldown.get(sig, 0)
            v_now = self._question_discrimination_value(q, o)
            rank = (q["priority"] * (0.6 + q["expected_info_gain"]) * (1.0 + 0.35 * v_now)) / (1.0 + 0.25 * repeats)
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

        # Cold-start minimum coverage (2 samples per action) shared across inquiry policies
        # so E/F/G/A/B/C/D all start from clean basic observations without starvation.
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
            if min_count < 2:
                action = self._coverage_fallback_action(obs)
                mode = "COLD_START_COVERAGE"
            else:
                action = self._coverage_fallback_action(obs)
                mode = "FALLBACK_NO_QUESTION"

        if not (0 <= action < self.actions):
            raise ValueError(f"action out of range: {action}")

        # Track question repetition count (only when acting on Core's own question)
        if effective is not None and effective.get("source") == SOURCE_CORE:
            sig = f"{effective['trigger_type']}:{effective['target_action']}:{effective['target_sensor']}:{effective.get('focus_sensor')}"
            self.question_cooldown[sig] = self.question_cooldown.get(sig, 0) + 1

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
        """Consume actual environment reply. Identical learner across all arms A-G!"""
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

        # Record action-level MSE for F/G and diagnostics
        step_mse = _mean([(nxt[j] - pred_routed[j]) ** 2 for j in range(self.width)])
        self.action_error_history[action].append(round(step_mse, 6))

        # Mark scope probes completed when target action actually runs on missing side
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

        # 1. Check existing ACTIVE/CONTESTED knowledge rules for counterexamples (RQ4)
        for claim, rule in list(self.knowledge.items()):
            if rule["action"] != action:
                continue
            t = rule["target"]
            pred_r = predict_hypothesis(rule, obs)
            err_r = (nxt[t] - pred_r) ** 2
            rule.setdefault("recent_errors", []).append(round(err_r, 6))
            if len(rule["recent_errors"]) > 12:
                rule["recent_errors"] = rule["recent_errors"][-12:]
            if err_r > self.REFUTATION_ERR_THRESHOLD:
                ce = {"step": step, "err_sq": round(err_r, 6), "obs_sensor": obs[rule["sensor"]]}
                rule.setdefault("counterexamples", []).append(ce)
                counterexamples_logged.append({"claim": claim, **ce})
                if len(rule["counterexamples"]) >= self.REFUTATION_TRIGGER_COUNT and rule["status"] == "ACTIVE":
                    rule["status"] = "CONTESTED"
                    first_ce_step = rule["counterexamples"][0]["step"]
                    self.revision_windows[claim] = first_ce_step
                    # Clear stale revision receipts for this claim
                    for rk in [k for k in list(self.receipts) if k.startswith(f"REV:{claim}:")]:
                        del self.receipts[rk]

        # Special RQ4 ablation: A_PARAM_ONLY passively tweaks old rule deltas on counterexamples
        # without structural hypothesis revision or distinguishing experiment!
        if policy == "A_PARAM_ONLY":
            for claim, rule in list(self.knowledge.items()):
                if rule["action"] == action and rule["status"] == "CONTESTED":
                    t = rule["target"]
                    side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                    actual_res = nxt[t] - (rule["slope"] * obs[t] + rule["intercept"])
                    # Exponential moving tweak of delta only, keeping old sensor & cut fixed
                    old_d = rule["delta"][side]
                    rule["delta"][side] = round(0.5 * old_d + 0.5 * actual_res, 6)
                    if len(rule["counterexamples"]) >= 6:
                        rule["status"] = "ACTIVE"
                        rule["counterexamples"] = []

        # 2. Prospective verification of rule candidates & revision candidates for executed action
        relevant = [c for c in pend["rule_candidates"] if c["rule"]["action"] == action]
        # Track competing sensors for same claim to prevent premature ambiguous promotion
        by_claim: Dict[str, List[Dict[str, Any]]] = {}
        for c in relevant:
            by_claim.setdefault(c["claim"], []).append(c)

        for claim, cand_list in by_claim.items():
            # Evaluate each candidate prospectively on this brand-new observation!
            for cand in cand_list:
                rule = cand["rule"]
                key = cand["key"]
                t = rule["target"]
                is_rev = bool(cand.get("is_revision"))
                if is_rev and policy == "A_PARAM_ONLY":
                    continue
                pred_alt = predict_hypothesis(rule, obs)
                err_alt = (nxt[t] - pred_alt) ** 2
                if is_rev:
                    old_rule = self.knowledge[claim]
                    err_ref = (nxt[t] - predict_hypothesis(old_rule, obs)) ** 2
                else:
                    err_ref = (nxt[t] - pred_base[t]) ** 2
                gain = err_ref - err_alt
                side = 1 if obs[rule["sensor"]] >= rule["cut"] else 0
                bucket = self.receipts.setdefault(
                    key,
                    {"sides": [], "confirm_count": 0, "refutations": 0, "gains": []},
                )
                # Confirm if significantly beats reference OR (for revision) achieves very low absolute error
                confirmed = (
                    (gain >= self.PROSPECTIVE_GAIN_MIN and err_alt <= self.PROSPECTIVE_ERR_RATIO * max(err_ref, 1e-6))
                    or (is_rev and err_alt < 0.025)
                )
                refuted = (err_alt > self.REFUTATION_ERR_THRESHOLD) or (gain <= -self.PROSPECTIVE_GAIN_MIN and err_alt > 0.04)
                if confirmed and not refuted:
                    if "locked_rule" not in bucket:
                        bucket["locked_rule"] = copy.deepcopy(rule)
                    bucket["sides"] = sorted(set(bucket["sides"] + [side]))
                    bucket["confirm_count"] += 1
                    bucket["gains"].append(round(gain, 6))
                elif refuted:
                    bucket["refutations"] += 1
                    if "locked_rule" in bucket and bucket["refutations"] >= 2:
                        del bucket["locked_rule"]
                        bucket["sides"] = []
                        bucket["confirm_count"] = 0

                comparisons.append({
                    "key": key,
                    "is_revision": is_rev,
                    "side": side,
                    "err_ref": round(err_ref, 6),
                    "err_alt": round(err_alt, 6),
                    "gain": round(gain, 6),
                    "confirmed": confirmed and not refuted,
                    "refuted": refuted,
                })

            # Check promotion / revision eligibility for this claim
            # Ensure no rival candidate for the same claim is unrefuted and equally confirmed
            eligible = []
            for cand in cand_list:
                key = cand["key"]
                bucket = self.receipts.get(key, {})
                is_rev = bool(cand.get("is_revision"))
                if is_rev and policy == "A_PARAM_ONLY":
                    continue
                sides_ok = bucket.get("sides") == [0, 1]
                enough_confirms = bucket.get("confirm_count", 0) >= 2
                low_ref = bucket.get("refutations", 0) == 0
                if is_rev:
                    # For revision, also allow 3 clean prospective confirmations if cutoff shifted far
                    if (sides_ok and enough_confirms and low_ref) or (bucket.get("confirm_count", 0) >= 3 and low_ref):
                        eligible.append((bucket.get("confirm_count", 0), _mean(bucket.get("gains", [0.0])), cand, bucket))
                else:
                    if claim not in self.knowledge and sides_ok and enough_confirms and low_ref:
                        eligible.append((bucket.get("confirm_count", 0), _mean(bucket.get("gains", [0.0])), cand, bucket))

            if eligible:
                # If two distinct sensors are simultaneously eligible & unrefuted, wait for disagreement evidence!
                if len(eligible) == 1 or (eligible[0][0] > eligible[1][0]) or (eligible[0][1] > eligible[1][1] + 0.04):
                    eligible.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    _, _, winner, w_bucket = eligible[0]
                    is_rev = bool(winner.get("is_revision"))
                    final_rule = copy.deepcopy(w_bucket.get("locked_rule", winner["rule"]))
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
                        "recent_errors": [],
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
                    # Reset cooldown so subsequent chained questions can fire smoothly
                    self.question_cooldown.clear()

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
        """Phase 3 downstream goal-directed planner using ONLY Core's learned world model.

        Beam/DFS search up to depth=min(3, remaining_steps) maximizing desired_sign * pred[target_sensor].
        """
        o = self._validate_obs(obs)
        params = self._fit_baseline_table()
        depth = max(1, min(3, int(remaining_steps)))
        kb = (knowledge_override if knowledge_override is not None else self.knowledge) if use_knowledge else {}
        # Pre-index active rules by action for fast pure-float rollout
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
    """Construct the exact effective question delivered to Core.act() for each experimental arm."""
    sel = prep["selected"]
    if arm in ("B", "E", "F", "G"):
        return None
    if arm == "D":
        # External fixed deterministic question schedule independent of Core residuals/anomalies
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
                 "target_side": side, "probe_magnitude": 0.45, "slope": 0.85, "intercept": 0.0},
            ],
        }
    if sel is None:
        return None
    if arm in ("A", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "A_PARAM_ONLY"):
        return sel
    if arm == "A_FORM":
        # Format/order-only perturbation: reverse key order & hypothesis order, add wording field
        reordered = dict(reversed(list(sel.items())))
        reordered["competing_hypotheses"] = list(reversed(sel["competing_hypotheses"]))
        reordered["wording"] = "Form-perturbed presentation of identical epistemic question."
        return reordered
    if arm == "A_CONTENT":
        # Semantic content perturbation: keep target_action & wrapper fixed, flip needed_sides & focus_cut/sensor!
        perturbed = copy.deepcopy(sel)
        perturbed["source"] = SOURCE_CONTENT_PERTURBED
        old_needed = perturbed.get("needed_sides", [0])
        if len(old_needed) == 1:
            flipped_side = 1 - old_needed[0]
            perturbed["needed_sides"] = [flipped_side]
        else:
            # Flip focus side to opposite of current observation
            obs = sel["observation"]
            cur_side = 1 if obs[sel["focus_sensor"]] >= sel["focus_cut"] else 0
            perturbed["needed_sides"] = [1 - cur_side]
        # Also shift the second hypothesis's sensor or equalize predictions to perturb discrimination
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
        # Substituted control: same structure/cost, rotated action & mismatched competing content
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
