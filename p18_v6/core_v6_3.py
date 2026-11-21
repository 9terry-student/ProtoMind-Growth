"""P18-v6 Candidate v6.3: Final Refined H1–H4 Self-Inquiry Core.

Targeted upgrades over v6.2 (diagnosed on fresh dev seeds 865001.. / 866001.., zero confirmation leakage):
  H1 (Null Abstention Refinement):
      - Skip SCOPE_LIMIT probes on actions whose mean residual variance across sensors is already
        >= 0.14 (pure aleatoric noise does not need scope probing; if real structure exists inside
        high variance, Tier 2/3 Bonferroni F-test + locked e-process handles it directly).
      - Preserves 100% of v6.2's exact always-valid margin-filtered e-process (FWER <= 0.01) and
        post-rejection parameter refit.
  H2 (Refutation-Conditioned Theory Revision Refinement):
      - Clean revision window anchor: max(recent_ces[0]["step"], step - 12) prevents stale Phase-1
        single-step noise from contaminating post-shift regression windows; also invalidates stale
        Phase-1 locked_tests for any contested/retracted claim so old hypotheses never resurrect.
      - Far-side cutoff localization probe: when counterexamples cluster on one side of old cut
        (e.g., SHIFT_CUTOFF moving cut from 0.0 to +0.54) and post-shift samples have not crossed
        past max(ce_vals), emit a directive-free scope_probe beyond the counterexample band to
        locate the far regime.
      - Retain top-3 distinct revision families (PARAMETRIC, STRUCTURAL_CUTOFF, STRUCTURAL_SENSOR)
        in prospective competition and actively steer to the under-verified side of the leading
        revision hypothesis when recent_sides != [0, 1].
  H3 & H4: Preserved 100% directive-free (A_FORM == 0.00%, pure C2 > 60%) and 5-stage natural reuse.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from math import exp, isfinite, log, sqrt
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from scipy import stats

SCHEMA = "pm_p18_self_inquiry_core_v6_3"
SOURCE_CORE = "PROTOMIND_CORE_GENERATED"
SOURCE_SWAP = "VALID_QUESTION_SWAP_C1"
SOURCE_HYP_PERTURBED = "HYPOTHESIS_CONTENT_INTERVENTION_C2"
SOURCE_EXTERNAL = "EXTERNAL_FIXED_CONTROL"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m])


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


def _f_test_p(fit: Dict[str, Any], n: int) -> float:
    if n <= 3 or fit["sse"] <= 1e-12:
        return 0.0 if fit["r2"] > 0.5 else 1.0
    f_stat = ((fit["sse_base"] - fit["sse"]) / 1.0) / (fit["sse"] / (n - 2))
    return float(stats.f.sf(f_stat, 1, n - 2))


def _stratified_kfold_cv(
    xs: Sequence[float],
    res: Sequence[float],
    k_folds: int = 4,
) -> Tuple[float, bool]:
    n = len(xs)
    if n < 7:
        return -1.0, False
    order = sorted(range(n), key=lambda i: xs[i])
    k = min(k_folds, n // 2)
    sse_model = 0.0
    sse_base = 0.0
    signs: List[int] = []
    for f in range(k):
        test_idx = [order[i] for i in range(f, n, k)]
        test_set = set(test_idx)
        train_idx = [i for i in order if i not in test_set]
        tx = [xs[i] for i in train_idx]
        tr = [res[i] for i in train_idx]
        fit = _best_threshold_split(tx, tr, min_side=2 if len(tx) >= 6 else 1)
        if fit is None:
            return -1.0, False
        diff = fit["delta"][1] - fit["delta"][0]
        signs.append(1 if diff > 0 else (-1 if diff < 0 else 0))
        tr_mean = _mean(tr)
        for i in test_idx:
            pred = fit["delta"][1] if xs[i] >= fit["cut"] else fit["delta"][0]
            sse_model += (res[i] - pred) ** 2
            sse_base += (res[i] - tr_mean) ** 2
    if sse_base <= 1e-10:
        return -1.0, False
    cv_r2 = 1.0 - sse_model / sse_base
    sign_ok = (len(set(signs)) == 1 and signs[0] != 0)
    return round(cv_r2, 6), sign_ok


def group_invariant_t_evalue(xs: Sequence[float], tau: float = 5.5) -> float:
    """Always-valid right-Haar group-invariant t-test e-value (Perez-Ortiz et al. 2024)."""
    n = len(xs)
    if n < 2:
        return 1.0
    m = _mean(xs)
    if m <= 0.0:
        return 0.0
    ss = sum((x - m) ** 2 for x in xs)
    var = max(ss / (n - 1), 1e-8)
    t_sq = (m * m) / (var / n)
    df = n - 1
    num = 1.0 + t_sq / df
    den = 1.0 + t_sq / (df * (1.0 + n * tau * tau))
    log_bf = -0.5 * log(1.0 + n * tau * tau) + 0.5 * n * log(num / den)
    return exp(min(log_bf, 50.0))


def delapena_nonparam_evalue(xs: Sequence[float], scale: float) -> float:
    """Distribution-free self-normalized supermartingale e-value (de la Pena 1999)."""
    if not xs:
        return 1.0
    s_sum = sum(xs)
    v_sum = sum(x * x for x in xs)
    base_lam = 1.0 / max(abs(scale), 0.15)
    vals = []
    for mult in (0.5, 1.0, 2.0):
        lam = base_lam * mult
        vals.append(exp(min(50.0, lam * s_sum - 0.5 * (lam * lam) * v_sum)))
    return _mean(vals)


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
    target = hyp["target"]
    base = hyp["slope"] * obs[target] + hyp["intercept"]
    side = 1 if obs[hyp["sensor"]] >= hyp["cut"] else 0
    return base + hyp["delta"][1 - side]


class SelfInquiryCoreV6:
    """ProtoMind P18 Core v6.3 integrating H1–H4."""

    MIN_SAMPLES_DISCOVERY = 7
    MIN_R2 = 0.50
    MIN_CV_R2 = 0.40
    MIN_SNR = 4.2
    MIN_RESIDUAL_GAIN = 0.032
    MIN_STEP_GAP = 0.36

    # H1: Always-valid sequential confirmatory budget (FWER <= 0.01 under H0)
    ALPHA_WORLD = 0.01
    K_MAX_CONFIRMATORY = 10
    EPROCESS_TAU = 5.5
    CONFIRMATORY_CUT_MARGIN = 0.06
    PROSPECTIVE_ABS_ERR_MAX = 0.060
    PROSPECTIVE_OPP_RATIO = 0.28

    # H2: Refutation, ce-band protection, parametric-vs-structural revision & boundary check
    REFUTATION_ERR_THRESHOLD = 0.16
    REFUTATION_WINDOW = 5
    REFUTATION_TRIGGER_COUNT = 2
    DECONTEST_CE_BAND_HITS = 4
    RETRACT_MAX_POST_STEPS = 46
    AMBIGUITY_R2_MARGIN = 0.14
    RECENT_WINDOW = 64
    SCOPE_MAX_ATTEMPTS = 2
    BOUNDARY_CHECK_COOLDOWN = 7

    def __init__(self, width: int, actions: int, *, alpha_world: float = 0.01) -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.alpha_world = float(alpha_world)
        self.samples: List[List[Any]] = []
        self.knowledge: Dict[str, Dict[str, Any]] = {}
        self.retracted_knowledge: List[Dict[str, Any]] = []
        self.locked_tests: Dict[str, Dict[str, Any]] = {}
        self.tests_allocated = 0
        self.receipts: Dict[str, Dict[str, Any]] = {}
        self.revision_windows: Dict[str, int] = {}
        self.scope_probed: Dict[str, List[int]] = {}
        self.scope_attempts: Dict[str, int] = {}
        self.boundary_last_checked: Dict[str, int] = {}
        self.action_error_history: List[List[float]] = [[] for _ in range(self.actions)]
        self.question_cooldown: Dict[str, int] = {}
        self.retrieval_log: List[Dict[str, Any]] = []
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
            "alpha_world": self.alpha_world,
            "samples": self.samples,
            "knowledge": self.knowledge,
            "retracted_knowledge": self.retracted_knowledge,
            "locked_tests": self.locked_tests,
            "tests_allocated": self.tests_allocated,
            "receipts": self.receipts,
            "revision_windows": self.revision_windows,
            "scope_probed": self.scope_probed,
            "scope_attempts": self.scope_attempts,
            "boundary_last_checked": self.boundary_last_checked,
            "action_error_history": self.action_error_history,
            "question_cooldown": self.question_cooldown,
            "retrieval_log": self.retrieval_log,
            "revision": self.revision,
        }

    def checkpoint(self) -> Dict[str, Any]:
        return copy.deepcopy(self._checkpoint_view())

    @classmethod
    def restore(cls, ckpt: Dict[str, Any]) -> "SelfInquiryCoreV6":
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
            "action_error_history",
            "question_cooldown",
            "retrieval_log",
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

    def _refit_threshold_rule(
        self,
        action: int,
        target: int,
        sensor: int,
        fallback_rule: Dict[str, Any],
        min_step: int = -1,
    ) -> Dict[str, Any]:
        rows = self._rows_for_action(action, min_step=min_step)
        if len(rows) < 6:
            return copy.deepcopy(fallback_rule)
        sl, ic = _fit_linear_1d([x[target] for _, x, _ in rows], [y[target] for _, _, y in rows])
        res = [y[target] - (sl * x[target] + ic) for _, x, y in rows]
        xs = [x[sensor] for _, x, _ in rows]
        fit = _best_threshold_split(xs, res, min_side=2)
        if fit is None or fit["step_gap"] < 0.30:
            return copy.deepcopy(fallback_rule)
        old_sign = fallback_rule["delta"][1] - fallback_rule["delta"][0]
        new_sign = fit["delta"][1] - fit["delta"][0]
        if old_sign * new_sign <= 0:
            return copy.deepcopy(fallback_rule)
        out = copy.deepcopy(fallback_rule)
        out["slope"] = sl
        out["intercept"] = ic
        out["cut"] = fit["cut"]
        out["delta"] = fit["delta"]
        return out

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
                if rule.get("status", "ACTIVE") == "RETRACTED":
                    continue
                a, t = rule["action"], rule["target"]
                routed[a][t] = predict_hypothesis(rule, o)
                applied.append(claim)
        return {"baseline": baseline, "routed": routed, "applied_rules": applied}

    # --- H4: Explicit Non-Linguistic 2-Hop Knowledge Retrieval ---
    def retrieve_relevant_knowledge(
        self,
        goal_sensors: Sequence[int],
        *,
        mode: str = "NORMAL",
    ) -> Dict[str, Dict[str, Any]]:
        if mode == "BLOCK":
            return {}
        active_kb = {c: r for c, r in self.knowledge.items() if r.get("status", "ACTIVE") == "ACTIVE"}
        if not active_kb:
            return {}
        if mode == "REPLACE_WRONG":
            wrong: Dict[str, Dict[str, Any]] = {}
            for claim, r in sorted(active_kb.items()):
                wr = copy.deepcopy(r)
                wr["sensor"] = (r["sensor"] + 2) % self.width
                wr["delta"] = [-r["delta"][0], -r["delta"][1]]
                wrong[claim] = wr
            return wrong

        retrieved: Dict[str, Dict[str, Any]] = {}
        frontier: Set[int] = set(goal_sensors)
        for _hop in range(2):
            next_frontier: Set[int] = set()
            for claim, r in sorted(active_kb.items()):
                if r["target"] in frontier and claim not in retrieved:
                    retrieved[claim] = r
                    next_frontier.add(r["sensor"])
            frontier = next_frontier
            if not frontier:
                break
        return retrieved

    def _action_mean_residual_var(self, action: int, params: List[List[Tuple[float, float]]]) -> float:
        rows = self._rows_for_action(action)
        if len(rows) < 4:
            return 0.0
        vs = []
        for t in range(self.width):
            sl, ic = params[action][t]
            res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
            vs.append(_mean([(r - _mean(res)) ** 2 for r in res]))
        return _mean(vs)

    def _is_aleatoric_now(self, action: int, params: List[List[Tuple[float, float]]]) -> bool:
        if any(r["action"] == action and r.get("status") == "ACTIVE" for r in self.knowledge.values()):
            return False
        rows = self._rows_for_action(action)
        if len(rows) < 6:
            return False
        max_var = 0.0
        best_r2 = 0.0
        best_p = 1.0
        for t in range(self.width):
            sl, ic = params[action][t]
            res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
            var_r = _mean([(r - _mean(res)) ** 2 for r in res])
            if var_r > max_var:
                max_var = var_r
            if var_r >= 0.08:
                for s in range(self.width):
                    if s == t:
                        continue
                    fit = _best_threshold_split([x[s] for _, x, _ in rows], res, min_side=2)
                    if fit is not None:
                        if fit["r2"] > best_r2:
                            best_r2 = fit["r2"]
                        best_p = min(best_p, _f_test_p(fit, len(rows)))
        if max_var >= 0.14 and best_p > 0.012 and best_r2 < 0.55:
            return True
        if len(rows) >= 9 and max_var >= 0.14 and best_p > 0.004:
            return True
        return False

    def _detect_controllable_sensors(
        self,
        params: List[List[Tuple[float, float]]],
        aleatoric_set: Set[int],
        *,
        allow_knowledge_reuse: bool = True,
    ) -> Tuple[List[int], Dict[int, List[str]]]:
        controllable: List[int] = []
        prereq_map: Dict[int, List[str]] = {}
        for j in range(self.width):
            rule_refs: List[str] = []
            if allow_knowledge_reuse:
                retrieved = self.retrieve_relevant_knowledge([j], mode="NORMAL")
                rule_refs = sorted(c for c, r in retrieved.items() if r["target"] == j)
            max_clean_shift = 0.0
            for a in range(self.actions):
                if a in aleatoric_set:
                    continue
                rows = self._rows_for_action(a)
                if len(rows) < 2:
                    continue
                sl, ic = params[a][j]
                res = [y[j] - (sl * x[j] + ic) for _, x, y in rows]
                var_r = _mean([(r - _mean(res)) ** 2 for r in res])
                if var_r < 0.12:
                    max_clean_shift = max(max_clean_shift, abs(ic))
            if max_clean_shift >= 0.28 or rule_refs:
                controllable.append(j)
                if rule_refs:
                    prereq_map[j] = rule_refs
        return controllable, prereq_map

    def _build_candidates_and_questions(
        self,
        obs: List[float],
        step: int,
        state_sha: str,
        params: List[List[Tuple[float, float]]],
        *,
        allow_knowledge_in_qgen: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[int]]:
        """Generate directive-free non-linguistic questions strictly from Core experience."""
        rule_candidates: List[Dict[str, Any]] = []
        questions: List[Dict[str, Any]] = []

        aleatoric_set = {a for a in range(self.actions) if self._is_aleatoric_now(a, params)}
        controllable, prereq_map = self._detect_controllable_sensors(
            params, aleatoric_set, allow_knowledge_reuse=allow_knowledge_in_qgen
        )
        m_triples = self.actions * self.width * (self.width - 1)
        alpha_bonf_explore = 0.05 / m_triples

        # --- TIER 1: COUNTEREXAMPLE_REFUTATION (H2: far-side cutoff probe + top-3 family competition) ---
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
            h_base = {
                "id": "H_baseline",
                "kind": "linear_baseline",
                "action": a,
                "target": t,
                "slope": slope,
                "intercept": intercept,
            }
            ce_band = rule.get("ce_band", [rule["cut"] - 0.3, rule["cut"] + 0.3])
            ce_mid = round(0.5 * (ce_band[0] + ce_band[1]), 6)

            competing: List[Tuple[float, str, Dict[str, Any]]] = []
            if len(recent) >= 4:
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in recent]
                # 1) H_param: same (sensor, cut), updated local deltas (SHIFT_INVERT fast path)
                low_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] < rule["cut"]]
                high_r = [r for (_, x, _), r in zip(recent, res) if x[rule["sensor"]] >= rule["cut"]]
                if len(low_r) >= 1 and len(high_r) >= 1:
                    d0, d1 = round(_mean(low_r), 6), round(_mean(high_r), 6)
                    if abs(d1 - d0) >= 0.28:
                        h_param = {
                            "id": "H_param",
                            "kind": "threshold_split",
                            "action": a,
                            "target": t,
                            "sensor": rule["sensor"],
                            "cut": rule["cut"],
                            "delta": [d0, d1],
                            "slope": slope,
                            "intercept": intercept,
                        }
                        err_p = _mean([(y[t] - predict_hypothesis(h_param, x)) ** 2 for _, x, y in recent])
                        competing.append((err_p, "PARAMETRIC", h_param))

                # 2) H_shift_cut: same sensor, new cutoff (SHIFT_CUTOFF)
                if len(recent) >= 5:
                    xs_same = [x[rule["sensor"]] for _, x, _ in recent]
                    fit_same = _best_threshold_split(xs_same, res, min_side=2 if len(recent) >= 6 else 1)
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
                        competing.append((err_cut, "STRUCTURAL_CUTOFF", h_cut))

                # 3) H_new_sensor: top-2 alternative sensors != old sensor (SHIFT_SENSOR)
                if len(recent) >= 5:
                    alt_list: List[Tuple[float, str, Dict[str, Any]]] = []
                    for s_alt in range(self.width):
                        if s_alt == rule["sensor"] or s_alt == t:
                            continue
                        xs_alt = [x[s_alt] for _, x, _ in recent]
                        fit_alt = _best_threshold_split(xs_alt, res, min_side=2 if len(recent) >= 6 else 1)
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
                            alt_list.append((err_alt, "STRUCTURAL_SENSOR", h_alt))
                    alt_list.sort(key=lambda item: item[0])
                    competing.extend(alt_list[:2])

            if competing:
                competing.sort(key=lambda item: item[0])
                # Slide stale mixed window early if top candidate still has high fit error!
                if len(recent) >= 9 and competing[0][0] > 0.075:
                    new_start = max(rule.get("contested_at_step", recent[-5][0]), recent[-5][0])
                    if new_start > win_start:
                        self.revision_windows[claim] = new_start
                        for rk in [k for k in list(self.receipts) if k.startswith(f"REV:{claim}:")]:
                            del self.receipts[rk]
                        continue

            # If we have no clean explanation yet, alternate reachable probes:
            # (1) OPP_SIDE of old cut (fast SHIFT_INVERT), (2) FAR_CUT clamped to [-0.58, 0.58] (SHIFT_CUTOFF),
            # and (3) ALT_SENSOR (SHIFT_SENSOR). All strictly directive-free!
            if len(recent) < 5 or not competing or (competing[0][0] > 0.07 and len(recent) < 9):
                probe_list = [
                    ("OPP_SIDE", rule["sensor"]),
                    ("FAR_CUT", rule["sensor"]),
                ] + [
                    ("ALT_SENSOR", s) for s in controllable if s != rule["sensor"] and s != t
                ]
                mode_tag, chosen_s = probe_list[len(recent) % len(probe_list)]
                if mode_tag == "OPP_SIDE":
                    lo_c = sum(1 for _, x, _ in recent if x[rule["sensor"]] < rule["cut"])
                    need_side = 0 if lo_c <= (len(recent) - lo_c) else 1
                    h_probe = {
                        "id": "H_opp_side_probe",
                        "kind": "scope_probe",
                        "action": a,
                        "target": t,
                        "sensor": rule["sensor"],
                        "cut": round(max(-0.50, min(0.50, rule["cut"])), 6),
                        "target_side": need_side,
                        "probe_magnitude": 0.65,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    h_pair_probe = [h_base, h_probe]
                elif mode_tag == "FAR_CUT":
                    xs_s = [x[rule["sensor"]] for _, x, _ in recent] if recent else [obs[rule["sensor"]]]
                    ce_side = 1 if ce_mid >= rule["cut"] else 0
                    if ce_side == 1:
                        far_cut = round(min(0.56, max(rule["cut"] + 0.42, 0.35)), 6)
                        if max(xs_s) >= far_cut + 0.12:
                            need_side = 0
                            far_cut = round(max(-0.56, rule["cut"] - 0.15), 6)
                        else:
                            need_side = 1
                    else:
                        far_cut = round(max(-0.56, min(rule["cut"] - 0.42, -0.35)), 6)
                        if min(xs_s) <= far_cut - 0.12:
                            need_side = 1
                            far_cut = round(min(0.56, rule["cut"] + 0.15), 6)
                        else:
                            need_side = 0
                    h_probe = {
                        "id": "H_far_cut_probe",
                        "kind": "scope_probe",
                        "action": a,
                        "target": t,
                        "sensor": rule["sensor"],
                        "cut": far_cut,
                        "target_side": need_side,
                        "probe_magnitude": 0.65,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    h_pair_probe = [h_base, h_probe]
                else:
                    low_c = sum(1 for _, x, _ in recent if x[chosen_s] < 0.0)
                    need_s = 0 if low_c <= (len(recent) - low_c) else 1
                    h_probe = {
                        "id": f"H_refute_probe_s{chosen_s}",
                        "kind": "scope_probe",
                        "action": a,
                        "target": t,
                        "sensor": chosen_s,
                        "cut": 0.0,
                        "target_side": need_s,
                        "probe_magnitude": 0.65,
                        "slope": slope,
                        "intercept": intercept,
                    }
                    h_pair_probe = [h_base, h_probe]
                prereqs = sorted(self.retrieve_relevant_knowledge([chosen_s], mode="NORMAL" if allow_knowledge_in_qgen else "BLOCK").keys())
                q_body = {
                    "trigger_type": "COUNTEREXAMPLE_REFUTATION",
                    "target_action": a,
                    "target_sensor": t,
                    "competing_hypotheses": h_pair_probe,
                    "expected_info_gain": 1.05,
                    "priority": 4.4,
                    "candidate_key": f"REV_PROBE:{claim}",
                    "prerequisite_knowledge_refs": prereqs,
                    "source_memory_refs": {
                        "contested_claim": claim,
                        "contested_revision": rule["revision"],
                        "ce_band": ce_band,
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

            # Register top-3 distinct revision hypotheses (preserving PARAMETRIC, CUTOFF, SENSOR!)
            best_err, best_kind, best_rev = competing[0]
            for err_c, rev_kind, hyp_c in competing[:3]:
                r_key = f"REV:{a}:{t}:{hyp_c['id']}"
                rule_candidates.append({
                    "key": r_key,
                    "is_revision": True,
                    "revision_kind": rev_kind,
                    "claim": claim,
                    "rule": hyp_c,
                    "fit_mse": round(err_c, 6),
                    "post_samples": len(recent),
                })

            best_key = f"REV:{a}:{t}:{best_rev['id']}"
            b_rcpt = self.receipts.get(best_key, {})
            both_sides_ok = b_rcpt.get("recent_sides") == [0, 1]
            # If leading revision candidate hasn't been verified on BOTH sides yet, pair [H_base, best_rev]
            # so Case 3 actively steers to its missing side! Otherwise pit top-2 rivals directly.
            if not both_sides_ok:
                h_pair = [h_base, best_rev]
            elif len(competing) >= 2 and (competing[1][0] - best_err) < 0.08:
                h_pair = [competing[1][2], best_rev]
            else:
                h_pair = [h_old, best_rev]

            inv_sensors = sorted({h["sensor"] for h in h_pair if "sensor" in h})
            prereqs = sorted(self.retrieve_relevant_knowledge(inv_sensors, mode="NORMAL" if allow_knowledge_in_qgen else "BLOCK").keys())
            q_body = {
                "trigger_type": "COUNTEREXAMPLE_REFUTATION",
                "target_action": a,
                "target_sensor": t,
                "competing_hypotheses": h_pair,
                "expected_info_gain": round(1.0 + 0.1 / (1.0 + best_err), 6),
                "priority": 4.2,
                "candidate_key": best_key,
                "prerequisite_knowledge_refs": prereqs,
                "source_memory_refs": {
                    "contested_claim": claim,
                    "contested_revision": rule["revision"],
                    "ce_band": ce_band,
                    "post_samples": len(recent),
                    "best_rev_kind": best_kind,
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

        # --- TIER 2 & 3: COMPETING_HYPOTHESES & UNEXPLAINED_STRUCTURE ---
        for a in range(self.actions):
            if a in aleatoric_set:
                continue
            rows = self._rows_for_action(a)
            if len(rows) < self.MIN_SAMPLES_DISCOVERY:
                continue
            for t in range(self.width):
                claim = f"{a}:{t}"
                if claim in self.knowledge and self.knowledge[claim].get("status") != "RETRACTED":
                    continue
                slope, intercept = params[a][t]
                res = [y[t] - (slope * x[t] + intercept) for _, x, y in rows]
                var_r = _mean([(r - _mean(res)) ** 2 for r in res])
                if var_r < 0.03:
                    continue

                sensor_fits: List[Dict[str, Any]] = []
                for s in range(self.width):
                    if s == t:
                        continue
                    xs = [x[s] for _, x, _ in rows]
                    fit = _best_threshold_split(xs, res, min_side=2)
                    if fit is None:
                        continue
                    p_f = _f_test_p(fit, len(rows))
                    cv_r2, sign_ok = _stratified_kfold_cv(xs, res)
                    if (
                        fit["r2"] < self.MIN_R2
                        or cv_r2 < self.MIN_CV_R2
                        or not sign_ok
                        or fit["snr"] < self.MIN_SNR
                        or fit["gain"] < self.MIN_RESIDUAL_GAIN
                        or fit["step_gap"] < self.MIN_STEP_GAP
                        or p_f >= alpha_bonf_explore
                    ):
                        continue

                    key = f"{a}:{t}:{s}"
                    lt = self.locked_tests.get(key)
                    if (
                        (lt is None or (lt["abandoned"] and lt.get("relocks", 0) < 1 and len(rows) >= lt["n_at_lock"] + 4))
                        and self.tests_allocated < self.K_MAX_CONFIRMATORY
                    ):
                        self.tests_allocated += 1
                        relocks = (lt.get("relocks", 0) + 1) if lt is not None else 0
                        alpha_k = self.alpha_world / self.K_MAX_CONFIRMATORY
                        locked_rule = {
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
                        self.locked_tests[key] = {
                            "rule": locked_rule,
                            "claim": claim,
                            "locked_at_step": step,
                            "n_at_lock": len(rows),
                            "relocks": relocks,
                            "alpha_k": alpha_k,
                            "threshold": 1.0 / alpha_k,
                            "future_low_res": [],
                            "future_high_res": [],
                            "future_paired_w": [],
                            "future_signed_z": [],
                            "future_hits": 0,
                            "future_misses": 0,
                            "future_sides": [],
                            "future_errs": [],
                            "future_base_errs": [],
                            "abandoned": False,
                        }
                        lt = self.locked_tests[key]

                    if lt is None or lt["abandoned"]:
                        continue

                    sensor_fits.append({
                        "key": key,
                        "is_revision": False,
                        "claim": claim,
                        "rule": copy.deepcopy(lt["rule"]),
                        "r2": fit["r2"],
                        "cv_r2": cv_r2,
                        "p_f": p_f,
                        "snr": fit["snr"],
                        "step_gap": fit["step_gap"],
                        "future_hits": lt["future_hits"],
                        "future_misses": lt["future_misses"],
                        "support_steps": [st for st, _, _ in rows[-12:]],
                    })

                if not sensor_fits:
                    continue

                sensor_fits.sort(key=lambda c: (c["cv_r2"] + 0.7 * c["r2"] - 0.30 * c["future_misses"]), reverse=True)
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
                    inv_s = [top["rule"]["sensor"], rival["rule"]["sensor"]]
                    prereqs = sorted(self.retrieve_relevant_knowledge(inv_s, mode="NORMAL" if allow_knowledge_in_qgen else "BLOCK").keys())
                    q_body = {
                        "trigger_type": "COMPETING_HYPOTHESES",
                        "target_action": a,
                        "target_sensor": t,
                        "competing_hypotheses": [top["rule"], rival["rule"]],
                        "expected_info_gain": round(0.6 * (top["step_gap"] + rival["step_gap"]), 6),
                        "priority": 3.5,
                        "candidate_key": top["key"],
                        "rival_key": rival["key"],
                        "prerequisite_knowledge_refs": prereqs,
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "top_cv_r2": top["cv_r2"],
                            "rival_cv_r2": rival["cv_r2"],
                        },
                    }
                else:
                    prereqs = sorted(self.retrieve_relevant_knowledge([top["rule"]["sensor"]], mode="NORMAL" if allow_knowledge_in_qgen else "BLOCK").keys())
                    q_body = {
                        "trigger_type": "UNEXPLAINED_STRUCTURE",
                        "target_action": a,
                        "target_sensor": t,
                        "competing_hypotheses": [h_base, top["rule"]],
                        "expected_info_gain": round(top["step_gap"] * (1.35 if top["future_hits"] > 0 else 1.05), 6),
                        "priority": 3.1 if top["future_hits"] > 0 else 2.7,
                        "candidate_key": top["key"],
                        "prerequisite_knowledge_refs": prereqs,
                        "source_memory_refs": {
                            "support_steps": top["support_steps"],
                            "cv_r2": top["cv_r2"],
                            "snr": top["snr"],
                            "p_f": round(top["p_f"], 8),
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

        # --- TIER 4: BOUNDED SCOPE_LIMIT (skipping already high-variance noise actions!) ---
        min_action_samples = min(len(self._rows_for_action(a)) for a in range(self.actions))
        if not questions and min_action_samples >= 4 and len(aleatoric_set) < self.actions - 1:
            for a in range(self.actions):
                if a in aleatoric_set:
                    continue
                if any(r["action"] == a and r.get("status") == "ACTIVE" for r in self.knowledge.values()):
                    continue
                # H1 Null Abstention: if action already has high mean residual variance across ALL outputs,
                # it is noisy (not one-sided deterministic!) -> do NOT spam SCOPE_LIMIT probes!
                if self._action_mean_residual_var(a, params) >= 0.14:
                    continue
                rows = self._rows_for_action(a)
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
                    prereqs = prereq_map.get(s, [])
                    chained_bonus = 0.85 if prereqs else 0.0
                    sample_bonus = 0.25 / sqrt(len(rows) + 1.0)
                    q_body = {
                        "trigger_type": "SCOPE_LIMIT",
                        "target_action": a,
                        "target_sensor": t_focus,
                        "competing_hypotheses": [h0, h1],
                        "expected_info_gain": round(0.45 + chained_bonus + sample_bonus, 6),
                        "priority": 1.1 + chained_bonus + sample_bonus,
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

        # --- TIER 5: IDLE-ONLY ACTIVE LAW BOUNDARY_CHECK (H2 SHIFT_CUTOFF detection) ---
        if not questions and self.knowledge:
            for claim, rule in sorted(self.knowledge.items()):
                if rule.get("status") != "ACTIVE":
                    continue
                if step - self.boundary_last_checked.get(claim, -99) < self.BOUNDARY_CHECK_COOLDOWN:
                    continue
                a, t, s, c = rule["action"], rule["target"], rule["sensor"], rule["cut"]
                recent = self._rows_for_action(a)[-10:]
                lo_recent = sum(1 for _, x, _ in recent if x[s] < c - 0.08)
                hi_recent = sum(1 for _, x, _ in recent if x[s] >= c + 0.08)
                near_recent = sum(1 for _, x, _ in recent if abs(x[s] - c) <= 0.42)
                if lo_recent > 0 and hi_recent > 0 and near_recent >= 2:
                    continue
                probe_dir = 1.0 if lo_recent >= hi_recent else -1.0
                if near_recent < 2 and lo_recent > 0 and hi_recent > 0:
                    probe_dir = 1.0 if ((step // 10) % 2 == 0) else -1.0
                c_probe = round(c + probe_dir * 0.48, 6)
                h_act = {
                    "id": "H_active_law",
                    "kind": "threshold_split",
                    "action": a,
                    "target": t,
                    "sensor": s,
                    "cut": c,
                    "delta": rule["delta"],
                    "slope": rule["slope"],
                    "intercept": rule["intercept"],
                }
                h_shift = {
                    "id": "H_boundary_shift_check",
                    "kind": "threshold_split",
                    "action": a,
                    "target": t,
                    "sensor": s,
                    "cut": c_probe,
                    "delta": rule["delta"],
                    "slope": rule["slope"],
                    "intercept": rule["intercept"],
                }
                prereqs = sorted(self.retrieve_relevant_knowledge([s], mode="NORMAL" if allow_knowledge_in_qgen else "BLOCK").keys())
                q_body = {
                    "trigger_type": "BOUNDARY_CHECK",
                    "target_action": a,
                    "target_sensor": t,
                    "competing_hypotheses": [h_act, h_shift],
                    "expected_info_gain": 0.42,
                    "priority": 0.75,
                    "candidate_key": f"BCHECK:{claim}",
                    "prerequisite_knowledge_refs": prereqs,
                    "source_memory_refs": {
                        "active_claim": claim,
                        "recent_lo": lo_recent,
                        "recent_hi": hi_recent,
                        "recent_near": near_recent,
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

    # --- H3: PURE Hypothesis-Content-Derived Discrimination Value ---
    def _derive_underverified_sides_from_memory(self, hyp: Dict[str, Any]) -> List[int]:
        a = hyp["action"]
        t = hyp["target"]
        s = hyp["sensor"]
        c = hyp["cut"]
        # Check prospective revision receipt first if contesting a claim!
        rev_key = f"REV:{a}:{t}:{hyp.get('id', '')}"
        b = self.receipts.get(rev_key)
        if b is not None:
            sides = b.get("recent_sides", [])
            if sides == [0]:
                return [1]
            if sides == [1]:
                return [0]
            if not sides:
                return [0, 1]
        key = f"{a}:{t}:{s}"
        lt = self.locked_tests.get(key)
        if lt is not None and not lt["abandoned"] and lt["rule"]["sensor"] == s and abs(lt["rule"]["cut"] - c) < 1e-4:
            n_lo = len(lt["future_low_res"])
            n_hi = len(lt["future_high_res"])
            if n_lo < n_hi:
                return [0]
            if n_hi < n_lo:
                return [1]
            return [0, 1]
        min_step = self.revision_windows.get(f"{a}:{t}", -1)
        rows = self._rows_for_action(a, min_step=min_step)
        n_lo = sum(1 for _, x, _ in rows if x[s] < c)
        n_hi = len(rows) - n_lo
        if n_lo + 1 < n_hi:
            return [0]
        if n_hi + 1 < n_lo:
            return [1]
        return [0, 1]

    def _question_discrimination_value(
        self,
        q: Dict[str, Any],
        obs: Sequence[float],
        *,
        for_steering: bool = False,
    ) -> float:
        hyps = q.get("competing_hypotheses") or []
        if len(hyps) < 2:
            return 0.0
        preds = [predict_hypothesis(h, obs) for h in hyps]
        gap = max(abs(preds[i] - preds[j]) for i in range(len(preds)) for j in range(i + 1, len(preds)))

        thresh_hyps = [h for h in hyps if h.get("kind") == "threshold_split"]
        scope_hyps = [h for h in hyps if h.get("kind") == "scope_probe"]

        if len(scope_hyps) == 1:
            hs = scope_hyps[0]
            s, c, t_side = hs["sensor"], hs["cut"], hs["target_side"]
            cur_side = 1 if obs[s] >= c else 0
            if cur_side == t_side and gap >= 0.25:
                margin_in = min(0.5, abs(obs[s] - c))
                return gap * (1.45 + 0.35 * margin_in)
            if for_steering:
                target_val = (c - 0.45) if t_side == 0 else (c + 0.45)
                return 0.82 * exp(-0.90 * abs(obs[s] - target_val))
            return gap * 0.10

        if len(thresh_hyps) >= 2:
            h0, h1 = thresh_hyps[0], thresh_hyps[1]
            if h0["sensor"] != h1["sensor"]:
                if gap >= 0.30:
                    return gap * 1.65
                if for_steering:
                    d0 = obs[h0["sensor"]] - h0["cut"]
                    d1 = obs[h1["sensor"]] - h1["cut"]
                    best_pot = 0.0
                    for dist_i in (abs(d0), abs(d1)):
                        best_pot = max(best_pot, 0.72 * exp(-1.1 * dist_i))
                    return best_pot
                return gap * 0.20

            if abs(h0["cut"] - h1["cut"]) >= 0.10:
                lo_c, hi_c = min(h0["cut"], h1["cut"]), max(h0["cut"], h1["cut"])
                s = h0["sensor"]
                if lo_c <= obs[s] <= hi_c and gap >= 0.28:
                    return gap * 1.70
                if for_steering:
                    mid = 0.5 * (lo_c + hi_c)
                    return 0.88 * exp(-1.35 * abs(obs[s] - mid))
                return gap * 0.15

            s, c = h0["sensor"], h0["cut"]
            needed = self._derive_underverified_sides_from_memory(h0)
            cur_side = 1 if obs[s] >= c else 0
            if cur_side in needed and gap >= 0.28:
                margin_in = min(0.5, abs(obs[s] - c))
                return gap * (1.45 + 0.35 * margin_in)
            if for_steering:
                target_val = (c - 0.50) if needed[0] == 0 else (c + 0.50)
                return 0.82 * exp(-0.85 * abs(obs[s] - target_val))
            return gap * 0.15

        if len(thresh_hyps) == 1:
            ht = thresh_hyps[0]
            s, c = ht["sensor"], ht["cut"]
            regime_contrast = abs(ht["delta"][1] - ht["delta"][0])
            needed = self._derive_underverified_sides_from_memory(ht)
            cur_side = 1 if obs[s] >= c else 0
            dist_cut = abs(obs[s] - c)
            if cur_side in needed and dist_cut >= self.CONFIRMATORY_CUT_MARGIN:
                eff_gap = max(gap, 0.55 * regime_contrast)
                margin_in = min(0.5, dist_cut)
                return eff_gap * (1.45 + 0.35 * margin_in)
            if for_steering:
                target_val = (c - 0.55) if needed[0] == 0 else (c + 0.55)
                return 0.84 * exp(-0.85 * abs(obs[s] - target_val))
            return gap * 0.10

        return gap

    def _select_action_from_question(
        self,
        obs: List[float],
        q: Dict[str, Any],
        params: List[List[Tuple[float, float]]],
        *,
        allow_steer: bool = True,
        retrieval_mode: str = "NORMAL",
    ) -> Tuple[int, str, Dict[str, float], List[str]]:
        v_now = self._question_discrimination_value(q, obs, for_steering=False)
        v_now_pot = self._question_discrimination_value(q, obs, for_steering=True)
        target_a = int(q["target_action"])
        scores: Dict[str, float] = {"direct_test": round(v_now, 6)}

        hyp_sensors = sorted({h["sensor"] for h in q.get("competing_hypotheses", []) if "sensor" in h})
        retrieved_kb = self.retrieve_relevant_knowledge(hyp_sensors, mode=retrieval_mode)
        retrieved_claims = sorted(retrieved_kb.keys())

        tau_test = 0.38
        if v_now >= tau_test:
            return target_a, "DIRECT_TEST", scores, retrieved_claims

        best_steer_val = v_now_pot
        best_steer_act = -1
        best_steer_mode = "NONE"

        if allow_steer:
            rules_by_a: List[List[Tuple[int, int, float, float, float, float, float]]] = [[] for _ in range(self.actions)]
            for r in retrieved_kb.values():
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
            return best_steer_act, best_steer_mode, scores, retrieved_claims
        if v_now >= 0.22:
            return target_a, "DIRECT_TEST_MARGINAL", scores, retrieved_claims
        return self._coverage_fallback_action(), "ABSTAIN_LOW_DISCRIMINATION", scores, retrieved_claims

    def _coverage_fallback_action(self) -> int:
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
                lp = max(0.0, _mean(hist[:mid]) - _mean(hist[mid:]))
            else:
                lp = 0.20
            scores.append(lp + bonus)
        return max(range(self.actions), key=lambda a: (scores[a], -a))

    def _information_gain_action(self, obs: List[float], params: List[List[Tuple[float, float]]]) -> int:
        scores = []
        for a in range(self.actions):
            rows = self._rows_for_action(a)
            if len(rows) < 4:
                scores.append(1e6 - a)
                continue
            even_r = rows[0::2]
            odd_r = rows[1::2]
            epistemic_var = 0.0
            aleatoric_var = 0.0
            for j in range(self.width):
                s_e, i_e = _fit_linear_1d([x[j] for _, x, _ in even_r], [y[j] for _, _, y in even_r])
                s_o, i_o = _fit_linear_1d([x[j] for _, x, _ in odd_r], [y[j] for _, _, y in odd_r])
                p_e = s_e * obs[j] + i_e
                p_o = s_o * obs[j] + i_o
                epistemic_var += 0.25 * (p_e - p_o) ** 2
                sl, ic = params[a][j]
                res = [y[j] - (sl * x[j] + ic) for _, x, y in rows]
                aleatoric_var += _mean([(r - _mean(res)) ** 2 for r in res])
            min_dist = min(sum((obs[j] - x[j]) ** 2 for j in range(self.width)) for _, x, _ in rows)
            ig = 0.5 * log(1.0 + (epistemic_var + 0.04 * min_dist) / max(aleatoric_var / self.width, 0.01))
            scores.append(ig + 0.15 / sqrt(len(rows) + 1.0))
        return max(range(self.actions), key=lambda a: (scores[a], -a))

    def prepare(
        self,
        obs: Sequence[float],
        step: int,
        generate: bool = True,
        *,
        allow_knowledge_in_qgen: bool = True,
    ) -> Dict[str, Any]:
        if self.pending is not None or self.prepared is not None:
            raise ValueError("unfinished decision")
        o = self._validate_obs(obs)
        state_sha = digest(self._checkpoint_view())
        params = self._fit_baseline_table()
        pred_table = self.predict(o, _baseline_params=params)
        rule_candidates, questions, aleatoric_set = self._build_candidates_and_questions(
            o, step, state_sha, params, allow_knowledge_in_qgen=allow_knowledge_in_qgen
        )
        if not generate:
            questions = []

        for q in questions:
            sig = f"{q['trigger_type']}:{q['target_action']}:{q['target_sensor']}:{q.get('candidate_key')}"
            repeats = self.question_cooldown.get(sig, 0)
            v_now = self._question_discrimination_value(q, o, for_steering=False)
            rank = (q["priority"] * (0.65 + q["expected_info_gain"]) * (1.0 + 0.30 * v_now)) / (1.0 + 0.18 * repeats)
            q["rank_score"] = round(rank, 6)
        questions.sort(key=lambda q: (q["rank_score"], q["id"]), reverse=True)
        selected = questions[0] if questions else None

        diag = {
            "state_sha256": state_sha,
            "predictions": pred_table,
            "candidates": rule_candidates,
            "questions": questions,
            "selected": selected,
            "generation_status": (
                "NOT_REQUESTED" if not generate
                else "GENERATED" if selected is not None
                else "ABANDONED_NO_LEARNABLE_STRUCTURE"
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
            "aleatoric_set": aleatoric_set,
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
        aleatoric_set = prep["aleatoric_set"]

        min_count = min(len(self._rows_for_action(a)) for a in range(self.actions))
        action_scores: Dict[str, float] = {}
        retrieved_claims: List[str] = []

        if policy == "E":
            action = int(draw) % self.actions
            mode = "POLICY_E_RANDOM"
        elif policy == "F":
            action = self._prediction_error_action()
            mode = "POLICY_F_PRED_ERROR"
        elif policy == "G":
            action = self._learning_progress_action()
            mode = "POLICY_G_LEARNING_PROGRESS"
        elif policy == "H":
            action = self._information_gain_action(obs, params)
            mode = "POLICY_H_INFO_GAIN"
        elif policy == "B":
            action = self._coverage_fallback_action()
            mode = "POLICY_B_NO_QUESTION"
        elif policy == "I":
            if min_count < 3:
                action = self._coverage_fallback_action()
            else:
                action = self._information_gain_action(obs, params)
            mode = "POLICY_I_QFREE_STRUCTURAL"
        elif effective is not None and policy in (
            "A", "C1", "C2", "D", "A_FORM", "A_NO_STEER",
            "A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_STEER", "A_REUSE_REPLACE_WRONG", "A_PARAM_ONLY",
        ):
            allow_steer = policy != "A_NO_STEER"
            if policy in ("A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_STEER"):
                r_mode = "BLOCK"
            elif policy == "A_REUSE_REPLACE_WRONG":
                r_mode = "REPLACE_WRONG"
            else:
                r_mode = "NORMAL"
            action, mode, action_scores, retrieved_claims = self._select_action_from_question(
                obs, effective, params, allow_steer=allow_steer, retrieval_mode=r_mode
            )
            if policy != "A":
                mode = f"{policy}:{mode}"
        else:
            if min_count < 3:
                action = self._coverage_fallback_action()
                mode = "COLD_START_COVERAGE"
            else:
                non_noise = [a for a in range(self.actions) if a not in aleatoric_set] or list(range(self.actions))
                under7 = [a for a in non_noise if len(self._rows_for_action(a)) < self.MIN_SAMPLES_DISCOVERY]
                if under7:
                    action = min(under7, key=lambda a: (len(self._rows_for_action(a)), a))
                    mode = "FALLBACK_BUILD_NON_NOISE"
                else:
                    last_seen = {a: (self._rows_for_action(a)[-1][0] if self._rows_for_action(a) else -1) for a in non_noise}
                    action = min(non_noise, key=lambda a: (last_seen[a], a))
                    mode = "FALLBACK_MONITOR_NON_NOISE"

        if not (0 <= action < self.actions):
            raise ValueError(f"action out of range: {action}")

        if effective is not None and effective.get("source") == SOURCE_CORE:
            sig = f"{effective['trigger_type']}:{effective['target_action']}:{effective['target_sensor']}:{effective.get('candidate_key')}"
            self.question_cooldown[sig] = self.question_cooldown.get(sig, 0) + 1
            if effective.get("trigger_type") == "SCOPE_LIMIT" and "scope_attempt_key" in effective:
                ak = effective["scope_attempt_key"]
                self.scope_attempts[ak] = self.scope_attempts.get(ak, 0) + 1

        if retrieved_claims and policy == "A":
            self.retrieval_log.append({
                "step": prep["step"],
                "question_id": prep["selected"]["id"] if prep["selected"] else None,
                "retrieved_claims": retrieved_claims,
                "decision_mode": mode,
                "action": action,
            })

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
            "retrieved_claims": retrieved_claims,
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
        if eff is not None and eff.get("target_action") == action:
            if eff.get("trigger_type") == "SCOPE_LIMIT":
                for h in eff.get("competing_hypotheses", []):
                    if h.get("kind") == "scope_probe":
                        side = 1 if obs[h["sensor"]] >= h["cut"] else 0
                        if side == h["target_side"]:
                            sk = f"{action}:{h['sensor']}"
                            self.scope_probed[sk] = sorted(set(self.scope_probed.get(sk, []) + [side]))
            elif eff.get("trigger_type") == "BOUNDARY_CHECK":
                ac = eff.get("source_memory_refs", {}).get("active_claim")
                if ac:
                    self.boundary_last_checked[ac] = step

        comparisons: List[Dict[str, Any]] = []
        counterexamples_logged: List[Dict[str, Any]] = []
        updates: List[Dict[str, Any]] = []

        # --- 1. H2 Counterexample-Region-Anchored Detection & Protected Auto-Decontest ---
        for claim, rule in list(self.knowledge.items()):
            if rule["action"] != action or rule.get("status") == "RETRACTED":
                continue
            t = rule["target"]
            s = rule["sensor"]
            pred_r = predict_hypothesis(rule, obs)
            err_r = (nxt[t] - pred_r) ** 2
            is_ce = err_r > self.REFUTATION_ERR_THRESHOLD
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
                    # Anchor revision window strictly to the recent contested burst (no stale Phase-1 leakage!)
                    self.revision_windows[claim] = max(recent_ces[0]["step"], step - 12)
                    for rk in [k for k in list(self.receipts) if k.startswith(f"REV:{claim}:")]:
                        del self.receipts[rk]
                    # Abandon stale Phase-1 locked_tests for this claim so old rules cannot resurrect!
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

        # --- 2. H1 Margin-Filtered Strictly-Future Locked E-Process Confirmation ---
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
            err_base = (nxt[t] - pred_base[t]) ** 2

            res_no_ic = nxt[t] - rule["slope"] * obs[t]
            sgn = 1.0 if (rule["delta"][1] - rule["delta"][0]) >= 0 else -1.0
            (lt["future_low_res"] if side == 0 else lt["future_high_res"]).append(res_no_ic)
            while len(lt["future_paired_w"]) < min(len(lt["future_low_res"]), len(lt["future_high_res"])):
                idx = len(lt["future_paired_w"])
                lt["future_paired_w"].append(sgn * (lt["future_high_res"][idx] - lt["future_low_res"][idx]))

            mid_d = 0.5 * (rule["delta"][0] + rule["delta"][1])
            pred_mid = rule["slope"] * obs[t] + rule["intercept"] + mid_d
            z_step = (1.0 if side == 1 else -1.0) * sgn * (nxt[t] - pred_mid)
            lt["future_signed_z"].append(z_step)
            lt["future_errs"].append(round(err_alt, 6))
            lt["future_base_errs"].append(round(err_base, 6))

            hit = (err_alt <= self.PROSPECTIVE_ABS_ERR_MAX) and (err_alt <= self.PROSPECTIVE_OPP_RATIO * max(err_opp, 1e-6))
            if hit:
                lt["future_hits"] += 1
                lt["future_sides"] = sorted(set(lt["future_sides"] + [side]))
            else:
                lt["future_misses"] += 1

            e_val_t = group_invariant_t_evalue(lt["future_signed_z"], tau=self.EPROCESS_TAU)
            e_val_np = delapena_nonparam_evalue(lt["future_signed_z"], scale=0.5 * abs(rule["delta"][1] - rule["delta"][0]))
            comparisons.append({
                "key": key,
                "is_revision": False,
                "side": side,
                "err_alt": round(err_alt, 6),
                "e_val_t": round(e_val_t, 4),
                "e_val_delapena": round(e_val_np, 4),
                "threshold": round(lt["threshold"], 2),
                "confirmed": hit,
            })

            if lt["future_misses"] >= 4 and lt["future_hits"] < lt["future_misses"] and e_val_t < 2.0:
                lt["abandoned"] = True
                continue

            pair_ok = len(lt["future_paired_w"]) >= 1 and _median(lt["future_paired_w"]) > 0.25
            if (
                lt["future_sides"] == [0, 1]
                and pair_ok
                and len(lt["future_signed_z"]) >= 4
                and e_val_t >= lt["threshold"]
                and _median(lt["future_errs"]) < 0.055
            ):
                rival_better = any(
                    ok != key and olt["claim"] == claim and not olt["abandoned"]
                    and group_invariant_t_evalue(olt["future_signed_z"], tau=self.EPROCESS_TAU) > e_val_t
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
                        "revision_kind": "DISCOVERY_EPROCESS",
                        "approval_e_val_t": round(e_val_t, 4),
                        "approval_e_val_delapena": round(e_val_np, 4),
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
                        "e_val_t": round(e_val_t, 4),
                        "rule": new_entry,
                    })
                    self.question_cooldown.clear()
                    self.scope_attempts.clear()

        # --- 3. H2 Prospective Revision Competition ---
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

                if rk == "PARAMETRIC":
                    if both_sides and n_ok >= 3 and acc >= 0.72 and med_e < 0.045 and fit_mse < 0.050 and post_n >= 5:
                        eligible.append((-fit_mse - med_e + 0.015, n_ok, cand))
                elif rk == "STRUCTURAL_SENSOR":
                    if both_sides and n_ok >= 3 and acc >= 0.72 and med_e < 0.050 and fit_mse < 0.055 and post_n >= 7:
                        eligible.append((-fit_mse - med_e, n_ok, cand))
                else:
                    sides_or_streak = (both_sides and n_ok >= 3) or (len(rec_ok) >= 4 and sum(rec_ok[-4:]) == 4)
                    if sides_or_streak and acc >= 0.72 and med_e < 0.050 and fit_mse < 0.055 and post_n >= 6:
                        eligible.append((-fit_mse - med_e + 0.012, n_ok, cand))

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
            if rule.get("status", "ACTIVE") == "RETRACTED":
                continue
            rules_by_action[rule["action"]].append((
                rule["target"], rule["sensor"], rule["cut"],
                rule["delta"][0], rule["delta"][1], rule["slope"], rule["intercept"],
            ))
        n_act, w = self.actions, self.width

        def rollout(state: List[float], rem: int) -> Tuple[float, int]:
            best_score, best_act = -1e9, 0
            for a in range(n_act):
                pa = params[a]
                nxt = [pa[j][0] * state[j] + pa[j][1] for j in range(w)]
                for tgt, sens, cut, d0, d1, sl, ic in rules_by_action[a]:
                    nxt[tgt] = sl * state[tgt] + ic + (d1 if state[sens] >= cut else d0)
                imm = desired_sign * nxt[target_sensor]
                val = imm if rem == 1 else (0.25 * imm + 0.95 * rollout(nxt, rem - 1)[0])
                if val > best_score:
                    best_score, best_act = val, a
            return best_score, best_act

        return rollout(o, depth)[1]


def deliver_question_v6(
    arm: str,
    prep: Dict[str, Any],
    step: int,
    width: int,
    actions: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    sel = prep["selected"]
    qs = prep["questions"]
    if arm in ("B", "E", "F", "G", "H", "I"):
        return None, "NO_QUESTION_ARM"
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
            "competing_hypotheses": [
                {"id": "ext_h0", "kind": "linear_baseline", "action": a, "target": t, "slope": 0.85, "intercept": 0.0},
                {"id": "ext_h1", "kind": "scope_probe", "action": a, "target": t, "sensor": s, "cut": 0.0,
                 "target_side": side, "probe_magnitude": 0.55, "slope": 0.85, "intercept": 0.0},
            ],
        }, "EXTERNAL_FIXED"
    if sel is None:
        return None, "NO_CORE_QUESTION"
    if arm in ("A", "A_NO_STEER", "A_REUSE_BLOCK_ALL", "A_REUSE_BLOCK_STEER", "A_REUSE_REPLACE_WRONG", "A_PARAM_ONLY"):
        return sel, "CORE_SELECTED"
    if arm == "A_FORM":
        reordered = dict(reversed(list(sel.items())))
        reordered["competing_hypotheses"] = list(reversed(sel["competing_hypotheses"]))
        reordered["wording"] = "Semantic-preserving form permutation of the same competing hypotheses."
        return reordered, "FORM_PERTURBED"
    if arm == "C1":
        alts = [q for q in qs if q["id"] != sel["id"] and q["target_action"] != sel["target_action"]]
        if not alts:
            alts = [q for q in qs if q["id"] != sel["id"]]
        if not alts:
            return None, "NO_VALID_ALT_QUESTION"
        swapped = copy.deepcopy(alts[0])
        swapped["source"] = SOURCE_SWAP
        swapped["parent_selected_id"] = sel["id"]
        return swapped, "VALID_SWAP_DELIVERED"
    if arm == "C2":
        pert = copy.deepcopy(sel)
        pert["source"] = SOURCE_HYP_PERTURBED
        pert["parent_selected_id"] = sel["id"]
        new_hyps = copy.deepcopy(pert["competing_hypotheses"])
        for h in new_hyps:
            if h.get("kind") == "threshold_split":
                h["sensor"] = (h["sensor"] + 1) % width
                if h["sensor"] == pert["target_sensor"]:
                    h["sensor"] = (h["sensor"] + 1) % width
                h["cut"] = round(-h["cut"] + (0.55 if h["cut"] <= 0 else -0.55), 6)
                h["delta"] = [h["delta"][1], h["delta"][0]]
            elif h.get("kind") == "scope_probe":
                h["sensor"] = (h["sensor"] + 1) % width
                if h["sensor"] == pert["target_sensor"]:
                    h["sensor"] = (h["sensor"] + 1) % width
                h["target_side"] = 1 - h["target_side"]
                h["cut"] = round(-h["cut"], 6)
        pert["competing_hypotheses"] = new_hyps
        return pert, "PURE_HYP_CONTENT_PERTURBED"
    raise ValueError(f"unknown arm: {arm}")
