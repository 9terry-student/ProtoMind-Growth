"""Phase B-1 (H1): Empirical comparison of 5 False-Knowledge Control mechanisms.

Compares on identical fresh v6 dev worlds (40 NullNoiseWorlds + 16 ProceduralInquiryWorlds,
completely disjoint from all v5 dev/confirmation seeds):
  M1: v5_baseline (exploratory 4-fold CV + sliding 3 prospective hits)
  M2: bonferroni_F (exploratory Bonferroni F-test across 180 triples + v5 prospective)
  M3: locked_prospective_split (freeze H at t_lock, strictly future 4+ hits on both sides)
  M4a: eprocess_t_spending (locked H + strictly future group-invariant t-test e-process
       with per-world alpha-spending sum alpha_k = 0.01)
  M4b: eprocess_delapena_nonparam (locked H + distribution-free de la Pena self-normalized
       supermartingale with alpha-spending)
  M5: eprocess_t_plus_null_abstain (M4a + explicit null-world epistemic abstention)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.core_v5 import (  # noqa: E402
    SelfInquiryCoreV5,
    _best_threshold_split,
    _mean,
    _stratified_kfold_cv,
    deliver_question_for_arm,
    predict_hypothesis,
    predict_opposite_side,
)
from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402


def group_invariant_t_evalue(xs: Sequence[float], tau: float = 1.5) -> float:
    """Always-valid one-sided right-Haar group-invariant t-test e-value (Perez-Ortiz et al. 2024).

    Valid under H0: xs ~ N(0, sigma^2) for arbitrary unknown sigma > 0 under optional stopping.
    Requires n >= 2. Returns 0.0 if sample mean <= 0 (one-sided directional bet).
    """
    n = len(xs)
    if n < 2:
        return 1.0
    m = _mean(xs)
    if m <= 0.0:
        return 0.0
    ss = sum((x - m) ** 2 for x in xs)
    # Guard against numerical zero variance on noiseless deterministic worlds
    var = max(ss / (n - 1), 1e-8)
    t_sq = (m * m) / (var / n)
    # Exact two-sided group-invariant Bayes factor for delta = mu/sigma ~ N(0, tau^2);
    # since mean > 0 and H0 is symmetric around 0, one-sided directional e-value <= 2 * BF_two_sided
    # (we use conservative 1.0x BF_two_sided, which is strictly <= 2x and always valid).
    df = n - 1
    num = 1.0 + t_sq / df
    den = 1.0 + t_sq / (df * (1.0 + n * tau * tau))
    log_bf = -0.5 * math.log(1.0 + n * tau * tau) + 0.5 * n * math.log(num / den)
    return math.exp(min(log_bf, 50.0))


def delapena_nonparam_evalue(xs: Sequence[float], scale: float) -> float:
    """100% distribution-free self-normalized supermartingale (de la Pena 1999).

    For ANY conditionally symmetric zero-mean noise (arbitrary variance/tails) and
    predictable lambda > 0: E[exp(lambda * S - 0.5 * lambda^2 * V)] <= 1.
    Uses a fixed discrete mixture over 3 predictable scales so no single lambda is brittle.
    """
    if not xs:
        return 1.0
    s_sum = sum(xs)
    v_sum = sum(x * x for x in xs)
    base_lam = 1.0 / max(abs(scale), 0.15)
    vals = []
    for mult in (0.5, 1.0, 2.0):
        lam = base_lam * mult
        expo = min(50.0, lam * s_sum - 0.5 * (lam * lam) * v_sum)
        vals.append(math.exp(expo))
    return _mean(vals)


class H1ProbeCore(SelfInquiryCoreV5):
    """Subclass of v5 overriding ONLY the candidate approval gate to compare M1..M5 fairly."""

    def __init__(self, width: int, actions: int, method: str, alpha_world: float = 0.01) -> None:
        super().__init__(width, actions)
        self.method = method
        self.alpha_world = alpha_world
        self.locked_tests: Dict[str, Dict[str, Any]] = {}  # key -> locked confirmatory state
        self.tests_allocated = 0
        self.null_abstain_active = False

    def _f_test_p(self, fit: Dict[str, Any], n: int) -> float:
        if n <= 3 or fit["sse"] <= 1e-12:
            return 0.0 if fit["r2"] > 0.5 else 1.0
        f_stat = ((fit["sse_base"] - fit["sse"]) / 1.0) / (fit["sse"] / (n - 2))
        return float(stats.f.sf(f_stat, 1, n - 2))

    def _build_candidates_and_questions(self, obs, step, state_sha, params):
        cands, qs, alea = super()._build_candidates_and_questions(obs, step, state_sha, params)

        # M2: filter discovery candidates by Bonferroni F-test across A * W * (W - 1) triples
        if self.method == "M2_bonferroni_F":
            m_tests = self.actions * self.width * (self.width - 1)
            alpha_bonf = self.alpha_world / m_tests
            keep_keys = set()
            filtered_cands = []
            for c in cands:
                if c.get("is_revision"):
                    filtered_cands.append(c)
                    keep_keys.add(c["key"])
                    continue
                a = c["rule"]["action"]
                t = c["rule"]["target"]
                s = c["rule"]["sensor"]
                rows = self._rows_for_action(a)
                sl, ic = params[a][t]
                res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
                fit = _best_threshold_split([x[s] for _, x, _ in rows], res, min_side=2)
                if fit is not None and self._f_test_p(fit, len(rows)) < alpha_bonf:
                    filtered_cands.append(c)
                    keep_keys.add(c["key"])
            cands = filtered_cands
            qs = [
                q for q in qs
                if q["trigger_type"] in ("SCOPE_LIMIT", "COUNTEREXAMPLE_REFUTATION")
                or q.get("candidate_key", "").startswith("EARLY:")
                or q.get("candidate_key") in keep_keys
            ]

        # M3 / M4a / M4b / M5: lock candidate rule at first exploratory passage!
        if self.method in ("M3_locked_split", "M4a_t_eprocess", "M4b_delapena_nonparam", "M5_t_eprocess_abstain"):
            for c in cands:
                if c.get("is_revision"):
                    continue
                key = c["key"]
                if key not in self.locked_tests:
                    # Extra exploratory cleanliness before spending an alpha_k slice
                    if c.get("cv_r2", 0.0) >= 0.45 and c.get("snr", 0.0) >= 5.0:
                        self.tests_allocated += 1
                        k = self.tests_allocated
                        # Basel alpha-spending: sum_{k=1}^inf 6 / (pi^2 * k^2) = 1
                        alpha_k = self.alpha_world * (6.0 / (math.pi * math.pi * k * k))
                        self.locked_tests[key] = {
                            "rule": copy.deepcopy(c["rule"]),
                            "claim": c["claim"],
                            "locked_at_step": step,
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
                # Replace candidate rule with its LOCKED frozen rule for strictly independent prospective eval!
                if key in self.locked_tests and not self.locked_tests[key]["abandoned"]:
                    c["rule"] = copy.deepcopy(self.locked_tests[key]["rule"])

        # M5: Null-world epistemic abstention (stop generating useless SCOPE_LIMIT when all actions
        # are either aleatoric noise or already covered with zero unexplained variance)
        if self.method == "M5_t_eprocess_abstain":
            # Tighter dynamic aleatoric detection at n >= 8 with high variance and low CV
            extra_alea = set(alea)
            for a in range(self.actions):
                if any(r["action"] == a for r in self.knowledge.values()):
                    continue
                rows = self._rows_for_action(a)
                if len(rows) >= 8:
                    max_var = 0.0
                    best_cv = -1.0
                    for t in range(self.width):
                        sl, ic = params[a][t]
                        res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
                        v = _mean([(r - _mean(res)) ** 2 for r in res])
                        max_var = max(max_var, v)
                        if v >= 0.08:
                            for s in range(self.width):
                                if s != t:
                                    cv, ok = _stratified_kfold_cv([x[s] for _, x, _ in rows], res)
                                    if ok and cv > best_cv:
                                        best_cv = cv
                    if max_var >= 0.12 and best_cv < 0.20:
                        extra_alea.add(a)
            alea = extra_alea
            # Drop SCOPE_LIMIT questions on aleatoric actions AND drop abandoned locked tests
            qs = [
                q for q in qs
                if not (q["trigger_type"] == "SCOPE_LIMIT" and q["target_action"] in alea)
                and not (q.get("candidate_key") in self.locked_tests and self.locked_tests[q["candidate_key"]]["abandoned"])
                and not (q["trigger_type"] == "UNEXPLAINED_STRUCTURE" and q["target_action"] in alea)
            ]

        return cands, qs, alea

    def observe(self, next_obs):
        if self.method in ("M1_v5_baseline", "M2_bonferroni_F"):
            return super().observe(next_obs)

        # For M3/M4a/M4b/M5: intercept discovery promotion and run strictly independent locked prospective test
        if self.pending is None:
            raise ValueError("observe called without pending action")
        nxt = self._validate_obs(next_obs)
        pend = self.pending
        self.pending = None

        rec = pend["receipt"]
        obs = rec["observation"]
        action = rec["action"]
        step = rec["step"]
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

        updates = []
        # Evaluate every active LOCKED test whose target action just executed (strictly future step > locked_at_step!)
        for key, lt in list(self.locked_tests.items()):
            if lt["abandoned"]:
                continue
            rule = lt["rule"]
            claim = lt["claim"]
            if claim in self.knowledge or rule["action"] != action or step <= lt["locked_at_step"]:
                continue
            t = rule["target"]
            s = rule["sensor"]
            side = 1 if obs[s] >= rule["cut"] else 0
            pred_alt = predict_hypothesis(rule, obs)
            pred_opp = predict_opposite_side(rule, obs)
            err_alt = (nxt[t] - pred_alt) ** 2
            err_opp = (nxt[t] - pred_opp) ** 2
            err_base = (nxt[t] - pred_base[t]) ** 2

            # Self-persistence residual (intercept cancels out in paired-side contrast!)
            res_no_ic = nxt[t] - rule["slope"] * obs[t]
            sgn = 1.0 if (rule["delta"][1] - rule["delta"][0]) >= 0 else -1.0
            if side == 0:
                lt["future_low_res"].append(res_no_ic)
            else:
                lt["future_high_res"].append(res_no_ic)
            # Form strictly independent future paired contrasts (1-to-1 unmatched pairing)
            n_pairs = min(len(lt["future_low_res"]), len(lt["future_high_res"]))
            while len(lt["future_paired_w"]) < n_pairs:
                idx = len(lt["future_paired_w"])
                w_val = sgn * (lt["future_high_res"][idx] - lt["future_low_res"][idx])
                lt["future_paired_w"].append(w_val)

            # Per-step directional contrast relative to locked midpoint
            mid_delta = 0.5 * (rule["delta"][0] + rule["delta"][1])
            pred_mid = rule["slope"] * obs[t] + rule["intercept"] + mid_delta
            z_step = (1.0 if side == 1 else -1.0) * sgn * (nxt[t] - pred_mid)
            lt["future_signed_z"].append(z_step)

            lt["future_errs"].append(err_alt)
            lt["future_base_errs"].append(err_base)
            hit = (err_alt <= 0.055) and (err_alt <= 0.25 * max(err_opp, 1e-6))
            if hit:
                lt["future_hits"] += 1
                lt["future_sides"] = sorted(set(lt["future_sides"] + [side]))
            else:
                lt["future_misses"] += 1

            # Early futility abandonment: if locked rule misses >= 3 times with < 50% hit rate, abandon cleanly
            total_f = lt["future_hits"] + lt["future_misses"]
            if lt["future_misses"] >= 3 and lt["future_hits"] < lt["future_misses"]:
                lt["abandoned"] = True
                continue

            # Promotion criterion by method
            promote = False
            both_sides = lt["future_sides"] == [0, 1]
            mean_e = _mean(lt["future_errs"])
            mean_b = _mean(lt["future_base_errs"])
            if self.method == "M3_locked_split":
                promote = (
                    both_sides
                    and lt["future_hits"] >= 4
                    and (lt["future_hits"] / max(1, total_f)) >= 0.80
                    and mean_e < 0.045
                    and mean_e < 0.40 * max(mean_b, 1e-6)
                )
            elif self.method in ("M4a_t_eprocess", "M5_t_eprocess_abstain"):
                # Group-invariant always-valid t-test e-value on strictly future directional contrasts
                # PLUS paired-side confirmation so both sides are genuinely verified!
                e_val = group_invariant_t_evalue(lt["future_signed_z"], tau=1.5)
                pair_ok = len(lt["future_paired_w"]) >= 2 and all(w > 0.25 for w in lt["future_paired_w"])
                promote = (
                    both_sides
                    and pair_ok
                    and len(lt["future_signed_z"]) >= 4
                    and e_val >= lt["threshold"]
                    and mean_e < 0.05
                    and mean_e < 0.42 * max(mean_b, 1e-6)
                )
            elif self.method == "M4b_delapena_nonparam":
                gap_lock = 0.5 * abs(rule["delta"][1] - rule["delta"][0])
                e_val = delapena_nonparam_evalue(lt["future_signed_z"], scale=gap_lock)
                pair_ok = len(lt["future_paired_w"]) >= 2 and all(w > 0.25 for w in lt["future_paired_w"])
                promote = (
                    both_sides
                    and pair_ok
                    and len(lt["future_signed_z"]) >= 4
                    and e_val >= lt["threshold"]
                    and mean_e < 0.05
                    and mean_e < 0.42 * max(mean_b, 1e-6)
                )

            if promote and claim not in self.knowledge:
                self.revision += 1
                self.knowledge[claim] = {
                    **rule,
                    "claim": claim,
                    "revision": self.revision,
                    "status": "ACTIVE",
                    "counterexamples": [],
                    "recent_flags": [],
                }
                updates.append({"event": "PROMOTED", "claim": claim, "revision": self.revision})
                self.question_cooldown.clear()
                self.scope_attempts.clear()

        self.samples.append([step, obs, action, nxt])
        return {"step": step, "updates": updates}


def _eval_method(method: str) -> Dict[str, Any]:
    null_seeds = [861000 + i * 13 for i in range(40)]
    real_seeds = [862000 + i * 17 for i in range(16)]

    # 1. NullNoiseWorld FPR & useless question count
    null_fp_worlds = 0
    null_fp_rules = 0
    null_q_counts = []
    null_locked = []
    for seed in null_seeds:
        w = NullNoiseWorld(seed)
        c = H1ProbeCore(w.WIDTH, w.ACTIONS, method=method, alpha_world=0.01)
        obs = w.reset()
        q_cnt = 0
        for s in range(100):
            if s > 0 and s % 10 == 0:
                obs = w.reset()
            prep = c.prepare(obs, step=s, generate=True)
            if prep["selected"] is not None:
                q_cnt += 1
            eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        null_q_counts.append(q_cnt)
        null_locked.append(c.tests_allocated)
        if c.knowledge:
            null_fp_worlds += 1
            null_fp_rules += len(c.knowledge)

    # 2. ProceduralInquiryWorld TPR (Law 1 & Law 2 exact discovery & heldout MSE)
    l1_hits, l2_hits, both_hits, fp_real, mses = 0, 0, 0, 0, []
    for seed in real_seeds:
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        c = H1ProbeCore(w.WIDTH, w.ACTIONS, method=method, alpha_world=0.01)
        rng = random.Random(seed ^ 0x3333)
        obs = w.reset(unbiased=False)
        for s in range(110):
            if s > 0 and s % 10 == 0:
                obs = w.reset(unbiased=False)
            prep = c.prepare(obs, step=s, generate=True)
            eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=rng.randrange(w.ACTIONS), effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        # Heldout MSE on law1 and law2
        heldout = w.generate_heldout_eval_set(n_states=32)
        params = c._fit_baseline_table()
        law_errs = []
        for o0, a0, y0 in heldout:
            pr = c.predict(o0, _baseline_params=params)["routed"][a0]
            if a0 == w.law1.action:
                law_errs.append((y0[w.law1.target] - pr[w.law1.target]) ** 2)
            elif a0 == w.law2.action:
                law_errs.append((y0[w.law2.target] - pr[w.law2.target]) ** 2)
        mses.append(_mean(law_errs))
        c1 = f"{w.law1.action}:{w.law1.target}"
        c2 = f"{w.law2.action}:{w.law2.target}"
        ok1 = c1 in c.knowledge and c.knowledge[c1]["sensor"] == w.law1.sensor and abs(c.knowledge[c1]["cut"] - w.law1.cut) <= 0.38
        ok2 = c2 in c.knowledge and c.knowledge[c2]["sensor"] == w.law2.sensor and abs(c.knowledge[c2]["cut"] - w.law2.cut) <= 0.38
        l1_hits += int(ok1)
        l2_hits += int(ok2)
        both_hits += int(ok1 and ok2)
        valid_claims = {c1, c2, f"{w.act_aux}:{w.s_distractor}", f"{w.act_aux}:{w.s_aux}"}
        fp_real += sum(1 for k in c.knowledge if k not in valid_claims)

    return {
        "method": method,
        "null_n": len(null_seeds),
        "null_fp_worlds": null_fp_worlds,
        "null_world_fpr": round(null_fp_worlds / len(null_seeds), 4),
        "null_fp_rules": null_fp_rules,
        "null_mean_questions": round(_mean(null_q_counts), 2),
        "null_mean_locked_tests": round(_mean(null_locked), 2),
        "real_n": len(real_seeds),
        "real_law1_rate": round(l1_hits / len(real_seeds), 4),
        "real_law2_rate": round(l2_hits / len(real_seeds), 4),
        "real_both_rate": round(both_hits / len(real_seeds), 4),
        "real_laws_mse": round(_mean(mses), 5),
        "real_fp_total": fp_real,
    }


if __name__ == "__main__":
    methods = [
        "M1_v5_baseline",
        "M2_bonferroni_F",
        "M3_locked_split",
        "M4a_t_eprocess",
        "M4b_delapena_nonparam",
        "M5_t_eprocess_abstain",
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_eval_method, methods))
    out = {"schema": "pm_p18_v6_exp_b1_h1_fpr_control_v1", "results": results}
    art = REPO_ROOT / "p18_v6/artifacts/exp_b1_h1_fpr_control.json"
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    hdr = f"{'METHOD':24s} | {'NullFP':>7s} | {'NullFPR':>7s} | {'NullQ':>6s} | {'L1':>5s} | {'L2':>5s} | {'Both':>5s} | {'LawMSE':>7s} | {'RealFP':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r['method']:24s} | {r['null_fp_worlds']:2d}/{r['null_n']:2d}  | {r['null_world_fpr']:7.4f} | "
            f"{r['null_mean_questions']:6.1f} | {r['real_law1_rate']:5.2f} | {r['real_law2_rate']:5.2f} | "
            f"{r['real_both_rate']:5.2f} | {r['real_laws_mse']:7.4f} | {r['real_fp_total']:6d}"
        )
