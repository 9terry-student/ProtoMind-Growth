"""Phase B-1: H1 Safe Discovery Yield vs Standard & Adversarial Null FPR Pareto Ablation.

Compares 4 confirmation mechanisms on fresh dev seeds (921000.., 922000.., 923000.., 100% disjoint
from all v5, v6, and Phase A seeds):
  - C0_v6_3_signed_z         : Untouched core_v6_3 (signed_z e-process).
  - C1_paired_w_t_alpha001   : Matched-time paired W_k + joint OLS + both-side residual check +
                               group-invariant t-eprocess (K>=4 pairs, tau=6.0, K_max=8, alpha=0.01).
  - C2_paired_w_t_alpha005   : Same paired W_k with alpha_world=0.05 (threshold=160, allows K>=3 pairs
                               at tau=8.0) -> maps speed vs FPR Pareto point.
  - C3_paired_w_delapena_np  : Pure distribution-free symmetry e-process (de la Pena / bounded
                               symmetry martingale on W_k, alpha_world=0.01, no normality assumption).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
from math import exp, log
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402
from p18_v6.core_v6_3 import (  # noqa: E402
    SelfInquiryCoreV6,
    _best_threshold_split,
    _mean,
    _median,
    deliver_question_v6,
    group_invariant_t_evalue,
    predict_hypothesis,
    predict_opposite_side,
)
from p18_v6.runner_v6 import _evaluate_heldout  # noqa: E402
from p18_v7.adversarial_nulls import ADVERSARIAL_REGIMES, AdversarialNullWorld  # noqa: E402

ART_DIR = REPO_ROOT / "p18_v7/artifacts"


def fit_joint_ols_threshold(
    rows: Sequence[Tuple[int, List[float], List[float]]],
    target: int,
    sensor: int,
    cut: float,
) -> Tuple[float, float, List[float]]:
    """Joint within-group OLS: y_t = slope * x_t + c_0 * I(x_s < cut) + c_1 * I(x_s >= cut).

    Eliminates omitted-variable slope bias when x_t and x_s are correlated!
    Returns (slope, intercept=0.0, [c_0, c_1]).
    """
    g0 = [(x[target], y[target]) for _, x, y in rows if x[sensor] < cut]
    g1 = [(x[target], y[target]) for _, x, y in rows if x[sensor] >= cut]
    if len(g0) < 1 or len(g1) < 1:
        xs = [x[target] for _, x, _ in rows]
        ys = [y[target] for _, _, y in rows]
        mx, my = _mean(xs), _mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sl = max(-2.0, min(2.5, (sxy + 0.01 * 0.85 * sxx) / (sxx * 1.01))) if sxx > 1e-6 else 0.85
        ic = my - sl * mx
        return round(sl, 6), round(ic, 6), [0.0, 0.0]

    mx0, my0 = _mean([p[0] for p in g0]), _mean([p[1] for p in g0])
    mx1, my1 = _mean([p[0] for p in g1]), _mean([p[1] for p in g1])
    sxx = sum((x - mx0) ** 2 for x, _ in g0) + sum((x - mx1) ** 2 for x, _ in g1)
    sxy = sum((x - mx0) * (y - my0) for x, y in g0) + sum((x - mx1) * (y - my1) for x, y in g1)
    if sxx < 1e-6:
        sl = 0.85
    else:
        sl = (sxy + 0.01 * 0.85 * sxx) / (sxx * 1.01)
        sl = max(-2.0, min(2.5, sl))
    c0 = my0 - sl * mx0
    c1 = my1 - sl * mx1
    mid = 0.5 * (c0 + c1)
    return round(sl, 6), round(mid, 6), [round(c0 - mid, 6), round(c1 - mid, 6)]


def symmetry_delapena_evalue(ws: Sequence[float], scale: float) -> float:
    """Distribution-free symmetry supermartingale e-value for conditionally symmetric W_k."""
    if not ws:
        return 1.0
    s_sum = sum(ws)
    v_sum = sum(w * w for w in ws)
    base = 1.0 / max(abs(scale), 0.15)
    vals = []
    for mult in (0.4, 0.8, 1.4, 2.2):
        lam = base * mult
        vals.append(exp(min(50.0, lam * s_sum - 0.5 * (lam * lam) * v_sum)))
    return _mean(vals)


class PairedEProcessProbeCore(SelfInquiryCoreV6):
    """Minimal H1 probe subclass testing paired-W confirmation variants with joint OLS."""

    def __init__(self, width: int, actions: int, *, variant: str) -> None:
        alpha = 0.05 if variant == "C2_paired_w_t_alpha005" else 0.01
        super().__init__(width, actions, alpha_world=alpha)
        self.variant = variant
        self.K_MAX_CONFIRMATORY = 8
        self.EPROCESS_TAU = 8.0 if variant == "C2_paired_w_t_alpha005" else 6.0
        self.MIN_PAIRS = 3 if variant == "C2_paired_w_t_alpha005" else 4
        self.MAX_PAIR_STEP_GAP = 24
        self.MIN_SAMPLES_DISCOVERY = 6

    def _fit_baseline_table(self) -> List[List[Tuple[float, float]]]:
        # Remove artificial [0.35, 1.15] slope clamp so smooth linear worlds (e.g. slope=1.25) fit cleanly!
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
                    n = len(xs)
                    mx, my = _mean(xs), _mean(ys)
                    if n < 3:
                        row_params.append((1.0, round(my - mx, 6)))
                    else:
                        sxx = sum((x - mx) ** 2 for x in xs)
                        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                        if sxx < 1e-6:
                            row_params.append((1.0, round(my - mx, 6)))
                        else:
                            sl = max(-2.0, min(2.5, (sxy + 0.01 * 0.85 * sxx) / (sxx * 1.01)))
                            row_params.append((round(sl, 6), round(my - sl * mx, 6)))
            table.append(row_params)
        return table

    def _refit_threshold_rule(self, action: int, target: int, sensor: int, fallback_rule: Dict[str, Any], min_step: int = -1) -> Dict[str, Any]:
        rows = self._rows_for_action(action, min_step=min_step)
        if len(rows) < 6:
            return copy.deepcopy(fallback_rule)
        sl_b, ic_b = self._fit_baseline_table()[action][target]
        res = [y[target] - (sl_b * x[target] + ic_b) for _, x, y in rows]
        xs = [x[sensor] for _, x, _ in rows]
        fit = _best_threshold_split(xs, res, min_side=2)
        if fit is None or fit["step_gap"] < 0.30:
            return copy.deepcopy(fallback_rule)
        sl_j, ic_j, d_j = fit_joint_ols_threshold(rows, target, sensor, fit["cut"])
        old_sign = fallback_rule["delta"][1] - fallback_rule["delta"][0]
        new_sign = d_j[1] - d_j[0]
        if old_sign * new_sign <= 0:
            return copy.deepcopy(fallback_rule)
        out = copy.deepcopy(fallback_rule)
        out["slope"] = sl_j
        out["intercept"] = ic_j
        out["cut"] = fit["cut"]
        out["delta"] = d_j
        return out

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
        pred_routed = rec["predictions"]["routed"][action]
        step_mse = _mean([(nxt[j] - pred_routed[j]) ** 2 for j in range(self.width)])
        self.action_error_history[action].append(round(step_mse, 6))

        eff = pend["effective"]
        if eff is not None and eff.get("target_action") == action and eff.get("trigger_type") == "SCOPE_LIMIT":
            for h in eff.get("competing_hypotheses", []):
                if h.get("kind") == "scope_probe":
                    side = 1 if obs[h["sensor"]] >= h["cut"] else 0
                    if side == h["target_side"]:
                        sk = f"{action}:{h['sensor']}"
                        self.scope_probed[sk] = sorted(set(self.scope_probed.get(sk, []) + [side]))

        # Matched-time PAIRED W_k e-process confirmation!
        promoted_claims = set()
        updates = []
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

            # Upgrade locked slope on first lock if still from baseline
            if "joint_upgraded" not in lt:
                rows_lock = self._rows_for_action(action)
                if len(rows_lock) >= 5:
                    sl_j, ic_j, d_j = fit_joint_ols_threshold(rows_lock, t, s, rule["cut"])
                    if (d_j[1] - d_j[0]) * (rule["delta"][1] - rule["delta"][0]) > 0:
                        rule["slope"], rule["intercept"], rule["delta"] = sl_j, ic_j, d_j
                lt["joint_upgraded"] = True
                lt.setdefault("lo_queue", [])
                lt.setdefault("hi_queue", [])
                lt.setdefault("lo_errs", [])
                lt.setdefault("hi_errs", [])

            side = 1 if obs[s] >= rule["cut"] else 0
            err_alt = (nxt[t] - predict_hypothesis(rule, obs)) ** 2
            err_opp = (nxt[t] - predict_opposite_side(rule, obs)) ** 2
            res_no_ic = nxt[t] - rule["slope"] * obs[t]
            sgn = 1.0 if (rule["delta"][1] - rule["delta"][0]) >= 0 else -1.0

            (lt["future_low_res"] if side == 0 else lt["future_high_res"]).append(res_no_ic)
            (lt["lo_errs"] if side == 0 else lt["hi_errs"]).append(err_alt)
            (lt["lo_queue"] if side == 0 else lt["hi_queue"]).append((step, res_no_ic))

            # Matched-time pairing: pair earliest compatible (lo, hi) within MAX_PAIR_STEP_GAP!
            while lt["lo_queue"] and lt["hi_queue"]:
                st_lo, r_lo = lt["lo_queue"][0]
                st_hi, r_hi = lt["hi_queue"][0]
                if abs(st_hi - st_lo) <= self.MAX_PAIR_STEP_GAP:
                    lt["lo_queue"].pop(0)
                    lt["hi_queue"].pop(0)
                    lt["future_paired_w"].append(sgn * (r_hi - r_lo))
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
            if self.variant == "C3_paired_w_delapena_np":
                e_val = symmetry_delapena_evalue(ws, scale=abs(rule["delta"][1] - rule["delta"][0]))
            else:
                e_val = group_invariant_t_evalue(ws, tau=self.EPROCESS_TAU)

            if lt["future_misses"] >= 4 and lt["future_hits"] < lt["future_misses"] and e_val < 2.0:
                lt["abandoned"] = True
                continue

            # Both-side residual tightness check defeats ADV_HETEROSCEDASTIC (where one side has sigma=0.85)!
            both_sides_tight = (
                len(lt["lo_errs"]) >= 2
                and len(lt["hi_errs"]) >= 2
                and _median(lt["lo_errs"]) < 0.055
                and _median(lt["hi_errs"]) < 0.055
            )
            if (
                lt["future_sides"] == [0, 1]
                and both_sides_tight
                and len(ws) >= self.MIN_PAIRS
                and _median(ws) > 0.30
                and e_val >= lt["threshold"]
            ):
                self.samples.append([step, obs, action, nxt])
                refitted = self._refit_threshold_rule(action, t, s, rule)
                self.samples.pop()
                self.revision += 1
                self.knowledge[claim] = {
                    **refitted,
                    "claim": claim,
                    "revision": self.revision,
                    "status": "ACTIVE",
                    "approval_e_val": round(e_val, 4),
                    "approval_n_pairs": len(ws),
                    "counterexamples": [],
                    "recent_flags": [],
                }
                promoted_claims.add(claim)
                updates.append({"event": "PROMOTED", "claim": claim})
                self.question_cooldown.clear()
                self.scope_attempts.clear()

        self.samples.append([step, obs, action, nxt])
        return {"step": step, "updates": updates}


def _eval_one_variant(args: Tuple[str, List[int], List[int], List[Tuple[str, int]]]) -> Dict[str, Any]:
    variant, real_seeds, null_seeds, adv_specs = args

    def make_core(w: int, a: int):
        if variant == "C0_v6_3_signed_z":
            return SelfInquiryCoreV6(w, a)
        return PairedEProcessProbeCore(w, a, variant=variant)

    # 1. Real worlds
    real_rows = []
    l1_steps, l2_steps = [], []
    for seed in real_seeds:
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        heldout = w.generate_heldout_eval_set(n_states=40)
        c = make_core(w.WIDTH, w.ACTIONS)
        obs = w.reset(unbiased=False)
        l1_s, l2_s = None, None
        c1_k = f"{w.law1.action}:{w.law1.target}"
        c2_k = f"{w.law2.action}:{w.law2.target}"
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
            obs = w.step(d["action"])
            c.observe(obs)
            if l1_s is None and c1_k in c.knowledge and c.knowledge[c1_k]["sensor"] == w.law1.sensor:
                l1_s = st
            if l2_s is None and c2_k in c.knowledge and c.knowledge[c2_k]["sensor"] == w.law2.sensor:
                l2_s = st
        ev = _evaluate_heldout(c, w, heldout)
        real_rows.append(ev)
        if l1_s is not None:
            l1_steps.append(l1_s)
        if l2_s is not None:
            l2_steps.append(l2_s)

    # 2. Standard NullNoiseWorld
    null_fp = 0
    null_qs = []
    for seed in null_seeds:
        w = NullNoiseWorld(seed)
        c = make_core(w.WIDTH, w.ACTIONS)
        obs = w.reset()
        q = 0
        for st in range(100):
            if st > 0 and st % 10 == 0:
                obs = w.reset()
            p = c.prepare(obs, step=st, generate=True)
            if p["selected"] is not None:
                q += 1
            e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
            obs = w.step(d["action"])
            c.observe(obs)
        if any(r.get("status", "ACTIVE") != "RETRACTED" for r in c.knowledge.values()):
            null_fp += 1
        null_qs.append(q)

    # 3. 6-Regime Adversarial Nulls
    adv_fp_by_reg: Dict[str, int] = {r: 0 for r in ADVERSARIAL_REGIMES}
    adv_tot_by_reg: Dict[str, int] = {r: 0 for r in ADVERSARIAL_REGIMES}
    for reg, seed in adv_specs:
        adv_tot_by_reg[reg] += 1
        w = AdversarialNullWorld(seed, reg)
        c = make_core(w.WIDTH, w.ACTIONS)
        obs = w.reset()
        for st in range(100):
            if st > 0 and st % 10 == 0:
                obs = w.reset()
            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=st % w.ACTIONS, effective=e)
            obs = w.step(d["action"])
            c.observe(obs)
        if any(r.get("status", "ACTIVE") != "RETRACTED" for r in c.knowledge.values()):
            adv_fp_by_reg[reg] += 1

    return {
        "variant": variant,
        "real_l1": round(mean(float(r["law1_discovered"]) for r in real_rows), 4),
        "real_l2": round(mean(float(r["law2_discovered"]) for r in real_rows), 4),
        "real_both": round(mean(float(r["exact_discovered_count"] == 2) for r in real_rows), 4),
        "safe_yield_ge1": round(mean(float(r["exact_discovered_count"] >= 1 and r["false_positive_count"] == 0) for r in real_rows), 4),
        "safe_yield_both": round(mean(float(r["exact_discovered_count"] == 2 and r["false_positive_count"] == 0) for r in real_rows), 4),
        "real_fp_mean": round(mean(r["false_positive_count"] for r in real_rows), 4),
        "real_law_mse": round(mean(r["laws_mean_mse"] for r in real_rows), 5),
        "mean_l1_step": round(mean(l1_steps), 1) if l1_steps else None,
        "mean_l2_step": round(mean(l2_steps), 1) if l2_steps else None,
        "std_null_fp": f"{null_fp}/{len(null_seeds)}",
        "std_null_fpr": round(null_fp / len(null_seeds), 4),
        "std_null_q": round(mean(null_qs), 2),
        "adv_null_fp_total": sum(adv_fp_by_reg.values()),
        "adv_null_total": len(adv_specs),
        "adv_null_by_regime": {r: f"{adv_fp_by_reg[r]}/{adv_tot_by_reg[r]}" for r in ADVERSARIAL_REGIMES},
    }


def main() -> None:
    t0 = time.perf_counter()
    real_seeds = [923001 + i * 19 for i in range(16)]
    null_seeds = [921001 + i * 13 for i in range(40)]
    adv_specs = [
        (reg, 922000 + r_idx * 500 + i * 7)
        for r_idx, reg in enumerate(ADVERSARIAL_REGIMES)
        for i in range(15)
    ]
    variants = (
        "C0_v6_3_signed_z",
        "C1_paired_w_t_alpha001",
        "C2_paired_w_t_alpha005",
        "C3_paired_w_delapena_np",
    )
    tasks = [(v, real_seeds, null_seeds, adv_specs) for v in variants]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_eval_one_variant, tasks))

    rep = {
        "schema": "pm_p18_v7_exp_b1_pareto_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "results": rows,
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "exp_b1_pareto_and_adversarial.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(f"=== EXP B-1 H1 PARETO & ADVERSARIAL NULLS ({rep['wall_seconds']}s) ===")
    for r in rows:
        print(
            f"{r['variant']:25s} | L1={r['real_l1']:.2f} L2={r['real_l2']:.2f} Both={r['real_both']:.2f} "
            f"SafeBoth={r['safe_yield_both']:.2f} MSE={r['real_law_mse']:.4f} RealFP={r['real_fp_mean']:.2f} "
            f"L1st={str(r['mean_l1_step']):>4s} L2st={str(r['mean_l2_step']):>4s} | "
            f"Null={r['std_null_fp']} Q={r['std_null_q']:4.1f} | AdvFP={r['adv_null_fp_total']}/{r['adv_null_total']} {r['adv_null_by_regime']}"
        )


if __name__ == "__main__":
    main()
