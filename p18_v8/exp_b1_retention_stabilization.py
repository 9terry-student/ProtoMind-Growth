"""Phase B-1: Selective Refutation Stabilization & Phase-2 Revision Ablation (Fresh v8 Dev Seeds 951001..).

Compares 4 minimal stabilization candidates on 24 fresh dev worlds (8 INVERT, 8 CUTOFF, 8 SENSOR;
100% disjoint from all v5/v6/v7 dev and confirmation seeds):
  - M0_v7_2_baseline              : Untouched core_v7_2.
  - M1_margin_guard_008           : Simple boundary margin guard (|obs[s] - cut| >= 0.08 to flag CE).
  - M2_local_calib_plus_region_ce : Distinguishes narrow boundary-imprecision (in-place local
                                    CUT_CALIBRATION without discarding history or incrementing
                                    structural revision when full-history fit is clean) from genuine
                                    regime shifts (outside band or pooled conflict -> CONTESTED).
  - M3_M2_plus_p2_paired_gate     : M2 + Phase-2 paired-improvement prospective gate requiring
                                    demonstrated error reduction over old_rule before overwriting.

Measures per shift kind: recovery rate, revision latency, functional retention, semantic retention,
strict v7 retention, unnecessary revision rate, wrongful functional damage rate, and post-P2 goals.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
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

from p18_self_inquiry.worlds import ProceduralInquiryWorld  # noqa: E402
from p18_v7.core_v7_1 import _mean, _median, fit_joint_ols_threshold, predict_hypothesis, predict_opposite_side  # noqa: E402
from p18_v7.core_v7_2 import SelfInquiryCoreV7, deliver_question_v7  # noqa: E402
from p18_v7.runner_v7 import _evaluate_goal_reuse, _evaluate_heldout  # noqa: E402

ART_DIR = REPO_ROOT / "p18_v8/artifacts"


class StabilizedProbeCore(SelfInquiryCoreV7):
    """Minimal probe subclass testing M1, M2, M3 stabilization mechanisms cleanly."""

    def __init__(self, width: int, actions: int, *, mode: str) -> None:
        super().__init__(width, actions)
        self.stab_mode = mode
        self.local_calibrations = 0

    def _try_local_cut_calibration(self, claim: str, rule: Dict[str, Any], step: int, obs: List[float], action: int, nxt: List[float]) -> bool:
        """Test whether an error inside the narrow boundary band is explained by a cleaner cut
        on ALL accumulated rows of this law (no regime conflict -> local calibration, no CONTESTED!)."""
        win_start = self.revision_windows.get(claim, -1)
        rows = self._rows_for_action(action, min_step=win_start) + [(step, obs, nxt)]
        if len(rows) < 8:
            return False
        t, s = rule["target"], rule["sensor"]
        self.samples.append([step, obs, action, nxt])
        refitted = self._refit_threshold_rule(action, t, s, rule, min_step=win_start)
        self.samples.pop()
        # Must remain same sensor, same sign, cut shift <= 0.25, AND explain ALL rows cleanly (mean sq err < 0.030)!
        if abs(refitted["cut"] - rule["cut"]) > 0.25:
            return False
        errs = [(y[t] - predict_hypothesis(refitted, x)) ** 2 for _, x, y in rows]
        if _mean(errs) < 0.030 and max(errs[-3:]) < 0.10:
            rule["cut"] = refitted["cut"]
            rule["cut_bracket"] = refitted.get("cut_bracket", rule.get("cut_bracket"))
            rule["slope"] = refitted["slope"]
            rule["intercept"] = refitted["intercept"]
            rule["delta"] = refitted["delta"]
            self.local_calibrations += 1
            return True
        return False

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        if self.stab_mode == "M0_v7_2_baseline":
            return super().observe(next_obs)

        if self.pending is None:
            raise ValueError("observe called without pending action")
        nxt = self._validate_obs(next_obs)
        pend = self.pending
        obs = pend["receipt"]["observation"]
        action = pend["receipt"]["action"]
        step = pend["receipt"]["step"]
        policy = pend["policy"]

        # Pre-check active rules before delegating so we cleanly control CE flagging and P2 revision gate!
        if self.stab_mode == "M1_margin_guard_008":
            # Temporarily mask active rules when obs[s] is within 0.08 of rule['cut']
            saved_status = {}
            for claim, rule in self.knowledge.items():
                if rule["action"] == action and rule.get("status") == "ACTIVE":
                    if abs(obs[rule["sensor"]] - rule["cut"]) < 0.08:
                        saved_status[claim] = rule["status"]
                        rule["status"] = "RETRACTED"  # skip CE check on this boundary step
            out = super().observe(next_obs)
            for claim, st_old in saved_status.items():
                self.knowledge[claim]["status"] = st_old
            return out

        # M2 / M3: Selective boundary-imprecision calibration vs genuine regime-shift refutation!
        saved_status = {}
        for claim, rule in self.knowledge.items():
            if rule["action"] == action and rule.get("status") == "ACTIVE":
                t, s = rule["target"], rule["sensor"]
                err_r = (nxt[t] - predict_hypothesis(rule, obs)) ** 2
                if err_r > self.REFUTATION_ERR_THRESHOLD:
                    bracket = rule.get("cut_bracket")
                    in_narrow_band = abs(obs[s] - rule["cut"]) < 0.12
                    in_bracket = bool(bracket and (bracket[0] - 0.02) <= obs[s] <= (bracket[1] + 0.02) and (bracket[1] - bracket[0]) <= 0.30)
                    if in_narrow_band or in_bracket:
                        # Attempt local cut calibration on FULL history first!
                        if self._try_local_cut_calibration(claim, rule, step, obs, action, nxt):
                            # Explained cleanly by local cut refinement with ZERO regime conflict!
                            saved_status[claim] = "ACTIVE"
                            rule["status"] = "RETRACTED"  # skip false CE flagging on this step

        # Snapshot pre-observe knowledge for M3 paired-improvement Phase-2 gate
        pre_kb = copy.deepcopy(self.knowledge) if self.stab_mode == "M3_M2_plus_p2_paired_gate" else None
        pre_rev = self.revision

        out = super().observe(next_obs)

        for claim, st_old in saved_status.items():
            self.knowledge[claim]["status"] = st_old

        # M3 Phase-2 Paired-Improvement Gate: veto any REVISED update that did NOT demonstrate
        # substantial prospective error reduction over old_rule on post-contested receipts!
        if self.stab_mode == "M3_M2_plus_p2_paired_gate" and pre_kb is not None:
            for u in list(out["updates"]):
                if u["event"] == "REVISED":
                    claim = u["claim"]
                    ckey = u["candidate_key"]
                    b = self.receipts.get(ckey, {})
                    old_errs = b.get("old_errs", [])
                    new_errs = b.get("errs", [])
                    n_pairs = min(len(old_errs), len(new_errs))
                    if n_pairs < 3:
                        veto = True
                    else:
                        mean_gain = _mean(old_errs[-n_pairs:]) - _mean(new_errs[-n_pairs:])
                        strict_wins = sum(1 for oe, ne in zip(old_errs[-n_pairs:], new_errs[-n_pairs:]) if oe > ne + 0.12)
                        # Require genuine improvement over old_rule (prevents spurious overwrites!)
                        veto = not (mean_gain >= 0.16 and strict_wins >= 2)
                    if veto and claim in pre_kb:
                        self.knowledge[claim] = pre_kb[claim]
                        self.revision = pre_rev
                        out["updates"].remove(u)

        return out


def _eval_mode(args: Tuple[str, List[int]]) -> Dict[str, Any]:
    mode, seeds = args
    per_world = []
    for seed in seeds:
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        heldout_p1 = w.generate_heldout_eval_set(n_states=40)
        w2_ref = w.clone()
        w2_ref.trigger_regime_shift()
        heldout_p2 = w2_ref.generate_heldout_eval_set(n_states=40)
        goals_p2 = w2_ref.generate_goal_tasks(n_tasks=20)

        c = StabilizedProbeCore(w.WIDTH, w.ACTIONS, mode=mode)
        draw_rng = random.Random(seed ^ 0x2468ACE0)
        draws = [draw_rng.randrange(w.ACTIONS) for _ in range(175)]
        obs = w.reset(unbiased=False)
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=draws[st], effective=e)
            obs = w.step(d["action"])
            c.observe(obs)

        ev1 = _evaluate_heldout(c, w, heldout_p1)
        unaff_name = "law2" if w.shifted_law_name == "law1" else "law1"
        unaff_law = w.law2 if unaff_name == "law2" else w.law1
        unaff_claim = f"{unaff_law.action}:{unaff_law.target}"
        unaff_before = copy.deepcopy(c.knowledge.get(unaff_claim))
        unaff_was_known = ev1["laws"][unaff_name]["exact_discovered"]

        sh_name = w.shifted_law_name
        sh_law = w.law1 if sh_name == "law1" else w.law2
        sh_claim = f"{sh_law.action}:{sh_law.target}"

        w.trigger_regime_shift()
        obs = w.reset(unbiased=False)
        first_sh_rev_offset = None
        unaff_rev_count = 0
        for off in range(60):
            st = 115 + off
            if off > 0 and off % 10 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v7("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=draws[st], effective=e)
            obs = w.step(d["action"])
            u = c.observe(obs)
            for uu in u["updates"]:
                if uu["event"] == "REVISED":
                    if uu["claim"] == sh_claim and first_sh_rev_offset is None:
                        first_sh_rev_offset = off
                    elif uu["claim"] == unaff_claim:
                        unaff_rev_count += 1

        ev2 = _evaluate_heldout(c, w, heldout_p2)
        goal_p2 = _evaluate_goal_reuse(c, w2_ref, goals_p2)["ALLOW"]["success_rate"]
        unaff_after = c.knowledge.get(unaff_claim)
        func_ret = bool(unaff_was_known and ev2["laws"][unaff_name]["exact_discovered"])
        sem_ret = bool(
            unaff_was_known
            and unaff_after is not None
            and unaff_after.get("status", "ACTIVE") != "RETRACTED"
            and unaff_after["sensor"] == unaff_law.sensor
            and ((unaff_law.delta_high - unaff_law.delta_low) * (unaff_after["delta"][1] - unaff_after["delta"][0])) > 0
            and abs(unaff_after["cut"] - unaff_law.cut) <= 0.25
        )
        rev_changed = bool(unaff_before is not None and (unaff_after is None or unaff_before["revision"] != unaff_after["revision"]))
        strict_ret = bool(func_ret and not rev_changed)
        func_dmg = bool(unaff_was_known and not func_ret)

        per_world.append({
            "seed": seed,
            "shift_kind": w.shift_kind,
            "p1_safeboth": ev1["safe_yield_both"],
            "p1_mse": ev1["laws_mean_mse"],
            "p1_fp": ev1["false_positive_count"],
            "p2_sh_rec": ev2["laws"][sh_name]["exact_discovered"],
            "p2_sh_mse": ev2["laws"][sh_name]["mse_routed"],
            "p2_rev_latency": first_sh_rev_offset,
            "p2_goal_allow": goal_p2,
            "unaff_was_known": unaff_was_known,
            "func_ret": func_ret,
            "sem_ret": sem_ret,
            "strict_ret": strict_ret,
            "unnec_rev": bool(unaff_was_known and rev_changed),
            "func_dmg": func_dmg,
            "local_calibs": c.local_calibrations,
        })

    unaff_rows = [r for r in per_world if r["unaff_was_known"]]
    by_shift = {}
    for sk in ("SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"):
        sub = [r for r in per_world if r["shift_kind"] == sk]
        lats = [r["p2_rev_latency"] for r in sub if r["p2_rev_latency"] is not None]
        by_shift[sk] = {
            "n": len(sub),
            "recovery": round(mean(float(r["p2_sh_rec"]) for r in sub), 4),
            "post_mse": round(mean(r["p2_sh_mse"] for r in sub), 4),
            "mean_latency": round(mean(lats), 1) if lats else None,
        }

    return {
        "mode": mode,
        "n_worlds": len(per_world),
        "n_unaff_known": len(unaff_rows),
        "p1_safeboth": round(mean(float(r["p1_safeboth"]) for r in per_world), 4),
        "p1_mse": round(mean(r["p1_mse"] for r in per_world), 4),
        "p1_fp": round(mean(r["p1_fp"] for r in per_world), 4),
        "p2_rec": round(mean(float(r["p2_sh_rec"]) for r in per_world), 4),
        "p2_mse": round(mean(r["p2_sh_mse"] for r in per_world), 4),
        "p2_goal_allow": round(mean(r["p2_goal_allow"] for r in per_world), 4),
        "functional_retention": round(mean(float(r["func_ret"]) for r in unaff_rows), 4) if unaff_rows else None,
        "semantic_retention": round(mean(float(r["sem_ret"]) for r in unaff_rows), 4) if unaff_rows else None,
        "strict_v7_retention": round(mean(float(r["strict_ret"]) for r in unaff_rows), 4) if unaff_rows else None,
        "unnecessary_revision_rate": round(mean(float(r["unnec_rev"]) for r in unaff_rows), 4) if unaff_rows else None,
        "functional_damage_rate": round(mean(float(r["func_dmg"]) for r in unaff_rows), 4) if unaff_rows else None,
        "mean_local_calibs": round(mean(r["local_calibs"] for r in per_world), 2),
        "by_shift": by_shift,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Select 24 fresh balanced dev worlds (8 INVERT, 8 CUTOFF, 8 SENSOR) from 951001..
    by_sk: Dict[str, List[int]] = {"SHIFT_INVERT": [], "SHIFT_CUTOFF": [], "SHIFT_SENSOR": []}
    cand = 951001
    while any(len(v) < 8 for v in by_sk.values()):
        w = ProceduralInquiryWorld(cand, include_noise_trap=True, obs_noise_std=0.012)
        if len(by_sk[w.shift_kind]) < 8:
            by_sk[w.shift_kind].append(cand)
        cand += 13
    seeds = by_sk["SHIFT_INVERT"] + by_sk["SHIFT_CUTOFF"] + by_sk["SHIFT_SENSOR"]

    modes = (
        "M0_v7_2_baseline",
        "M1_margin_guard_008",
        "M2_local_calib_plus_region_ce",
        "M3_M2_plus_p2_paired_gate",
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_eval_mode, [(m, seeds) for m in modes]))

    rep = {
        "schema": "pm_p18_v8_exp_b1_stabilization_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "dev_seeds_balanced_24": seeds,
        "results": rows,
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "exp_b1_retention_stabilization.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(f"=== EXP B-1 SELECTIVE STABILIZATION ABLATION (24 balanced fresh dev worlds, {rep['wall_seconds']}s) ===")
    for r in rows:
        bs = r["by_shift"]
        print(
            f"{r['mode']:30s} | SafeB={r['p1_safeboth']:.2f} MSE={r['p1_mse']:.3f} | "
            f"FuncRet={r['functional_retention']:.3f} StrictRet={r['strict_v7_retention']:.3f} "
            f"UnnecRev={r['unnecessary_revision_rate']:.3f} Dmg={r['functional_damage_rate']:.3f} (cal={r['mean_local_calibs']}) | "
            f"P2Rec={r['p2_rec']:.2f} P2Goal={r['p2_goal_allow']:.2f} | "
            f"INV={bs['SHIFT_INVERT']['recovery']:.2f} CUT={bs['SHIFT_CUTOFF']['recovery']:.2f} SEN={bs['SHIFT_SENSOR']['recovery']:.2f}"
        )


if __name__ == "__main__":
    main()
