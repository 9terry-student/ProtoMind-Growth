"""Phase C (Pre-Confirmation Freeze) & Phase D (One-Shot Confirmation) for P18-M0.1.

Strictly disjoint fresh seeds in [8_000_000_000_000, 9_000_000_000_000):
  - Verified 0 overlap against ALL 2,584 prior confirmation seeds (v5, v6, v7, v8, v9, M0)
    AND all M0.1 development seeds (991001..999999).
  - Preserves frozen P18-M0 confirmation failure (11/12 PASS, G10 FAIL) untouched and records
    its exact SHA-256 digest in the freeze and confirmation artifacts.

Commands:
  python p18_m01_safety/confirmation_m01.py --freeze
  python p18_m01_safety/confirmation_m01.py --execute

CPU strictly capped at max_workers=2, 1 thread per worker.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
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

from scipy import stats  # noqa: E402

from p18_v9_e2.e2_world import E2_ADVERSARIAL_REGIMES, E2AdversarialNullWorld, E2World  # noqa: E402
from p18_m0_unified.core_unified import UnifiedInquiryCore  # noqa: E402
from p18_m0_unified.runner_m0 import (  # noqa: E402
    _eval_heldout_mse,
    _eval_phase3_goals_unified,
    _rule_matches_spec,
    audit_core_no_leakage,
)
from p18_m0_unified.worlds_m0 import (  # noqa: E402
    M0_INVARIANT_KINDS,
    M0_REAL_SHIFT_KINDS,
    M0_SHIFT_KINDS,
    M0_STRUCTURAL_SHIFT_KINDS,
    MixedRelationalWorld,
    canonical_digest,
)
from p18_m01_safety.core_m01 import EPISTEMIC_CAUSAL, M01_GATE_PRESETS, SafeUnifiedInquiryCore  # noqa: E402
from p18_m01_safety.core_worker_ipc_m01 import SubprocessCoreClientM01  # noqa: E402
from p18_m01_safety.hard_negatives_m01 import (  # noqa: E402
    HARD_NEGATIVE_KINDS,
    POSITIVE_CONTROL_KINDS,
    HardNegativeWorldM01,
    make_positive_control_world,
)

FREEZE_PATH = REPO_ROOT / "p18_m01_safety/artifacts/CONFIRMATION_FREEZE_M01.json"
RESULT_PATH = REPO_ROOT / "p18_m01_safety/artifacts/CONFIRMATION_RESULT_M01.json"
M0_FROZEN_RESULT_PATH = REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json"

SEED_LOW = 8_000_000_000_000
SEED_HIGH = 9_000_000_000_000

OTHER_ADV_NULL_REGIMES = tuple(r for r in E2_ADVERSARIAL_REGIMES if r != "ADV_SELECTION_BIAS")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_all_prior_confirmation_seeds() -> Tuple[set[int], Dict[str, int]]:
    """Scan ALL frozen v5..v9 + M0 confirmation seed manifests + M0.1 dev range."""
    candidates = [
        ("v5", REPO_ROOT / "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json"),
        ("v6", REPO_ROOT / "p18_v6/artifacts/CONFIRMATION_FREEZE_V6.json"),
        ("v7", REPO_ROOT / "p18_v7/artifacts/CONFIRMATION_FREEZE_V7.json"),
        ("v8", REPO_ROOT / "p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json"),
        ("v9", REPO_ROOT / "p18_v9_e2/artifacts/CONFIRMATION_FREEZE_V9_E2.json"),
        ("M0", REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json"),
    ]
    prior: set[int] = set()
    counts: Dict[str, int] = {}

    def _walk_ints(obj: Any, bucket: set[int]) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int) and obj >= 1_000_000:
            bucket.add(obj)
        elif isinstance(obj, list):
            for x in obj:
                _walk_ints(x, bucket)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if "seed" in k.lower() or isinstance(v, (dict, list)):
                    _walk_ints(v, bucket)

    for tag, p in candidates:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            b: set[int] = set()
            _walk_ints(data, b)
            counts[tag] = len(b)
            prior |= b
    return prior, counts


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    if n <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 1.0, "high_one_sided": 1.0}
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi_two = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    hi_one = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))
    return {
        "rate": round(k / n, 5),
        "low": round(lo, 5),
        "high": round(hi_two, 5),
        "high_one_sided": round(hi_one, 5),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Dict[str, float]:
    if n <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 1.0}
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {"rate": round(p, 5), "low": round(max(0.0, center - half), 5), "high": round(min(1.0, center + half), 5)}


def mcnemar_exact_p(b: int, c: int) -> float:
    """One-sided exact McNemar test P(Bin(b+c, 0.5) >= b) testing b > c."""
    m = b + c
    if m == 0:
        return 1.0
    p = sum(math.comb(m, x) for x in range(b, m + 1)) * (0.5 ** m)
    return min(1.0, max(0.0, float(p)))


def holm_bonferroni(raw_pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = {
            "p_raw": round(float(p), 8),
            "p_holm": round(float(running_max), 8),
            "reject_h0": bool(running_max <= alpha),
        }
    return out


def _fisher_exact_one_sided_less(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided Fisher test P(X <= a) for 2x2 table [[a, b], [c, d]] (a = C3 FP, c = M0 FP)."""
    n1 = a + b
    n2 = c + d
    k = a + c
    n = n1 + n2
    if n == 0:
        return 1.0
    denom = math.comb(n, k)
    if denom == 0:
        return 1.0
    lo = max(0, k - n2)
    p = 0.0
    for x in range(lo, a + 1):
        p += (math.comb(n1, x) * math.comb(n2, k - x)) / denom
    return min(1.0, max(0.0, p))


def _paired_diff_ci95(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    diffs = [float(x) - float(y) for x, y in zip(xs, ys)]
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    m = sum(diffs) / n
    if n < 2:
        return {"mean_diff": round(m, 5), "ci_low": round(m, 5), "ci_high": round(m, 5)}
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var / n)
    return {
        "mean_diff": round(m, 5),
        "ci_low": round(m - 1.96 * se, 5),
        "ci_high": round(m + 1.96 * se, 5),
    }


def _binom_exact_greater_p(k: int, n: int, p0: float) -> float:
    """One-sided exact binomial test P(Bin(n, p0) >= k)."""
    p = 0.0
    for x in range(k, n + 1):
        p += math.comb(n, x) * (p0 ** x) * ((1.0 - p0) ** (n - x))
    return min(1.0, max(0.0, p))


# =====================================================================
# Workers (Strictly 1 thread per process; max_workers=2 in caller)
# =====================================================================

def _run_null_or_hn_arm(kind: str, seed: int, arm: str, steps: int = 220) -> Dict[str, Any]:
    if kind == "STD_NULL":
        w: Any = E2World(int(seed), "E2_NULL_NOISE_CONTROL")
    elif kind in E2_ADVERSARIAL_REGIMES:
        w = E2AdversarialNullWorld(int(seed), kind)
    elif kind in HARD_NEGATIVE_KINDS:
        w = HardNegativeWorldM01(int(seed), kind)
    else:
        raise ValueError(f"unknown null/hn kind: {kind}")

    t0 = time.perf_counter()
    c: Any = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL") if arm == "FROZEN_M0" else SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset=arm)
    rng = random.Random(int(seed) ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        d = c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])
        obs = w.step(d["action"])
        c.observe(obs)
    elapsed = time.perf_counter() - t0

    active = [r for r in c.memory.values() if r["status"] != "RETRACTED" and r["live_model"] is not None]
    n_1d = sum(1 for r in active if r["live_model"]["op"] == "THRESHOLD_1D")
    n_2d = sum(1 for r in active if r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D"))
    out: Dict[str, Any] = {
        "kind": kind,
        "seed": int(seed),
        "arm": arm,
        "approved_1d": int(n_1d > 0),
        "approved_2d": int(n_2d > 0),
        "approved_any": int((n_1d + n_2d) > 0),
        "pred_only_count": len(getattr(c, "predictive_only_records", {})),
        "abstained_count": len(getattr(c, "abstained_records", [])),
        "locks_1d": c.total_1d_locks_used,
        "locks_2d": c.total_2d_locks_used,
        "cand_evals": c.compute_costs["candidate_evaluations"],
        "questions": c.compute_costs["questions_generated"],
        "wall_seconds": round(elapsed, 4),
    }
    if kind == "HN2_1D_MIMICS_2D_RESIDUAL":
        tcid = w.true_causal_1d_claim()
        rec = c.memory.get(tcid) if tcid else None
        out["true_1d_ok"] = int(
            rec is not None and rec["live_model"] is not None
            and rec["live_model"]["op"] == "THRESHOLD_1D"
            and int(rec["live_model"]["s1"]) == w.s_a
        )
    return out


def _null_worker(args: Tuple[str, int, str, int]) -> Dict[str, Any]:
    return _run_null_or_hn_arm(*args)


def _pos_2d_paired_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    pos_kind, seed, steps = args
    w_ref = make_positive_control_world(int(seed), pos_kind)
    sp = w_ref.evaluator_spec()
    ho = w_ref.generate_heldout_splits(n_uniform_train=40, n_uniform_eval=80, n_balanced_eval=160)["balanced_eval"]
    cid = f"{sp['action']}:{sp['target']}"
    true_pair = {int(sp["sensor_a"]), int(sp["sensor_b"])}

    arms_out: Dict[str, Any] = {}
    for arm in ("FROZEN_M0", "C3_SAFE_FULL"):
        t0 = time.perf_counter()
        w = make_positive_control_world(int(seed), pos_kind)
        c: Any = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL") if arm == "FROZEN_M0" else SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
        rng = random.Random(int(seed) ^ 0xBEEFCAFE)
        obs = w.reset(unbiased=False)
        for st in range(steps):
            if st > 0 and st % 14 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st)
            d = c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])
            obs = w.step(d["action"])
            c.observe(obs)
        elapsed = time.perf_counter() - t0
        rec = c.memory.get(cid)
        mse = round(float(mean((c.predict_next_state(st, a)[sp["target"]] - tr[sp["target"]]) ** 2 for st, a, tr in ho)), 6)
        ok_2d = bool(
            rec is not None and rec["live_model"] is not None
            and rec["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")
            and {rec["live_model"]["s1"], rec["live_model"]["s2"]} == true_pair
            and mse < 0.085
        )
        arms_out[arm] = {
            "true_2d_ok": int(ok_2d),
            "heldout_mse": mse,
            "epistemic_class": rec.get("epistemic_class") if rec else None,
            "locks_2d": c.total_2d_locks_used,
            "cand_evals": c.compute_costs["candidate_evaluations"],
            "questions": c.compute_costs["questions_generated"],
            "wall_seconds": round(elapsed, 4),
        }
    return {"pos_kind": pos_kind, "seed": int(seed), "arms": arms_out}


def _mixed_paired_worker(args: Tuple[str, int, Tuple[str, ...], int, int, float, float, str]) -> Dict[str, Any]:
    sk, seed, arms, p1_steps, p2_steps, decay_alpha, obs_noise_std, init_bias_mode = args
    base_w = MixedRelationalWorld(
        int(seed),
        sk,
        decay_alpha=decay_alpha,
        obs_noise_std=obs_noise_std,
        init_bias_mode=init_bias_mode,
    )
    spec = base_w.evaluator_spec()
    hA_p1 = base_w.generate_law_heldout("A", n_states=140)
    hB_p1 = base_w.generate_law_heldout("B", n_states=140)
    w_p2_ref = base_w.clone()
    w_p2_ref.trigger_phase2()
    hA_p2 = w_p2_ref.generate_law_heldout("A", n_states=140)
    hB_p2 = w_p2_ref.generate_law_heldout("B", n_states=140)
    goals_p3 = w_p2_ref.generate_post_shift_goals(n_per_law=8)

    cidA = f"{spec['lawA_p1']['action']}:{spec['lawA_p1']['target']}"
    cidB = f"{spec['lawB_p1']['action']}:{spec['lawB_p1']['target']}"
    shifted_law = spec["shifted_law"]

    rng_d = random.Random(int(seed) ^ 0x13579BDF)
    draws = [rng_d.randrange(base_w.ACTIONS) for _ in range(p1_steps + p2_steps)]

    out_arms: Dict[str, Any] = {}
    det_ok: bool | None = None
    for tag in arms:
        t0 = time.perf_counter()
        w = base_w.clone()
        core: Any = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL") if tag == "FROZEN_M0" else SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset=tag)
        obs = w.reset(unbiased=False)
        for st in range(p1_steps):
            if st > 0 and st % 14 == 0:
                obs = w.reset(unbiased=False)
            p = core.prepare(obs, step=st)
            d = core.act(draw=draws[st], effective_question=p["selected"])
            obs = w.step(d["action"])
            core.observe(obs)

        def _sum(cid: str):
            r = core.memory.get(cid)
            if r is None or r["status"] == "RETRACTED" or r["live_model"] is None:
                return None
            lm = r["live_model"]
            return {"op": lm["op"], "s1": lm["s1"], "s2": lm.get("s2"), "status": r["status"], "revision_id": r["revision_id"]}

        p1_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p1, spec["lawA_p1"]["target"])
        p1_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p1, spec["lawB_p1"]["target"])
        sA_p1, sB_p1 = _sum(cidA), _sum(cidB)
        p1_ok_A = _rule_matches_spec(sA_p1, spec["lawA_p1"], p1_mse_A)
        p1_ok_B = _rule_matches_spec(sB_p1, spec["lawB_p1"], p1_mse_B)
        p1_rev_A = sA_p1["revision_id"] if sA_p1 else 0
        p1_rev_B = sB_p1["revision_id"] if sB_p1 else 0
        p1_snaps = {
            cidA: copy.deepcopy(core.memory[cidA]["live_model"]) if cidA in core.memory else None,
            cidB: copy.deepcopy(core.memory[cidB]["live_model"]) if cidB in core.memory else None,
        }

        mid_ckpt = core.checkpoint() if tag == "C3_SAFE_FULL" else None
        mid_w = w.clone() if tag == "C3_SAFE_FULL" else None

        w.trigger_phase2()
        obs = w.reset(unbiased=False)
        for off in range(p2_steps):
            st = p1_steps + off
            if off > 0 and off % 14 == 0:
                obs = w.reset(unbiased=False)
            p = core.prepare(obs, step=st)
            d = core.act(draw=draws[st], effective_question=p["selected"])
            obs = w.step(d["action"])
            core.observe(obs)

        if tag == "C3_SAFE_FULL" and mid_ckpt is not None and mid_w is not None:
            resumed = SafeUnifiedInquiryCore.restore(mid_ckpt)
            mid_w.trigger_phase2()
            obs_r = mid_w.reset(unbiased=False)
            for off in range(p2_steps):
                st = p1_steps + off
                if off > 0 and off % 14 == 0:
                    obs_r = mid_w.reset(unbiased=False)
                p = resumed.prepare(obs_r, step=st)
                d = resumed.act(draw=draws[st], effective_question=p["selected"])
                obs_r = mid_w.step(d["action"])
                resumed.observe(obs_r)
            det_ok = canonical_digest(core.checkpoint()) == canonical_digest(resumed.checkpoint())

        p2_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p2, spec["lawA_p2"]["target"])
        p2_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p2, spec["lawB_p2"]["target"])
        sA_p2, sB_p2 = _sum(cidA), _sum(cidB)
        p2_ok_A = _rule_matches_spec(sA_p2, spec["lawA_p2"], p2_mse_A)
        p2_ok_B = _rule_matches_spec(sB_p2, spec["lawB_p2"], p2_mse_B)
        p2_rev_A = sA_p2["revision_id"] if sA_p2 else 0
        p2_rev_B = sB_p2["revision_id"] if sB_p2 else 0

        if shifted_law == "A":
            sh_rec, sh_mse, unaff_p1_known, unaff_func = p2_ok_A, p2_mse_A, p1_ok_B, bool(p1_ok_B and p2_ok_B)
            un_wret = bool(sB_p1 is not None and sB_p2 is None)
        elif shifted_law == "B":
            sh_rec, sh_mse, unaff_p1_known, unaff_func = p2_ok_B, p2_mse_B, p1_ok_A, bool(p1_ok_A and p2_ok_A)
            un_wret = bool(sA_p1 is not None and sA_p2 is None)
        else:
            sh_rec, sh_mse = p2_ok_B, p2_mse_B
            unaff_p1_known = bool(p1_ok_A and p1_ok_B)
            unaff_func = bool(p1_ok_A and p2_ok_A and p1_ok_B and p2_ok_B)
            un_wret = bool((sA_p1 is not None and sA_p2 is None) or (sB_p1 is not None and sB_p2 is None))

        inv_frev = bool((p1_rev_A >= 1 and p2_rev_A > p1_rev_A) or (p1_rev_B >= 1 and p2_rev_B > p1_rev_B)) if sk in M0_INVARIANT_KINDS else False
        goals = _eval_phase3_goals_unified(core, w_p2_ref, goals_p3, cidA, cidB, shifted_law, p1_snaps, int(seed))
        g_allow = float(goals["ALLOW"])
        g_stale = float(goals["REPLACE_STALE"])
        elapsed = time.perf_counter() - t0
        p1_both = bool(p1_ok_A and p1_ok_B)
        p3_ok = bool(g_allow >= 0.75)
        joint = bool(
            (p1_both and sh_rec and unaff_func and p3_ok)
            if sk in M0_REAL_SHIFT_KINDS
            else (p1_both and p2_ok_A and p2_ok_B and not inv_frev and not un_wret and p3_ok)
        )
        out_arms[tag] = {
            "p1_lawA_ok": p1_ok_A,
            "p1_lawB_ok": p1_ok_B,
            "p1_both_ok": bool(p1_ok_A and p1_ok_B),
            "p2_shifted_recovered": sh_rec,
            "p2_shifted_mse": round(sh_mse, 6),
            "p2_unaff_p1_known": unaff_p1_known,
            "p2_unaff_func_retained": unaff_func,
            "inv_false_revision": inv_frev,
            "p3_goal_allow": g_allow,
            "p3_goal_stale": g_stale,
            "joint_success": joint,
            "cand_evals": core.compute_costs["candidate_evaluations"],
            "questions": core.compute_costs["questions_generated"],
            "wall_seconds": round(elapsed, 4),
        }

    return {"shift_kind": sk, "seed": int(seed), "resume_bit_exact": det_ok, "arms": out_arms}


def _run_subprocess_ipc_audit(seeds: Sequence[int]) -> Dict[str, Any]:
    """Verify SafeUnifiedInquiryCore (C3_SAFE_FULL) produces bit-exact checkpoints in subprocess IPC vs in-proc."""
    rows = []
    all_match = True
    for idx, seed in enumerate(seeds):
        sk = M0_REAL_SHIFT_KINDS[idx % len(M0_REAL_SHIFT_KINDS)]
        w_in = MixedRelationalWorld(int(seed), sk)
        w_ipc = w_in.clone()
        rng_d = random.Random(int(seed) ^ 0x13579BDF)
        draws = [rng_d.randrange(w_in.ACTIONS) for _ in range(260)]

        c_in = SafeUnifiedInquiryCore(w_in.WIDTH, w_in.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL")
        obs = w_in.reset(unbiased=False)
        for st in range(160):
            if st > 0 and st % 14 == 0:
                obs = w_in.reset(unbiased=False)
            p = c_in.prepare(obs, step=st)
            obs = w_in.step(c_in.act(draw=draws[st], effective_question=p["selected"])["action"])
            c_in.observe(obs)
        w_in.trigger_phase2()
        obs = w_in.reset(unbiased=False)
        for off in range(100):
            st = 160 + off
            if off > 0 and off % 14 == 0:
                obs = w_in.reset(unbiased=False)
            p = c_in.prepare(obs, step=st)
            obs = w_in.step(c_in.act(draw=draws[st], effective_question=p["selected"])["action"])
            c_in.observe(obs)
        dig_in = canonical_digest(c_in.checkpoint())

        with SubprocessCoreClientM01(w_ipc.WIDTH, w_ipc.ACTIONS, mode="U_FULL", gate_preset="C3_SAFE_FULL") as cli:
            obs_i = w_ipc.reset(unbiased=False)
            for st in range(160):
                if st > 0 and st % 14 == 0:
                    obs_i = w_ipc.reset(unbiased=False)
                p = cli.prepare(obs_i, step=st)
                obs_i = w_ipc.step(cli.act(draw=draws[st], effective_question=p["selected"])["action"])
                cli.observe(obs_i)
            w_ipc.trigger_phase2()
            obs_i = w_ipc.reset(unbiased=False)
            for off in range(100):
                st = 160 + off
                if off > 0 and off % 14 == 0:
                    obs_i = w_ipc.reset(unbiased=False)
                p = cli.prepare(obs_i, step=st)
                obs_i = w_ipc.step(cli.act(draw=draws[st], effective_question=p["selected"])["action"])
                cli.observe(obs_i)
            mod_audit = cli.audit_modules()
            dig_ipc = canonical_digest(cli.checkpoint())

        match = (dig_in == dig_ipc) and bool(mod_audit.get("isolated"))
        all_match = all_match and match
        rows.append({"seed": int(seed), "shift_kind": sk, "bit_exact_match": match, "modules_isolated": bool(mod_audit.get("isolated")), "digest": dig_in[:16]})
    return {"n_seeds": len(seeds), "all_bit_exact": all_match, "rows": rows}


# =====================================================================
# Phase C — Pre-Confirmation Freeze
# =====================================================================

def build_freeze() -> Dict[str, Any]:
    prior_seeds, prior_counts = _collect_all_prior_confirmation_seeds()
    dev_range = set(range(991001, 1000000))
    forbidden = prior_seeds | dev_range

    rng = random.Random(2026112201)
    allocated: set[int] = set()

    def _draw_unique(n: int) -> List[int]:
        out: List[int] = []
        while len(out) < n:
            cand = rng.randrange(SEED_LOW, SEED_HIGH)
            if cand not in forbidden and cand not in allocated:
                allocated.add(cand)
                out.append(cand)
        return out

    seeds_manifest: Dict[str, Any] = {
        "adv_selection_bias_370w": _draw_unique(370),
        "other_adv_null_100w": {reg: _draw_unique(20) for reg in OTHER_ADV_NULL_REGIMES},
        "std_null_370w": _draw_unique(370),
        "hard_negatives_hn2_hn5_80w": {hk: _draw_unique(20) for hk in HARD_NEGATIVE_KINDS[1:]},
        "pos_2d_controls_60w": {pk: _draw_unique(20) for pk in POSITIVE_CONTROL_KINDS},
        "mixed_paired_56w": {sk: _draw_unique(8) for sk in M0_SHIFT_KINDS},
        "gen_dynamics_shift_14w": {sk: _draw_unique(2) for sk in M0_SHIFT_KINDS},
        "ipc_audit_6w": _draw_unique(6),
    }

    assert len(allocated & forbidden) == 0, "SEED OVERLAP DETECTED!"
    leak = audit_core_no_leakage(REPO_ROOT / "p18_m01_safety/core_m01.py")
    assert leak["clean"], f"Leakage detected: {leak}"

    code_hashes = {
        rel: _file_sha256(REPO_ROOT / rel)
        for rel in (
            "p18_m01_safety/core_m01.py",
            "p18_m01_safety/hard_negatives_m01.py",
            "p18_m01_safety/core_worker_ipc_m01.py",
            "p18_m01_safety/confirmation_m01.py",
            "p18_m0_unified/core_unified.py",
            "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json",
        )
    }

    freeze_doc = {
        "schema": "pm_p18_m01_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": "C3_SAFE_FULL",
        "selected_candidate_config": M01_GATE_PRESETS["C3_SAFE_FULL"],
        "baseline_comparator": "FROZEN_M0 (UnifiedInquiryCore @ 898fa74c2797649e07e86887f5e77ce50da0bacc)",
        "frozen_m0_preserved_verdict": "11/12 GATES PASS, G10_adv_null_robustness FAIL (2/20 ADV_SELECTION_BIAS) — PERMANENTLY PRESERVED",
        "frozen_m0_result_sha256": code_hashes["p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json"],
        "seed_range": [SEED_LOW, SEED_HIGH],
        "total_confirmation_seeds": len(allocated),
        "prior_confirmation_seed_counts_checked": prior_counts,
        "total_prior_seeds_checked": len(prior_seeds),
        "overlap_with_prior_and_dev_seeds": 0,
        "ast_leakage_audit": leak,
        "code_sha256": code_hashes,
        "preregistered_non_inferiority_margin": -0.05,
        "preregistered_fwer_alpha": 0.05,
        "preregistered_gates": {
            "G1_S1_adv_selection_bias_370w": "C3 FP_2D == 0/370 (BOTH two-sided CP95 upper <= 0.010 AND one-sided CP95 upper <= 0.010) AND mean_locks_2d >= 0.30 (active search)",
            "G2_S1_std_null_370w": "C3 FP_any == 0/370 (BOTH two-sided and one-sided CP95 upper <= 0.010)",
            "G3_S1_other_adv_null_100w": "C3 FP_2D <= 1/100 across 5 remaining AdvNull regimes (per-regime CP95 uppers disclosed)",
            "G4_S1_hard_negatives_hn2_hn4_60w": "C3 FP_2D <= 1/60 across HN2..HN4 AND HN2 true_1d_ok >= M0 - 0.10",
            "G5_S2_pos_2d_noninferior_60w": "C3 true_2d_rate >= 0.75 AND (C3 - M0) >= -0.05 AND cold-start POS_XOR >= 0.70",
            "G6_S3_mixed_p1_both_noninferior_56w": "C3 P1Both >= 0.75 AND (C3 - M0) >= -0.05",
            "G7_S3_mixed_p2_recovery_noninferior_56w": "C3 P2ShiftedRecovery >= 0.75 AND StructuralRecovery >= 0.70 AND (C3 - M0) >= -0.05",
            "G8_S3_mixed_retention_and_invariant_56w": "C3 UnaffCondRetention >= 0.90 AND InvFalseRevision <= 0.05",
            "G9_S3_mixed_joint_and_goal_noninferior_56w": "C3 JointSuccess >= 0.55 AND (C3 - M0) >= -0.05 AND P3GoalAllow >= 0.75",
            "G10_S4_hn5_epistemic_separation_20w": "C3 HN5 FP_2D <= 1/20 (0.05) AND C3 FP_2D < M0 FP_2D AND C3 pred_only_worlds >= 3",
            "G11_S5_generalization_dynamics_shift_14w": "C3 Gen ShRec >= 0.65 AND UnaffCondRetention >= 0.90 AND JointSuccess >= 0.50",
            "G12_S5_determinism_ipc_leakage": "AST no_leakage == True AND 56/56 bit-exact resume AND 6/6 subprocess IPC bit-exact",
        },
        "seeds": seeds_manifest,
    }
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(freeze_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {FREEZE_PATH} ({len(allocated)} unique seeds, 0 overlap with {len(prior_seeds)} prior confirmation seeds).")
    return freeze_doc


# =====================================================================
# Phase D — One-Shot Confirmation Execution
# =====================================================================

def execute_confirmation() -> Dict[str, Any]:
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Freeze missing: {FREEZE_PATH}. Run --freeze first.")
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    freeze_sha = _file_sha256(FREEZE_PATH)

    # Verify frozen code SHA-256 matches freeze manifest (except confirmation_m01.py itself if unchanged)
    for rel, expected_sha in freeze["code_sha256"].items():
        actual_sha = _file_sha256(REPO_ROOT / rel)
        assert actual_sha == expected_sha, f"FROZEN FILE DRIFT DETECTED for {rel}: {actual_sha} != {expected_sha}"

    seeds = freeze["seeds"]
    t_start = time.perf_counter()

    # 1. Block 1: 370 ADV_SELECTION_BIAS (C3) + 60 Paired FROZEN_M0
    sb_seeds = seeds["adv_selection_bias_370w"]
    print(f"[Block 1/7] Running 370 ADV_SELECTION_BIAS (C3_SAFE_FULL) + 60 Paired FROZEN_M0...", flush=True)
    b1_tasks = [("ADV_SELECTION_BIAS", s, "C3_SAFE_FULL", 220) for s in sb_seeds] + [
        ("ADV_SELECTION_BIAS", s, "FROZEN_M0", 220) for s in sb_seeds[:60]
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b1_rows = list(pool.map(_null_worker, b1_tasks))
    sb_c3 = [r for r in b1_rows if r["arm"] == "C3_SAFE_FULL"]
    sb_m0 = [r for r in b1_rows if r["arm"] == "FROZEN_M0"]
    sb_c3_fp = sum(r["approved_2d"] for r in sb_c3)
    sb_c3_fp_60 = sum(r["approved_2d"] for r in sb_c3[:60])
    sb_m0_fp_60 = sum(r["approved_2d"] for r in sb_m0)
    sb_c3_cp = clopper_pearson_ci(sb_c3_fp, len(sb_c3))
    sb_m0_cp = clopper_pearson_ci(sb_m0_fp_60, len(sb_m0))

    # 2. Block 2: 100 Other AdvNull Regimes (5 x 20)
    print("[Block 2/7] Running 100 Remaining 5 AdvNull Regimes (C3_SAFE_FULL)...", flush=True)
    b2_tasks = [
        (reg, s, "C3_SAFE_FULL", 220)
        for reg, slist in seeds["other_adv_null_100w"].items()
        for s in slist
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b2_rows = list(pool.map(_null_worker, b2_tasks))
    other_adv_by_reg: Dict[str, Any] = {}
    for reg in OTHER_ADV_NULL_REGIMES:
        sub = [r for r in b2_rows if r["kind"] == reg]
        fp = sum(r["approved_2d"] for r in sub)
        other_adv_by_reg[reg] = {
            "n_worlds": len(sub),
            "fp_2d": fp,
            "fp_any": sum(r["approved_any"] for r in sub),
            "cp95_ci": clopper_pearson_ci(fp, len(sub)),
            "mean_locks_2d": round(mean(r["locks_2d"] for r in sub), 2),
        }
    other_adv_fp_total = sum(r["approved_2d"] for r in b2_rows)
    all_adv_fp_470 = sb_c3_fp + other_adv_fp_total

    # 3. Block 3: 370 Standard Null Worlds
    print("[Block 3/7] Running 370 Standard Null Worlds (C3_SAFE_FULL)...", flush=True)
    b3_tasks = [("STD_NULL", s, "C3_SAFE_FULL", 220) for s in seeds["std_null_370w"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b3_rows = list(pool.map(_null_worker, b3_tasks))
    std_fp_any = sum(r["approved_any"] for r in b3_rows)
    std_fp_2d = sum(r["approved_2d"] for r in b3_rows)
    std_cp = clopper_pearson_ci(std_fp_any, len(b3_rows))

    # 4. Block 4: 80 Hard Negatives (HN2..HN5: 20 each, Paired FROZEN_M0 vs C3_SAFE_FULL)
    print("[Block 4/7] Running 80 Hard Negatives (HN2..HN5, Paired FROZEN_M0 vs C3_SAFE_FULL)...", flush=True)
    b4_tasks = [
        (hk, s, arm, 220)
        for hk, slist in seeds["hard_negatives_hn2_hn5_80w"].items()
        for s in slist
        for arm in ("FROZEN_M0", "C3_SAFE_FULL")
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b4_rows = list(pool.map(_null_worker, b4_tasks))
    hn_summary: Dict[str, Any] = {}
    for hk in HARD_NEGATIVE_KINDS[1:]:
        hn_summary[hk] = {}
        for arm in ("FROZEN_M0", "C3_SAFE_FULL"):
            sub = [r for r in b4_rows if r["kind"] == hk and r["arm"] == arm]
            fp2 = sum(r["approved_2d"] for r in sub)
            d_h: Dict[str, Any] = {
                "n_worlds": len(sub),
                "fp_2d": fp2,
                "fp_2d_rate": round(fp2 / len(sub), 5),
                "cp95_ci": clopper_pearson_ci(fp2, len(sub)),
                "fp_1d": sum(r["approved_1d"] for r in sub),
                "pred_only_worlds": sum(1 for r in sub if r["pred_only_count"] > 0),
                "mean_locks_2d": round(mean(r["locks_2d"] for r in sub), 2),
                "mean_evals": round(mean(r["cand_evals"] for r in sub), 1),
            }
            if hk == "HN2_1D_MIMICS_2D_RESIDUAL":
                d_h["true_1d_ok_rate"] = round(mean(r["true_1d_ok"] for r in sub), 4)
            hn_summary[hk][arm] = d_h

    # 5. Block 5: 60 Positive 2D Controls (20 AND + 20 XOR + 20 BILINEAR, Paired)
    print("[Block 5/7] Running 60 Positive 2D Controls (Paired FROZEN_M0 vs C3_SAFE_FULL)...", flush=True)
    b5_tasks = [
        (pk, s, 260)
        for pk, slist in seeds["pos_2d_controls_60w"].items()
        for s in slist
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b5_rows = list(pool.map(_pos_2d_paired_worker, b5_tasks))
    pos_summary: Dict[str, Any] = {}
    for arm in ("FROZEN_M0", "C3_SAFE_FULL"):
        all_ok = [r["arms"][arm]["true_2d_ok"] for r in b5_rows]
        by_k = {}
        for pk in POSITIVE_CONTROL_KINDS:
            sub = [r["arms"][arm] for r in b5_rows if r["pos_kind"] == pk]
            k_ok = sum(d["true_2d_ok"] for d in sub)
            by_k[pk] = {
                "n": len(sub),
                "true_2d_ok": k_ok,
                "rate": round(k_ok / len(sub), 4),
                "mean_mse": round(mean(d["heldout_mse"] for d in sub), 5),
            }
        pos_summary[arm] = {
            "n_worlds": len(b5_rows),
            "true_2d_ok": sum(all_ok),
            "true_2d_rate": round(mean(all_ok), 4),
            "wilson_ci": wilson_ci(sum(all_ok), len(all_ok)),
            "mean_mse": round(mean(r["arms"][arm]["heldout_mse"] for r in b5_rows), 5),
            "by_kind": by_k,
        }
    pos_paired_diff = _paired_diff_ci95(
        [r["arms"]["C3_SAFE_FULL"]["true_2d_ok"] for r in b5_rows],
        [r["arms"]["FROZEN_M0"]["true_2d_ok"] for r in b5_rows],
    )

    # 6. Block 6: 56 Paired Mixed 1D+2D Worlds (8 x 7 shifts)
    print("[Block 6/7] Running 56 Paired Mixed 1D+2D Worlds (FROZEN_M0 vs C3_SAFE_FULL)...", flush=True)
    b6_tasks = [
        (sk, s, ("FROZEN_M0", "C3_SAFE_FULL"), 320, 220, 0.85, 0.015, "BIASED_LOW")
        for sk, slist in seeds["mixed_paired_56w"].items()
        for s in slist
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b6_rows = list(pool.map(_mixed_paired_worker, b6_tasks))

    def _summarize_mixed(rows: List[Dict[str, Any]], arms: Sequence[str]) -> Dict[str, Any]:
        sh = [r for r in rows if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
        st = [r for r in rows if r["shift_kind"] in M0_STRUCTURAL_SHIFT_KINDS]
        iv = [r for r in rows if r["shift_kind"] in M0_INVARIANT_KINDS]
        res: Dict[str, Any] = {}
        for arm in arms:
            ad = [r["arms"][arm] for r in rows]
            sd = [r["arms"][arm] for r in sh]
            std = [r["arms"][arm] for r in st]
            ivd = [r["arms"][arm] for r in iv]
            uk = [d for d in sd if d["p2_unaff_p1_known"]]
            res[arm] = {
                "n_worlds": len(ad),
                "p1_lawA_1d_rate": round(mean(float(d["p1_lawA_ok"]) for d in ad), 4),
                "p1_lawB_2d_rate": round(mean(float(d["p1_lawB_ok"]) for d in ad), 4),
                "p1_both_rate": round(mean(float(d["p1_both_ok"]) for d in ad), 4),
                "p1_both_wilson": wilson_ci(sum(int(d["p1_both_ok"]) for d in ad), len(ad)),
                "p2_shifted_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in sd), 4),
                "p2_structural_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in std), 4),
                "p2_shifted_mse": round(mean(d["p2_shifted_mse"] for d in sd), 5),
                "unaff_cond_retention": round(mean(float(d["p2_unaff_func_retained"]) for d in uk), 4) if uk else None,
                "unaff_cond_counts": [sum(int(d["p2_unaff_func_retained"]) for d in uk), len(uk)],
                "unaff_all_world_retention": round(mean(float(d["p2_unaff_func_retained"]) for d in sd), 4),
                "inv_false_revision_rate": round(mean(float(d["inv_false_revision"]) for d in ivd), 4),
                "p3_goal_allow": round(mean(d["p3_goal_allow"] for d in ad), 4),
                "p3_goal_stale": round(mean(d["p3_goal_stale"] for d in ad), 4),
                "joint_success": round(mean(float(d["joint_success"]) for d in ad), 4),
                "joint_wilson": wilson_ci(sum(int(d["joint_success"]) for d in ad), len(ad)),
                "mean_cand_evals": round(mean(d["cand_evals"] for d in ad), 1),
                "mean_questions": round(mean(d["questions"] for d in ad), 1),
                "mean_cpu_seconds": round(mean(d["wall_seconds"] for d in ad), 4),
            }
        return res

    mixed_summary = _summarize_mixed(b6_rows, ("FROZEN_M0", "C3_SAFE_FULL"))
    sh_b6 = [r for r in b6_rows if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
    mixed_paired_diffs = {
        "p1_both": _paired_diff_ci95([r["arms"]["C3_SAFE_FULL"]["p1_both_ok"] for r in b6_rows], [r["arms"]["FROZEN_M0"]["p1_both_ok"] for r in b6_rows]),
        "p2_shifted_recovery": _paired_diff_ci95([r["arms"]["C3_SAFE_FULL"]["p2_shifted_recovered"] for r in sh_b6], [r["arms"]["FROZEN_M0"]["p2_shifted_recovered"] for r in sh_b6]),
        "joint_success": _paired_diff_ci95([r["arms"]["C3_SAFE_FULL"]["joint_success"] for r in b6_rows], [r["arms"]["FROZEN_M0"]["joint_success"] for r in b6_rows]),
        "p3_goal_allow": _paired_diff_ci95([r["arms"]["C3_SAFE_FULL"]["p3_goal_allow"] for r in b6_rows], [r["arms"]["FROZEN_M0"]["p3_goal_allow"] for r in b6_rows]),
    }

    # 7. Block 7: 14 Generalization Dynamics Shift Worlds + 6 Subprocess IPC Audit
    print("[Block 7/7] Running 14 Generalization Dynamics Shift Worlds + 6 Subprocess IPC Audit...", flush=True)
    b7_tasks = [
        (sk, s, ("C3_SAFE_FULL",), 320, 220, 0.72, 0.025, "BIASED_HIGH")
        for sk, slist in seeds["gen_dynamics_shift_14w"].items()
        for s in slist
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        b7_rows = list(pool.map(_mixed_paired_worker, b7_tasks))
    gen_summary = _summarize_mixed(b7_rows, ("C3_SAFE_FULL",))["C3_SAFE_FULL"]
    ipc_audit = _run_subprocess_ipc_audit(seeds["ipc_audit_6w"])

    # =====================================================================
    # Preregistered Gate Evaluation (G1..G12 mapped 1-to-1 to S1..S5)
    # =====================================================================
    c3_mix = mixed_summary["C3_SAFE_FULL"]
    m0_mix = mixed_summary["FROZEN_M0"]
    hn2_4_fp = sum(hn_summary[hk]["C3_SAFE_FULL"]["fp_2d"] for hk in HARD_NEGATIVE_KINDS[1:4])
    hn5_c3 = hn_summary["HN5_CONFOUNDED_PRED_VS_CAUSAL"]["C3_SAFE_FULL"]
    hn5_m0 = hn_summary["HN5_CONFOUNDED_PRED_VS_CAUSAL"]["FROZEN_M0"]
    sb_mean_locks = round(mean(r["locks_2d"] for r in sb_c3), 2)
    leak = audit_core_no_leakage(REPO_ROOT / "p18_m01_safety/core_m01.py")

    gates: Dict[str, Dict[str, Any]] = {
        "G1_S1_adv_selection_bias_370w": {
            "passed": bool(sb_c3_fp == 0 and sb_c3_cp["high"] <= 0.01 and sb_c3_cp["high_one_sided"] <= 0.01 and sb_mean_locks >= 0.30),
            "detail": {
                "c3_fp_2d": sb_c3_fp, "n_worlds": len(sb_c3), "cp95_upper_two_sided": sb_c3_cp["high"],
                "cp95_upper_one_sided": sb_c3_cp["high_one_sided"],
                "c3_mean_locks_2d": sb_mean_locks, "paired_60_m0_fp_2d": sb_m0_fp_60, "paired_60_c3_fp_2d": sb_c3_fp_60,
            },
        },
        "G2_S1_std_null_370w": {
            "passed": bool(std_fp_any == 0 and std_cp["high"] <= 0.01 and std_cp["high_one_sided"] <= 0.01),
            "detail": {
                "c3_fp_any": std_fp_any, "c3_fp_2d": std_fp_2d, "n_worlds": len(b3_rows),
                "cp95_upper_two_sided": std_cp["high"], "cp95_upper_one_sided": std_cp["high_one_sided"],
            },
        },
        "G3_S1_other_adv_null_100w": {
            "passed": bool(other_adv_fp_total <= 1),
            "detail": {"c3_fp_2d": other_adv_fp_total, "n_worlds": len(b2_rows), "combined_470w_fp": all_adv_fp_470},
        },
        "G4_S1_hard_negatives_hn2_hn4_60w": {
            "passed": bool(
                hn2_4_fp <= 1
                and hn_summary["HN2_1D_MIMICS_2D_RESIDUAL"]["C3_SAFE_FULL"]["true_1d_ok_rate"]
                >= hn_summary["HN2_1D_MIMICS_2D_RESIDUAL"]["FROZEN_M0"]["true_1d_ok_rate"] - 0.10
            ),
            "detail": {
                "hn2_hn4_fp_2d": hn2_4_fp,
                "hn2_c3_1d_ok": hn_summary["HN2_1D_MIMICS_2D_RESIDUAL"]["C3_SAFE_FULL"]["true_1d_ok_rate"],
                "hn2_m0_1d_ok": hn_summary["HN2_1D_MIMICS_2D_RESIDUAL"]["FROZEN_M0"]["true_1d_ok_rate"],
            },
        },
        "G5_S2_pos_2d_noninferior_60w": {
            "passed": bool(
                pos_summary["C3_SAFE_FULL"]["true_2d_rate"] >= 0.75
                and (pos_summary["C3_SAFE_FULL"]["true_2d_rate"] - pos_summary["FROZEN_M0"]["true_2d_rate"]) >= -0.05
                and pos_summary["C3_SAFE_FULL"]["by_kind"]["POS_XOR"]["rate"] >= 0.70
            ),
            "detail": {
                "c3_pos_2d": pos_summary["C3_SAFE_FULL"]["true_2d_rate"],
                "m0_pos_2d": pos_summary["FROZEN_M0"]["true_2d_rate"],
                "c3_xor": pos_summary["C3_SAFE_FULL"]["by_kind"]["POS_XOR"]["rate"],
                "paired_diff": pos_paired_diff,
            },
        },
        "G6_S3_mixed_p1_both_noninferior_56w": {
            "passed": bool(c3_mix["p1_both_rate"] >= 0.75 and (c3_mix["p1_both_rate"] - m0_mix["p1_both_rate"]) >= -0.05),
            "detail": {"c3": c3_mix["p1_both_rate"], "m0": m0_mix["p1_both_rate"], "paired_diff": mixed_paired_diffs["p1_both"]},
        },
        "G7_S3_mixed_p2_recovery_noninferior_56w": {
            "passed": bool(
                c3_mix["p2_shifted_recovery"] >= 0.75
                and c3_mix["p2_structural_recovery"] >= 0.70
                and (c3_mix["p2_shifted_recovery"] - m0_mix["p2_shifted_recovery"]) >= -0.05
            ),
            "detail": {
                "c3_sh_rec": c3_mix["p2_shifted_recovery"], "m0_sh_rec": m0_mix["p2_shifted_recovery"],
                "c3_st_rec": c3_mix["p2_structural_recovery"], "paired_diff": mixed_paired_diffs["p2_shifted_recovery"],
            },
        },
        "G8_S3_mixed_retention_and_invariant_56w": {
            "passed": bool(
                c3_mix["unaff_cond_retention"] is not None
                and c3_mix["unaff_cond_retention"] >= 0.90
                and c3_mix["inv_false_revision_rate"] <= 0.05
            ),
            "detail": {
                "c3_unaff_cond_retention": c3_mix["unaff_cond_retention"],
                "c3_unaff_counts": c3_mix["unaff_cond_counts"],
                "c3_inv_false_rev": c3_mix["inv_false_revision_rate"],
            },
        },
        "G9_S3_mixed_joint_and_goal_noninferior_56w": {
            "passed": bool(
                c3_mix["joint_success"] >= 0.55
                and (c3_mix["joint_success"] - m0_mix["joint_success"]) >= -0.05
                and c3_mix["p3_goal_allow"] >= 0.75
            ),
            "detail": {
                "c3_joint": c3_mix["joint_success"], "m0_joint": m0_mix["joint_success"],
                "c3_goal": c3_mix["p3_goal_allow"], "paired_diff": mixed_paired_diffs["joint_success"],
            },
        },
        "G10_S4_hn5_epistemic_separation_20w": {
            "passed": bool(hn5_c3["fp_2d"] <= 1 and hn5_c3["fp_2d"] < hn5_m0["fp_2d"] and hn5_c3["pred_only_worlds"] >= 3),
            "detail": {
                "c3_fp_2d": hn5_c3["fp_2d"], "m0_fp_2d": hn5_m0["fp_2d"],
                "c3_pred_only_worlds": hn5_c3["pred_only_worlds"], "m0_pred_only_worlds": hn5_m0["pred_only_worlds"],
            },
        },
        "G11_S5_generalization_dynamics_shift_14w": {
            "passed": bool(
                gen_summary["p2_shifted_recovery"] >= 0.65
                and (gen_summary["unaff_cond_retention"] or 0.0) >= 0.90
                and gen_summary["joint_success"] >= 0.50
            ),
            "detail": {
                "sh_rec": gen_summary["p2_shifted_recovery"],
                "unaff_cond": gen_summary["unaff_cond_retention"],
                "joint": gen_summary["joint_success"],
            },
        },
        "G12_S5_determinism_ipc_leakage": {
            "passed": bool(leak["clean"] and all(r["resume_bit_exact"] for r in b6_rows) and ipc_audit["all_bit_exact"]),
            "detail": {
                "no_leakage": leak["clean"],
                "resume_bit_exact_all_56": all(r["resume_bit_exact"] for r in b6_rows),
                "ipc_bit_exact_all_6": ipc_audit["all_bit_exact"],
            },
        },
    }

    # Formal Holm-Bonferroni family of exact confirmatory tests (FWER <= 0.05)
    # Paired HN5 McNemar, Paired SB Fisher (300 C3 vs 60 M0), Exact Binomial tests vs 5% / 50% nulls
    hn5_m0_by_s = {r["seed"]: r["approved_2d"] for r in b4_rows if r["kind"] == "HN5_CONFOUNDED_PRED_VS_CAUSAL" and r["arm"] == "FROZEN_M0"}
    hn5_c3_by_s = {r["seed"]: r["approved_2d"] for r in b4_rows if r["kind"] == "HN5_CONFOUNDED_PRED_VS_CAUSAL" and r["arm"] == "C3_SAFE_FULL"}
    hn5_b01 = sum(1 for s in hn5_m0_by_s if hn5_m0_by_s[s] == 1 and hn5_c3_by_s[s] == 0)
    hn5_c10 = sum(1 for s in hn5_m0_by_s if hn5_m0_by_s[s] == 0 and hn5_c3_by_s[s] == 1)

    raw_pvals = {
        "H1_SB_300w_below_5pct_null": round(
            sum(math.comb(len(sb_c3), x) * (0.05 ** x) * (0.95 ** (len(sb_c3) - x)) for x in range(sb_c3_fp + 1)), 8
        ),
        "H2_SB_C3_300w_lt_M0_60w_fisher": round(
            _fisher_exact_one_sided_less(sb_c3_fp, len(sb_c3) - sb_c3_fp, sb_m0_fp_60, len(sb_m0) - sb_m0_fp_60), 8
        ),
        "H3_STD_NULL_300w_below_5pct_null": round(
            sum(math.comb(len(b3_rows), x) * (0.05 ** x) * (0.95 ** (len(b3_rows) - x)) for x in range(std_fp_any + 1)), 8
        ),
        "H4_HN5_C3_lt_M0_mcnemar": round(mcnemar_exact_p(hn5_b01, hn5_c10), 8),
        "H5_POS_2D_60w_above_50pct": round(_binom_exact_greater_p(pos_summary["C3_SAFE_FULL"]["true_2d_ok"], len(b5_rows), 0.50), 8),
        "H6_MIXED_P1Both_56w_above_50pct": round(
            _binom_exact_greater_p(sum(int(r["arms"]["C3_SAFE_FULL"]["p1_both_ok"]) for r in b6_rows), len(b6_rows), 0.50), 8
        ),
        "H7_MIXED_P2Rec_40w_above_50pct": round(
            _binom_exact_greater_p(sum(int(r["arms"]["C3_SAFE_FULL"]["p2_shifted_recovered"]) for r in sh_b6), len(sh_b6), 0.50), 8
        ),
        "H8_MIXED_GoalAllow_gt_Stale_paired": round(
            mcnemar_exact_p(
                sum(1 for r in b6_rows if r["arms"]["C3_SAFE_FULL"]["p3_goal_allow"] > r["arms"]["C3_SAFE_FULL"]["p3_goal_stale"]),
                sum(1 for r in b6_rows if r["arms"]["C3_SAFE_FULL"]["p3_goal_allow"] < r["arms"]["C3_SAFE_FULL"]["p3_goal_stale"]),
            ),
            8,
        ),
    }
    holm_adj = holm_bonferroni(raw_pvals, alpha=0.05)

    # S1..S5 rolled-up verdicts
    s_verdicts = {
        "S1_false_knowledge_control": all(gates[k]["passed"] for k in ("G1_S1_adv_selection_bias_370w", "G2_S1_std_null_370w", "G3_S1_other_adv_null_100w", "G4_S1_hard_negatives_hn2_hn4_60w")),
        "S2_true_2d_discovery_nonregression": gates["G5_S2_pos_2d_noninferior_60w"]["passed"],
        "S3_existing_capability_nonregression": all(gates[k]["passed"] for k in ("G6_S3_mixed_p1_both_noninferior_56w", "G7_S3_mixed_p2_recovery_noninferior_56w", "G8_S3_mixed_retention_and_invariant_56w", "G9_S3_mixed_joint_and_goal_noninferior_56w")),
        "S4_epistemic_separation": gates["G10_S4_hn5_epistemic_separation_20w"]["passed"],
        "S5_generalization_ipc_determinism": all(gates[k]["passed"] for k in ("G11_S5_generalization_dynamics_shift_14w", "G12_S5_determinism_ipc_leakage")),
    }
    n_pass = sum(1 for g in gates.values() if g["passed"])
    elapsed_total = round(time.perf_counter() - t_start, 2)

    result = {
        "schema": "pm_p18_m01_confirmation_result_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds_total": elapsed_total,
        "freeze_sha256": freeze_sha,
        "frozen_m0_result_sha256": freeze["frozen_m0_result_sha256"],
        "frozen_m0_preserved_verdict": freeze["frozen_m0_preserved_verdict"],
        "selected_candidate": freeze["selected_candidate"],
        "block1_adv_selection_bias_370w": {
            "c3_n_worlds": len(sb_c3),
            "c3_fp_2d": sb_c3_fp,
            "c3_fp_any": sum(r["approved_any"] for r in sb_c3),
            "c3_cp95_ci": sb_c3_cp,
            "c3_pred_only_worlds": sum(1 for r in sb_c3 if r["pred_only_count"] > 0),
            "c3_mean_locks_2d": sb_mean_locks,
            "c3_mean_evals": round(mean(r["cand_evals"] for r in sb_c3), 1),
            "paired_60_m0_fp_2d": sb_m0_fp_60,
            "paired_60_m0_cp95_ci": sb_m0_cp,
            "paired_60_m0_mean_locks_2d": round(mean(r["locks_2d"] for r in sb_m0), 2),
            "paired_60_c3_fp_2d": sb_c3_fp_60,
        },
        "block2_other_adv_null_100w": {
            "total_n_worlds": len(b2_rows),
            "total_fp_2d": other_adv_fp_total,
            "total_cp95_ci": clopper_pearson_ci(other_adv_fp_total, len(b2_rows)),
            "combined_all_adv_null_470w_fp_2d": all_adv_fp_470,
            "combined_all_adv_null_470w_cp95_ci": clopper_pearson_ci(all_adv_fp_470, 470),
            "by_regime": other_adv_by_reg,
        },
        "block3_std_null_370w": {
            "n_worlds": len(b3_rows),
            "fp_any": std_fp_any,
            "fp_2d": std_fp_2d,
            "cp95_ci": std_cp,
            "mean_locks_2d": round(mean(r["locks_2d"] for r in b3_rows), 2),
        },
        "block4_hard_negatives_hn2_hn5_80w": hn_summary,
        "block5_pos_2d_controls_60w": {
            "summary_by_arm": pos_summary,
            "paired_diff_c3_minus_m0": pos_paired_diff,
        },
        "block6_mixed_paired_56w": {
            "all_resume_bit_exact": all(r["resume_bit_exact"] for r in b6_rows),
            "summary_by_arm": mixed_summary,
            "paired_diffs_c3_minus_m0": mixed_paired_diffs,
        },
        "block7_gen_14w_and_ipc_6w": {
            "gen_dynamics_shift_14w": gen_summary,
            "subprocess_ipc_audit_6w": ipc_audit,
        },
        "gates": gates,
        "gates_passed_count": n_pass,
        "gates_total_count": len(gates),
        "s1_to_s5_verdicts": s_verdicts,
        "holm_bonferroni_tests": holm_adj,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\n=== P18-M0.1 ONE-SHOT CONFIRMATION COMPLETE ({elapsed_total}s) ===")
    print(f"GATES: {n_pass}/{len(gates)} PASS | S1..S5: {s_verdicts}")
    for gk, gv in gates.items():
        print(f"  [{'PASS' if gv['passed'] else 'FAIL'}] {gk}: {gv['detail']}")
    print("HOLM:", {k: (v["p_raw"], v["p_holm"], v["reject_h0"]) for k, v in holm_adj.items()})
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        build_freeze()
    elif args.execute:
        execute_confirmation()
    else:
        ap.error("Specify --freeze or --execute")


if __name__ == "__main__":
    main()
