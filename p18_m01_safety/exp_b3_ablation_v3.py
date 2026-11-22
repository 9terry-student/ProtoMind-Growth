"""Phase B-3 Clean Ablation (v3): C2_DUAL_CONST_ONLY vs C3_QUAD_STEER_ABLATION vs C3_SAFE_FULL.

Demonstrates on the identical M0.1 development seeds (991001..995999) why:
  - C2_DUAL_CONST_ONLY fixes HN1..HN4 (0/100) but fails HN5 passive confounding (7/20),
  - C3_QUAD_STEER_ABLATION fixes all 5 hard negatives (0/120) but degrades POS_XOR & Mixed Joint via steering hijack,
  - C3_SAFE_FULL (Dual-Baseline + Causal Intervenability, no steering override) achieves 0/120 across ALL 5 hard negatives
    while matching C2 on POS_2D (0.900), POS_XOR (0.900), and Mixed 1D+2D JointSuccess (0.643).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import mean
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_m0_unified.worlds_m0 import (  # noqa: E402
    M0_INVARIANT_KINDS,
    M0_REAL_SHIFT_KINDS,
    M0_SHIFT_KINDS,
    M0_STRUCTURAL_SHIFT_KINDS,
)
from p18_m01_safety.core_m01 import M01_GATE_PRESETS  # noqa: E402
from p18_m01_safety.exp_b_dev_m01 import _closed_loop_hn_or_pos_worker, _paired_nonreg_worker  # noqa: E402
from p18_m01_safety.hard_negatives_m01 import HARD_NEGATIVE_KINDS, POSITIVE_CONTROL_KINDS  # noqa: E402


def main() -> None:
    presets = ("C2_DUAL_CONST_ONLY", "C3_QUAD_STEER_ABLATION", "C3_SAFE_FULL")
    tasks = (
        [("HN1_ADV_SELECTION_BIAS", 991001 + i, pr, 220) for pr in presets for i in range(40)]
        + [(hk, 993001 + hi * 40 + j, pr, 220) for pr in presets for hi, hk in enumerate(HARD_NEGATIVE_KINDS[1:]) for j in range(20)]
        + [(pk, 992001 + pi * 20 + j, pr, 260) for pr in presets for pi, pk in enumerate(POSITIVE_CONTROL_KINDS) for j in range(10)]
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_closed_loop_hn_or_pos_worker, tasks))

    nr_tasks = [(sk, 995001 + i * 20 + j, presets, 320, 220) for i, sk in enumerate(M0_SHIFT_KINDS) for j in range(4)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        nr_rows = list(pool.map(_paired_nonreg_worker, nr_tasks))

    hn_sum = {}
    for hk in HARD_NEGATIVE_KINDS:
        hn_sum[hk] = {}
        for pr in presets:
            sub = [r for r in rows if r["kind"] == hk and r["preset"] == pr]
            d = {
                "n_worlds": len(sub),
                "fp_2d_worlds": sum(r["approved_2d"] for r in sub),
                "fp_2d_rate": round(mean(r["approved_2d"] for r in sub), 5),
                "pred_only_worlds": sum(1 for r in sub if r["pred_only_count"] > 0),
                "mean_locks_2d": round(mean(r["locks_2d"] for r in sub), 2),
            }
            if hk == "HN2_1D_MIMICS_2D_RESIDUAL":
                d["true_1d_ok_rate"] = round(mean(r["true_1d_ok"] for r in sub), 4)
            hn_sum[hk][pr] = d

    pos_sum = {}
    for pr in presets:
        sub = [r for r in rows if r["is_pos"] and r["preset"] == pr]
        xor_s = [r for r in sub if r["kind"] == "POS_XOR"]
        pos_sum[pr] = {
            "pos_true_2d_rate": round(mean(r["true_2d_ok"] for r in sub), 4),
            "pos_xor_true_2d_rate": round(mean(r["true_2d_ok"] for r in xor_s), 4),
            "pos_mean_mse": round(mean(r["heldout_mse"] for r in sub), 5),
        }

    sh_nr = [r for r in nr_rows if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
    st_nr = [r for r in nr_rows if r["shift_kind"] in M0_STRUCTURAL_SHIFT_KINDS]
    iv_nr = [r for r in nr_rows if r["shift_kind"] in M0_INVARIANT_KINDS]
    nr_sum = {}
    for pr in presets:
        ad = [r["arms"][pr] for r in nr_rows]
        sd = [r["arms"][pr] for r in sh_nr]
        std = [r["arms"][pr] for r in st_nr]
        ivd = [r["arms"][pr] for r in iv_nr]
        uk = [d for d in sd if d["p2_unaff_p1_known"]]
        nr_sum[pr] = {
            "p1_lawA_1d_rate": round(mean(float(d["p1_lawA_ok"]) for d in ad), 4),
            "p1_lawB_2d_rate": round(mean(float(d["p1_lawB_ok"]) for d in ad), 4),
            "p1_both_rate": round(mean(float(d["p1_both_ok"]) for d in ad), 4),
            "p2_shifted_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in sd), 4),
            "p2_structural_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in std), 4),
            "unaff_cond_retention": round(mean(float(d["p2_unaff_func_retained"]) for d in uk), 4),
            "inv_false_revision_rate": round(mean(float(d["inv_false_revision"]) for d in ivd), 4),
            "p3_goal_allow": round(mean(d["p3_goal_allow"] for d in ad), 4),
            "joint_success": round(mean(float(d["joint_success"]) for d in ad), 4),
            "mean_cpu_seconds": round(mean(d["wall_seconds"] for d in ad), 4),
        }

    out = {
        "schema": "pm_p18_m01_phase_b3_ablation_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "presets": {k: M01_GATE_PRESETS[k] for k in presets},
        "hard_negatives_5x": hn_sum,
        "pos_2d_30w": pos_sum,
        "mixed_28w": nr_sum,
        "all_c3_resume_bit_exact": all(r["resume_bit_exact"] for r in nr_rows),
    }
    p = REPO_ROOT / "p18_m01_safety/artifacts/phase_b3_ablation_v3.json"
    p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {p}")
    for pr in presets:
        print(
            pr,
            "HN_FP=", {hk: hn_sum[hk][pr]["fp_2d_worlds"] for hk in HARD_NEGATIVE_KINDS},
            "HN5_PO=", hn_sum["HN5_CONFOUNDED_PRED_VS_CAUSAL"][pr]["pred_only_worlds"],
            "POS=", pos_sum[pr]["pos_true_2d_rate"],
            "XOR=", pos_sum[pr]["pos_xor_true_2d_rate"],
            "MIX_JOINT=", nr_sum[pr]["joint_success"],
        )


if __name__ == "__main__":
    main()
