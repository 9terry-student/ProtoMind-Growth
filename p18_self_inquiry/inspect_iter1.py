"""Diagnostic failure-mode inspector for P18 development iterations."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.analysis import holm_bonferroni, paired_contrast_summary  # noqa: E402


def inspect_report(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["per_world"]
    print(f"=== DETAILED FAILURE & CONTRAST ANALYSIS: {path.name} ===")
    print(f"Worlds: {len(rows)} | Wall: {data['wall_seconds']}s | Determinism: {data['all_resume_determinism_bit_exact']}")

    # 1. Per-shift-kind Phase 2 recovery breakdown (RQ4)
    print("\n--- Phase 2 Shift Recovery by Shift Kind (Arm A vs A_PARAM_ONLY vs B vs F vs G) ---")
    for sk in ("SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"):
        sub = [r for r in rows if r["shift_kind"] == sk]
        if not sub:
            continue
        parts = [f"{sk:12s} (n={len(sub)})"]
        for arm in ("A", "A_PARAM_ONLY", "B", "C", "E", "F", "G"):
            if arm in sub[0]["arms"]:
                rec = mean(float(r["arms"][arm]["phase2_refutation"]["shifted_law_recovered"]) for r in sub)
                mse = mean(r["arms"][arm]["phase2_refutation"]["shifted_law_mse_post"] for r in sub)
                parts.append(f"{arm}={rec:.2f}(mse={mse:.3f})")
        print(" | ".join(parts))

    # 2. Where did Arm A fail in Phase 1 or Phase 2?
    print("\n--- Arm A Failure Cases (if any) ---")
    failures = 0
    for r in rows:
        a_p1 = r["arms"]["A"]["phase1"]
        a_p2 = r["arms"]["A"]["phase2_refutation"]
        if (not a_p1["law1_discovered"]) or (not a_p1["law2_discovered"]) or (not a_p2["shifted_law_recovered"]):
            failures += 1
            print(
                f"seed={r['seed']} shift={r['shift_kind']}({r['shifted_law_name']}): "
                f"L1={a_p1['law1_discovered']}(mse={a_p1['laws']['law1']['mse_routed']:.4f},sens={a_p1['laws']['law1']['exact_sensor']}) "
                f"L2={a_p1['law2_discovered']}(mse={a_p1['laws']['law2']['mse_routed']:.4f},sens={a_p1['laws']['law2']['exact_sensor']}) "
                f"P2_rec={a_p2['shifted_law_recovered']}(mse={a_p2['shifted_law_mse_post']:.4f},refQ={a_p2['refutation_questions_generated']},rev={a_p2['revisions_committed']}) "
                f"triggers={a_p1['trigger_counts']}"
            )
    if failures == 0:
        print("None! Arm A succeeded on all Phase 1 & Phase 2 checks across all seeds.")

    # 3. Paired statistical contrasts (A vs B, C, D, E, F, G, A_NO_STEER, A_REUSE_BLOCKED_INQUIRY, A_PARAM_ONLY)
    print("\n--- Paired Contrasts: Phase 1 Laws MSE (lower is better) ---")
    a_mse = [r["arms"]["A"]["phase1"]["laws_mean_mse"] for r in rows]
    p_map = {}
    for comp in ("B", "C", "D", "E", "F", "G", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY"):
        if comp not in rows[0]["arms"]:
            continue
        b_mse = [r["arms"][comp]["phase1"]["laws_mean_mse"] for r in rows]
        c = paired_contrast_summary(a_mse, b_mse, higher_is_better=False)
        p_map[f"MSE_A_vs_{comp}"] = c["wilcoxon_one_sided_p"]
        print(
            f"A vs {comp:23s}: A={c['a_mean']:.4f} vs {comp[:5]}={c['b_mean']:.4f} | "
            f"adv={c['mean_advantage_A']:+.4f} CI95={c['ci95_advantage_A']} dz={c['cohen_dz']} "
            f"wins={c['sign_test']['wins']}/{c['n_worlds']} p={c['wilcoxon_one_sided_p']:.5f}"
        )

    print("\n--- Paired Contrasts: Phase 2 Shifted Law MSE (lower is better) ---")
    a_p2m = [r["arms"]["A"]["phase2_refutation"]["shifted_law_mse_post"] for r in rows]
    for comp in ("A_PARAM_ONLY", "B", "C", "E", "F", "G"):
        if comp not in rows[0]["arms"]:
            continue
        b_p2m = [r["arms"][comp]["phase2_refutation"]["shifted_law_mse_post"] for r in rows]
        c = paired_contrast_summary(a_p2m, b_p2m, higher_is_better=False)
        print(
            f"A vs {comp:23s}: A={c['a_mean']:.4f} vs {comp[:5]}={c['b_mean']:.4f} | "
            f"adv={c['mean_advantage_A']:+.4f} dz={c['cohen_dz']} "
            f"wins={c['sign_test']['wins']}/{c['n_worlds']} p={c['wilcoxon_one_sided_p']:.5f}"
        )

    print("\n--- Phase 3 Interventional Goal Reuse (Arm A: ALLOW vs DENY vs SHUFFLE) ---")
    al = [r["arms"]["A"]["phase1"]["goal_reuse"]["ALLOW"]["success_rate"] for r in rows]
    dn = [r["arms"]["A"]["phase1"]["goal_reuse"]["DENY"]["success_rate"] for r in rows]
    sh = [r["arms"]["A"]["phase1"]["goal_reuse"]["SHUFFLE"]["success_rate"] for r in rows]
    for name, comp_v in (("DENY", dn), ("SHUFFLE", sh)):
        c = paired_contrast_summary(al, comp_v, higher_is_better=True)
        print(
            f"ALLOW vs {name:7s}: ALLOW={c['a_mean']:.4f} vs {name}={c['b_mean']:.4f} | "
            f"adv={c['mean_advantage_A']:+.4f} dz={c['cohen_dz']} wins={c['sign_test']['wins']}/{c['n_worlds']} p={c['wilcoxon_one_sided_p']:.5f}"
        )


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "p18_self_inquiry/artifacts/iter1_dev_v1_report.json"
    inspect_report(p)
