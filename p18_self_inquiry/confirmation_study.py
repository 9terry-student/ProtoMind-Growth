"""Preregistered Freeze, A Priori Power Calculation, and Independent Confirmation Study
for ProtoMind P18 — Core Self-Inquiry & Autonomous Knowledge Formation.

Strict Scientific Protocol (§6 & §7):
  1. Computes a priori statistical power from frozen development results (`iter5_dev_v5_report.json`).
  2. Records SHA-256 hashes of all frozen code (`core_v5.py`, `worlds.py`, `runner.py`, `analysis.py`)
     and preregistered endpoints/thresholds into `CONFIRMATION_FREEZE.json` BEFORE seed execution.
  3. Draws fresh cryptographically random confirmation seeds (`secrets.randbelow`) verified
     disjoint from ALL development seeds and ALL historical ProtoMind seeds in the repository.
  4. Executes the confirmation suite ONCE on isolated CPU (max 2 workers, 1 thread/worker)
     with zero post-hoc seed replacement or metric alteration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import secrets
from statistics import mean
import sys
from typing import Any, Dict, List, Sequence, Set

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.analysis import (  # noqa: E402
    compute_apriori_power_plan,
    holm_bonferroni,
    paired_contrast_summary,
)
from p18_self_inquiry.runner import (  # noqa: E402
    ALL_ARMS,
    CORE_ARMS,
    audit_core_source_no_leakage,
    run_batch,
    run_null_noise_fpr_test,
    sha_file,
)
from p18_self_inquiry.worlds import canonical_digest  # noqa: E402

ART_DIR = REPO_ROOT / "p18_self_inquiry/artifacts"
FREEZE_PATH = ART_DIR / "CONFIRMATION_FREEZE.json"
RESULT_PATH = ART_DIR / "CONFIRMATION_RESULT.json"
TRACE_PATH = ART_DIR / "CONFIRMATION_RAW_TRACE_SAMPLE.json"


def collect_all_excluded_seeds() -> Set[int]:
    """Gather all historical ProtoMind seeds and all P18 dev/test seeds to enforce strict disjointness."""
    excluded: Set[int] = set()
    # Historical E0 protocol seeds
    excluded.update(range(1200, 1600))
    # P18 dev, null-dev, origin-transfer, and unit-test seeds
    excluded.update(range(710000, 720000))
    excluded.update(range(810000, 840000))
    excluded.update(range(990000, 991000))
    # Scan all docs/*seed*.json and docs/*freeze*.json in the repository
    for pattern in ("docs/*seed*.json", "docs/*freeze*.json"):
        for fp in glob.glob(str(REPO_ROOT / pattern)):
            try:
                obj = json.loads(Path(fp).read_text(encoding="utf-8"))
            except Exception:
                continue
            for k, v in obj.items():
                if "seed" in k.lower() and isinstance(v, list):
                    for item in v:
                        if isinstance(item, int):
                            excluded.add(item)
    return excluded


def draw_disjoint_seeds(count: int, excluded: Set[int]) -> List[int]:
    """Cryptographically draw fresh disjoint seeds in [10^12, 2*10^12)."""
    drawn: List[int] = []
    seen = set(excluded)
    while len(drawn) < count:
        cand = 10**12 + secrets.randbelow(10**12)
        if cand not in seen:
            seen.add(cand)
            drawn.append(cand)
    return drawn


def create_or_load_freeze() -> Dict[str, Any]:
    """Create immutable pre-confirmation freeze manifest (never regenerates once created!)."""
    if FREEZE_PATH.is_file():
        return json.loads(FREEZE_PATH.read_text(encoding="utf-8"))

    dev_path = ART_DIR / "iter5_dev_v5_report.json"
    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    dev_rows = dev_data["per_world"]

    # Extract development Cohen's dz for primary & secondary contrasts
    a_p1 = [r["arms"]["A"]["phase1"]["laws_mean_mse"] for r in dev_rows]
    a_p2 = [r["arms"]["A"]["phase2_refutation"]["shifted_law_mse_post"] for r in dev_rows]
    a_al = [r["arms"]["A"]["phase1"]["goal_reuse"]["ALLOW"]["success_rate"] for r in dev_rows]
    a_dn = [r["arms"]["A"]["phase1"]["goal_reuse"]["DENY"]["success_rate"] for r in dev_rows]

    primary_dev_dz: Dict[str, float] = {}
    for comp in ("B", "C", "D", "E", "F", "G"):
        c = paired_contrast_summary(a_p1, [r["arms"][comp]["phase1"]["laws_mean_mse"] for r in dev_rows], higher_is_better=False)
        primary_dev_dz[f"P1_MSE_A_vs_{comp}"] = float(c["cohen_dz"]) if isinstance(c["cohen_dz"], (int, float)) else 2.5
    c_reuse = paired_contrast_summary(a_al, a_dn, higher_is_better=True)
    primary_dev_dz["P3_REUSE_ALLOW_vs_DENY"] = float(c_reuse["cohen_dz"]) if isinstance(c_reuse["cohen_dz"], (int, float)) else 2.5

    secondary_dev_dz: Dict[str, float] = {}
    for comp in ("B", "C", "E", "F", "G"):
        c = paired_contrast_summary(a_p2, [r["arms"][comp]["phase2_refutation"]["shifted_law_mse_post"] for r in dev_rows], higher_is_better=False)
        secondary_dev_dz[f"P2_SHIFT_MSE_A_vs_{comp}"] = float(c["cohen_dz"]) if isinstance(c["cohen_dz"], (int, float)) else 2.5

    power_primary = compute_apriori_power_plan(
        primary_dev_dz,
        alpha_fwer=0.05,
        target_power=0.80,
        shrinkage_factor=0.75,
        min_n=32,
        max_n=40,
    )
    power_secondary = compute_apriori_power_plan(
        secondary_dev_dz,
        alpha_fwer=0.05,
        target_power=0.80,
        shrinkage_factor=0.75,
        min_n=32,
        max_n=40,
    )
    n_confirm_main = int(max(36, min(40, power_primary["recommended_confirmation_worlds"])))
    n_confirm_null = 12
    n_confirm_clean = 12

    excluded = collect_all_excluded_seeds()
    main_seeds = draw_disjoint_seeds(n_confirm_main, excluded)
    excluded.update(main_seeds)
    null_seeds = draw_disjoint_seeds(n_confirm_null, excluded)
    excluded.update(null_seeds)
    clean_seeds = draw_disjoint_seeds(n_confirm_clean, excluded)

    frozen_files = [
        "p18_self_inquiry/core_v5.py",
        "p18_self_inquiry/worlds.py",
        "p18_self_inquiry/runner.py",
        "p18_self_inquiry/analysis.py",
    ]
    code_hashes = {rel: sha_file(REPO_ROOT / rel) for rel in frozen_files}

    freeze = {
        "schema": "pm_p18_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_core_version": "v5",
        "frozen_code_sha256": code_hashes,
        "leakage_audit_prefreeze": audit_core_source_no_leakage(REPO_ROOT / "p18_self_inquiry/core_v5.py"),
        "development_reference": {
            "dev_report": "p18_self_inquiry/artifacts/iter5_dev_v5_report.json",
            "dev_report_sha256": sha_file(dev_path),
            "dev_world_count": len(dev_rows),
        },
        "apriori_power_plan": {
            "primary_family": power_primary,
            "secondary_phase2_family": power_secondary,
            "selected_main_confirmation_worlds": n_confirm_main,
            "selected_null_noise_worlds": n_confirm_null,
            "selected_clean_deterministic_worlds": n_confirm_clean,
        },
        "preregistered_protocol": {
            "unit_of_analysis": "independent_world_seed",
            "arms": list(ALL_ARMS),
            "phase1_steps": 110,
            "phase2_steps": 55,
            "reset_every": 10,
            "main_include_noise_trap": True,
            "main_obs_noise_std": 0.012,
            "primary_contrasts_holm_fwer_0_05": [
                "P1_MSE_A_vs_B",
                "P1_MSE_A_vs_C",
                "P1_MSE_A_vs_D",
                "P1_MSE_A_vs_E",
                "P1_MSE_A_vs_F",
                "P1_MSE_A_vs_G",
                "P3_REUSE_ALLOW_vs_DENY",
            ],
            "secondary_phase2_contrasts_holm_fwer_0_05": [
                "P2_SHIFT_MSE_A_vs_B",
                "P2_SHIFT_MSE_A_vs_C",
                "P2_SHIFT_MSE_A_vs_E",
                "P2_SHIFT_MSE_A_vs_F",
                "P2_SHIFT_MSE_A_vs_G",
            ],
            "rq2_mechanistic_gates": {
                "a_form_action_diff_rate_must_equal": 0.0,
                "a_content_action_diff_rate_min": 0.50,
            },
            "false_positive_gate": {
                "null_worlds_max_false_positive_rate": 0.05,
            },
            "integrity_gates": {
                "resume_determinism_bit_exact_all_worlds": True,
                "static_ast_no_leakage": True,
                "core_question_provenance_100pct": True,
            },
            "seed_generation_method": "secrets.randbelow(10^12) + 10^12, verified disjoint from all dev and historical repo seeds; no inspection or replacement.",
        },
        "confirmation_seeds": {
            "main_worlds": main_seeds,
            "null_noise_worlds": null_seeds,
            "clean_deterministic_worlds": clean_seeds,
        },
    }
    freeze["freeze_manifest_sha256"] = canonical_digest(freeze)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return freeze


def evaluate_confirmation(freeze: Dict[str, Any], main_res: Dict[str, Any], null_res: Dict[str, Any], clean_res: Dict[str, Any]) -> Dict[str, Any]:
    rows = main_res["per_world"]
    a_p1 = [r["arms"]["A"]["phase1"]["laws_mean_mse"] for r in rows]
    a_p1_disc = [r["arms"]["A"]["phase1"]["exact_discovered_count"] for r in rows]
    a_p2 = [r["arms"]["A"]["phase2_refutation"]["shifted_law_mse_post"] for r in rows]
    a_al = [r["arms"]["A"]["phase1"]["goal_reuse"]["ALLOW"]["success_rate"] for r in rows]
    a_dn = [r["arms"]["A"]["phase1"]["goal_reuse"]["DENY"]["success_rate"] for r in rows]
    a_sh = [r["arms"]["A"]["phase1"]["goal_reuse"]["SHUFFLE"]["success_rate"] for r in rows]

    # Primary family contrasts (Holm-Bonferroni FWER = 0.05)
    primary_details: Dict[str, Any] = {}
    primary_pvals: Dict[str, float] = {}
    for comp in ("B", "C", "D", "E", "F", "G"):
        key = f"P1_MSE_A_vs_{comp}"
        c = paired_contrast_summary(a_p1, [r["arms"][comp]["phase1"]["laws_mean_mse"] for r in rows], higher_is_better=False)
        primary_details[key] = c
        primary_pvals[key] = c["wilcoxon_one_sided_p"]
    c_ad = paired_contrast_summary(a_al, a_dn, higher_is_better=True)
    primary_details["P3_REUSE_ALLOW_vs_DENY"] = c_ad
    primary_pvals["P3_REUSE_ALLOW_vs_DENY"] = c_ad["wilcoxon_one_sided_p"]
    primary_holm = holm_bonferroni(primary_pvals)

    # Secondary Phase 2 family contrasts (Holm-Bonferroni FWER = 0.05)
    secondary_details: Dict[str, Any] = {}
    secondary_pvals: Dict[str, float] = {}
    for comp in ("B", "C", "E", "F", "G"):
        key = f"P2_SHIFT_MSE_A_vs_{comp}"
        c = paired_contrast_summary(a_p2, [r["arms"][comp]["phase2_refutation"]["shifted_law_mse_post"] for r in rows], higher_is_better=False)
        secondary_details[key] = c
        secondary_pvals[key] = c["wilcoxon_one_sided_p"]
    secondary_holm = holm_bonferroni(secondary_pvals)

    # Additional mechanistic / ablation contrasts
    diagnostics = {
        "P1_DISCOVERY_COUNT_A_vs_B": paired_contrast_summary(
            a_p1_disc, [r["arms"]["B"]["phase1"]["exact_discovered_count"] for r in rows], higher_is_better=True
        ),
        "P1_MSE_A_vs_A_NO_STEER": paired_contrast_summary(
            a_p1, [r["arms"]["A_NO_STEER"]["phase1"]["laws_mean_mse"] for r in rows], higher_is_better=False
        ),
        "P1_MSE_A_vs_A_REUSE_BLOCKED_INQUIRY": paired_contrast_summary(
            a_p1, [r["arms"]["A_REUSE_BLOCKED_INQUIRY"]["phase1"]["laws_mean_mse"] for r in rows], higher_is_better=False
        ),
        "P2_SHIFT_MSE_A_vs_A_PARAM_ONLY": paired_contrast_summary(
            a_p2, [r["arms"]["A_PARAM_ONLY"]["phase2_refutation"]["shifted_law_mse_post"] for r in rows], higher_is_better=False
        ),
        "P3_REUSE_ALLOW_vs_SHUFFLE": paired_contrast_summary(a_al, a_sh, higher_is_better=True),
    }

    # Phase 2 breakdown by shift kind
    shift_breakdown: Dict[str, Any] = {}
    for sk in ("SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"):
        sub = [r for r in rows if r["shift_kind"] == sk]
        if not sub:
            continue
        shift_breakdown[sk] = {
            "n_worlds": len(sub),
            "by_arm": {
                arm: {
                    "recovery_rate": round(mean(float(r["arms"][arm]["phase2_refutation"]["shifted_law_recovered"]) for r in sub), 4),
                    "mean_post_mse": round(mean(r["arms"][arm]["phase2_refutation"]["shifted_law_mse_post"] for r in sub), 5),
                }
                for arm in ("A", "A_PARAM_ONLY", "A_NO_STEER", "A_REUSE_BLOCKED_INQUIRY", "B", "C", "D", "E", "F", "G")
            },
        }

    # Clean deterministic transfer contrasts
    c_rows = clean_res["per_world"]
    ca_p1 = [r["arms"]["A"]["phase1"]["laws_mean_mse"] for r in c_rows]
    clean_contrasts = {
        f"CLEAN_MSE_A_vs_{comp}": paired_contrast_summary(
            ca_p1, [r["arms"][comp]["phase1"]["laws_mean_mse"] for r in c_rows], higher_is_better=False
        )
        for comp in ("B", "C", "D", "E", "F", "G")
    }

    # Provenance & gate checks
    total_a_q = sum(r["arms"]["A"]["phase1"]["questions_generated"] for r in rows)
    total_a_core_q = sum(r["arms"]["A"]["phase1"]["core_provenance_questions"] for r in rows)
    rq2 = main_res["rq2_paired_interventions"]
    null_fpr = null_res["worlds_with_any_false_positive"] / max(1, null_res["n_null_worlds"])

    gates = {
        "all_primary_holm_rejected_0_05": all(v["reject_0_05"] for v in primary_holm.values()),
        "all_secondary_phase2_holm_rejected_0_05": all(v["reject_0_05"] for v in secondary_holm.values()),
        "rq2_a_form_exact_zero": rq2["action_diffs_from_A"]["A_FORM"] == 0,
        "rq2_a_content_above_0_50": rq2["action_diff_rates"]["A_CONTENT"] >= 0.50,
        "null_noise_fpr_below_0_05": null_fpr <= 0.05,
        "resume_determinism_all_bit_exact": bool(main_res["all_resume_determinism_bit_exact"]),
        "leakage_audit_clean": bool(main_res["leakage_audit"]["clean"]),
        "core_provenance_100pct": (total_a_q > 0 and total_a_q == total_a_core_q),
    }

    return {
        "schema": "pm_p18_confirmation_result_v1",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_sha256": freeze["freeze_manifest_sha256"],
        "frozen_code_verified_unchanged": all(
            sha_file(REPO_ROOT / rel) == h for rel, h in freeze["frozen_code_sha256"].items()
        ),
        "gates": gates,
        "primary_holm_bonferroni": primary_holm,
        "primary_contrast_details": primary_details,
        "secondary_phase2_holm_bonferroni": secondary_holm,
        "secondary_phase2_contrast_details": secondary_details,
        "mechanistic_and_ablation_diagnostics": diagnostics,
        "phase2_shift_kind_breakdown": shift_breakdown,
        "rq2_paired_interventions": rq2,
        "core_question_provenance": {
            "arm_A_total_phase1_questions": total_a_q,
            "arm_A_core_generated_questions": total_a_core_q,
            "core_generated_fraction": round(total_a_core_q / max(1, total_a_q), 6),
        },
        "main_summary_by_arm": main_res["summary_by_arm"],
        "main_wall_seconds": main_res["wall_seconds"],
        "null_noise_confirmation": null_res,
        "clean_deterministic_summary_by_arm": clean_res["summary_by_arm"],
        "clean_deterministic_contrasts": clean_contrasts,
        "clean_wall_seconds": clean_res["wall_seconds"],
        "main_per_world": main_res["per_world"],
        "clean_per_world": clean_res["per_world"],
    }


def main() -> None:
    freeze = create_or_load_freeze()
    # Verify frozen code hashes match manifest BEFORE execution
    for rel, expected in freeze["frozen_code_sha256"].items():
        actual = sha_file(REPO_ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"INTEGRITY_FAILURE: frozen file drifted: {rel}")

    main_seeds = freeze["confirmation_seeds"]["main_worlds"]
    null_seeds = freeze["confirmation_seeds"]["null_noise_worlds"]
    clean_seeds = freeze["confirmation_seeds"]["clean_deterministic_worlds"]

    print(f"Freeze SHA-256: {freeze['freeze_manifest_sha256']}")
    print(f"Running confirmation: main={len(main_seeds)} worlds, null={len(null_seeds)} worlds, clean={len(clean_seeds)} worlds (max_workers=2)")

    main_res = run_batch(
        main_seeds,
        core_version="v5",
        include_noise_trap=True,
        obs_noise_std=0.012,
        phase1_steps=110,
        phase2_steps=55,
        arms=ALL_ARMS,
        max_workers=2,
        record_trace_for_first=True,
    )
    trace = main_res.pop("sample_trace_chain", None)
    null_res = run_null_noise_fpr_test(null_seeds, core_version="v5", steps=100)
    clean_res = run_batch(
        clean_seeds,
        core_version="v5",
        include_noise_trap=False,
        obs_noise_std=0.0,
        phase1_steps=110,
        phase2_steps=55,
        arms=CORE_ARMS,
        max_workers=2,
        record_trace_for_first=False,
    )

    final = evaluate_confirmation(freeze, main_res, null_res, clean_res)
    RESULT_PATH.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if trace:
        TRACE_PATH.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")

    print("\n=== CONFIRMATION STUDY COMPLETE ===")
    print("Gates:", json.dumps(final["gates"], indent=2))
    print("Primary Holm-Bonferroni:", json.dumps(final["primary_holm_bonferroni"], indent=2))
    print("Secondary Phase 2 Holm-Bonferroni:", json.dumps(final["secondary_phase2_holm_bonferroni"], indent=2))
    print("RQ2 Paired Diffs:", json.dumps(final["rq2_paired_interventions"], indent=2))
    print("Null Noise FPR:", {k: v for k, v in null_res.items() if k != "per_seed"})


if __name__ == "__main__":
    main()
