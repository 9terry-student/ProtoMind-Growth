"""Host-owned development protocol for a real InquiryCore causal test."""
from pathlib import Path
from hashlib import sha256

from .core import sha_file

CASES = {
    "noisy_threshold": "noisy held-out observations with variable latent thresholds and action effects",
    "shifted_observations": "a held-out observation-distribution shift with unchanged action laws",
    "distractor_competition": "a competing genuine action effect and held-out observations",
}


def proposal_for(portfolio, cycle_id):
    case = portfolio["core_case"]
    return {
        "hypothesis_id": f"H-PM-CODEX-A-{case.upper().replace('_', '-')}-{cycle_id[3:].upper()}",
        "parent_hypothesis_id": portfolio["parent_hypothesis_id"],
        "follow_up_rationale": "Reserved causal development slot on the pinned, observation-only InquiryCore.",
        "question": f"Does intervening on internally generated questions change action and improve held-out prediction in {CASES[case]}?",
        "hypothesis": "The natural-question policy reduces mean held-out prediction MSE by at least 0.015 "
                      "against question removal, wins on at least 6 of 8 roots, and changes same-state action "
                      "choices on at least 6 roots.",
        "competing_hypothesis": "Questions change action allocation without improving held-out prediction, "
                                "or the question-free policy already selects equivalent actions.",
        "mechanism": "Clone matched pretrained state; vary only the question channel at the action boundary. "
                     "Measure environment feedback, verified knowledge and later reuse.",
        "treatment_arm": "Natural InquiryCore-generated questions routed to the policy.",
        "control_arm": "Question removal (primary), content substitution, random actions, and simple pooled prediction "
                       "on the same observation and budget.",
        "falsifier": "Falsified if absolute MSE reduction is below 0.015, fewer than 6 of 8 roots win, "
                     "or same-state question removal changes action on fewer than 6 roots.",
        "claim_limit": "Scoped to the pinned InquiryCore and synthetic CPU development environments. "
                       "The experiment hypothesis belongs to the external supervisor.",
        "metrics_plan": ["paired held-out MSE on equal environment roots", "same-state removal and substitution contrasts",
                         "verified knowledge updates and later rule use", "matched ablation and random-arm outcomes"],
        "dev_seed_count": 8,
        "budget_seconds": 45,
        "research_topic": "A",
        "generator_spec": f"Each issued root independently samples action effects, threshold, sensor axis, ordered "
                          f"observations and transition noise. Case: {case}. Use common pretraining and separate heldout observations.",
        "novelty_rationale": f"Directly tests action-channel causality for the actual InquiryCore under {CASES[case]}.",
    }


def executor_payload():
    source = Path(__file__).with_name("continuous_core_assay.py").read_text(encoding="utf-8")
    return {"summary": "Host-owned, pinned InquiryCore causal development assay", "python_source": source}


def contract_for(portfolio, core_source):
    return {
        "schema": "pm_continuous_cpu_core_causal_assay_v1",
        "case": portfolio["core_case"],
        "core_sha256": sha_file(core_source),
        "assay_sha256": sha256(executor_payload()["python_source"].encode()).hexdigest(),
        "hypothesis_owner": "HOST_DEVELOPMENT_PROTOCOL",
        "minimum_mse_gain": 0.015,
        "minimum_root_wins": 6,
        "minimum_roots_with_action_change": 6,
        "arms": ["natural", "question_removed", "question_replaced", "random", "simple_learner"],
    }


def interpretation_for(result):
    valid = result["controls_passed"]
    falsified = result["falsifier_triggered"]
    m = result["comparison"]
    changed = result["treatment_metrics"]["changed_roots"]
    substituted = result["treatment_metrics"]["substitution_changed_roots"]
    return {
        "assessment": "INCONCLUSIVE" if not valid else "FALSIFIED" if falsified else "SUPPORTED",
        "summary": f"Natural-question vs removal held-out MSE: {m['treatment_mean']:.6f} vs "
                   f"{m['control_mean']:.6f}. Same-state removal changed action on {changed}/8 roots "
                   f"and substitution on {substituted}/8 roots.",
        "control_analysis": "Matched starting checkpoints and observation budgets; substitution, random actions, "
                            "and pooled predictions are separately measured.",
        "falsification_result": "The host applied the preregistered MSE, directional-win and action-change thresholds.",
        "theory_update": "This measures a question channel in the pinned observation-only InquiryCore.",
        "limitations": "Synthetic development worlds, one pinned component and an environment-root matched comparison.",
        "next_experiment": "Test a preregistered change of observation distribution or a competing action effect.",
        "information_value": "material" if valid else "low",
    }
