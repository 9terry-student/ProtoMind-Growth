"""Preregister independently reviewed Director hypotheses for fixed observation-only assays."""

from math import fsum
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .continuous_portfolio import CORE_TRACK
from .core import atomic_write_json, canonical, load_json, sha_file

SCHEMA = "pm_continuous_cpu_director_core_v1"
SEED_COUNT = 8
MINIMUM_PAIRED_WINS = 6
CPU_BUDGET_SECONDS = 45
CASES = {
    "knowledge_revision_routing": {
        "intervention": "In the same InquiryCore state, use routed predictions or mask the stored rule at readout using its pooled prediction. Measure both after a reversal and under a stable-world control.",
        "control": "Pooled estimates from the identical observed experience; stable-world matched diagnostic.",
        "metric": "post_change_prediction_mse", "gain": 0.02,
        "regime_specificity": "The directional routing gap after reversal must exceed its stable-world gap.",
        "budget": {"warm_observations": 48, "new_observations": 24, "heldout_observations": 18},
    },
    "question_priority_regret": {
        "intervention": "Select Core's highest-scored generated question or select a genuinely generated question for the least-observed action. Both arms use the same Core feedback and learning path.",
        "control": "Observation-coverage ranking of the same candidate question set at each decision; use the same fallback when the set is empty.",
        "metric": "heldout_one_step_regret", "gain": 0.025,
        "budget": {"warm_observations": 24, "new_observations": 28, "heldout_observations": 18},
    },
}
DRAFT_FIELDS = ("question", "hypothesis", "rival_hypothesis", "mechanism", "prior_evidence_link",
                "distinguishing_prediction", "falsifier_rationale")


def available_families(completed, failures):
    used = {row.get("core_intervention", {}).get("case") for row in completed}
    used.update(row.get("director_core_family") for row in failures)
    return {case: design for case, design in CASES.items() if case not in used}


def prepare_contract(cycle, portfolio, memory, failures, call_role, envelope):
    """Persist the input snapshot, receipt and preregistration before any seed is issued."""
    hold = cycle / "CORE_CONTRACT_HOLD.json"
    if hold.is_file():
        return portfolio
    families = available_families(memory["completed_cycles"], failures)
    if not families:
        atomic_write_json(hold, {"reason": "NO_UNUSED_VERIFIED_CORE_ASSAY_FAMILY", "opportunity": portfolio["allocation_opportunity"]})
        return portfolio

    ctx_path = cycle / "CORE_CONTEXT.json"
    core = cycle / "CORE_CANDIDATE.py"
    assay = cycle / "CORE_ASSAY.py"
    for destination, name in ((core, "e0_inquiry_core.py"), (assay, "continuous_core_discovery_assay.py")):
        if not destination.is_file():
            source = Path(__file__).with_name(name).read_text(encoding="utf-8")
            with NamedTemporaryFile(dir=cycle, delete=False, mode="w", encoding="utf-8", newline="\n") as file:
                file.write(source)
                file.flush()
                os.fsync(file.fileno())
            os.replace(file.name, destination)
    if not ctx_path.is_file():
        fields = ("cycle_id", "hypothesis_id", "hypothesis_origin", "assessment", "comparison", "core_intervention")
        earlier = [{key: row[key] for key in fields if key in row} for row in memory["completed_cycles"]
                   if row.get("core_intervention")]
        atomic_write_json(ctx_path, {
            "memory_revision": memory["revision"], "core_sha256": sha_file(core), "assay_sha256": sha_file(assay),
            "available_assays": families, "previous_core_results": earlier,
            "recent_contract_holds": [row["core_contract_hold"] for row in memory["completed_cycles"]
                                      if row.get("core_contract_hold")][-6:],
            "seed_count": SEED_COUNT, "minimum_paired_wins": MINIMUM_PAIRED_WINS,
            "cpu_budget_seconds": CPU_BUDGET_SECONDS,
        })
    ctx = load_json(ctx_path)
    if (ctx["memory_revision"] != memory["revision"] or ctx["available_assays"] != families
            or ctx["core_sha256"] != sha_file(core) or ctx["assay_sha256"] != sha_file(assay)):
        raise RuntimeError("INTEGRITY_FAILURE:Director Core context changed")
    contract_path = cycle / "CORE_PREREGISTRATION.json"
    if contract_path.is_file():
        contract = load_json(contract_path)
        verify_contract(cycle, contract)
        case = contract["case"]
    else:
        stage = "director"
        proposed_case = None
        try:
            draft = call_role(cycle / "roles" / "core-contract-director", "director", director_prompt(ctx, core), envelope)
            normalized = validate_draft(draft, ctx)
            proposed_case = normalized["case"]
            stage = "independent_review"
            review = call_role(cycle / "roles" / "core-contract-review", "critic",
                               reviewer_prompt(ctx, core, normalized), envelope)
            if (not isinstance(review, dict) or set(review) != {"verdict", "reason"}
                    or review["verdict"] not in ("ACCEPT", "HOLD") or not isinstance(review["reason"], str)
                    or not review["reason"].strip() or len(review["reason"]) > 1000):
                raise ValueError("review receipt must contain a valid verdict and bounded reason")
            if review["verdict"] != "ACCEPT":
                raise ValueError("independent review held the contract: " + review["reason"])
        except ValueError as exc:
            atomic_write_json(hold, {"stage": stage, "case": proposed_case, "reason": str(exc)[:1100],
                                     "opportunity": portfolio["allocation_opportunity"]})
            return portfolio
        case = normalized["case"]
        design = families[case]
        contract = {
            "schema": SCHEMA, "cycle_id": cycle.name, "case": case, "hypothesis_owner": "CODEX_DIRECTOR",
            "context_sha256": sha_file(ctx_path), "core_sha256": ctx["core_sha256"], "assay_sha256": ctx["assay_sha256"],
            "director_response_sha256": sha_file(cycle / "roles/core-contract-director/RESULT.json"),
            "independent_review_sha256": sha_file(cycle / "roles/core-contract-review/RESULT.json"),
            "hypothesis": normalized, "design": design, "seed_count": ctx.get("seed_count", SEED_COUNT),
            "minimum_paired_wins": ctx.get("minimum_paired_wins", MINIMUM_PAIRED_WINS),
            "cpu_budget_seconds": ctx.get("cpu_budget_seconds", CPU_BUDGET_SECONDS),
            "seed_scope": "continuous_cpu development only",
            "preservation": "Keep preregistration, matched per-root results, both execution receipts and traces including negative results.",
            "metric_direction": normalized["direction"], "outcome_basis": "effect size and paired wins on the primary endpoint",
        }
        atomic_write_json(contract_path, contract)
    candidate = dict(portfolio["candidates"]["A"], eligible=True)
    parent = next((row["hypothesis_id"] for row in reversed(memory["completed_cycles"])
                   if row.get("research_topic") == "A"), "BASE-MEM-REV23")
    updated = {**portfolio, "selected_topic": "A", "allocation_track": CORE_TRACK,
               "reason": "reserved_core_independently_reviewed_director_contract",
               "core_case": case, "core_hypothesis_origin": "CODEX_DIRECTOR",
               "parent_hypothesis_id": parent,
               "core_preregistration_sha256": sha_file(contract_path),
               "candidates": {topic: dict(entry, eligible=False) for topic, entry in portfolio["candidates"].items()} | {"A": candidate}}
    return updated


def director_prompt(context, core):
    return ("You are the ProtoMind Continuous CPU Director. Propose a new falsifiable hypothesis about this actual frozen "
            "InquiryCore. Analyze the implementation and the prior observed comparisons, including negative results. "
            "The supplied assay definitions are fixed instrumentation. Pick one unused case and state a competing mechanism "
            "and directional expected primary endpoint. No external answers, latent rules, seeds, firmware changes, or code. "
            f"Your falsifier must cover the listed minimum mean effect and at least {context.get('minimum_paired_wins', MINIMUM_PAIRED_WINS)} "
            f"of {context.get('seed_count', SEED_COUNT)} paired roots in the expected direction, plus any listed regime specificity. "
            "If choosing a previously held family, explain how this draft addresses the recorded reason. "
            "Action changes alone are not evidence of better prediction, planning, or knowledge revision. "
            f"Return JSON with case, direction (treatment_better or treatment_worse), prior_cycle_id (one evidence ID), and "
            f"nonempty text fields {', '.join(DRAFT_FIELDS)}. If no valid hypothesis is possible, use an empty object. "
            "Put the JSON object as a string in the response_json field of the transport envelope.\n"
            f"EVIDENCE AND AVAILABLE ASSAYS\n{canonical(context)}\nFROZEN CORE SOURCE\n{core.read_text(encoding='utf-8')}")


def validate_draft(draft, context):
    if not isinstance(draft, dict) or set(draft) != {*DRAFT_FIELDS, "case", "direction", "prior_cycle_id"}:
        raise ValueError("Director contract does not match the restricted draft schema")
    if not isinstance(draft["case"], str) or draft["case"] not in context["available_assays"]:
        raise ValueError("mechanism has no unused independently implementable assay")
    if draft["direction"] not in ("treatment_better", "treatment_worse"):
        raise ValueError("expected primary endpoint direction must be preregistered")
    ids = [row["cycle_id"] for row in context["previous_core_results"]]
    if draft["prior_cycle_id"] not in ids:
        raise ValueError("cited prior Core evidence was not supplied")
    if any(not isinstance(draft[field], str) or not (16 <= len(draft[field].strip()) <= 1000) for field in DRAFT_FIELDS):
        raise ValueError("missing or unbounded causal hypothesis fields")
    if draft["hypothesis"].strip().casefold() == draft["rival_hypothesis"].strip().casefold():
        raise ValueError("hypothesis and rival must make different predictions")
    return draft


def reviewer_prompt(context, core, draft):
    return ("You are an independent Core methods reviewer. Reject by default if the draft does not cite the observed evidence "
            "accurately, rephrases a prior mechanism, infers an unsupported capability, introduces leakage, or its claimed "
            "causal contrast, direction and falsifier cannot be tested by the supplied code and frozen design. "
            "Return only a response_json string containing an object with verdict ACCEPT or HOLD and a specific reason. "
            "Evaluate a development experiment only.\n"
            f"DRAFT\n{canonical(draft)}\nDESIGN AND EVIDENCE\n{canonical(context)}\n"
            f"FROZEN CORE SOURCE\n{core.read_text(encoding='utf-8')}\n"
            f"FROZEN ASSAY SOURCE\n{core.with_name('CORE_ASSAY.py').read_text(encoding='utf-8')}")


def verify_contract(cycle, contract):
    bindings = {
        "context_sha256": "CORE_CONTEXT.json", "core_sha256": "CORE_CANDIDATE.py", "assay_sha256": "CORE_ASSAY.py",
        "director_response_sha256": "roles/core-contract-director/RESULT.json",
        "independent_review_sha256": "roles/core-contract-review/RESULT.json",
    }
    if (contract.get("schema") != SCHEMA or contract.get("cycle_id") != cycle.name
            or contract.get("hypothesis_owner") != "CODEX_DIRECTOR"
            or any(not (cycle / name).is_file() or sha_file(cycle / name) != contract.get(key)
                   for key, name in bindings.items())):
        raise RuntimeError("INTEGRITY_FAILURE:Director Core preregistration binding drift")
    context = load_json(cycle / "CORE_CONTEXT.json")
    draft = load_json(cycle / bindings["director_response_sha256"])
    review = load_json(cycle / bindings["independent_review_sha256"])
    if (draft != contract["hypothesis"] or review.get("verdict") != "ACCEPT"
            or draft["case"] != contract["case"] or draft["direction"] != contract["metric_direction"]
            or context["available_assays"].get(contract["case"]) != contract["design"]):
        raise RuntimeError("INTEGRITY_FAILURE:Director Core preregistration decision drift")


def proposal_for(contract, portfolio, expected_parent, cycle_id):
    draft, design = contract["hypothesis"], contract["design"]
    falsifier = (f"{design['metric']} must favor {contract['metric_direction']} by at least {design['gain']} "
                 f"with at least {contract['minimum_paired_wins']} paired wins.")
    if design.get("regime_specificity"):
        falsifier += " " + design["regime_specificity"]
    return {
        "hypothesis_id": f"H-PM-CODEX-A-{contract['case'].replace('_', '-').upper()}-{cycle_id[3:].upper()}",
        "parent_hypothesis_id": expected_parent, "follow_up_rationale": draft["prior_evidence_link"],
        "research_topic": portfolio["selected_topic"], "question": draft["question"],
        "hypothesis": draft["hypothesis"], "competing_hypothesis": draft["rival_hypothesis"],
        "mechanism": draft["mechanism"], "treatment_arm": design["intervention"], "control_arm": design["control"],
        "falsifier": falsifier + " Otherwise falsified if controls pass.",
        "claim_limit": "InquiryCore synthetic development only. A behavioral change does not suffice.",
        "metrics_plan": [design["metric"], "prediction MSE", "one-step planning regret when applicable",
                         "action changes", "verified knowledge updates and retained rule counts"],
        "dev_seed_count": contract["seed_count"], "budget_seconds": contract["cpu_budget_seconds"],
        "generator_spec": f"Frozen {contract['case']} assay with matched observation-only arm budgets {design['budget']}.",
        "novelty_rationale": draft["distinguishing_prediction"],
    }


def interpretation_for(contract, result):
    comp = result["comparison"]
    return {
        "assessment": "INCONCLUSIVE" if not result["controls_passed"] else
                      "FALSIFIED" if result["falsifier_triggered"] else "SUPPORTED",
        "summary": f"{comp['primary_metric']} treatment {comp['treatment_mean']:.6f}, control {comp['control_mean']:.6f}.",
        "control_analysis": "Matched observations, paired roots and independently replayed fixed interventions.",
        "falsification_result": result["falsifier_detail"],
        "theory_update": f"Development evidence for the directional {contract['case']} contrast only.",
        "limitations": "A pinned InquiryCore component, synthetic dynamics and development roots; no general planning claim.",
        "next_experiment": "Evaluate a distinct causally testable mechanism using the retained negative and positive evidence.",
        "information_value": "material" if result["controls_passed"] else "low",
    }


def check_outcome(contract, result):
    comparison = result["comparison"]
    direction = -1 if contract["metric_direction"] == "treatment_better" else 1
    paired_wins = comparison["wins"] if direction < 0 else comparison["losses"]
    fail = (direction * comparison["delta"] < contract["design"]["gain"]
            or paired_wins < contract["minimum_paired_wins"])
    diagnostics = [root.get("diagnostics", {}) for root in result["per_seed"]]
    exposure = "initial_rules" if contract["case"] == "knowledge_revision_routing" else "questions_generated"
    required = {exposure, "action_changes", "treatment_verified_updates"}
    if (any(not isinstance(row, dict) or any(type(row.get(key)) is not int or row[key] < 0 for key in required)
            or type(row.get("equal_observation_counts")) is not bool for row in diagnostics)):
        raise RuntimeError("INTEGRITY_FAILURE:Director Core diagnostic measurements missing")
    if contract["design"].get("regime_specificity"):
        stable_gap = fsum(row["stable_routed_mse"] - row["stable_masked_mse"] for row in diagnostics) / len(diagnostics)
        fail = fail or direction * (comparison["delta"] - stable_gap) <= 0
    if (comparison["primary_metric"] != contract["design"]["metric"]
            or comparison["higher_is_better"] or result["falsifier_triggered"] != fail
            or result["controls_passed"] != (sum(row[exposure] > 0 for row in diagnostics) >= 6
                                             and all(row["equal_observation_counts"] for row in diagnostics))):
        raise RuntimeError("INTEGRITY_FAILURE:Director Core primary endpoint or falsifier mismatch")
