"""ProtoMind Charter P18 contract: Autonomous Scientific Theory Creation, isolation audits, and structured evaluation."""

from __future__ import annotations

import ast
from typing import Any, Dict, Iterable, List, Optional, Sequence

P18_CHARTER_VERSION = "P01-P18"

P18_OBJECTIVE = (
    "Autonomous Scientific Theory Creation: develop a nonlinguistic intelligence capable of "
    "autonomously forming, testing, revising, and extending novel concepts, representations, "
    "explanatory theories, and scientific or mathematical knowledge through environmental interaction, "
    "internal reasoning, thought experiments, and formally verifiable inference, without injecting "
    "human scientific answers as learned knowledge."
)

PRECURSOR_RESEARCH_SCOPE = (
    "Learning principles, dynamic/non-fixed architectures, world models, memory/routing, and "
    "compositional generalization are precursor mechanism studies toward P18 Autonomous Scientific "
    "Theory Creation. Intermediate metrics (relation discovery, prediction MSE reduction, memory "
    "growth, planning success rate, compositional generalization, benchmark scores) are intermediate "
    "validations rather than ultimate success criteria. No structure (cells, Router, World Model, "
    "Mamba, Transformer, hinge, LUT, latent representation, gradient learning) is fixed as a "
    "mandatory final architecture."
)

FUNCTIONAL_CAPABILITIES: tuple[str, ...] = (
    "A_autonomous_concept_and_hypothesis_generation",
    "B_explanatory_system_and_prediction_generation",
    "C_competing_hypothesis_discrimination",
    "D_evidence_driven_theory_revision",
    "E_knowledge_reuse_and_transfer",
    "F_formal_knowledge_discovery",
)

INITIALIZATION_REGIMES: tuple[str, ...] = (
    "COLD_START",
    "ACCUMULATED_KNOWLEDGE",
    "EXTERNALLY_INITIALIZED",
)

PROVENANCE_CATEGORIES: tuple[str, ...] = (
    "HUMAN_SPECIFIED_PRIOR",
    "EXTERNAL_RESEARCH_AGENT",
    "PROTOMIND_CORE_GENERATED",
    "EVALUATOR_ONLY",
)

VERIFICATION_DOMAINS: tuple[str, ...] = (
    "EMPIRICAL",
    "FORMAL",
    "HYBRID",
)

CANONICAL_RESEARCH_DOMAINS: tuple[str, ...] = (
    "concept_and_representation_invention",
    "autonomous_scientific_inquiry",
    "theory_formation_prediction_and_falsification",
    "internal_reasoning_and_mathematical_discovery",
)

CYCLE_OUTCOME_CLASSES: tuple[str, ...] = (
    "VERIFIED_SCIENTIFIC_DISCOVERY",
    "HYPOTHESIS_FALSIFICATION_OR_BOTTLENECK_ISOLATION",
    "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY",
    "CAPABILITY_PERFORMANCE_OR_EFFICIENCY_GAIN",
    "RESEARCH_AUTOMATION_OR_INFRA_IMPROVEMENT",
    "INCONCLUSIVE_UNRESOLVED",
)

DISCOVERY_TIERS: tuple[str, ...] = (
    "NONE_OR_PRECURSOR",
    "INDEPENDENT_REDISCOVERY",
    "ENVIRONMENT_NOVEL_RULE",
    "HUMAN_UNKNOWN_DISCOVERY",
)

NON_SUCCESS_RESEARCH_REVIEW_VERDICTS: tuple[str, ...] = (
    "PARTIAL_VERIFIED_BUDGET_EXCEEDED",
    "INCOMPLETE_TIMEOUT",
)

PRIOR_KNOWLEDGE_INVENTORY_KEYS: tuple[str, ...] = (
    "initial_parameters_and_pretraining",
    "prior_experience_and_accumulated_knowledge",
    "human_provided_structures_grammars_objectives",
    "prespecified_hypotheses_and_search_space",
    "external_agent_intervention_scope",
    "protomind_core_generated_artifacts",
    "evaluator_only_hidden_truth",
)

INFORMATION_FLOW_CHANNELS: tuple[str, ...] = (
    "data",
    "prompts",
    "teacher_signals",
    "rewards",
    "model_initialization",
    "memory",
    "training_loss",
    "evaluation_path",
)

SELECTION_RATIONALE_KEYS: tuple[str, ...] = (
    "prior_falsifications_reviewed",
    "primary_bottleneck_targeted",
    "expected_information_gain",
    "cost_budget_justification",
    "redundancy_and_non_repetition_check",
    "core_autonomous_discovery_relevance",
    "goal_objective_alignment",
)

STRUCTURED_REPORT_FIELDS: tuple[str, ...] = (
    "scientific_question",
    "prior_knowledge_inventory",
    "hypothesis_origin",
    "core_generated_discoveries",
    "competing_explanations",
    "functional_capability_tested",
    "causal_evidence",
    "novel_prediction_evidence",
    "formal_verification_evidence",
    "falsification_result",
    "capability_progress",
    "information_gain",
    "compute_and_interaction_cost",
    "next_research_implications",
)

_EVALUATOR_ONLY_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "oracle_truth",
        "true_relations",
        "true_th",
        "true_c",
        "phase_boundaries",
        "hidden_laws",
        "target_theorems",
        "ground_truth_proofs",
        "blind_world_spec",
    }
)

_EXTERNAL_TRANSFER_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "external_discovered_theories",
        "external_teacher_answers",
        "pretrained_concept_labels",
        "external_solution_rules",
        "teacher_signal",
        "injected_theory",
    }
)

_CORE_FUNCTION_PREFIXES: tuple[str, ...] = (
    "init",
    "predict",
    "update",
    "act",
    "train",
    "discover",
    "reason",
    "infer",
    "propose",
    "revise",
)

_CORE_ORACLE_TOKENS: tuple[str, ...] = (
    "blindworld",
    "blindworldspec",
    "collect_blind",
    "oracle_truth",
    "true_th",
    "true_c",
    "phase_boundaries",
    "hidden_law",
    "ground_truth",
)

_CORE_EXTERNAL_LEAK_TOKENS: tuple[str, ...] = (
    "external_teacher",
    "external_theory",
    "injected_theory",
    "teacher_answer",
    "external_answer",
    "oracle_reward",
    "oracle_loss",
    "oracle_signal",
)


def build_goal_payload(
    *,
    agent_id: str,
    authority_id: str,
    kaggle_prefix: str,
    git_branch: str,
    existing_goal: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build GOAL.json payload with P18 Autonomous Scientific Theory Creation objective."""
    base = dict(existing_goal or {})
    return {
        "agent_id": base.get("agent_id", agent_id),
        "authority_id": base.get("authority_id", authority_id),
        "charter": P18_CHARTER_VERSION,
        "normal_max_cycles": base.get("normal_max_cycles", None),
        "max_versions": base.get("max_versions", None),
        "fixed_final_architecture": base.get("fixed_final_architecture", None),
        "objective": P18_OBJECTIVE,
        "precursor_research_scope": PRECURSOR_RESEARCH_SCOPE,
        "top_level_goal_change_requires_user": True,
        "resources": base.get("resources", ["cpu", "free_gpu_if_available"]),
        "kaggle_prefix": base.get("kaggle_prefix", kaggle_prefix),
        "git_branch": base.get("git_branch", git_branch),
    }


def is_p18_goal_active(goal: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(goal, dict):
        return False
    if goal.get("charter") == P18_CHARTER_VERSION:
        return True
    obj = str(goal.get("objective") or "")
    return "Autonomous Scientific Theory Creation" in obj or "P18" in obj


def _normalize_capabilities(raw: Any) -> List[str]:
    if isinstance(raw, str) and raw.strip():
        caps = [c.strip() for c in raw.split(",") if c.strip()]
    elif isinstance(raw, list) and all(isinstance(x, str) and x.strip() for x in raw):
        caps = [x.strip() for x in raw]
    else:
        raise RuntimeError("WAIT_AUTHORITY:p18_invalid_functional_capability_tested")
    invalid = [c for c in caps if c not in FUNCTIONAL_CAPABILITIES]
    if not caps or invalid:
        raise RuntimeError(f"WAIT_AUTHORITY:p18_unknown_functional_capabilities:{invalid}")
    return caps


def validate_p18_proposal(
    proposal: Dict[str, Any],
    *,
    require_structured_fields: bool = True,
    from_external_director: bool = True,
) -> Dict[str, Any]:
    """Validate P18 charter isolation, origin honesty, empirical/formal separation, and structured fields."""
    if proposal.get("top_level_goal_override") or proposal.get("modify_charter_p01_p18"):
        raise RuntimeError("FORBIDDEN_OPERATION:top_level_objective_change_requires_user")

    ext_transfer = proposal.get("external_knowledge_transfer")
    indep_claim = proposal.get("independent_core_discovery_claim")
    init_regime = proposal.get("initialization_regime")
    hyp_origin = proposal.get("hypothesis_origin")
    verif_domain = proposal.get("verification_domain")

    if (
        proposal.get("external_knowledge_injected_to_core") is True
        or proposal.get("external_theory_injected_to_core") is True
    ):
        if ext_transfer is not True or indep_claim is True:
            raise RuntimeError("FORBIDDEN_OPERATION:external_knowledge_injected_to_independent_core")

    if ext_transfer is True and indep_claim is True:
        raise RuntimeError("FORBIDDEN_OPERATION:external_transfer_cannot_claim_independent_discovery")

    if init_regime == "EXTERNALLY_INITIALIZED" and indep_claim is True:
        raise RuntimeError("FORBIDDEN_OPERATION:externally_initialized_cannot_claim_independent_discovery")

    if hyp_origin == "PROTOMIND_CORE_GENERATED" and (
        from_external_director or proposal.get("problem_setter") != "PROTOMIND_CORE_AT_RUNTIME"
    ):
        raise RuntimeError("INTEGRITY_FAILURE:external_director_problem_reclassified_as_core_self_set")

    if verif_domain == "FORMAL" and proposal.get("claims_empirical_natural_law") is True:
        raise RuntimeError("INTEGRITY_FAILURE:formal_proof_cannot_claim_empirical_law_without_experiment")
    if verif_domain == "EMPIRICAL" and proposal.get("claims_formal_proof") is True:
        raise RuntimeError("INTEGRITY_FAILURE:empirical_run_cannot_claim_formal_proof")

    if not require_structured_fields:
        return {"p18_validated": True, "strict": False}

    research_domain = proposal.get("research_domain")
    if not isinstance(research_domain, str) or not research_domain.strip():
        raise RuntimeError("WAIT_AUTHORITY:p18_missing_research_domain")

    caps = _normalize_capabilities(proposal.get("functional_capability_tested"))

    if verif_domain not in VERIFICATION_DOMAINS:
        raise RuntimeError(f"WAIT_AUTHORITY:p18_invalid_verification_domain:{verif_domain}")

    if init_regime not in INITIALIZATION_REGIMES:
        raise RuntimeError(f"WAIT_AUTHORITY:p18_invalid_initialization_regime:{init_regime}")

    if hyp_origin not in ("HUMAN_SPECIFIED_PRIOR", "EXTERNAL_RESEARCH_AGENT", "PROTOMIND_CORE_GENERATED"):
        raise RuntimeError(f"WAIT_AUTHORITY:p18_invalid_hypothesis_origin:{hyp_origin}")

    if not isinstance(ext_transfer, bool):
        raise RuntimeError("WAIT_AUTHORITY:p18_non_bool_external_knowledge_transfer")
    if not isinstance(indep_claim, bool):
        raise RuntimeError("WAIT_AUTHORITY:p18_non_bool_independent_core_discovery_claim")

    inv = proposal.get("prior_knowledge_inventory")
    if not isinstance(inv, dict):
        raise RuntimeError("WAIT_AUTHORITY:p18_missing_prior_knowledge_inventory")
    for key in PRIOR_KNOWLEDGE_INVENTORY_KEYS:
        val = inv.get(key)
        if not isinstance(val, (str, list)) or (isinstance(val, str) and not val.strip()):
            raise RuntimeError(f"WAIT_AUTHORITY:p18_incomplete_prior_knowledge_inventory:{key}")

    sel = proposal.get("selection_rationale")
    if not isinstance(sel, dict):
        raise RuntimeError("WAIT_AUTHORITY:p18_missing_selection_rationale")
    for key in SELECTION_RATIONALE_KEYS:
        val = sel.get(key)
        if not isinstance(val, str) or not val.strip():
            raise RuntimeError(f"WAIT_AUTHORITY:p18_incomplete_selection_rationale:{key}")

    return {
        "p18_validated": True,
        "strict": True,
        "research_domain": research_domain.strip(),
        "functional_capability_tested": caps,
        "verification_domain": verif_domain,
        "initialization_regime": init_regime,
        "hypothesis_origin": hyp_origin,
        "external_knowledge_transfer": ext_transfer,
        "independent_core_discovery_claim": indep_claim,
    }


def _scan_forbidden_keys(obj: Any, forbidden: frozenset[str], path: str = "") -> List[str]:
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if str(k) in forbidden:
                hits.append(cur)
            hits.extend(_scan_forbidden_keys(v, forbidden, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_scan_forbidden_keys(item, forbidden, f"{path}[{idx}]"))
    return hits


def audit_input_payload(payload: Dict[str, Any], proposal: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure INPUT.json never leaks evaluator-only truth or external answers into Core discovery."""
    eval_hits = _scan_forbidden_keys(payload, _EVALUATOR_ONLY_FORBIDDEN_KEYS)
    if eval_hits:
        raise RuntimeError(f"FORBIDDEN_OPERATION:evaluator_only_leak_in_input:{eval_hits}")

    ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
    indep_claim = bool(proposal.get("independent_core_discovery_claim", False))
    if indep_claim or not ext_transfer:
        ext_hits = _scan_forbidden_keys(payload, _EXTERNAL_TRANSFER_FORBIDDEN_KEYS)
        if ext_hits:
            raise RuntimeError(f"FORBIDDEN_OPERATION:external_knowledge_leak_in_input:{ext_hits}")

    if payload.get("schema") == "pm_partition_role_input_v1":
        allowed = {"schema", "cycle_id", "hypothesis_id", "development_protocol_sha256", "contract_sha256", "replay", "dev_seeds"}
        if set(payload) != allowed:
            raise RuntimeError("FORBIDDEN_OPERATION:partition_input_outside_frozen_fields")
    return {"data_clean": True, "checked_keys": len(payload)}


def audit_core_prompt_or_context(context: Dict[str, Any], *, independent_core_discovery: bool = True) -> None:
    """Reject evaluator-only or external-agent answers inside Core-facing prompts/contexts."""
    eval_hits = _scan_forbidden_keys(context, _EVALUATOR_ONLY_FORBIDDEN_KEYS)
    if eval_hits:
        raise RuntimeError(f"FORBIDDEN_OPERATION:evaluator_only_leak_in_core_context:{eval_hits}")
    if independent_core_discovery:
        ext_hits = _scan_forbidden_keys(context, _EXTERNAL_TRANSFER_FORBIDDEN_KEYS)
        if ext_hits:
            raise RuntimeError(f"FORBIDDEN_OPERATION:external_theory_leak_in_core_context:{ext_hits}")


def _is_core_function_name(name: str) -> bool:
    low = name.lower()
    if any(low == p or low.startswith(p + "_") for p in _CORE_FUNCTION_PREFIXES):
        return True
    return any(tok in low for tok in ("core", "learner", "agent_policy"))


def audit_source_information_flow(
    source: str,
    proposal: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Static AST audit checking Core learner/discover/reason functions for oracle or external-answer injection."""
    tree = ast.parse(source)
    prop = proposal or {}
    indep_claim = bool(prop.get("independent_core_discovery_claim", False))
    ext_transfer = bool(prop.get("external_knowledge_transfer", False))
    init_regime = prop.get("initialization_regime")

    violations: List[str] = []

    def _inspect_fn_body(fn_node: ast.AST, scope_label: str) -> None:
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    low_mod = alias.name.lower()
                    if any(tok in low_mod for tok in ("track_b_v101.worlds", "blindworld")):
                        violations.append(f"{scope_label}:oracle_import:{alias.name}")
            elif isinstance(sub, ast.ImportFrom):
                low_mod = (sub.module or "").lower()
                names = [a.name.lower() for a in sub.names]
                if any(tok in low_mod for tok in ("worlds",)) or any(
                    tok in n for n in names for tok in _CORE_ORACLE_TOKENS
                ):
                    violations.append(f"{scope_label}:oracle_import_from:{sub.module}")
            elif isinstance(sub, ast.Name):
                low = sub.id.lower()
                if any(tok in low for tok in _CORE_ORACLE_TOKENS):
                    violations.append(f"{scope_label}:oracle_symbol:{sub.id}")
                if init_regime == "COLD_START" and low in ("from_pretrained", "load_state_dict"):
                    violations.append(f"{scope_label}:cold_start_pretrained_load:{sub.id}")
                if (indep_claim or not ext_transfer) and any(tok in low for tok in _CORE_EXTERNAL_LEAK_TOKENS):
                    violations.append(f"{scope_label}:external_leak_symbol:{sub.id}")
            elif isinstance(sub, ast.Attribute):
                low_attr = sub.attr.lower()
                if any(tok in low_attr for tok in _CORE_ORACLE_TOKENS):
                    violations.append(f"{scope_label}:oracle_attr:{sub.attr}")
                if init_regime == "COLD_START" and low_attr in ("from_pretrained", "load_state_dict"):
                    violations.append(f"{scope_label}:cold_start_pretrained_load:{sub.attr}")
                if (indep_claim or not ext_transfer) and any(tok in low_attr for tok in _CORE_EXTERNAL_LEAK_TOKENS):
                    violations.append(f"{scope_label}:external_leak_attr:{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                low_s = sub.value.lower()
                if any(tok in low_s for tok in ("true_th", "true_c", "oracle_truth", "blindworldspec")):
                    violations.append(f"{scope_label}:oracle_string_key:{sub.value}")
                if (indep_claim or not ext_transfer) and any(
                    tok in low_s
                    for tok in ("external_teacher_answers", "external_discovered_theories", "injected_theory")
                ):
                    violations.append(f"{scope_label}:external_leak_string_key:{sub.value}")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and _is_core_function_name(node.name):
            _inspect_fn_body(node, node.name)
        elif isinstance(node, ast.ClassDef):
            low_cls = node.name.lower()
            if any(tok in low_cls for tok in ("core", "learner", "agent", "theorist", "reasoner")):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        _inspect_fn_body(item, f"{node.name}.{item.name}")

    if violations:
        raise RuntimeError(f"FORBIDDEN_OPERATION:core_information_flow_leakage:{violations[:5]}")

    return {
        "static_ast_clean": True,
        "independent_core_discovery_claim": indep_claim,
        "external_knowledge_transfer": ext_transfer,
    }


def _validate_single_info_flow_audit(audit: Any, *, proposal: Dict[str, Any], role: str) -> Dict[str, Any]:
    if not isinstance(audit, dict):
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_information_flow_audit_missing:{role}")
    indep_claim = bool(proposal.get("independent_core_discovery_claim", False))
    channel_status: Dict[str, bool] = {}
    for ch in INFORMATION_FLOW_CHANNELS:
        entry = audit.get(ch)
        if not isinstance(entry, dict) or not isinstance(entry.get("clean"), bool):
            raise RuntimeError(f"INTEGRITY_FAILURE:p18_invalid_channel_audit:{role}:{ch}")
        details = entry.get("details")
        if not isinstance(details, str) or not details.strip():
            raise RuntimeError(f"INTEGRITY_FAILURE:p18_missing_channel_details:{role}:{ch}")
        clean = bool(entry["clean"])
        channel_status[ch] = clean
        if indep_claim and not clean:
            raise RuntimeError(f"FORBIDDEN_OPERATION:information_flow_leakage:{ch}:{details[:120]}")
    return channel_status


def _validate_single_empirical_formal_audit(audit: Any, *, proposal: Dict[str, Any], role: str) -> Dict[str, Any]:
    if not isinstance(audit, dict):
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_empirical_vs_formal_audit_missing:{role}")
    domain = audit.get("verification_domain")
    if domain not in VERIFICATION_DOMAINS:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_invalid_verification_domain:{role}:{domain}")
    if proposal.get("verification_domain") and domain != proposal.get("verification_domain"):
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_verification_domain_drift:{role}:{domain}!={proposal.get('verification_domain')}")

    formal_ok = audit.get("formal_verified_by_axioms")
    emp_ok = audit.get("empirical_verified_by_independent_observation")
    env_int = audit.get("environment_causal_experiment_performed")
    model_int = audit.get("internal_model_causal_intervention_performed")
    for flag_name, val in (
        ("formal_verified_by_axioms", formal_ok),
        ("empirical_verified_by_independent_observation", emp_ok),
        ("environment_causal_experiment_performed", env_int),
        ("internal_model_causal_intervention_performed", model_int),
    ):
        if not isinstance(val, bool):
            raise RuntimeError(f"INTEGRITY_FAILURE:p18_non_bool_{flag_name}:{role}")

    if audit.get("formal_proof_establishes_empirical_law") is True and not emp_ok:
        raise RuntimeError(f"INTEGRITY_FAILURE:formal_proof_claimed_as_empirical_law:{role}")
    if domain == "FORMAL" and not formal_ok:
        raise RuntimeError(f"INTEGRITY_FAILURE:formal_domain_missing_axiom_verification:{role}")
    if domain == "EMPIRICAL" and role == "reviewer" and not emp_ok:
        raise RuntimeError(f"INTEGRITY_FAILURE:empirical_domain_missing_observation_verification:{role}")
    if domain == "EMPIRICAL" and formal_ok:
        raise RuntimeError(f"INTEGRITY_FAILURE:empirical_domain_cannot_claim_formal_proof:{role}")
    if domain == "HYBRID" and (not formal_ok or (role == "reviewer" and not emp_ok)):
        raise RuntimeError(f"INTEGRITY_FAILURE:hybrid_domain_requires_separate_formal_and_empirical:{role}")

    return {
        "verification_domain": domain,
        "formal_verified_by_axioms": formal_ok,
        "empirical_verified_by_independent_observation": emp_ok,
        "environment_causal_experiment_performed": env_int,
        "internal_model_causal_intervention_performed": model_int,
    }


def _validate_single_provenance_audit(
    audit: Any,
    *,
    proposal: Dict[str, Any],
    channel_status: Dict[str, bool],
    role: str,
) -> Dict[str, Any]:
    if not isinstance(audit, dict):
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_discovery_provenance_audit_missing:{role}")
    for cat in ("human_specified_prior", "external_research_agent", "protomind_core_generated", "evaluator_only"):
        if cat not in audit:
            raise RuntimeError(f"INTEGRITY_FAILURE:p18_provenance_missing_{cat}:{role}")
    eligible = audit.get("independent_core_discovery_eligible")
    if not isinstance(eligible, bool):
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_non_bool_independent_core_discovery_eligible:{role}")

    ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
    init_regime = proposal.get("initialization_regime")
    all_clean = all(channel_status.values())
    if (ext_transfer or init_regime == "EXTERNALLY_INITIALIZED" or not all_clean) and eligible:
        raise RuntimeError(f"FORBIDDEN_OPERATION:ineligible_independent_core_discovery_marked_true:{role}")
    if proposal.get("independent_core_discovery_claim") is True and not eligible:
        raise RuntimeError(f"FORBIDDEN_OPERATION:independent_core_discovery_claim_failed_audit:{role}")

    return {
        "independent_core_discovery_eligible": eligible,
        "human_specified_prior": audit["human_specified_prior"],
        "external_research_agent": audit["external_research_agent"],
        "protomind_core_generated": audit["protomind_core_generated"],
        "evaluator_only": audit["evaluator_only"],
    }


def validate_runtime_p18_audits(
    *,
    proposal: Dict[str, Any],
    executor_result: Dict[str, Any],
    reviewer_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate role reports. Supervisor evidence verification is a separate step."""
    ex_flow = _validate_single_info_flow_audit(
        executor_result.get("information_flow_audit"), proposal=proposal, role="executor"
    )
    rev_flow = _validate_single_info_flow_audit(
        reviewer_result.get("information_flow_audit"), proposal=proposal, role="reviewer"
    )
    if ex_flow != rev_flow:
        raise RuntimeError("INTEGRITY_FAILURE:p18_information_flow_audit_mismatch")

    ex_ef = _validate_single_empirical_formal_audit(
        executor_result.get("empirical_vs_formal_audit"), proposal=proposal, role="executor"
    )
    rev_ef = _validate_single_empirical_formal_audit(
        reviewer_result.get("empirical_vs_formal_audit"), proposal=proposal, role="reviewer"
    )
    observation_key = "empirical_verified_by_independent_observation"
    compared_fields = ex_ef.keys() - ({observation_key} if ex_ef["verification_domain"] in {"EMPIRICAL", "HYBRID"} else set())
    if any(ex_ef[key] != rev_ef[key] for key in compared_fields):
        raise RuntimeError("INTEGRITY_FAILURE:p18_empirical_vs_formal_audit_mismatch")

    ex_prov = _validate_single_provenance_audit(
        executor_result.get("discovery_provenance_audit"),
        proposal=proposal,
        channel_status=ex_flow,
        role="executor",
    )
    rev_prov = _validate_single_provenance_audit(
        reviewer_result.get("discovery_provenance_audit"),
        proposal=proposal,
        channel_status=rev_flow,
        role="reviewer",
    )
    if ex_prov["independent_core_discovery_eligible"] != rev_prov["independent_core_discovery_eligible"]:
        raise RuntimeError("INTEGRITY_FAILURE:p18_provenance_eligibility_mismatch")

    return {
        "all_channels_clean": all(ex_flow.values()),
        "channels": ex_flow,
        "empirical_vs_formal": ex_ef,
        "executor_empirical_observation_reported": ex_ef[observation_key],
        "reviewer_independent_empirical_observation_claimed": rev_ef[observation_key],
        "independent_core_discovery_eligible": ex_prov["independent_core_discovery_eligible"],
        "executor_provenance": ex_prov,
        "reviewer_provenance": rev_prov,
    }


def extract_preregistered_budget_seconds(proposal: Dict[str, Any]) -> Optional[float]:
    """Read immutable preregistered wall-clock budget from proposal without altering PROPOSAL.json."""
    ceiling = proposal.get("budget_ceiling")
    if isinstance(ceiling, (int, float)) and not isinstance(ceiling, bool) and ceiling > 0:
        return float(ceiling)
    if isinstance(ceiling, dict):
        for k in ("preregistered_budget_seconds", "max_wall_seconds", "hard_budget_seconds", "target_wall_seconds"):
            v = ceiling.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return float(v)
    return None


def evaluate_budget_compliance(
    *,
    proposal: Dict[str, Any],
    actual_wall_seconds: Optional[float],
    execution_recovery_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare actual runtime against preregistered budget; classify over-budget runs as DIAGNOSTIC_BUDGET_EXCEEDED."""
    budget_s = extract_preregistered_budget_seconds(proposal)
    recovery_exceeded = bool((execution_recovery_audit or {}).get("budget_exceeded", False))
    wall_exceeded = (
        budget_s is not None
        and actual_wall_seconds is not None
        and float(actual_wall_seconds) > float(budget_s)
    )
    budget_exceeded = bool(recovery_exceeded or wall_exceeded)
    return {
        "preregistered_budget_seconds": budget_s,
        "actual_wall_seconds": round(float(actual_wall_seconds), 3) if actual_wall_seconds is not None else None,
        "budget_exceeded": budget_exceeded,
        "execution_classification": "DIAGNOSTIC_BUDGET_EXCEEDED" if budget_exceeded else "WITHIN_PREREGISTERED_BUDGET",
        "retroactive_success_prohibited": budget_exceeded,
        "preregistered_budget_immutable": True,
    }


def validate_p18_critic_output(
    interp: Dict[str, Any],
    *,
    proposal: Dict[str, Any],
    runtime_p18_receipt: Optional[Dict[str, Any]] = None,
    reviewer_verdict: Optional[str] = None,
    budget_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Enforce Section 8 structured report fields, Section 9 equivalence vs superiority, and outcome classification."""
    if not isinstance(interp, dict):
        raise RuntimeError("INTEGRITY_FAILURE:p18_critic_output_not_dict")

    missing = [k for k in STRUCTURED_REPORT_FIELDS if k not in interp]
    if missing:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_critic_missing_structured_fields:{missing}")

    for k in STRUCTURED_REPORT_FIELDS:
        val = interp.get(k)
        if val is None or (isinstance(val, str) and not val.strip()):
            raise RuntimeError(f"INTEGRITY_FAILURE:p18_critic_empty_field:{k}")

    outcome_class = interp.get("cycle_outcome_classification")
    if outcome_class not in CYCLE_OUTCOME_CLASSES:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_invalid_cycle_outcome_classification:{outcome_class}")

    discovery_tier = interp.get("discovery_tier")
    if discovery_tier not in DISCOVERY_TIERS:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_invalid_discovery_tier:{discovery_tier}")

    budget_exceeded = bool((budget_audit or {}).get("budget_exceeded", False))
    if (reviewer_verdict is not None and reviewer_verdict != "VERIFIED_RESEARCH") or budget_exceeded:
        reason = reviewer_verdict or "DIAGNOSTIC_BUDGET_EXCEEDED"
        assessment = str(interp.get("assessment") or "").strip().upper()
        if assessment in ("CONFIRMED", "SUPPORTED"):
            raise RuntimeError(f"INTEGRITY_FAILURE:non_verified_review_claimed_confirmed:{reason}:{assessment}")
        if outcome_class in ("VERIFIED_SCIENTIFIC_DISCOVERY", "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY"):
            raise RuntimeError(f"INTEGRITY_FAILURE:non_verified_review_claimed_discovery:{reason}:{outcome_class}")
        if discovery_tier != "NONE_OR_PRECURSOR":
            raise RuntimeError(f"INTEGRITY_FAILURE:non_verified_review_claimed_discovery_tier:{reason}:{discovery_tier}")

    causal = interp.get("causal_evidence")
    if not isinstance(causal, dict):
        raise RuntimeError("INTEGRITY_FAILURE:p18_causal_evidence_must_be_dict")
    if "internal_model_interventions" not in causal or "environment_interventions" not in causal:
        raise RuntimeError("INTEGRITY_FAILURE:p18_causal_evidence_must_separate_model_and_environment")

    comp = interp.get("theory_comparison_basis")
    if isinstance(comp, dict):
        if (
            comp.get("equivalent_explanatory_power") is True
            and comp.get("claims_scientific_superiority") is True
            and comp.get("substantive_prediction_or_scope_improvement") is not True
        ):
            raise RuntimeError("INTEGRITY_FAILURE:equivalence_reported_as_scientific_superiority")

    # Never classify an external knowledge transfer or externally initialized run as independent discovery
    ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
    init_regime = proposal.get("initialization_regime")
    if (ext_transfer or init_regime == "EXTERNALLY_INITIALIZED") and outcome_class == "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY":
        if runtime_p18_receipt and not runtime_p18_receipt.get("independent_core_discovery_eligible"):
            raise RuntimeError("FORBIDDEN_OPERATION:external_transfer_classified_as_independent_core_discovery")

    if (ext_transfer or init_regime == "EXTERNALLY_INITIALIZED") and discovery_tier == "INDEPENDENT_REDISCOVERY":
        raise RuntimeError("FORBIDDEN_OPERATION:external_transfer_classified_as_independent_rediscovery")

    return {
        "cycle_outcome_classification": outcome_class,
        "discovery_tier": discovery_tier,
        "functional_capability_tested": interp.get("functional_capability_tested"),
        "structured_fields_verified": True,
    }


def build_director_selection_context(
    *,
    memory: Dict[str, Any],
    done_records: Sequence[Dict[str, Any]],
    goal: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute P18-aligned selection context: falsifications, capability coverage, stagnation, and rules."""
    recent_cycles: List[Dict[str, Any]] = []
    consecutive_falsified = 0
    for rec in done_records:
        verdict = str(rec.get("critic_assessment") or rec.get("scientific_verdict") or "")
        is_falsified = "FALSIF" in verdict.upper()
        if is_falsified:
            consecutive_falsified += 1
        elif verdict:
            consecutive_falsified = 0
        recent_cycles.append(
            {
                "cycle_id": rec.get("cycle_id"),
                "hypothesis_id": rec.get("hypothesis_id"),
                "port_id": rec.get("port_id"),
                "verdict_head": verdict[:140],
                "cycle_outcome_classification": rec.get("cycle_outcome_classification"),
                "functional_capability_tested": rec.get("functional_capability_tested"),
            }
        )

    capability_counts: Dict[str, int] = {cap: 0 for cap in FUNCTIONAL_CAPABILITIES}
    cold_start_controls = 0
    domain_counts: Dict[str, int] = {dom: 0 for dom in CANONICAL_RESEARCH_DOMAINS}
    for ev in memory.get("cycle_evaluations", []):
        if isinstance(ev, dict):
            tested = ev.get("functional_capability_tested")
            items: Iterable[str] = tested if isinstance(tested, list) else ([tested] if isinstance(tested, str) else [])
            for c in items:
                if c in capability_counts:
                    capability_counts[c] += 1
            if ev.get("initialization_regime") == "COLD_START" and ev.get("independent_core_discovery_eligible"):
                cold_start_controls += 1
            dom = ev.get("research_domain")
            if isinstance(dom, str) and dom in domain_counts:
                domain_counts[dom] += 1

    stagnation_alert = consecutive_falsified >= 3
    return {
        "charter": goal.get("charter", P18_CHARTER_VERSION),
        "goal_objective": goal.get("objective", P18_OBJECTIVE),
        "precursor_research_scope": goal.get("precursor_research_scope", PRECURSOR_RESEARCH_SCOPE),
        "total_completed_cycles": len(done_records),
        "consecutive_falsified_cycles": consecutive_falsified,
        "stagnation_alert": stagnation_alert,
        "stagnation_guidance": (
            "CRITICAL: 3+ consecutive cycles falsified. Do NOT mindlessly rerun identical settings or "
            "add architectural complexity automatically. Re-examine shared failure causes, compare simpler "
            "alternatives or bottleneck isolations, and prioritize direct tests of Core autonomous discovery "
            "capabilities (A-F) and representation/inquiry/formal-discovery bottlenecks."
            if stagnation_alert
            else "Select highest expected information gain experiment aligned with P18 Autonomous Scientific Theory Creation."
        ),
        "capability_coverage_counts": capability_counts,
        "research_domain_coverage_counts": domain_counts,
        "cold_start_independent_controls_recorded": cold_start_controls,
        "recent_cycle_summaries": recent_cycles[-10:],
        "non_fixation_rule": (
            "Do NOT treat cells, Router, World Model, Mamba, Transformer, hinge, LUT, latent representations, "
            "or gradient learning as mandatory final architectures. Evidence may create, modify, or remove structures."
        ),
        "isolation_and_provenance_rules": {
            "required_provenance_tags": list(PROVENANCE_CATEGORIES),
            "required_init_regimes": list(INITIALIZATION_REGIMES),
            "required_verification_domains": list(VERIFICATION_DOMAINS),
            "required_channels_to_audit": list(INFORMATION_FLOW_CHANNELS),
            "director_problem_origin": "EXTERNAL_RESEARCH_AGENT (never reclassify as PROTOMIND_CORE_GENERATED)",
        },
    }
