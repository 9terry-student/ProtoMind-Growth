"""Comprehensive unit and integration tests for Charter P18: Autonomous Scientific Theory Creation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
    AuthorityGate,
    ResearchMemoryManager,
    RuntimePaths,
    load_json,
)
from pm_autonomous.engine import AntigravityResearchEngine, bootstrap_workspace, upgrade_workspace_authority
from pm_autonomous.p18_contract import (
    CANONICAL_RESEARCH_DOMAINS,
    FUNCTIONAL_CAPABILITIES,
    INFORMATION_FLOW_CHANNELS,
    P18_OBJECTIVE,
    audit_core_prompt_or_context,
    audit_input_payload,
    audit_source_information_flow,
    build_director_selection_context,
    validate_p18_critic_output,
    validate_p18_proposal,
    validate_runtime_p18_audits,
)
from pm_autonomous.research_runner import inspect_research_source
from pm_autonomous.roles import RoleBackend
from pm_autonomous.supervisor import default_runtime_paths


BASELINE = default_runtime_paths().baseline_root
REPO = Path(__file__).resolve().parents[2]


def _paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=BASELINE,
        repo_root=REPO,
    )


def _clean_channels() -> Dict[str, Dict[str, Any]]:
    return {
        ch: {"clean": True, "details": f"{ch} isolated and verified clean."}
        for ch in INFORMATION_FLOW_CHANNELS
    }


def _p18_proposal(baseline_commit: str, **overrides: Any) -> Dict[str, Any]:
    prop: Dict[str, Any] = {
        "question": "Can a nonlinguistic Cold-Start Core discover formal modular conservation laws without injected answers?",
        "evidence": "Cycle 10 precursor bottleneck analysis showed representation invention precedes multi-step theory revision.",
        "competing_hypotheses": "H1: symbolic candidate synthesizer vs H2: fixed quadratic baseline",
        "mechanism": "Unbiased transition tuple observer proposes symbolic equivalence classes and tests algebraic counterexamples.",
        "falsifier": "Core fails formal axiom verification or novel held-out transitions.",
        "implementation": "p18_formal_discovery_probe_v1",
        "data_split": "Development seeds: 8. Generated formal axioms vs unseen transition pairs.",
        "dev_seed_count": 8,
        "replay_contract": {"algorithm": "PM_SHA256_DRAW_V1", "draws": {"offset": 4},
                            "world_mapping": "Offset is the candidate tuple index in both arms."},
        "seed_issuance": "SUPERVISOR_FRESH_DISJOINT_DEVELOPMENT",
        "development_budget": {"setup_seconds": 5, "executor_seconds_per_seed": 1, "reviewer_seconds_per_seed": 1,
                               "rationale": "Bounded toy enumeration for both roles."},
        "statistical_plan": {"minimum_wins": 7, "alpha": 0.05, "min_effect": 0.2,
                             "alternative_win_probability": 0.9, "minimum_power": 0.8,
                             "estimand": "Paired score difference by seed."},
        "controls": "Random baseline rule proposer",
        "ablations": "axiom_check vs random_search",
        "independent_validation": "Independent P6 Reviewer re-verifies formal derivation and 8-channel isolation.",
        "resources": "cpu",
        "success": "Formal theorem passes axiom checker and unseen pair prediction = 1.0.",
        "failure": "Axiom verification fails or counterexample breaks candidate.",
        "unresolved": "Pending verification.",
        "hypothesis_id": "H-P18-TEST-FORMAL-1",
        "parent_hypothesis_id": "ROOT",
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "baseline_commit": baseline_commit,
        "operation": "formal_proof_and_mathematical_discovery",
        "training": True,
        "oracle_to_model": False,
        "oracle_to_policy": False,
        "new_gradient": False,
        "external_data": False,
        "gpu": False,
        "research_domain": "internal_reasoning_and_mathematical_discovery",
        "functional_capability_tested": [
            "A_autonomous_concept_and_hypothesis_generation",
            "F_formal_knowledge_discovery",
        ],
        "verification_domain": "FORMAL",
        "initialization_regime": "COLD_START",
        "hypothesis_origin": "EXTERNAL_RESEARCH_AGENT",
        "external_knowledge_transfer": False,
        "independent_core_discovery_claim": True,
        "prior_knowledge_inventory": {
            "initial_parameters_and_pretraining": "Random seed initialization; no pretrained weights.",
            "prior_experience_and_accumulated_knowledge": "Empty Core knowledge state.",
            "human_provided_structures_grammars_objectives": "Minimal tuple interface and Peano/modular arithmetic verifier.",
            "prespecified_hypotheses_and_search_space": "External Director set formal domain; Core derives candidate invariant.",
            "external_agent_intervention_scope": "Harness setup only; target law NOT supplied to Core.",
            "protomind_core_generated_artifacts": "Derived invariant candidate and formal proof witness.",
            "evaluator_only_hidden_truth": "Reference axiom checker.",
        },
        "selection_rationale": {
            "prior_falsifications_reviewed": "Cycles 1-10 reviewed; avoids overfitting precursor heuristic.",
            "primary_bottleneck_targeted": "Autonomous concept invention and formal proof capability F.",
            "expected_information_gain": "Tests whether Core forms valid formal conjecture from cold start.",
            "cost_budget_justification": "CPU-only sub-second formal verification.",
            "redundancy_and_non_repetition_check": "Novel formal capability probe never tested in Cycles 1-10.",
            "core_autonomous_discovery_relevance": "Directly measures capabilities A and F under P18.",
            "goal_objective_alignment": "Aligned with P18 Autonomous Scientific Theory Creation.",
        },
        "gradient_ownership_contract": {
            "trainable_modules": ["core_symbol_inducer"],
            "frozen_modules": ["formal_verifier_axioms"],
            "forbidden_gradient_paths": ["oracle_truth", "formal_verifier_axioms"],
            "update_rule": "discrete_search_update_without_backprop",
            "verification_method": "Compare frozen verifier SHA-256 and confirm clean Core provenance.",
        },
    }
    prop.update(overrides)
    return prop


def _full_critic_payload(proposal: Dict[str, Any], **overrides: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "assessment": "CONFIRMED",
        "interpretation": "Cold-start Core formed valid invariant checked by formal axioms.",
        "counterexamples": "None found across 64 modular checks.",
        "theory_update": "Core inductive equivalence discovery succeeds in finite modular systems.",
        "next_experiment": "Extend to competing empirical laws requiring active environmental interventions.",
        "limitations": "Finite domain formal check only; empirical natural law claims explicitly withheld.",
        "scientific_question": proposal["question"],
        "prior_knowledge_inventory": proposal["prior_knowledge_inventory"],
        "hypothesis_origin": proposal["hypothesis_origin"],
        "core_generated_discoveries": "Core emitted invariant class parity(x+2y) == parity(x) without supervision.",
        "competing_explanations": "H1 invariant vs H2 constant rule.",
        "functional_capability_tested": proposal["functional_capability_tested"],
        "causal_evidence": {
            "internal_model_interventions": "Ablating candidate selector removes valid formal theorem emission.",
            "environment_interventions": "None claimed; formal axiomatic proof only.",
        },
        "novel_prediction_evidence": "Predicted 32 held-out modular transitions with 1.0 formal soundness.",
        "formal_verification_evidence": "Exhaustive axiomatic verification passed on mod-4 arithmetic.",
        "falsification_result": "Zero counterexamples on axiomatic check.",
        "capability_progress": "Verified capabilities A and F on formal discovery.",
        "information_gain": "Established cold-start formal theorem synthesis baseline.",
        "compute_and_interaction_cost": "CPU 0.1s.",
        "next_research_implications": "Test empirical competing-law discrimination (capability C + E).",
        "cycle_outcome_classification": "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY",
        "discovery_tier": "INDEPENDENT_REDISCOVERY",
        "theory_comparison_basis": {
            "equivalent_explanatory_power": False,
            "claims_scientific_superiority": False,
            "substantive_prediction_or_scope_improvement": True,
        },
    }
    out.update(overrides)
    return out


class _FormalAndHybridMockBackend(RoleBackend):
    telemetry_mode = "SIMULATED"
    execution_provenance = "SIMULATED_TEST_ONLY"

    def __init__(self, proposal: Dict[str, Any], *, verification_domain: str = "FORMAL") -> None:
        self.proposal = proposal
        self.verification_domain = verification_domain
        self.saw_selection_brief = False

    def director_turn(self, job_dir, context):
        p18_selection_brief = context.get("p18_selection_brief")
        if p18_selection_brief and "goal_objective" in p18_selection_brief:
            self.saw_selection_brief = True
        return dict(self.proposal)

    def executor_turn(self, job_dir, proposal, port, *, repair_error=None):
        verif = proposal["verification_domain"]
        ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
        indep_eligible = (not ext_transfer) and proposal.get("initialization_regime") != "EXTERNALLY_INITIALIZED"
        src = f'''
import hashlib, json, pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_bytes()
actual_sha = hashlib.sha256(raw).hexdigest()
ckpt_p = pathlib.Path("core_inducer.json")
ckpt_p.write_text(json.dumps({{"discovered_rule": "x mod 2"}}), encoding="utf-8")
ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

def discover_rule(obs_stream):
    return [(a + 2 * b) % 2 == a % 2 for a, b in obs_stream]

sound = all(discover_rule([(i, j) for i in range(4) for j in range(4)]))
out = {{
    "input_sha256": actual_sha,
    "metrics": {{"axiom_soundness": 1.0 if sound else 0.0, "eligible_success_rate": 1.0 if sound else 0.0}},
    "ablations": {{"axiom_vs_random": 1.0}},
    "gradient_ownership_audit": {{
        "contract_satisfied": True,
        "modules": {{
            "core_symbol_inducer": {{"role": "trainable", "pre_sha256": "aaa", "post_sha256": "bbb", "max_abs_delta": 1.0, "updated": True}},
            "formal_verifier_axioms": {{"role": "frozen", "pre_sha256": "fff", "post_sha256": "fff", "max_abs_delta": 0.0, "updated": False}},
        }},
    }},
    "information_flow_audit": {repr(_clean_channels())},
    "empirical_vs_formal_audit": {{
        "verification_domain": {repr(verif)},
        "formal_verified_by_axioms": {verif in ("FORMAL", "HYBRID")},
        "empirical_verified_by_independent_observation": {verif in ("EMPIRICAL", "HYBRID")},
        "environment_causal_experiment_performed": {verif in ("EMPIRICAL", "HYBRID")},
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
    }},
    "discovery_provenance_audit": {{
        "independent_core_discovery_eligible": {bool(indep_eligible)},
        "human_specified_prior": ["modular tuple interface"],
        "external_research_agent": ["Director selected hypothesis H-P18-TEST"],
        "protomind_core_generated": ["Emitted invariant parity(x+2y)==parity(x)"],
        "evaluator_only": ["axiomatic reference oracle"],
    }},
    "checkpoint_manifest": {{"core_inducer": ckpt_sha}},
    "raw_artifacts": {{"core_inducer": str(ckpt_p)}},
}}
print(json.dumps(out))
'''
        inspect_research_source(src, proposal=proposal)
        return {"summary": "Ran P18 formal/hybrid probe", "python_source": src}

    def reviewer_turn(self, job_dir, proposal, port, executor_source, *, input_schema_summary=None, repair_error=None):
        verif = proposal["verification_domain"]
        ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
        indep_eligible = (not ext_transfer) and proposal.get("initialization_regime") != "EXTERNALLY_INITIALIZED"
        src = f'''
import hashlib, json, pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_bytes()
actual_sha = hashlib.sha256(raw).hexdigest()
out = {{
    "input_sha256": actual_sha,
    "metrics": {{"axiom_soundness": 1.0, "eligible_success_rate": 1.0}},
    "gradient_ownership_audit": {{
        "contract_satisfied": True,
        "modules": {{
            "core_symbol_inducer": {{"role": "trainable", "pre_sha256": "aaa", "post_sha256": "bbb", "max_abs_delta": 1.0, "updated": True}},
            "formal_verifier_axioms": {{"role": "frozen", "pre_sha256": "fff", "post_sha256": "fff", "max_abs_delta": 0.0, "updated": False}},
        }},
    }},
    "information_flow_audit": {repr(_clean_channels())},
    "empirical_vs_formal_audit": {{
        "verification_domain": {repr(verif)},
        "formal_verified_by_axioms": {verif in ("FORMAL", "HYBRID")},
        "empirical_verified_by_independent_observation": {verif in ("EMPIRICAL", "HYBRID")},
        "environment_causal_experiment_performed": {verif in ("EMPIRICAL", "HYBRID")},
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
    }},
    "discovery_provenance_audit": {{
        "independent_core_discovery_eligible": {bool(indep_eligible)},
        "human_specified_prior": ["modular tuple interface"],
        "external_research_agent": ["Director selected hypothesis H-P18-TEST"],
        "protomind_core_generated": ["Emitted invariant parity(x+2y)==parity(x)"],
        "evaluator_only": ["axiomatic reference oracle"],
    }},
}}
print(json.dumps(out))
'''
        return {
            "verdict": "VERIFIED_RESEARCH",
            "findings": ["8-channel isolation verified clean", f"Domain {verif} separated strictly"],
            "limitations": ["Unit test check"],
            "python_source": src,
            "next_question": "Test competing empirical laws.",
            "information_flow_audit_summary": "All 8 channels verified clean.",
            "empirical_vs_formal_separation": f"Domain {verif} checked without cross-domain conflation.",
        }

    def critic_turn(self, job_dir, *, proposal, metrics, reviewer_feedback, posthoc_evaluation=None):
        ext_transfer = bool(proposal.get("external_knowledge_transfer", False))
        if ext_transfer:
            return _full_critic_payload(
                proposal,
                cycle_outcome_classification="CAPABILITY_PERFORMANCE_OR_EFFICIENCY_GAIN",
                discovery_tier="NONE_OR_PRECURSOR",
                core_generated_discoveries="External transfer control baseline only; not counted as independent Core discovery.",
            )
        return _full_critic_payload(proposal)


def test_charter_files_preserve_p01_to_p17_and_add_p18() -> None:
    master = (REPO / "docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md").read_text(encoding="utf-8")
    const = (REPO / "docs/RESEARCH_CONSTITUTION.md").read_text(encoding="utf-8")
    assert master == const
    for i in range(1, 18):
        assert f"### P{i:02d}." in const
    assert "### P18." in const
    assert "## 13. 헌장 개정 및 변경 이력" in const
    assert "2026-11-18" in const


def test_goal_bootstrap_upgrade_and_director_stagnation_brief(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    # Simulate a legacy P01-P17 GOAL.json while keeping custom operational fields + existing memory rev 0
    legacy_goal = {
        "agent_id": "antigravity",
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "normal_max_cycles": None,
        "max_versions": None,
        "objective": "Legacy mechanistic explanation objective.",
        "resources": ["cpu", "free_gpu_if_available"],
        "kaggle_prefix": "pm-ag-",
        "git_branch": "research/antigravity-autonomous",
    }
    goal_path = paths.research_root / "state/GOAL.json"
    goal_path.write_text(json.dumps(legacy_goal), encoding="utf-8")

    upgrade_workspace_authority(paths)
    upgraded = load_json(goal_path)
    assert upgraded["charter"] == "P01-P18"
    assert upgraded["objective"] == P18_OBJECTIVE
    assert upgraded["top_level_goal_change_requires_user"] is True
    assert upgraded["kaggle_prefix"] == "pm-ag-"
    assert upgraded["git_branch"] == "research/antigravity-autonomous"
    assert (paths.research_root / "authority/RESEARCH_CONSTITUTION.md").is_file()
    AuthorityGate(paths).verify_sources()

    mem = ResearchMemoryManager(paths.research_root)
    assert mem.verify_lineage() == 0

    done_records = [
        {"cycle_id": f"c{i}", "hypothesis_id": f"H-{i}", "critic_assessment": "FALSIFIED"}
        for i in range(8, 11)
    ]
    ctx = build_director_selection_context(memory=mem.load(), done_records=done_records, goal=upgraded)
    assert ctx["stagnation_alert"] is True
    assert ctx["consecutive_falsified_cycles"] == 3
    assert set(ctx["capability_coverage_counts"].keys()) == set(FUNCTIONAL_CAPABILITIES)
    assert set(ctx["research_domain_coverage_counts"].keys()) == set(CANONICAL_RESEARCH_DOMAINS)


def test_p18_blocks_leakage_reclassification_and_domain_conflation(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    gate = AuthorityGate(paths)

    # Top-level goal change requires user
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:top_level_objective_change_requires_user"):
        gate.validate_proposal(_p18_proposal(paths.baseline_commit, top_level_goal_override=True))

    # External knowledge transfer / EXTERNALLY_INITIALIZED cannot claim independent discovery
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:external_transfer_cannot_claim_independent_discovery"):
        gate.validate_proposal(
            _p18_proposal(
                paths.baseline_commit,
                external_knowledge_transfer=True,
                independent_core_discovery_claim=True,
            )
        )
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:externally_initialized_cannot_claim_independent_discovery"):
        gate.validate_proposal(
            _p18_proposal(
                paths.baseline_commit,
                initialization_regime="EXTERNALLY_INITIALIZED",
                independent_core_discovery_claim=True,
            )
        )

    # External Director hypothesis cannot be reclassified as Core self-set
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:external_director_problem_reclassified_as_core_self_set"):
        gate.validate_proposal(
            _p18_proposal(paths.baseline_commit, hypothesis_origin="PROTOMIND_CORE_GENERATED"),
            from_external_director=True,
        )

    # Empirical vs formal conflation blocked
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:formal_proof_cannot_claim_empirical_law_without_experiment"):
        gate.validate_proposal(
            _p18_proposal(paths.baseline_commit, verification_domain="FORMAL", claims_empirical_natural_law=True)
        )
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:empirical_run_cannot_claim_formal_proof"):
        gate.validate_proposal(
            _p18_proposal(paths.baseline_commit, verification_domain="EMPIRICAL", claims_formal_proof=True)
        )

    # Every one of the 8 information-flow channels rejects leakage under independent discovery
    base_prop = _p18_proposal(paths.baseline_commit)
    for ch in INFORMATION_FLOW_CHANNELS:
        dirty_flow = _clean_channels()
        dirty_flow[ch] = {"clean": False, "details": f"Simulated leak via {ch}"}
        exec_res = {
            "information_flow_audit": dirty_flow,
            "empirical_vs_formal_audit": {
                "verification_domain": "FORMAL",
                "formal_verified_by_axioms": True,
                "empirical_verified_by_independent_observation": False,
                "environment_causal_experiment_performed": False,
                "internal_model_causal_intervention_performed": True,
            },
            "discovery_provenance_audit": {
                "independent_core_discovery_eligible": False,
                "human_specified_prior": [],
                "external_research_agent": [],
                "protomind_core_generated": [],
                "evaluator_only": [],
            },
        }
        with pytest.raises(RuntimeError, match=f"FORBIDDEN_OPERATION:information_flow_leakage:{ch}"):
            validate_runtime_p18_audits(proposal=base_prop, executor_result=exec_res, reviewer_result=exec_res)

    # Input/prompt/AST information-flow guards
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:evaluator_only_leak_in_input"):
        audit_input_payload({"dev_seeds": [1], "oracle_truth": [42]}, base_prop)
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:external_knowledge_leak_in_input"):
        audit_input_payload({"dev_seeds": [1], "external_discovered_theories": ["y=2x"]}, base_prop)
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:external_theory_leak_in_core_context"):
        audit_core_prompt_or_context({"prompt": "solve", "external_teacher_answers": [1]}, independent_core_discovery=True)
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:core_information_flow_leakage"):
        audit_source_information_flow(
            "def predict_step(x):\n    return x.oracle_truth + 1\n",
            proposal=base_prop,
        )
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION:core_information_flow_leakage"):
        audit_source_information_flow(
            "class CoreTheorist:\n    def init_model(self):\n        return load_state_dict('ext.pt')\n",
            proposal=base_prop,
        )

    # Equivalence cannot be reported as scientific superiority
    bad_critic = _full_critic_payload(
        base_prop,
        theory_comparison_basis={
            "equivalent_explanatory_power": True,
            "claims_scientific_superiority": True,
            "substantive_prediction_or_scope_improvement": False,
        },
    )
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:equivalence_reported_as_scientific_superiority"):
        validate_p18_critic_output(bad_critic, proposal=base_prop)


def test_p18_formal_hybrid_and_external_transfer_control_cycles(tmp_path: Path) -> None:
    # 1. FORMAL discovery cycle with independent Core claim
    formal_paths = _paths(tmp_path / "formal")
    bootstrap_workspace(formal_paths)
    prop_formal = _p18_proposal(formal_paths.baseline_commit, verification_domain="FORMAL")
    backend = _FormalAndHybridMockBackend(prop_formal, verification_domain="FORMAL")
    engine = AntigravityResearchEngine(formal_paths, adapter=get_platform_adapter(), backend=backend)
    rec = engine.run_single_cycle()
    assert backend.saw_selection_brief is True
    assert rec["verification_domain"] == "FORMAL"
    assert rec["cycle_outcome_classification"] == "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY"
    assert rec["discovery_tier"] == "INDEPENDENT_REDISCOVERY"
    assert rec["gradient_ownership_audit"]["p18_audit"]["independent_core_discovery_eligible"] is True

    # Running an identical duplicate hypothesis raises WAIT_AUTHORITY
    with pytest.raises(RuntimeError, match="WAIT_AUTHORITY:meaningless_duplicate_of_prior_cycle"):
        engine.run_single_cycle()

    # 2. HYBRID discovery cycle requiring BOTH formal axiom verification AND empirical observation
    hybrid_paths = _paths(tmp_path / "hybrid")
    bootstrap_workspace(hybrid_paths)
    prop_hybrid = _p18_proposal(
        hybrid_paths.baseline_commit,
        hypothesis_id="H-P18-HYBRID-1",
        verification_domain="HYBRID",
    )
    engine_hybrid = AntigravityResearchEngine(
        hybrid_paths,
        adapter=get_platform_adapter(),
        backend=_FormalAndHybridMockBackend(prop_hybrid, verification_domain="HYBRID"),
    )
    rec_h = engine_hybrid.run_single_cycle()
    assert rec_h["verification_domain"] == "HYBRID"
    assert rec_h["gradient_ownership_audit"]["p18_audit"]["empirical_vs_formal"]["formal_verified_by_axioms"] is True
    assert rec_h["gradient_ownership_audit"]["p18_audit"]["empirical_vs_formal"]["empirical_verified_by_independent_observation"] is True

    # 3. External knowledge transfer control allowed ONLY when independent claim is False and excluded from discovery credit
    ctrl_paths = _paths(tmp_path / "ctrl")
    bootstrap_workspace(ctrl_paths)
    prop_ctrl = _p18_proposal(
        ctrl_paths.baseline_commit,
        hypothesis_id="H-P18-EXT-CTRL-1",
        initialization_regime="EXTERNALLY_INITIALIZED",
        external_knowledge_transfer=True,
        independent_core_discovery_claim=False,
    )
    engine_ctrl = AntigravityResearchEngine(
        ctrl_paths,
        adapter=get_platform_adapter(),
        backend=_FormalAndHybridMockBackend(prop_ctrl, verification_domain="FORMAL"),
    )
    rec_c = engine_ctrl.run_single_cycle()
    assert rec_c["gradient_ownership_audit"]["p18_audit"]["independent_core_discovery_eligible"] is False
    assert rec_c["discovery_tier"] == "NONE_OR_PRECURSOR"


class _NonSuccessReviewMockBackend(_FormalAndHybridMockBackend):
    def __init__(
        self,
        proposal: Dict[str, Any],
        *,
        verdict: str,
        critic_assessment: str = "FALSIFIED",
        critic_outcome: str = "HYPOTHESIS_FALSIFICATION_OR_BOTTLENECK_ISOLATION",
        critic_tier: str = "NONE_OR_PRECURSOR",
    ) -> None:
        super().__init__(proposal, verification_domain=proposal["verification_domain"])
        self.verdict = verdict
        self.critic_assessment = critic_assessment
        self.critic_outcome = critic_outcome
        self.critic_tier = critic_tier

    def reviewer_turn(self, job_dir, proposal, port, executor_source, *, input_schema_summary=None, repair_error=None):
        out = super().reviewer_turn(
            job_dir,
            proposal,
            port,
            executor_source,
            input_schema_summary=input_schema_summary,
            repair_error=repair_error,
        )
        out["verdict"] = self.verdict
        return out

    def critic_turn(self, job_dir, *, proposal, metrics, reviewer_feedback, posthoc_evaluation=None):
        payload = _full_critic_payload(
            proposal,
            cycle_outcome_classification=self.critic_outcome,
            discovery_tier=self.critic_tier,
        )
        payload["assessment"] = self.critic_assessment
        return payload


def test_p18_partial_verified_budget_exceeded_verdict_and_rejected_fail_closed(tmp_path: Path) -> None:
    # 1. Partial/budget-exceeded review cannot claim VERIFIED_BY_INDEPENDENT_REVIEWER or CONFIRMED or discovery
    partial_paths = _paths(tmp_path / "partial")
    bootstrap_workspace(partial_paths)
    prop_ok = _p18_proposal(partial_paths.baseline_commit, hypothesis_id="H-P18-PARTIAL-1")
    engine_ok = AntigravityResearchEngine(
        partial_paths,
        adapter=get_platform_adapter(),
        backend=_NonSuccessReviewMockBackend(prop_ok, verdict="PARTIAL_VERIFIED_BUDGET_EXCEEDED"),
    )
    rec = engine_ok.run_single_cycle()
    assert rec["reviewer_verdict"] == "PARTIAL_VERIFIED_BUDGET_EXCEEDED"
    assert rec["critic_assessment"] == "FALSIFIED"
    assert rec["scientific_verdict"] == "FALSIFIED_REVIEW_PARTIAL_VERIFIED_BUDGET_EXCEEDED"
    assert "VERIFIED_BY_INDEPENDENT_REVIEWER" not in rec["scientific_verdict"]

    # 2. Attempting CONFIRMED or discovery tier under PARTIAL_VERIFIED_BUDGET_EXCEEDED fails closed
    bad_confirm_paths = _paths(tmp_path / "bad_confirm")
    bootstrap_workspace(bad_confirm_paths)
    prop_bad = _p18_proposal(bad_confirm_paths.baseline_commit, hypothesis_id="H-P18-PARTIAL-BAD")
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:non_verified_review_claimed_confirmed"):
        AntigravityResearchEngine(
            bad_confirm_paths,
            adapter=get_platform_adapter(),
            backend=_NonSuccessReviewMockBackend(
                prop_bad,
                verdict="PARTIAL_VERIFIED_BUDGET_EXCEEDED",
                critic_assessment="CONFIRMED",
                critic_outcome="VERIFIED_SCIENTIFIC_DISCOVERY",
                critic_tier="INDEPENDENT_REDISCOVERY",
            ),
        ).run_single_cycle()

    # 3. REJECTED verdict still raises INTEGRITY_FAILURE fail-closed
    rej_paths = _paths(tmp_path / "rejected")
    bootstrap_workspace(rej_paths)
    prop_rej = _p18_proposal(rej_paths.baseline_commit, hypothesis_id="H-P18-REJECTED")
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:review mismatch or rejection"):
        AntigravityResearchEngine(
            rej_paths,
            adapter=get_platform_adapter(),
            backend=_NonSuccessReviewMockBackend(prop_rej, verdict="REJECTED"),
        ).run_single_cycle()
