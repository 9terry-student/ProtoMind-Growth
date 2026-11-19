"""Antigravity Continuous Autonomous Research Engine & Workspace Bootstrapper."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional
import uuid

from .adapters import PlatformAdapter, get_platform_adapter
from .blind_env import FROZEN_V101_CONFIRMATION_SEEDS, generate_disjoint_dev_seeds
from .broker import ResourceBroker
from .coordination import ParallelCoordinator
from .core import (
    APPROVED_DIAGNOSTIC_OPERATIONS,
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
    DIAGNOSTIC_AUTHORITY_ID,
    AuthorityGate,
    CheckpointManager,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    append_error_log,
    atomic_write_json,
    check_scientific_hold,
    digest,
    load_json,
    once_write_json,
    sha_file,
    utc_now_iso,
    validate_gradient_ownership_contract,
    write_heartbeat,
)
from .isolation import equivalent, inspect_source, run_isolated_source
from .p18_observation import HOLD_RECEIPT, RECEIPT, verify_saved_empirical_observations
from .p18_contract import (
    NON_SUCCESS_RESEARCH_REVIEW_VERDICTS,
    P18_CHARTER_VERSION,
    audit_input_payload,
    build_director_selection_context,
    build_goal_payload,
    evaluate_budget_compliance,
    extract_preregistered_budget_seconds,
    is_p18_goal_active,
    validate_p18_critic_output,
)
from .partition_contract import unsupported
from .preregistration import ADJUDICATION_FILE, HOLD_FILE, REJECTION
from .program_supervisor import POST_REJECTION, SCHEMA as PROGRAM_SUCCESSION, SELECTION_FILE, selection_receipt
from .partition_runtime import (
    LOCK as PARTITION_LOCK,
    input_fields as partition_input_fields,
    preflight as partition_preflight,
    run_and_verify as verify_partition,
)
from .ports.v101_diagnostics import (
    PORTS as DIAGNOSTIC_PORTS,
    evaluate_unlabeled_changepoints_posthoc,
    get_diagnostic_port,
    list_diagnostic_ports,
)
from .research_runner import (
    inspect_research_source,
    run_research_source,
    verify_research_agreement,
)
from .roles import AntigravityAutonomousBackend, CodexSlotBackend, RoleBackend
from .inquiry import cycle_goal_snapshot, inquiry_cycle_evidence, inquiry_summary
from .seed_audit import INFERENCE, freeze_population
from .seed_protocol import SINGLE_PROBE_MAPPING, development_count, score_development_protocol, validate_development_protocol
from .slots import DEFAULT_RESEARCH_OUTPUT_CONTRACT, AwaitingAgentTurn, RoleSlotLedger
from .succession import (
    DEV_SCOPE, EMPIRICAL_SUCCESSION, OBJECTIVE_REVIEW_SUCCESSION, PROTOCOL_SUCCESSIONS,
    journal_successor, require_continuous_authority, verify_successor,
)


DEVELOPMENT_INPUT_HOLD = "DEVELOPMENT_INPUT_HOLD.json"


def record_development_input_hold(cycle: Path, expected_seeds: int, repair_slot_id: str) -> None:
    """Preserve a known mismatch between preregistration and the issued input."""
    source = cycle / "INPUT.json"
    seeds = load_json(source)["dev_seeds"]
    if len(seeds) != expected_seeds:
        once_write_json(cycle / DEVELOPMENT_INPUT_HOLD, {
            "schema": "pm_development_input_hold_v1", "cycle_id": cycle.name, "repair_slot_id": repair_slot_id,
            "proposal_sha256": sha_file(cycle / "PROPOSAL.json"), "input_sha256": sha_file(source),
            "expected_dev_seeds": expected_seeds, "issued_dev_seeds": len(seeds),
        })


def check_development_input_hold(cycle: Path, input_path: Path) -> None:
    marker = cycle / DEVELOPMENT_INPUT_HOLD
    if not marker.is_file():
        return
    hold = load_json(marker)
    if (
        hold.get("schema") != "pm_development_input_hold_v1" or hold.get("cycle_id") != cycle.name
        or hold.get("proposal_sha256") != sha_file(cycle / "PROPOSAL.json")
        or hold.get("input_sha256") != sha_file(input_path)
        or hold.get("issued_dev_seeds") != len(load_json(input_path)["dev_seeds"])
    ):
        raise RuntimeError("INTEGRITY_FAILURE:development input hold binding mismatch")
    raise RuntimeError(
        f"WAIT_PROTOCOL:preregistration requires {hold['expected_dev_seeds']} development seeds; "
        f"immutable input issued {hold['issued_dev_seeds']}"
    )


@dataclass(frozen=True)
class ResearchPort:
    port_id: str
    operation: str
    hypothesis_focus: str
    title: str
    contract: str
    input_schema_desc: str
    research_mode: bool = True





def _baseline_auth_docs(paths: RuntimePaths) -> List[Path]:
    docs = paths.baseline_root / "docs"
    if not docs.is_dir():
        raise RuntimeError(f"INTEGRITY_FAILURE:missing baseline docs in {docs}")
    return [
        docs / "PROTOMIND_LONG_TERM_MASTER_PLAN.md",
        docs / "TRACK_B_ORIGIN_RESEARCH_PROGRAM.md",
        docs / "RESEARCH_DECISIONS_AND_OPEN_QUESTIONS.md",
        docs / "TRACK_A_EVIDENCE_LEDGER.md",
        docs / "TRACK_B_EVIDENCE_LEDGER.md",
        docs / "TRACK_B_V0_10_REPORT_KO.md",
        docs / "TRACK_B_V0_10_1_REPORT_KO.md",
        docs / "v101_failure_analysis_KO.md",
        docs / "v101_protocol_audit_KO.md",
        paths.baseline_root / "track_b_v101/protocol.json",
        docs / "v101_confirmation_freeze.json",
        docs / "v101_confirmation_seeds.json",
    ]


def _write_authority_documents(paths: RuntimePaths, *, overwrite: bool) -> None:
    user_scope = paths.research_root / "authority/USER_AUTHORITY_SCOPE.md"
    sci_auth = paths.research_root / "authority/SCIENTIFIC_AUTHORITY.md"
    constitution_dest = paths.research_root / "authority/RESEARCH_CONSTITUTION.md"
    repo_const = paths.repo_root / "docs/RESEARCH_CONSTITUTION.md"
    baseline_plan = paths.baseline_root / "docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md"
    src_const = repo_const if repo_const.is_file() else baseline_plan
    if (overwrite or not constitution_dest.exists()) and src_const.is_file():
        constitution_dest.write_text(src_const.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    scope_md = (
        "# Antigravity Continuous Autonomous Research Authority Scope\n\n"
        "- Active Continuous Authority (`PM-USER-20261116-CONTINUOUS-AUTONOMOUS`): Ongoing user-approved "
        "full autonomous scientific research under Charter P01-P18 (Autonomous Scientific Theory Creation).\n"
        "- Top-Level Research Objective (P18): Develop a nonlinguistic intelligence capable of autonomously forming, "
        "testing, revising, and extending novel concepts, representations, explanatory theories, and scientific or "
        "mathematical knowledge through environmental interaction, internal reasoning, thought experiments, and formally "
        "verifiable inference, without injecting human scientific answers as learned knowledge. Existing learning "
        "principles, architectures, and compositional generalization work are precursor mechanism studies.\n"
        "- Architecture Non-Fixation: Cells, Router, World Model, Mamba, Transformer, hinge, LUT, latent "
        "representations, and gradient learning are NOT fixed mandatory architectures; structures may be created, "
        "modified, or removed based on scientific evidence.\n"
        "- Authorized autonomous operations without per-experiment user approval: theory/hypothesis generation, "
        "new learning/inference mechanisms, representation/concept invention, formal/mathematical discovery, "
        "architecture creation/modification/removal, parameter & gradient path design, loss/objective modification, "
        "experiment/evaluation design, CPU & free GPU training, active experience collection, ablations & causal "
        "interventions, independent verification & falsification, failure analysis, theory revision/deprecation, "
        "and automatic follow-up cycles.\n"
        "- User-Reserved Authority: Only the user may modify ProtoMind's top-level research objective or Charter P01-P18.\n"
        "- Preserved Read-Only Diagnostic Authority (`PM-USER-20261116-DIAGNOSTIC`): Legacy read-only CPU stored-evidence "
        "& post-hoc evaluator diagnostics on frozen commit `a5c971381e0a0c7b96fd01cae72beb06d9ac5efa`.\n"
        "- Gradient Ownership Policy: Managed per-candidate as a preregistered scientific contract verified empirically "
        "by the Independent Reviewer (no uncontracted or conflicting parameter mutations).\n"
        "- Strictly Forbidden: oracle leakage to learner/planner (`oracle_to_model`/`oracle_to_policy`), injecting external "
        "research-agent answers/theories into independent Core discovery paths, reclassifying external Director problems "
        "as Core-self-set, conflating formal proofs with empirical natural laws, reporting equivalence as superiority, "
        "reusing frozen v0.10.1 confirmation seeds as new-architecture blind tests, modifying frozen baseline `a5c9713` "
        "or Cycles 1-10 historical results, paid billing/API-key fallback/account switch/quota bypass, or mutating "
        "ContraMamba/Codex state.\n"
        "- Unbounded Discovery Horizon: `normal_max_cycles: null`, `max_versions: null`, `fixed_final_architecture: null`.\n"
    )
    sci_md = (
        "# ProtoMind Scientific Authority Registry Summary\n\n"
        f"- Primary Authority: `{CONTINUOUS_AUTONOMOUS_AUTHORITY_ID}` (CONTINUOUS_FULL_AUTONOMY)\n"
        f"- Secondary Legacy Diagnostic Authority: `{DIAGNOSTIC_AUTHORITY_ID}` (READ_ONLY_DIAGNOSTIC)\n"
        f"- Frozen Baseline Reference: `{paths.baseline_commit}` (IMMUTABLE)\n"
        f"- Charter Invariants: {P18_CHARTER_VERSION}, anti-oracle firewall, 8-channel Core-vs-external isolation, "
        "empirical vs formal verification separation, internal-model vs environment causal intervention separation, "
        "disjoint dev vs confirmation seeds, adversarial P6 independence, checkpoint & raw-result preservation, "
        "per-candidate gradient contracts, user-reserved P01-P18 & objective amendment authority.\n"
    )
    if overwrite or not user_scope.exists():
        user_scope.write_text(scope_md, encoding="utf-8", newline="\n")
    if overwrite or not sci_auth.exists():
        sci_auth.write_text(sci_md, encoding="utf-8", newline="\n")

    sources = [
        {
            "path": str(p),
            "sha256": sha_file(p),
            "classification": "existing_evidence_or_protocol_not_blanket_approval",
        }
        for p in _baseline_auth_docs(paths)
    ] + [
        {
            "path": str(user_scope),
            "sha256": sha_file(user_scope),
            "classification": "current_user_continuous_autonomous_grant",
        },
        {
            "path": str(sci_auth),
            "sha256": sha_file(sci_auth),
            "classification": "current_user_continuous_autonomous_grant",
        },
    ]
    if constitution_dest.is_file():
        sources.append(
            {
                "path": str(constitution_dest),
                "sha256": sha_file(constitution_dest),
                "classification": "current_user_p18_charter_amendment",
            }
        )

    auth_reg = paths.research_root / "authority/AUTHORITY_REGISTRY.json"
    if overwrite or not auth_reg.exists():
        atomic_write_json(
            auth_reg,
            {
                "schema": 3,
                "charter": P18_CHARTER_VERSION,
                "agent_id": paths.agent_id,
                "active_authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                "top_level_objective_change_authority": "USER_ONLY",
                "authorities": [
                    {
                        "id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                        "scope": "Ongoing full autonomous ProtoMind research under P01-P18 (Autonomous Scientific Theory Creation: theories, concept/representation invention, formal proofs, internal reasoning, architectures, gradient contracts, training, active collection, causal ablations, independent review, theory revision, follow-up)",
                        "derivative_only": False,
                        "ongoing_grant": True,
                        "oracle_to_model": False,
                        "paid_or_quota_bypass": False,
                    },
                    {
                        "id": DIAGNOSTIC_AUTHORITY_ID,
                        "scope": "CPU stored-evidence and post-hoc evaluator diagnostics; no training",
                        "derivative_only": True,
                    },
                ],
                "sources": sources,
            },
        )

    forbidden_payload = {
        "forbidden": [
            "CM source/state/task/process mutation",
            "Codex live TaskQueue/continuous overwrite",
            "oracle truth into learner/planner/detector",
            "external research agent theory/answer injection into independent Core discovery paths",
            "reclassifying external Director research question as Core-self-set problem",
            "conflating formal mathematical proof with natural-world empirical verification",
            "reporting equivalent explanatory power as verified scientific superiority",
            "uncontracted or conflicting gradient ownership",
            "frozen baseline or Cycle 1-10 historical retroactive mutation",
            "top-level objective or P01-P18 charter modification without user authority",
            "confirmation seed reuse for development tuning or seed replacement",
            "paid/API-key/account/quota bypass fallback",
            "unknown-outcome resubmission",
        ]
    }
    forb_path = paths.research_root / "authority/FORBIDDEN_OPERATIONS.json"
    if overwrite or not forb_path.exists():
        atomic_write_json(forb_path, forbidden_payload)

    grad_path = paths.research_root / "authority/GRADIENT_OWNERSHIP_REGISTRY.json"
    if overwrite or not grad_path.exists():
        existing_grad = load_json(grad_path) if grad_path.exists() else {}
        atomic_write_json(
            grad_path,
            {
                "contract_mode": "PER_CANDIDATE_PREREGISTERED_AND_INDEPENDENTLY_VERIFIED",
                "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                "baseline_v101": "optimizer owns sgd_head only; sparse net under torch.no_grad()",
                "registered_contracts": existing_grad.get("registered_contracts", []),
            },
        )


def upgrade_workspace_authority(paths: RuntimePaths) -> None:
    """Upgrade an existing workspace's Scientific Authority files without touching historical cycles or memory."""
    paths.ensure_dirs()
    _write_authority_documents(paths, overwrite=True)

    docs = paths.baseline_root / "docs"
    seed_dest = paths.research_root / "authority/SEED_REGISTRY.json"
    if not seed_dest.exists():
        once_write_json(seed_dest, load_json(docs / "v101_confirmation_seeds.json"))

    goal_path = paths.research_root / "state/GOAL.json"
    existing_goal = load_json(goal_path) if goal_path.exists() else None
    atomic_write_json(
        goal_path,
        build_goal_payload(
            agent_id=paths.agent_id,
            authority_id=CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
            kaggle_prefix=paths.kaggle_prefix,
            git_branch=paths.agent_branch,
            existing_goal=existing_goal,
        ),
    )


def bootstrap_workspace(
    paths: RuntimePaths,
    *,
    provenance_memory_path: Optional[Path] = None,
) -> None:
    """Initialize a fresh, Codex-isolated Antigravity runtime workspace from frozen baseline docs."""
    paths.ensure_dirs()
    _write_authority_documents(paths, overwrite=False)

    docs = paths.baseline_root / "docs"
    seed_dest = paths.research_root / "authority/SEED_REGISTRY.json"
    if not seed_dest.exists():
        once_write_json(seed_dest, load_json(docs / "v101_confirmation_seeds.json"))

    goal_path = paths.research_root / "state/GOAL.json"
    if not goal_path.exists():
        atomic_write_json(
            goal_path,
            build_goal_payload(
                agent_id=paths.agent_id,
                authority_id=CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                kaggle_prefix=paths.kaggle_prefix,
                git_branch=paths.agent_branch,
            ),
        )

    mem_latest = paths.research_root / "memory/LATEST.json"
    if not mem_latest.exists():
        if provenance_memory_path and provenance_memory_path.exists():
            init_mem = load_json(provenance_memory_path)
        else:
            init_mem = {
                "revisions": 0,
                "confirmed_facts": [
                    {
                        "fact": "50 runs; 9/40 eligible; 0% unseen success; full relation recall 4/35 (all old)",
                        "source": "v101_failure_analysis_KO.md",
                        "status": "historical_baseline_pending_antigravity_recalculation",
                    }
                ],
                "partially_supported": [],
                "falsified": [],
                "unconfirmed": [],
                "implemented": ["Antigravity OS-agnostic core, broker, quota triage, coordination"],
                "not_executed": ["new architecture training", "GPU research", "fresh confirmation"],
                "technical_failures": [],
                "scientific_failures": ["v0.10.1 does not demonstrate blind compositional generalization"],
                "forbidden": [],
                "awaiting_authority": [],
                "next_questions": [
                    "Regime interference across inactive vs active phases",
                    "Upstream-gated active support starvation and hold shortage",
                    "Evaluated oracle vs learner planning gap",
                ],
            }
        once_write_json(paths.research_root / "memory/revision-000000.json", init_mem)
        atomic_write_json(mem_latest, init_mem)


class AntigravityResearchEngine:
    """Executes check-pointed, authority-gated autonomous scientific cycles."""

    def __init__(
        self,
        paths: RuntimePaths,
        *,
        adapter: Optional[PlatformAdapter] = None,
        backend: Optional[RoleBackend] = None,
        coordinator: Optional[ParallelCoordinator] = None,
        auto_drive_sync: bool = False,
        auto_git_backup: bool = False,
        enforce_preregistered_budget: bool = False,
        continuous_codex: bool = False,
    ) -> None:
        self.paths = paths
        self.adapter = adapter or get_platform_adapter()
        self.backend = backend or AntigravityAutonomousBackend()
        self.authority_gate = AuthorityGate(paths)
        self.memory = ResearchMemoryManager(paths.research_root)
        self.checkpoints = CheckpointManager(paths.research_root, paths.agent_id)
        self.coordinator = coordinator or ParallelCoordinator(paths)
        self.auto_drive_sync = auto_drive_sync
        self.auto_git_backup = auto_git_backup
        self.enforce_preregistered_budget = enforce_preregistered_budget
        self.continuous_codex = continuous_codex

    def _status_path(self) -> Path:
        return self.paths.research_root / "state/STATUS.json"

    def _status_md_path(self) -> Path:
        return self.paths.research_root / "state/STATUS.md"

    def load_status(self) -> Dict[str, Any]:
        sp = self._status_path()
        if sp.exists():
            return load_json(sp)
        return {
            "agent_id": self.paths.agent_id,
            "completed_cycles": 0,
            "status": "NEW",
            "stage": "RECOVER",
            "git_branch": self.paths.agent_branch,
            "kaggle_prefix": self.paths.kaggle_prefix,
        }

    def save_status(self, state: Dict[str, Any], stage: Optional[str] = None, **updates: Any) -> None:
        if stage:
            state["stage"] = stage
        state.update(updates, updated_at=utc_now_iso())
        stop_req = self.paths.research_root / "state/STOP_REQUEST.json"
        if stage and stop_req.exists():
            state.update(status="STOPPED", reason="USER_STOP_AT_CHECKPOINT")
            atomic_write_json(self._status_path(), state)
            self._write_status_md(state)
            raise RuntimeError("STOPPED:USER_STOP")
        atomic_write_json(self._status_path(), state)
        self._write_status_md(state)
        cycle_id = Path(state["cycle_path"]).name if "cycle_path" in state else "controller"
        self.checkpoints.save_stage_checkpoint(cycle_id, state.get("stage", "UNKNOWN"), dict(state))
        pending = state.get("pending_slot") or {}
        write_heartbeat(
            self.paths.research_root,
            stage=state.get("stage", "UNKNOWN"),
            status=state.get("status", "RUNNING"),
            cycle_id=cycle_id,
            slot_id=pending.get("slot_id"),
            role=pending.get("role"),
        )

    def _write_status_md(self, state: Dict[str, Any]) -> None:
        lines = ["# AI-Edison (ProtoMind-Growth) Antigravity 자율 연구 상태", ""]
        for k in sorted(state.keys()):
            lines.append(f"- **{k}**: `{state[k]}`")
        self._status_md_path().write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    def re_adjudicate_awaiting_authority(self) -> List[Dict[str, Any]]:
        """Re-evaluate previously parked WAIT_AUTHORITY proposals under active AuthorityGate scope.

        Preserves original archived WAIT_AUTHORITY artifacts immutably while logging
        `WAIT_AUTHORITY_REEVALUATED` and promoting eligible candidates into `hypotheses/runnable/`.
        """
        self.paths.ensure_dirs()
        self.authority_gate.verify_sources()
        await_dir = self.paths.research_root / "hypotheses/awaiting_authority"
        runnable_dir = self.paths.research_root / "hypotheses/runnable"
        registry = load_json(self.paths.research_root / "authority/AUTHORITY_REGISTRY.json")
        has_autonomous_grant = any(
            a.get("id") == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
            for a in registry.get("authorities", [])
        )
        if not has_autonomous_grant:
            return []

        ledger_db = self.paths.research_root / "registry/events.sqlite"
        jsonl_snap = self.paths.research_root / "registry/events_snapshot.jsonl"
        ledger = (
            Ledger.restore_from_jsonl(jsonl_snap, ledger_db)
            if (not ledger_db.exists() and jsonl_snap.exists())
            else Ledger(ledger_db)
        )
        decisions: List[Dict[str, Any]] = []
        try:
            ledger.verify()
            for p in sorted(await_dir.glob("*.json")):
                if p.name.endswith(".readjudicated.json"):
                    continue
                archived = load_json(p)
                if archived.get("status") != "WAIT_AUTHORITY":
                    continue
                proposal = dict(archived.get("proposal") or {})
                hid = str(proposal.get("hypothesis_id") or p.stem)
                receipt_path = await_dir / f"{hid}.readjudicated.json"
                if receipt_path.exists():
                    continue

                # Build candidate promoted under CONTINUOUS_AUTONOMOUS_AUTHORITY_ID if eligible
                promoted = dict(proposal)
                promoted["authority_id"] = CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
                if hid == "H-V011-REGIME-CHANGEPOINT-ARCH":
                    promoted["hypothesis_id"] = "H-V011-REGIME-CHANGEPOINT-ARCH-V1"
                    promoted["parent_hypothesis_id"] = "H-V011-CHANGEPOINT-PREREQ"
                    promoted["operation"] = "candidate_v011_regime_architecture"
                    promoted["implementation"] = "v011_tail_regime_active_probe_v1"
                    promoted["evidence"] = (
                        str(proposal.get("evidence", ""))
                        + " Cycle 4 falsified bottom-75% trimmed AR-RLS CUSUM (F1=0.0), showing regime shifts concentrate in upper-tail conditional residuals."
                    ).strip()
                    promoted["mechanism"] = (
                        "Dual-regime causal architecture without bottom trimming: "
                        "(1) upper-tail surprise & bidirectional sliding window / action-conditional slice divergence for regime segmentation, "
                        "(2) active boundary-seeking exploration targeting high-uncertainty candidate slots near estimated threshold, "
                        "(3) per-regime conditional hinge slot memory with frozen-anchor non-forgetting preservation."
                    )
                    promoted["ablations"] = (
                        "Compare v101_growth_baseline vs v011_tail_regime_only vs v011_active_probe_only vs v011_full vs v011_no_preserve across fresh disjoint secrets.randbits(63) seeds."
                    )
                    promoted["gradient_ownership_contract"] = {
                        "trainable_modules": ["sgd_head", "regime_gate_params", "discovered_hinge_blocks"],
                        "frozen_modules": ["v09_sparse_backbone"],
                        "forbidden_gradient_paths": ["oracle_truth", "v09_sparse_backbone"],
                        "update_rule": "adam_on_sgd_head_plus_regime_weighted_conditional_ols_and_frozen_anchor_preservation",
                        "verification_method": "Independent Reviewer verifies SHA-256 invariance on v09_sparse_backbone before/after training and recomputes seed-level & ablation metrics.",
                    }
                    promoted["output_contract"] = DEFAULT_RESEARCH_OUTPUT_CONTRACT
                    promoted["unresolved"] = "Requires live multi-seed execution, ablation, and Independent Reviewer verification."
                    promoted.setdefault("research_domain", "concept_and_representation_invention")
                    promoted.setdefault("functional_capability_tested", ["A_autonomous_concept_and_hypothesis_generation", "B_explanatory_system_and_prediction_generation"])
                    promoted.setdefault("verification_domain", "EMPIRICAL")
                    promoted.setdefault("initialization_regime", "COLD_START")
                    promoted.setdefault("hypothesis_origin", "EXTERNAL_RESEARCH_AGENT")
                    promoted.setdefault("external_knowledge_transfer", False)
                    promoted.setdefault("independent_core_discovery_claim", False)
                    promoted.setdefault(
                        "prior_knowledge_inventory",
                        {
                            "initial_parameters_and_pretraining": "Randomly initialized sgd_head/regime_gate/hinge blocks alongside frozen v09_sparse_backbone.",
                            "prior_experience_and_accumulated_knowledge": "None across seeds (fresh per-seed BlindEnvSession).",
                            "human_provided_structures_grammars_objectives": "Piecewise-linear 1D hinge parametrization, regime gate, MSE objective.",
                            "prespecified_hypotheses_and_search_space": "Candidate (k, d, s_dir, slot) space on 6D observations and 5 discrete actions.",
                            "external_agent_intervention_scope": "External agents design architecture, training loop, and evaluation harness; zero oracle or theory answers injected into Core.",
                            "protomind_core_generated_artifacts": "Online estimated changepoints, slot specs, hinge parameters, and planning rollouts.",
                            "evaluator_only_hidden_truth": "BlindWorldSpec true_th, true_c, phase boundaries, and compositional suite tasks.",
                        },
                    )
                    promoted.setdefault(
                        "selection_rationale",
                        {
                            "prior_falsifications_reviewed": "Cycle 4 falsified bottom-75% trimmed AR-RLS CUSUM (F1=0.0).",
                            "primary_bottleneck_targeted": "Pooled-regime interference and boundary support starvation.",
                            "expected_information_gain": "Isolates tail-surprise segmentation and active probing impact on recall and planning.",
                            "cost_budget_justification": "Small multi-seed CPU execution.",
                            "redundancy_and_non_repetition_check": "First live execution of re-authorized H-V011-REGIME-CHANGEPOINT-ARCH-V1.",
                            "core_autonomous_discovery_relevance": "Precursor mechanism test toward autonomous concept discovery.",
                            "goal_objective_alignment": "Precursor mechanism study aligned with P18 Autonomous Scientific Theory Creation.",
                        },
                    )

                try:
                    psha = self.authority_gate.validate_proposal(promoted)
                    status = "ELIGIBLE_PROMOTED"
                    reason = f"Authorized under {CONTINUOUS_AUTONOMOUS_AUTHORITY_ID}"
                    dest_runnable = runnable_dir / f"{promoted['hypothesis_id']}.json"
                    once_write_json(dest_runnable, promoted)
                except RuntimeError as exc:
                    psha = None
                    status = "REMAINS_BLOCKED"
                    reason = str(exc)

                receipt = {
                    "original_hypothesis_id": hid,
                    "original_reason": archived.get("reason"),
                    "promoted_hypothesis_id": promoted.get("hypothesis_id") if status == "ELIGIBLE_PROMOTED" else None,
                    "promoted_sha256": psha,
                    "decision": status,
                    "reason": reason,
                    "evaluated_at": utc_now_iso(),
                }
                once_write_json(receipt_path, receipt)
                ledger.add("WAIT_AUTHORITY_REEVALUATED", receipt)
                if status == "ELIGIBLE_PROMOTED":
                    self.memory.record_cycle_update(
                        cycle_id=f"readjudicate-{hid}",
                        resolved_awaiting_prefixes=[f"{hid}:"],
                        next_question=f"Execute re-authorized {promoted['hypothesis_id']} with Cycle 4 tail-regime + gradient contract.",
                        parent_hypothesis_id=hid,
                    )
                decisions.append(receipt)
            ledger.export_jsonl(jsonl_snap)
        finally:
            ledger.close()
        return decisions

    def _select_next_awaiting_or_runnable(self, ledger: Ledger) -> Optional[Dict[str, Any]]:
        runnable_dir = self.paths.research_root / "hypotheses/runnable"
        seen = {x.get("sha256") for x in ledger.records("QUEUED_PROPOSAL_DECISION")}
        for p in sorted(runnable_dir.glob("*.json")):
            proposal = load_json(p)
            pid = digest(proposal)
            if pid in seen:
                continue
            try:
                self.authority_gate.validate_proposal(proposal)
            except RuntimeError as exc:
                ledger.add("QUEUED_PROPOSAL_DECISION", {"sha256": pid, "status": "WAIT_AUTHORITY", "reason": str(exc)})
                self._archive_awaiting_authority(proposal, str(exc))
                continue
            ledger.add("QUEUED_PROPOSAL_DECISION", {"sha256": pid, "status": "SELECTED"})
            return proposal
        return None

    def _archive_awaiting_authority(self, proposal: Dict[str, Any], reason: str) -> None:
        hid = proposal.get("hypothesis_id") or uuid.uuid4().hex[:10]
        dest = self.paths.research_root / "hypotheses/awaiting_authority" / f"{hid}.json"
        if not dest.exists():
            once_write_json(
                dest,
                {
                    "status": "WAIT_AUTHORITY",
                    "reason": reason,
                    "archived_at": utc_now_iso(),
                    "proposal": proposal,
                },
            )
        self.memory.record_cycle_update(
            cycle_id=hid,
            awaiting_entry=f"{hid}: {reason}",
        )

    def _best_effort_post_sync(self, *, stage_label: Optional[str] = None) -> None:
        if not (self.auto_drive_sync or self.auto_git_backup):
            return
        drive_receipt: Optional[Dict[str, Any]] = None
        if self.auto_drive_sync:
            try:
                from .drive_sync import sync_antigravity_to_drive
                drive_receipt = sync_antigravity_to_drive(self.paths, stage_label=stage_label)
            except Exception as exc:
                atomic_write_json(
                    self.paths.research_root / "state/DRIVE_SYNC_WARNING.json",
                    {"failed_at": utc_now_iso(), "stage": stage_label, "error": str(exc)[:500]},
                )
        if self.auto_git_backup:
            try:
                from .drive_sync import sync_research_snapshot_to_repo
                sync_research_snapshot_to_repo(self.paths, stage_label=stage_label, commit_and_push=True)
            except Exception as exc:
                atomic_write_json(
                    self.paths.research_root / "state/GIT_BACKUP_WARNING.json",
                    {"failed_at": utc_now_iso(), "stage": stage_label, "error": str(exc)[:500]},
                )
        try:
            from .restore import save_recovery_pointer
            save_recovery_pointer(self.paths, drive_receipt=drive_receipt)
        except Exception:
            pass

    def activate_scientific_successor(self, held_id: str, *, prereg_rejection_sha256: str | None = None) -> dict:
        """Move the active pointer while leaving the predecessor and its slot immutable."""
        root = self.paths.research_root
        with self.adapter.host_lock(root / "state/controller.lock"):
            if (root / "state/STOP_REQUEST.json").exists():
                raise RuntimeError("STOPPED:stop requested before succession")
            state = self.load_status()
            db_path = root / "registry/events.sqlite"
            if not db_path.is_file():
                raise RuntimeError("INTEGRITY_FAILURE:verified live ledger required for succession")
            ledger = Ledger(db_path)
            try:
                self.memory.verify_lineage()
                if prereg_rejection_sha256 and state.get("status") == "SUCCESSOR_READY":
                    active = Path(state["cycle_path"])
                    verified = verify_successor(self.paths, active, ledger)
                    if (verified and verified["schema"] == OBJECTIVE_REVIEW_SUCCESSION
                            and verified["held_cycle_id"] == held_id
                            and verified["hold_digest"] == prereg_rejection_sha256):
                        return verified
                successor, context = journal_successor(
                    self.paths, held_id, state, ledger, prereg_rejection_sha256=prereg_rejection_sha256,
                )
                # Publish only after the immutable file, ledger event and portable ledger exist.
                self.save_status(
                    {
                        "agent_id": state["agent_id"],
                        "completed_cycles": state["completed_cycles"],
                        "git_branch": self.paths.agent_branch,
                        "kaggle_prefix": self.paths.kaggle_prefix,
                    },
                    "DIRECTOR",
                    cycle_path=str(successor),
                    status="SUCCESSOR_READY",
                    reason=("PROTOCOL_HOLD_SUCCESSION" if context["schema"] in PROTOCOL_SUCCESSIONS | {EMPIRICAL_SUCCESSION}
                            else "SCIENTIFIC_HOLD_SUCCESSION"),
                )
                return context
            finally:
                ledger.close()

    def run_single_cycle(self) -> Dict[str, Any]:
        """Run or resume one complete scientific cycle under host lock & hash-chained ledger."""
        self.paths.ensure_dirs()
        self.authority_gate.verify_sources()
        if self.continuous_codex:
            require_continuous_authority(self.paths)

        with self.adapter.host_lock(self.paths.research_root / "state/controller.lock"):
            current = self.load_status()
            if current.get("cycle_path"):
                cycle_path = Path(current["cycle_path"]).resolve()
                if cycle_path.parent != (self.paths.research_root / "experiments").resolve():
                    raise RuntimeError("INTEGRITY_FAILURE:current cycle is outside the selected research root")
                check_scientific_hold(self.paths.research_root, cycle_path.name)
                if (cycle_path / HOLD_FILE).is_file() or (
                    current.get("status") == "WAIT_PROTOCOL" and current.get("reason") == REJECTION
                    and (cycle_path / ADJUDICATION_FILE).is_file()
                ):
                    raise RuntimeError(REJECTION)
            ledger_db = self.paths.research_root / "registry/events.sqlite"
            jsonl_snap = self.paths.research_root / "registry/events_snapshot.jsonl"
            if not ledger_db.exists() and jsonl_snap.exists():
                ledger = Ledger.restore_from_jsonl(jsonl_snap, ledger_db)
            else:
                ledger = Ledger(ledger_db)
            broker = ResourceBroker(self.paths.broker_root / "ledger/leases.sqlite", self.adapter)
            try:
                ledger.verify()
                broker.recover()
                state = self.load_status()
                state.pop("pending_slot", None)

                if "cycle_path" not in state:
                    cycle_id = f"ag-{uuid.uuid4().hex[:16]}"
                    cycle_dir = self.paths.research_root / "experiments" / cycle_id
                    state["cycle_path"] = str(cycle_dir)
                    self.save_status(state, "RECOVER", status="RUNNING")
                    cycle_dir.mkdir(parents=True, exist_ok=True)
                    queued = None if self.continuous_codex else self._select_next_awaiting_or_runnable(ledger)
                    if queued is not None:
                        once_write_json(cycle_dir / "PROPOSAL.json", queued)
                else:
                    cycle_dir = Path(state["cycle_path"])
                    cycle_id = cycle_dir.name
                    self.save_status(state, "RECOVER", status="RUNNING")

                return self._execute_cycle_body(state, cycle_dir, cycle_id, ledger, broker)
            except AwaitingAgentTurn as exc:
                state = self.load_status()
                self.save_status(
                    state,
                    status="AWAITING_AGENT_TURN",
                    reason=f"Awaiting {exc.role} subagent response for slot {exc.slot_id}",
                    pending_slot={
                        "slot_id": exc.slot_id,
                        "role": exc.role,
                        "slot_dir": str(exc.slot_dir),
                        "cycle_id": exc.cycle_id,
                        "prompt_path": str(exc.slot_dir / "PROMPT.md"),
                        "schema_path": str(exc.slot_dir / "OUTPUT_SCHEMA.json"),
                    },
                )
                ledger.export_jsonl(jsonl_snap)
                self._best_effort_post_sync(stage_label=f"AWAITING_{exc.role.upper()}")
                raise
            except Exception as exc:
                msg = str(exc)
                category = msg.split(":", 1)[0]
                if category not in (
                    "STOPPED",
                    "CODEX_QUOTA",
                    "ORDINARY_USAGE_DENIED",
                    "PAID_GATE_BLOCKED",
                    "KAGGLE_QUOTA",
                    "WAIT_RESOURCE",
                    "WAIT_PROTOCOL",
                    "WAIT_AUTHORITY",
                    "FORBIDDEN_OPERATION",
                    "TRANSIENT_FAILURE",
                    "UNKNOWN_OUTCOME",
                    "INTEGRITY_FAILURE",
                    "ENVIRONMENT_MISMATCH",
                    "SUBAGENT_TIMEOUT",
                    "SCIENTIFIC_HOLD",
                ):
                    category = "TRANSIENT_FAILURE"
                state = self.load_status()
                cid = Path(state["cycle_path"]).name if "cycle_path" in state else "controller"
                failures = ledger.records("FAILURE_REVISION") if category == "WAIT_RESOURCE" else []
                if not (failures and state.get("reason") == msg and failures[-1].get("cycle_id") == cid):
                    ledger.add(
                        "FAILURE_REVISION",
                        {"cycle_id": cid, "status": category, "error": msg, "time": time.time()},
                    )
                append_error_log(
                    self.paths.research_root,
                    stage=state.get("stage", "UNKNOWN"),
                    category=category,
                    error=msg,
                    cycle_id=cid,
                )
                if category == "WAIT_AUTHORITY" and "cycle_path" in state:
                    pfile = Path(state["cycle_path"]) / "PROPOSAL.json"
                    if pfile.exists():
                        self._archive_awaiting_authority(load_json(pfile), msg)
                    state.pop("cycle_path", None)
                self.save_status(state, status=category, reason=msg)
                ledger.export_jsonl(jsonl_snap)
                self._best_effort_post_sync(stage_label=f"STATUS_{category}")
                raise
            finally:
                ledger.close()
                broker.close()

    def _build_research_port_and_input(
        self,
        *,
        proposal: Dict[str, Any],
        cycle_dir: Path,
        memory: Dict[str, Any],
        partition_lock: Optional[dict] = None,
    ) -> tuple[ResearchPort, Path]:
        port_id = str(proposal.get("implementation") or proposal.get("hypothesis_id"))
        contract_text = str(proposal.get("output_contract") or DEFAULT_RESEARCH_OUTPUT_CONTRACT)
        port = ResearchPort(
            port_id=port_id,
            operation=str(proposal["operation"]),
            hypothesis_focus=str(proposal["hypothesis_id"]),
            title=str(proposal.get("question", port_id))[:180],
            contract=contract_text,
            input_schema_desc=(
                "{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, "
                "dev_seeds:list[int], excluded_confirmation_seeds:list[int], "
                "gradient_ownership_contract:dict, goal_objective, p18_isolation_policy:dict, "
                "memory_revisions:int, recent_falsified:list, recent_next_questions:list, recent_cycle_evaluations:list, "
                "development_protocol_sha256?:str}. The writable artifact directory is sys.argv[3], outside the JSON."
            ),
            research_mode=True,
        )
        inp_path = cycle_dir / "INPUT.json"
        protocol_path = cycle_dir / "DEVELOPMENT_PROTOCOL.json"
        protocol = None
        require_protocol = self.continuous_codex or (isinstance(self.backend, CodexSlotBackend) and not inp_path.exists())
        if partition_lock or protocol_path.is_file() or (require_protocol and not (cycle_dir / DEVELOPMENT_INPUT_HOLD).is_file()):
            protocol = validate_development_protocol(proposal, partition_required=partition_lock is not None)
            once_write_json(protocol_path, {**protocol, "proposal_sha256": sha_file(cycle_dir / "PROPOSAL.json")})
        if not inp_path.exists():
            seed_count = development_count(proposal)
            seed_registry = self.paths.research_root / "authority/SEED_REGISTRY.json"
            registered_confirmation = load_json(seed_registry)["seeds"] if seed_registry.is_file() else []
            excluded_confirmation = set(FROZEN_V101_CONFIRMATION_SEEDS) | set(registered_confirmation)
            audited = partition_lock and partition_lock.get("seed_protocol_audit")
            if audited and freeze_population(self.paths.research_root, f"{proposal['hypothesis_id']}:{cycle_dir.name}",
                                             allow_issued=True) != audited["population"]:
                raise RuntimeError("INTEGRITY_FAILURE:seed population changed after preregistration")
            if audited and (self.paths.research_root / "state/STOP_REQUEST.json").exists():
                raise RuntimeError("STOPPED:stop requested before audited seed issuance")
            min_elig = int(proposal.get("min_eligible_plans", 1 if proposal.get("require_eligible_plans") else 0))
            dev_seeds = generate_disjoint_dev_seeds(
                seed_count,
                registry_path=self.paths.research_root / "authority/DEV_SEED_REGISTRY.json",
                purpose=f"{proposal['hypothesis_id']}:{cycle_dir.name}",
                existing_exclude=excluded_confirmation,
                baseline_root=self.paths.baseline_root if min_elig > 0 else None,
                min_eligible_plans=min_elig,
                resume_registered_batch=True,
            )
            artifacts_dir = cycle_dir / "raw_artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            goal_path = self.paths.research_root / "state/GOAL.json"
            goal_obj = load_json(goal_path) if goal_path.exists() else {}
            inp_payload = {
                "schema": "pm_autonomous_research_input_v2",
                "cycle_id": cycle_dir.name,
                "hypothesis_id": proposal["hypothesis_id"],
                "operation": proposal["operation"],
                "baseline_root": str(self.paths.baseline_root),
                "baseline_commit": self.paths.baseline_commit,
                "dev_seeds": dev_seeds,
                "excluded_confirmation_seeds": sorted(excluded_confirmation),
                **({"development_protocol_sha256": sha_file(protocol_path)} if protocol else {}),
                "gradient_ownership_contract": proposal["gradient_ownership_contract"],
                "goal_objective": goal_obj.get("objective", ""),
                "p18_isolation_policy": {
                    "charter": goal_obj.get("charter", P18_CHARTER_VERSION),
                    "verification_domain": proposal.get("verification_domain"),
                    "initialization_regime": proposal.get("initialization_regime"),
                    "hypothesis_origin": proposal.get("hypothesis_origin"),
                    "external_knowledge_transfer": bool(proposal.get("external_knowledge_transfer", False)),
                    "independent_core_discovery_claim": bool(proposal.get("independent_core_discovery_claim", False)),
                    "director_problem_origin": "EXTERNAL_RESEARCH_AGENT",
                },
                "memory_revisions": memory.get("revisions", 0),
                "recent_falsified": [f.get("hypothesis_id") for f in memory.get("falsified", [])[-5:]],
                "recent_next_questions": memory.get("next_questions", [])[-4:],
                "recent_cycle_evaluations": memory.get("cycle_evaluations", [])[-5:],
            }
            if partition_lock:
                inp_payload = partition_input_fields(cycle_dir.name, proposal["hypothesis_id"],
                                                     sha_file(protocol_path), partition_lock, dev_seeds)
            elif protocol and digest(proposal.get("replay_contract")) == SINGLE_PROBE_MAPPING:
                for key in ("recent_falsified", "recent_next_questions", "recent_cycle_evaluations", "memory_revisions"):
                    inp_payload.pop(key)
                inp_payload["excluded_confirmation_seeds"] = []
                inp_payload["confirmation_exclusion_sha256"] = digest(sorted(excluded_confirmation))
            audit_input_payload(inp_payload, proposal)
            once_write_json(inp_path, inp_payload)
        else:
            issued = load_json(inp_path)
            audit_input_payload(issued, proposal)
            if protocol:
                registry = self.paths.research_root / "authority"
                prior = load_json(registry / "DEV_SEED_REGISTRY.json")["batches"]
                confirmation = registry / "SEED_REGISTRY.json"
                excluded = set(FROZEN_V101_CONFIRMATION_SEEDS) | set(load_json(confirmation)["seeds"] if confirmation.is_file() else [])
                purpose = f"{proposal['hypothesis_id']}:{cycle_dir.name}"
                seeds = issued["dev_seeds"]
                earlier = {seed for batch in prior if batch["purpose"] != purpose for seed in batch["seeds"]}
                if (
                    issued.get("development_protocol_sha256") != sha_file(protocol_path)
                    or len(seeds) != protocol["dev_seed_count"] or len(set(seeds)) != len(seeds)
                    or any(type(seed) is not int or not 10**12 <= seed < 2**63 for seed in seeds)
                    or set(seeds) & (excluded | earlier)
                    or [b["seeds"] for b in prior if b["purpose"] == purpose] != [seeds]
                ):
                    raise RuntimeError("INTEGRITY_FAILURE:issued development seeds differ from locked protocol")
        return port, inp_path

    @staticmethod
    def _director_evidence(record: Dict[str, Any]) -> Dict[str, Any]:
        keys = (
            "cycle_id", "hypothesis_id", "parent_hypothesis_id", "critic_assessment",
            "scientific_verdict", "falsification_result", "next_action",
        )
        metrics = {
            key: value for key, value in (record.get("metrics") or {}).items()
            if type(value) in (int, float, bool)
        }
        return {
            **{key: str(record[key])[:1200] for key in keys if record.get(key) is not None},
            "scalar_metrics": dict(list(metrics.items())[:20]),
            "record_sha256": digest(record),
        }

    def _execute_cycle_body(
        self,
        state: Dict[str, Any],
        cycle_dir: Path,
        cycle_id: str,
        ledger: Ledger,
        broker: ResourceBroker,
    ) -> Dict[str, Any]:
        proposal_path = cycle_dir / "PROPOSAL.json"
        succession = verify_successor(self.paths, cycle_dir, ledger)
        if succession and not isinstance(self.backend, CodexSlotBackend):
            raise RuntimeError("WAIT_AUTHORITY:scientific successor requires the independent Codex slot backend")
        done_records = ledger.records("CYCLE_COMPLETED")
        earlier_cycles = [record for record in done_records if record["cycle_id"] != cycle_id]
        predecessor = earlier_cycles[-1] if self.continuous_codex and earlier_cycles else None
        successor_parent = succession["held_hypothesis_id"] if succession else None
        parent = successor_parent or (predecessor["hypothesis_id"] if predecessor else None)
        memory = self.memory.load()
        goal_path = self.paths.research_root / "state/GOAL.json"
        goal = load_json(goal_path) if goal_path.exists() else {}
        frozen_goal_path = cycle_dir / "GOAL_SNAPSHOT.json"
        if frozen_goal_path.is_file():
            goal = cycle_goal_snapshot(self.paths.repo_root, frozen_goal_path, goal)
        if not proposal_path.exists():
            self.save_status(state, "CHECK_AUTHORITY", status="RUNNING")
            if not frozen_goal_path.is_file():
                if self.continuous_codex and isinstance(self.backend, CodexSlotBackend):
                    goal = cycle_goal_snapshot(self.paths.repo_root, frozen_goal_path, goal)
                else:
                    once_write_json(frozen_goal_path, goal)
            completed_ports = [r.get("port_id") for r in done_records if r.get("port_id")]
            completed_hids = [r.get("hypothesis_id") for r in done_records if r.get("hypothesis_id")]
            available_ports = [
                {
                    "port_id": p.port_id,
                    "operation": p.operation,
                    "hypothesis_focus": p.hypothesis_focus,
                    "title": p.title,
                }
                for p in list_diagnostic_ports()
            ]
            selection_brief = build_director_selection_context(
                memory=memory,
                done_records=done_records,
                goal=goal,
            )

            director_succession = succession
            if succession and succession["schema"] in {OBJECTIVE_REVIEW_SUCCESSION, PROGRAM_SUCCESSION, POST_REJECTION}:
                # Keep operational evidence and previous reviewers out of the role packet.
                director_succession = {key: succession[key] for key in (
                    "schema", "held_cycle_id", "held_hypothesis_id", "reserved_hypothesis_id",
                    "authority_id", "execution_scope",
                )}
                if succession["schema"] in {PROGRAM_SUCCESSION, POST_REJECTION}:
                    director_succession.update({key: succession[key] for key in (
                        "prior_hypothesis", "research_objective", "new_preregistration_required",
                        "independent_review_required",
                    )})
                    director_succession["development_task_opened"] = "development_task_id" in succession
                    if "seed_audit_task_id" in succession:
                        director_succession["seed_inference_required"] = INFERENCE
            director_memory = memory
            director_records = done_records
            prior_fingerprints = ledger.records("PROPOSAL_FINGERPRINT")
            if self.continuous_codex or succession:
                # Long-lived workspaces keep full evidence on disk and send a bounded role packet.
                director_memory = {
                    "revision": memory.get("revisions", 0),
                    "head_digest": digest(memory),
                    "recent_falsified": [
                        {key: str(value)[:500] for key, value in item.items()}
                        for item in memory.get("falsified", [])[-8:]
                    ],
                    "recent_next_questions": [str(q)[:700] for q in memory.get("next_questions", [])[-6:]],
                }
                director_records = [self._director_evidence(record) for record in earlier_cycles[-8:]]
                completed_ports = completed_ports[-18:]
                completed_hids = completed_hids[-18:]
                prior_fingerprints = prior_fingerprints[-18:]

            self.save_status(state, "DIRECTOR")
            proposal = self.backend.director_turn(
                cycle_dir / "roles/director",
                {
                    "goal": goal,
                    "memory": director_memory,
                    "baseline_commit": self.paths.baseline_commit,
                    "completed_ports": completed_ports,
                    "completed_hypothesis_ids": completed_hids,
                    "completed_cycle_records": director_records,
                    "available_ports": available_ports,
                    "prior_fingerprints": prior_fingerprints,
                    "p18_selection_brief": selection_brief,
                    **({"inquiry_summary": inquiry_summary(earlier_cycles, memory, ledger.records("FAILURE_REVISION"))}
                       if "constitution_revision" in goal else {}),
                    **({"required_parent_hypothesis_id": parent} if parent else {}),
                    **({"require_development_protocol": True} if isinstance(self.backend, CodexSlotBackend) else {}),
                    **({"scientific_succession": director_succession} if director_succession else {}),
                },
            )
            once_write_json(proposal_path, proposal)

        proposal = load_json(proposal_path)
        director_receipt = cycle_dir / "roles/director/director-SLOT_RECEIPT.json"
        if director_receipt.is_file() and isinstance(self.backend, CodexSlotBackend):
            slot_id = load_json(director_receipt)["slot_id"]
            slot_ledger = RoleSlotLedger(self.paths.research_root)
            slot = slot_ledger.slots_dir / slot_id
            if slot.parent != slot_ledger.slots_dir or slot.name != slot_id:
                raise RuntimeError("INTEGRITY_FAILURE:invalid Director charter slot path")
            job = slot_ledger.verify_slot_binding(slot)
            meta = load_json(slot / "REQUEST.json").get("source") or {}
            if (meta.get("constitution_revision") or goal.get("constitution_revision")) and (
                job["cycle_id"] != cycle_id or job["role"] != "director"
                or meta.get("goal_sha256") != digest(goal)
                or meta.get("constitution_revision") != (goal.get("constitution_revision") or {}).get("revision")
            ):
                raise RuntimeError("INTEGRITY_FAILURE:Director charter differs from frozen context")
        state["hypothesis_id"] = proposal["hypothesis_id"]

        self.save_status(state, "VALIDATE_PROPOSAL")
        proposal_sha = self.authority_gate.validate_proposal(proposal, from_external_director=True)
        if self.continuous_codex or succession:
            existing = [
                load_json(path) for path in cycle_dir.parent.glob("*/PROPOSAL.json")
                if path != proposal_path and (
                    (path.parent / "REGISTERED.json").is_file()
                    or (path.parent / "SCIENTIFIC_HOLD.json").is_file()
                    or (succession and path.parent.name == succession["held_cycle_id"])
                    or any(r["cycle_id"] == path.parent.name for r in earlier_cycles)
                )
            ]
            claims = ("question", "mechanism", "falsifier")
            if any(
                previous.get("hypothesis_id") == proposal["hypothesis_id"]
                or all(" ".join(previous.get(key, "").casefold().split()) ==
                       " ".join(proposal[key].casefold().split()) for key in claims)
                for previous in existing
            ):
                raise RuntimeError("WAIT_AUTHORITY:duplicate preregistered hypothesis")
            if parent and proposal["parent_hypothesis_id"] != parent:
                raise RuntimeError("WAIT_AUTHORITY:Director preregistration does not bind the required predecessor")
        if succession:
            receipt = load_json(cycle_dir / "roles/director/director-SLOT_RECEIPT.json")
            slot_ledger = RoleSlotLedger(self.paths.research_root)
            slot = slot_ledger.slots_dir / receipt["slot_id"]
            job = slot_ledger.verify_slot_binding(slot)
            capsule = slot_ledger.load_verified_result(slot)
            if (
                job["cycle_id"] != cycle_id or job["role"] != "director"
                or capsule["response"] != proposal
                or capsule["ledger_hash"] != receipt["ledger_hash"]
                or capsule["execution_provenance"] != CodexSlotBackend.execution_provenance
                or not capsule.get("subagent_conversation_id")
                or capsule["subagent_conversation_id"] in {
                    succession["prior_independent_director_session_id"],
                    succession.get("prior_independent_reviewer_session_id"),
                    succession.get("seed_audit_reviewer_thread_id"),
                }
            ):
                raise RuntimeError("INTEGRITY_FAILURE:successor lacks an independent Director receipt")
            evidence = [load_json(path) for path in slot.glob("CODEX_CLI/attempt-*/COMPLETION.json")]
            if len(evidence) != 1 or (
                evidence[0].get("thread_id") != capsule["subagent_conversation_id"]
                or evidence[0].get("response_sha256") != capsule["response_sha256"]
                or evidence[0].get("intent_sha256") != capsule["intent_sha256"]
                or evidence[0].get("request_sha256") != job["request_sha256"]
            ):
                raise RuntimeError("INTEGRITY_FAILURE:successor Director lacks matching Codex dispatch evidence")
            if (
                proposal.get("execution_scope") != DEV_SCOPE
                or proposal.get("authority_id") != CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
                or proposal["hypothesis_id"] == succession["reserved_hypothesis_id"]
            ):
                raise RuntimeError("WAIT_AUTHORITY:successor requires a distinct local CPU development preregistration")
            if succession["schema"] in {PROGRAM_SUCCESSION, POST_REJECTION} and proposal.get("scientific_hold_reason") is None:
                if "seed_audit_task_id" in succession:
                    rationale = (proposal.get("selection_rationale") or {}).get("e0_self_question_priority")
                    if (proposal.get("seed_inference") != INFERENCE or not isinstance(rationale, str) or not rationale.strip()):
                        raise RuntimeError("WAIT_PROTOCOL:audited follow-up requires finite-population inference and an E0 rationale")
                previous = load_json(cycle_dir.parent / succession["held_cycle_id"] / "PROPOSAL.json")
                relevant = ("candidates", "actions", "partitions", "rankings", "survivor_target")
                previous_world = (previous.get("replay_contract") or {}).get("world_mapping") or {}
                proposed_world = (proposal.get("replay_contract") or {}).get("world_mapping") or {}
                same_intervention = previous_world == proposed_world
                if isinstance(previous_world, dict) and isinstance(proposed_world, dict):
                    same_intervention = all(previous_world.get(key) == proposed_world.get(key) for key in relevant)
                same_falsifier = previous["falsifier"].casefold().split() == proposal["falsifier"].casefold().split()
                if same_intervention or same_falsifier:
                    raise RuntimeError("WAIT_PROTOCOL:program successor requires a distinct intervention and falsifier")
                once_write_json(cycle_dir / SELECTION_FILE, selection_receipt(cycle_dir, proposal, succession))
            if succession["schema"] == OBJECTIVE_REVIEW_SUCCESSION:
                rationale = proposal.get("selection_rationale") or {}
                e0_review = rationale.get("e0_self_question_priority")
                if not isinstance(e0_review, str) or not e0_review.strip():
                    raise RuntimeError("WAIT_PROTOCOL:E0 self-question precursor selection rationale required")
                new_world = (proposal.get("replay_contract") or {}).get("world_mapping")
                once_write_json(cycle_dir / "INQUIRY_SELECTION.json", {
                    "schema": "pm_inquiry_selection_v1", "proposal_sha256": sha_file(proposal_path),
                    "predecessor_cycle_id": succession["held_cycle_id"],
                    "priority_review": e0_review,
                    "reviewed_external_ranking_repetition": rationale["redundancy_and_non_repetition_check"],
                    "declared_protocol": new_world.get("schema") if isinstance(new_world, dict) else None,
                    "external_question_origin": "EXTERNAL_RESEARCH_AGENT",
                    "core_question_trace": "NOT_IMPLEMENTED",
                    "scientific_hold": proposal.get("scientific_hold_reason"),
                })
            if succession["schema"] == OBJECTIVE_REVIEW_SUCCESSION and not proposal.get("scientific_hold_reason"):
                old = load_json(cycle_dir.parent / succession["held_cycle_id"] / "PROPOSAL.json")
                old_world = old["replay_contract"]["world_mapping"]
                new_world = (proposal.get("replay_contract") or {}).get("world_mapping")
                experiment_fields = ("candidates", "actions", "partitions", "rankings", "survivor_target")
                if (isinstance(new_world, dict) and isinstance(old_world, dict)
                        and all(new_world.get(field) == old_world[field] for field in experiment_fields)):
                    raise RuntimeError("WAIT_PROTOCOL:objective review successor requires a different experiment")
            if succession["schema"] == EMPIRICAL_SUCCESSION and not proposal.get("scientific_hold_reason"):
                plan = proposal.get("statistical_plan") or {}
                if (
                    proposal.get("replay_contract") != succession["supported_replay_contract"]
                    or proposal.get("dev_seed_count") != 24
                    or any(plan.get(key) != value for key, value in {
                        "minimum_wins": 17, "alpha": 0.05, "min_effect": 0,
                        "minimum_power": 0.8, "alternative_win_probability": 0.8,
                    }.items())
                    or proposal.get("verification_domain") != "EMPIRICAL"
                    or proposal.get("initialization_regime") != "EXTERNALLY_INITIALIZED"
                    or proposal.get("hypothesis_origin") != "EXTERNAL_RESEARCH_AGENT"
                    or proposal.get("independent_core_discovery_claim") is not False
                    or proposal.get("training") is not False or proposal.get("new_gradient") is not False
                ):
                    raise RuntimeError("WAIT_PROTOCOL:empirical successor differs from supported blinded replication")

        if isinstance(self.backend, CodexSlotBackend) and proposal.get("scientific_hold_reason") is not None:
            reason = proposal["scientific_hold_reason"]
            if not isinstance(reason, str) or not reason.strip():
                raise RuntimeError("INTEGRITY_FAILURE:invalid scientific hold reason")
            once_write_json(cycle_dir / "SCIENTIFIC_HOLD.json", {
                "schema": "pm_scientific_hold_v1",
                "cycle_id": cycle_id,
                "proposal_sha256": sha_file(proposal_path),
                "reason": reason.strip(),
            })
            check_scientific_hold(self.paths.research_root, cycle_id)

        port_id = proposal.get("implementation", "v101_event_summary_v1")
        is_diagnostic_port = (
            proposal.get("authority_id") == DIAGNOSTIC_AUTHORITY_ID
            or (
                proposal.get("operation") in APPROVED_DIAGNOSTIC_OPERATIONS
                and port_id in DIAGNOSTIC_PORTS
                and not proposal.get("training")
                and not proposal.get("new_gradient")
            )
        )
        research_budget = None
        if self.enforce_preregistered_budget and not is_diagnostic_port:
            if proposal.get("gpu") or proposal.get("external_data"):
                raise RuntimeError("WAIT_AUTHORITY:Codex slot execution is limited to local CPU experiments")
            research_budget = extract_preregistered_budget_seconds(proposal)
            if research_budget is None or not math.isfinite(research_budget):
                raise RuntimeError("WAIT_AUTHORITY:finite preregistered wall-clock budget required")

        p18_active = is_p18_goal_active(goal)
        require_empirical_receipt = (
            not is_diagnostic_port and p18_active and self.backend.telemetry_mode == "OBSERVED"
            and proposal.get("verification_domain") in {"EMPIRICAL", "HYBRID"}
        )
        partition_lock = None
        partition_protocol = None
        if require_empirical_receipt:
            if not isinstance(self.backend, CodexSlotBackend):
                raise RuntimeError("INTEGRITY_FAILURE:p18_independent_empirical:unbound_live_backend")
            if proposal["verification_domain"] != "EMPIRICAL":
                unsupported("unsupported_verification_domain")
            historical_replay = (
                (cycle_dir / "INPUT.json").is_file() and (cycle_dir / "EXECUTOR_CODE.json").is_file()
                and all((cycle_dir / name).is_file() for name in ("EXECUTOR_RESULT.json", "REVIEWER_RESULT.json"))
                and not (cycle_dir / PARTITION_LOCK).exists()
                and digest(proposal.get("replay_contract")) == SINGLE_PROBE_MAPPING
            )
            if not historical_replay:
                partition_protocol = validate_development_protocol(proposal, partition_required=True)
                if (cycle_dir / "INPUT.json").exists() and not (cycle_dir / PARTITION_LOCK).is_file():
                    raise RuntimeError("INTEGRITY_FAILURE:partition input predates its frozen contract")
                self.save_status(state, "PREREGISTRATION_REVIEW")
                partition_lock = partition_preflight(self.paths, self.backend, cycle_dir, proposal, partition_protocol)
                self.save_status(state, "ISSUE_DEVELOPMENT_SEEDS")
            if any((cycle_dir / name).exists() for name in (RECEIPT, HOLD_RECEIPT)) and not all(
                (cycle_dir / name).is_file() for name in ("EXECUTOR_RESULT.json", "REVIEWER_RESULT.json")
            ):
                raise RuntimeError("INTEGRITY_FAILURE:p18_independent_empirical:receipt_inputs_missing")

        if is_diagnostic_port:
            port: Any = get_diagnostic_port(port_id)
            if proposal.get("operation") != port.operation:
                raise RuntimeError(f"WAIT_AUTHORITY:operation_port_mismatch:{proposal.get('operation')}!={port.operation}")
            if not (cycle_dir / "INPUT.json").exists():
                port.collect_input(self.paths.baseline_root, cycle_dir / "INPUT.json")
            inp_path = cycle_dir / "INPUT.json"
            research_mode = False
        else:
            port, inp_path = self._build_research_port_and_input(
                proposal=proposal,
                cycle_dir=cycle_dir,
                memory=memory,
                partition_lock=partition_lock,
            )
            research_mode = True

        if partition_lock and "seed_protocol_audit" in partition_lock:
            # Bind issuance to the reviewed input without exposing the actual seed list in the event.
            seed_input = load_json(inp_path)
            issuance = {"cycle_id": cycle_id, "hypothesis_id": proposal["hypothesis_id"],
                        "contract_sha256": digest(partition_lock), "count": len(seed_input["dev_seeds"]),
                        "ordered_seeds_sha256": digest(seed_input["dev_seeds"]),
                        "input_sha256": sha_file(inp_path)}
            prior_issuance = [entry for entry in ledger.records("DEVELOPMENT_SEEDS_ISSUED")
                              if entry["cycle_id"] == cycle_id]
            if prior_issuance not in ([], [issuance]):
                raise RuntimeError("INTEGRITY_FAILURE:ordered seed issuance evidence changed")
            if not prior_issuance:
                ledger.add("DEVELOPMENT_SEEDS_ISSUED", issuance)
                ledger.export_jsonl(self.paths.research_root / "registry/events_snapshot.jsonl")

        port_identity = digest(
            {
                "port_id": port.port_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "input_sha256": sha_file(inp_path),
                "contract_sha256": digest(port.contract),
                "protocol_sha256": sha_file(self.paths.baseline_root / "track_b_v101/protocol.json"),
            }
        )
        identity = digest({k: proposal[k] for k in ("hypothesis_id", "question", "falsifier", "implementation")})

        done_records = ledger.records("CYCLE_COMPLETED")
        if not research_mode and any(x.get("port_identity") == port_identity and x.get("cycle_id") != cycle_id for x in done_records):
            raise RuntimeError(f"WAIT_AUTHORITY:duplicate completed port {port.port_id}")
        if research_mode and is_p18_goal_active(goal) and any(
            x.get("proposal_fingerprint") == identity and x.get("cycle_id") != cycle_id for x in done_records
        ):
            raise RuntimeError(f"WAIT_AUTHORITY:meaningless_duplicate_of_prior_cycle:{proposal['hypothesis_id']}")

        self.save_status(state, "CLAIM_AND_COORDINATE")
        claim_key: Optional[str] = None
        if not (cycle_dir / "COORDINATION_CLAIM.json").exists():
            claim_res = self.coordinator.claim(
                cycle_id=cycle_id,
                hypothesis_id=proposal["hypothesis_id"],
                port_identity=port_identity,
                proposal_fingerprint=identity,
            )
            if not claim_res.acquired:
                raise RuntimeError(f"WAIT_RESOURCE:coordination_conflict:{claim_res.reason}")
            claim_key = claim_res.claim_id
            once_write_json(cycle_dir / "COORDINATION_CLAIM.json", {"claim_id": claim_key})
        else:
            claim_key = load_json(cycle_dir / "COORDINATION_CLAIM.json")["claim_id"]
            claims_map = self.coordinator._load_claims().get("claims", {})
            existing_claim = claims_map.get(claim_key)
            if (
                not existing_claim
                or existing_claim.get("status") == "RELEASED"
                or (
                    existing_claim.get("status") == "ACTIVE"
                    and float(existing_claim.get("expires_at", 0.0)) <= time.time()
                )
            ):
                claim_res = self.coordinator.claim(
                    cycle_id=cycle_id,
                    hypothesis_id=proposal["hypothesis_id"],
                    port_identity=port_identity,
                    proposal_fingerprint=identity,
                )
                if not claim_res.acquired:
                    raise RuntimeError(f"WAIT_RESOURCE:coordination_conflict:{claim_res.reason}")
                claim_key = claim_res.claim_id
                atomic_write_json(cycle_dir / "COORDINATION_CLAIM.json", {"claim_id": claim_key})

        if not (cycle_dir / "REGISTERED.json").exists():
            ledger.add(
                "PROPOSAL_FINGERPRINT",
                {"hypothesis_id": proposal["hypothesis_id"], "fingerprint": identity, "port_id": port.port_id},
            )
            once_write_json(self.paths.research_root / "hypotheses" / f"{cycle_id}.json", proposal)
            once_write_json(cycle_dir / "REGISTERED.json", {"proposal_sha256": proposal_sha, "identity": identity})

        self.save_status(state, "ACQUIRE_RESOURCES")
        lease_id = None
        if not (cycle_dir / "EXECUTOR_RESULT.json").exists():
            lease_id = broker.acquire(
                resource="cpu",
                observation=self.adapter.observe_cpu().to_dict(),
                estimate=30.0 if research_mode else 20.0,
                agent_id=self.paths.agent_id,
                telemetry_mode=self.backend.telemetry_mode,
            )
        artifacts_dir = cycle_dir / "raw_artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        rev_artifacts_dir = cycle_dir / "reviewer_raw_artifacts"
        rev_artifacts_dir.mkdir(parents=True, exist_ok=True)

        def _exec_run(source_code: str, wd: Path, art_dir: Path, out_p: Path) -> Dict[str, Any]:
            budget_left = research_budget
            if isinstance(self.backend, CodexSlotBackend):
                _inspect_fn(source_code)
                if wd.name.startswith("reviewer") and source_code.strip() == active_exec["python_source"].strip():
                    raise RuntimeError("INTEGRITY_FAILURE:Reviewer reused Executor source")
                input_sha = sha_file(inp_path)
                role_prefix = wd.name.split("-", 1)[0]
                attempt = wd / "SUBPROCESS_INTENT.json"
                if attempt.exists():
                    intent = load_json(attempt)
                    execution = wd / "EXECUTION.json"
                    if not execution.is_file():
                        raise RuntimeError(f"UNKNOWN_OUTCOME:interrupted experiment attempt {wd.name}")
                    receipt = load_json(execution)
                    code = wd / ("experiment_script.py" if research_mode else "analysis.py")
                    if (
                        not code.is_file() or code.read_text(encoding="utf-8") != source_code
                        or intent.get("source_digest") != digest(source_code)
                        or intent.get("input_sha256") != input_sha
                        or receipt.get("source_sha256") != sha_file(code)
                        or receipt.get("input_sha256") != input_sha
                    ):
                        raise RuntimeError("INTEGRITY_FAILURE:subprocess receipt binding mismatch")
                    timed_out = receipt.get("timed_out_reason") or ""
                    if timed_out.startswith("RESEARCH_TOTAL_WALL_CEILING:"):
                        raise RuntimeError(f"TRANSIENT_FAILURE:{timed_out}")
                    if receipt.get("returncode") != 0 or receipt.get("timed_out_reason"):
                        raise RuntimeError(f"TRANSIENT_FAILURE:previous {wd.name} experiment attempt failed")
                    if research_mode:
                        stdout_log = wd / "_stdout.log"
                        if not stdout_log.is_file() or sha_file(stdout_log) != receipt.get("stdout_sha256"):
                            raise RuntimeError("INTEGRITY_FAILURE:subprocess stdout receipt mismatch")
                        stdout = stdout_log.read_text(encoding="utf-8")
                    else:
                        stdout = receipt["stdout"]
                    try:
                        result = json.loads(stdout.strip().splitlines()[-1] if research_mode else stdout)
                    except (ValueError, IndexError) as exc:
                        raise RuntimeError("TRANSIENT_FAILURE:previous experiment returned invalid JSON") from exc
                    if not isinstance(result, dict) or result.get("input_sha256") != receipt["input_sha256"]:
                        raise RuntimeError("INTEGRITY_FAILURE:recovered result input mismatch")
                    once_write_json(out_p, result)
                    return result
                if budget_left is not None:
                    marker_pattern = "*/SUBPROCESS_INTENT.json" if require_empirical_receipt else f"{role_prefix}*/SUBPROCESS_INTENT.json"
                    for marker in sorted(wd.parent.glob(marker_pattern)):
                        execution = marker.parent / "EXECUTION.json"
                        if not execution.is_file():
                            raise RuntimeError(f"UNKNOWN_OUTCOME:previous experiment attempt {marker.parent.name}")
                        elapsed = load_json(execution).get("elapsed_seconds")
                        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                            raise RuntimeError("INTEGRITY_FAILURE:invalid previous attempt duration")
                        budget_left -= elapsed
                    if budget_left <= 0:
                        raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:role budget exhausted")
                wd.mkdir(parents=True, exist_ok=True)
                once_write_json(attempt, {
                    "source_digest": digest(source_code),
                    "input_sha256": sha_file(inp_path),
                    "budget_seconds": budget_left,
                })
            if research_mode:
                unit_t = proposal.get("unit_timeout_seconds")
                stall_t = proposal.get("stall_timeout_seconds", 180.0)
                spin_t = proposal.get("spin_timeout_seconds", 360.0)
                rss_lim = proposal.get("max_rss_mib", 4096.0)
                return run_research_source(
                    source=source_code,
                    input_path=inp_path,
                    output_path=out_p,
                    work_dir=wd,
                    artifacts_dir=art_dir,
                    repo_root=self.paths.repo_root,
                    baseline_root=self.paths.baseline_root,
                    adapter=self.adapter,
                    timeout=None,
                    unit_timeout=int(unit_t) if unit_t is not None else None,
                    max_total_wall_seconds=budget_left,
                    stall_timeout=float(stall_t) if stall_t is not None else None,
                    spin_timeout=float(spin_t) if spin_t is not None else None,
                    max_rss_mib=float(rss_lim) if rss_lim is not None else None,
                    heartbeat_path=self.paths.research_root / "state/HEARTBEAT.json",
                    error_log_root=self.paths.research_root,
                    restrict_role_reads=isinstance(self.backend, CodexSlotBackend),
                )
            return run_isolated_source(
                source=source_code,
                input_path=inp_path,
                output_path=out_p,
                work_dir=wd,
                adapter=self.adapter,
            )

        def _inspect_fn(source_code: str) -> None:
            if research_mode:
                inspect_research_source(source_code, proposal=proposal)
            else:
                inspect_source(source_code)

        try:
            self.save_status(state, "EXECUTOR")
            if partition_lock:
                independent_receipt = verify_partition(
                    cycle_dir, inp_path, proposal, partition_protocol, partition_lock,
                    self.paths.research_root / "state/STOP_REQUEST.json", lambda stage: self.save_status(state, stage),
                )
                active_exec = {}
                once_write_json(cycle_dir / "REVIEW.json", {
                    "verdict": "VERIFIED_RESEARCH",
                    "findings": "Ordered observations independently reproduced and verified against the frozen contract.",
                    "next_question": proposal["unresolved"],
                })
            else:
                exec_code_path = cycle_dir / "EXECUTOR_CODE.json"
                if not exec_code_path.exists():
                    ex = self.backend.executor_turn(cycle_dir / "roles/executor", proposal, port)
                    once_write_json(exec_code_path, ex)
                ex = load_json(exec_code_path)
                check_development_input_hold(cycle_dir, inp_path)

                repair_specs = [
                    (cycle_dir / "EXECUTOR_REPAIR_2_CODE.json", cycle_dir / "STATIC_TEST_REPAIR_2.json", cycle_dir / "roles/executor-repair-2", self.paths.workspaces_root / "cycles" / cycle_id / "executor-repair-2"),
                    (cycle_dir / "EXECUTOR_REPAIR_CODE.json", cycle_dir / "STATIC_TEST_REPAIR.json", cycle_dir / "roles/executor-repair", self.paths.workspaces_root / "cycles" / cycle_id / "executor-repair"),
                ]
                active_exec = ex
                static_path = cycle_dir / "STATIC_TEST.json"
                exec_work_dir = self.paths.workspaces_root / "cycles" / cycle_id / "executor"
                for r_code_p, r_static_p, _, r_wd in repair_specs:
                    if r_code_p.exists():
                        active_exec = load_json(r_code_p)
                        static_path = r_static_p
                        exec_work_dir = r_wd
                        break

                for attempt_idx in range(3):
                    try:
                        self.save_status(state, "TEST")
                        _inspect_fn(active_exec["python_source"])
                        if not static_path.exists():
                            once_write_json(
                                static_path,
                                {"passed": True, "source_sha256": digest(active_exec["python_source"]), "research_mode": research_mode},
                            )
                        self.save_status(state, "EXPERIMENT")
                        if not (cycle_dir / "EXECUTOR_RESULT.json").exists():
                            _exec_run(active_exec["python_source"], exec_work_dir, artifacts_dir, cycle_dir / "EXECUTOR_RESULT.json")
                        break
                    except Exception as exc:
                        msg = str(exc)
                        if (
                            not self.backend.uses_slot_ledger
                            or (cycle_dir / "EXECUTOR_RESULT.json").exists()
                            or msg.startswith("ENVIRONMENT_MISMATCH:")
                            or msg.startswith("FORBIDDEN_OPERATION:")
                            or msg.startswith(("UNKNOWN_OUTCOME:", "INTEGRITY_FAILURE:"))
                            or msg.startswith("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:")
                            or attempt_idx >= 2
                        ):
                            raise
                        err_info = {
                            "attempt": attempt_idx + 1,
                            "reason": msg[-3000:],
                            "original_source": active_exec["python_source"],
                            "original_code_sha256": digest(active_exec["python_source"]),
                        }
                        next_spec = (
                            repair_specs[1] if attempt_idx == 0 else repair_specs[0]
                        )
                        repair_path, static_path, repair_role_dir, exec_work_dir = next_spec
                        if not repair_path.exists():
                            rep = self.backend.executor_turn(
                                repair_role_dir,
                                proposal,
                                port,
                                repair_error=err_info,
                            )
                            once_write_json(repair_path, rep)
                        active_exec = load_json(repair_path)
        finally:
            if lease_id is not None:
                broker.release(lease_id, telemetry_mode=self.backend.telemetry_mode)

        self.save_status(state, "INDEPENDENT_REVIEW")
        review_path = cycle_dir / "REVIEW.json"
        if not review_path.exists():
            # Codex Reviewer receives a preregistered packet with a neutral port identifier.
            # The backend binds the Executor source digest outside that packet.
            rev = self.backend.reviewer_turn(
                cycle_dir / "roles/reviewer",
                proposal,
                port,
                active_exec["python_source"],
            )
            once_write_json(review_path, rev)
        rev = load_json(review_path)

        active_rev = (
            load_json(cycle_dir / "REVIEW_REPAIR.json")
            if (cycle_dir / "REVIEW_REPAIR.json").exists()
            else rev
        )
        rev_work_dir = self.paths.workspaces_root / "cycles" / cycle_id / (
            "reviewer-repair" if (cycle_dir / "REVIEW_REPAIR.json").exists() else "reviewer"
        )
        if not (cycle_dir / "REVIEWER_RESULT.json").exists():
            if require_empirical_receipt and active_rev.get("verdict") != "VERIFIED_RESEARCH":
                raise RuntimeError("INTEGRITY_FAILURE:p18_independent_empirical:reviewer_slot_verdict_not_verified_research")
            obs_rev = self.adapter.observe_cpu().to_dict()
            rev_lease = broker.acquire(
                resource="cpu",
                observation=obs_rev,
                estimate=30.0 if research_mode else 20.0,
                agent_id=self.paths.agent_id,
                telemetry_mode=self.backend.telemetry_mode,
            )
            try:
                try:
                    _exec_run(
                        active_rev["python_source"],
                        self.paths.workspaces_root / "cycles" / cycle_id / "reviewer",
                        rev_artifacts_dir,
                        cycle_dir / "REVIEWER_RESULT.json",
                    )
                except Exception as exc:
                    if (
                        not self.backend.uses_slot_ledger
                        or (cycle_dir / "REVIEWER_RESULT.json").exists()
                        or str(exc).startswith(("UNKNOWN_OUTCOME:", "INTEGRITY_FAILURE:"))
                        or str(exc).startswith("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:")
                    ):
                        raise
                    err_info = {
                        "reason": str(exc)[-3000:],
                        "original_source": rev["python_source"],
                        "original_code_sha256": digest(rev["python_source"]),
                    }
                    rep_rev_path = cycle_dir / "REVIEW_REPAIR.json"
                    if not rep_rev_path.exists():
                        rep_rev = self.backend.reviewer_turn(
                            cycle_dir / "roles/reviewer-repair",
                            proposal,
                            port,
                            active_exec["python_source"],
                            repair_error=err_info,
                        )
                        once_write_json(rep_rev_path, rep_rev)
                    active_rev = load_json(rep_rev_path)
                    rev_work_dir = self.paths.workspaces_root / "cycles" / cycle_id / "reviewer-repair"
                    _exec_run(
                        active_rev["python_source"],
                        rev_work_dir,
                        rev_artifacts_dir,
                        cycle_dir / "REVIEWER_RESULT.json",
                    )
            finally:
                broker.release(rev_lease, telemetry_mode=self.backend.telemetry_mode)

        independent = load_json(cycle_dir / "REVIEWER_RESULT.json")
        actual = load_json(cycle_dir / "EXECUTOR_RESULT.json")

        rec_audit = actual.get("execution_recovery_audit") if isinstance(actual.get("execution_recovery_audit"), dict) else None
        raw_wall_s = (
            rec_audit.get("combined_wall_seconds")
            if rec_audit and rec_audit.get("combined_wall_seconds") is not None
            else (actual.get("metrics") or {}).get("wall_seconds_total")
        )
        budget_audit = evaluate_budget_compliance(
            proposal=proposal,
            actual_wall_seconds=float(raw_wall_s) if isinstance(raw_wall_s, (int, float)) else None,
            execution_recovery_audit=rec_audit,
        )

        gradient_audit_receipt: Any = "NO_TRAINING_NO_MODEL_UPDATE"
        empirical_receipt_sha: Optional[str] = None
        allowed_research_verdicts = ("VERIFIED_RESEARCH",) + NON_SUCCESS_RESEARCH_REVIEW_VERDICTS
        rev_verdict = str(active_rev.get("verdict") or "")
        if research_mode:
            if not require_empirical_receipt and rev_verdict not in allowed_research_verdicts:
                if claim_key:
                    self.coordinator.release_claim(claim_key, reason="REVIEW_REJECTION_RESEARCH")
                raise RuntimeError("INTEGRITY_FAILURE:review mismatch or rejection")
            if require_empirical_receipt:
                ledger.verify()
                if not partition_lock:
                    independent_receipt = verify_saved_empirical_observations(
                        self.paths, cycle_dir, executor_work=exec_work_dir, reviewer_work=rev_work_dir,
                    )
                empirical_receipt_sha = sha_file(cycle_dir / RECEIPT)
                budget_audit = evaluate_budget_compliance(
                    proposal=proposal,
                    actual_wall_seconds=independent_receipt.get(
                        "actual_wall_seconds", independent_receipt["combined_role_wall_seconds"]
                    ),
                )
            gradient_audit_receipt = verify_research_agreement(
                executor_result=actual,
                reviewer_result=independent,
                contract=proposal["gradient_ownership_contract"],
                training=bool(proposal.get("training")),
                new_gradient=bool(proposal.get("new_gradient")),
                proposal=proposal,
                require_p18_audits=p18_active,
            )
            if empirical_receipt_sha:
                gradient_audit_receipt["independent_empirical_verification_receipt_sha256"] = empirical_receipt_sha
            grad_reg_path = self.paths.research_root / "authority/GRADIENT_OWNERSHIP_REGISTRY.json"
            grad_reg = load_json(grad_reg_path) if grad_reg_path.exists() else {}
            registered = list(grad_reg.get("registered_contracts", []))
            if not any(c.get("cycle_id") == cycle_id for c in registered):
                registered.append(
                    {
                        "cycle_id": cycle_id,
                        "hypothesis_id": proposal["hypothesis_id"],
                        "contract": validate_gradient_ownership_contract(
                            proposal["gradient_ownership_contract"],
                            require_trainable_nonempty=bool(proposal.get("training") or proposal.get("new_gradient")),
                        ),
                        "verified_audit": gradient_audit_receipt["executor_audit"],
                        "recorded_at": utc_now_iso(),
                    }
                )
            grad_reg.update(
                {
                    "contract_mode": "PER_CANDIDATE_PREREGISTERED_AND_INDEPENDENTLY_VERIFIED",
                    "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                    "baseline_v101": "optimizer owns sgd_head only; sparse net under torch.no_grad()",
                    "registered_contracts": registered,
                }
            )
            atomic_write_json(grad_reg_path, grad_reg)
        else:
            if not equivalent(independent, actual) or active_rev.get("verdict") != "VERIFIED_DIAGNOSTIC":
                if claim_key:
                    self.coordinator.release_claim(claim_key, reason="REVIEW_MISMATCH_OR_REJECTION")
                raise RuntimeError("INTEGRITY_FAILURE:review mismatch or rejection")

        self.save_status(state, "SCIENTIFIC_INTERPRETATION")
        protocol_path = cycle_dir / "DEVELOPMENT_PROTOCOL.json"
        protocol_decision = score_development_protocol(load_json(protocol_path), actual, independent) if protocol_path.exists() else None
        if protocol_decision is not None:
            once_write_json(cycle_dir / "DEVELOPMENT_DECISION.json", protocol_decision)
        posthoc_eval: Optional[Dict[str, Any]] = None
        if port.port_id == "v101_unlabeled_trace_diagnostic_v1" and "predicted_changepoints_by_run" in actual.get("metrics", {}):
            preds = actual["metrics"]["predicted_changepoints_by_run"]
            posthoc_eval = {
                "classification": "POSTHOC_FROZEN_BOUNDARY_EVALUATION",
                "tolerance_3": evaluate_unlabeled_changepoints_posthoc(preds, tolerance=3),
                "tolerance_5": evaluate_unlabeled_changepoints_posthoc(preds, tolerance=5),
            }
            if not (cycle_dir / "POSTHOC_EVALUATION.json").exists():
                once_write_json(cycle_dir / "POSTHOC_EVALUATION.json", posthoc_eval)

        interp_path = cycle_dir / "INTERPRETATION.json"
        if not interp_path.exists():
            interp = self.backend.critic_turn(
                cycle_dir / "roles/critic",
                proposal=proposal,
                metrics=actual["metrics"],
                reviewer_feedback={
                    **active_rev,
                    "supervisor_verification": {
                        "independently_executed": True,
                        "deterministic_results_agree": True,
                        "reviewer_verdict": rev_verdict,
                        "input_sha256": sha_file(inp_path),
                        "executor_result_sha256": sha_file(cycle_dir / "EXECUTOR_RESULT.json"),
                        "reviewer_result_sha256": sha_file(cycle_dir / "REVIEWER_RESULT.json"),
                        "budget_audit": budget_audit,
                        "development_decision": protocol_decision,
                        **({
                            "independent_empirical_verification_confirmed": True,
                            "independent_empirical_verification_receipt_sha256": empirical_receipt_sha,
                        } if empirical_receipt_sha else {}),
                    },
                },
                posthoc_evaluation=posthoc_eval or actual.get("ablations"),
            )
            once_write_json(interp_path, interp)
        interp = load_json(interp_path)
        if protocol_decision and not protocol_decision["passes"] and interp.get("assessment", "").strip().upper() in {"CONFIRMED", "SUPPORTED"}:
            raise RuntimeError("INTEGRITY_FAILURE:Critic endorsement contradicts locked statistical decision")
        p18_critic_summary: Optional[Dict[str, Any]] = None
        if research_mode and p18_active:
            p18_runtime_audit = gradient_audit_receipt.get("p18_audit") if isinstance(gradient_audit_receipt, dict) else None
            p18_critic_summary = validate_p18_critic_output(
                interp,
                proposal=proposal,
                runtime_p18_receipt=p18_runtime_audit,
                reviewer_verdict=rev_verdict,
                budget_audit=budget_audit,
            )
        elif research_mode and (rev_verdict != "VERIFIED_RESEARCH" or budget_audit["budget_exceeded"]):
            if str(interp.get("assessment") or "").strip().upper() in ("CONFIRMED", "SUPPORTED"):
                raise RuntimeError(f"INTEGRITY_FAILURE:non_verified_review_claimed_confirmed:{rev_verdict}")

        exp_rec_path = cycle_dir / "EXPERIMENT_RECORD.json"
        if exp_rec_path.exists():
            record = load_json(exp_rec_path)
        else:
            cand_commit = subprocess.run(
                ["git", "-C", str(self.paths.repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            assessment_upper = str(interp.get("assessment") or "EVALUATED").upper()
            if research_mode:
                if rev_verdict != "VERIFIED_RESEARCH":
                    sci_verdict = f"{assessment_upper}_REVIEW_{rev_verdict}"
                elif budget_audit["budget_exceeded"]:
                    sci_verdict = f"{assessment_upper}_DIAGNOSTIC_BUDGET_EXCEEDED"
                else:
                    sci_verdict = f"{assessment_upper}_VERIFIED_BY_INDEPENDENT_REVIEWER"
            else:
                sci_verdict = "DIAGNOSTIC_VERIFIED_WITHIN_BASELINE_SCOPE"
            record = {
                "research_id": "ProtoMind",
                "agent_id": self.paths.agent_id,
                "backend_mode": self.backend.backend_mode,
                "execution_provenance": self.backend.execution_provenance,
                "telemetry_mode": self.backend.telemetry_mode,
                "cycle_id": cycle_id,
                "port_id": port.port_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "parent_hypothesis_id": proposal["parent_hypothesis_id"],
                "authority_id": proposal["authority_id"],
                "baseline_commit": proposal["baseline_commit"],
                "candidate_commit": cand_commit,
                "source_sha256": (partition_lock["role_source_sha256"]["executor"] if partition_lock
                                  else digest(active_exec["python_source"])),
                **({"empirical_replay_provenance": "INDEPENDENT_TRUSTED_PARTITION_IMPLEMENTATIONS"} if partition_lock else {}),
                "data_sha256": sha_file(inp_path),
                "protocol_sha256": sha_file(self.paths.baseline_root / "track_b_v101/protocol.json"),
                "gradient_contract": proposal.get("gradient_ownership_contract") if research_mode else "NO_TRAINING_NO_MODEL_UPDATE",
                "gradient_ownership_audit": gradient_audit_receipt,
                "raw_result_manifest": {
                    "executor": sha_file(cycle_dir / "EXECUTOR_RESULT.json"),
                    "reviewer": sha_file(cycle_dir / "REVIEWER_RESULT.json"),
                },
                "metrics": actual["metrics"],
                "ablations": actual.get("ablations"),
                "checkpoint_manifest": actual.get("checkpoint_manifest"),
                "posthoc_evaluation": posthoc_eval,
                "execution_recovery_audit": actual.get("execution_recovery_audit"),
                "budget_audit": budget_audit,
                "reviewer_verdict": active_rev["verdict"],
                "critic_assessment": interp.get("assessment"),
                "scientific_verdict": sci_verdict,
                "next_action": interp.get("next_experiment") or active_rev["next_question"],
                "proposal_fingerprint": identity,
                "port_identity": port_identity,
                "completed_at": utc_now_iso(),
            }
            if research_mode and p18_active:
                record.update(
                    {
                        "charter": P18_CHARTER_VERSION,
                        "goal_objective": goal.get("objective"),
                        "research_domain": proposal.get("research_domain"),
                        "verification_domain": proposal.get("verification_domain"),
                        "initialization_regime": proposal.get("initialization_regime"),
                        "external_knowledge_transfer": proposal.get("external_knowledge_transfer"),
                        "independent_core_discovery_claim": proposal.get("independent_core_discovery_claim"),
                        "independent_core_discovery_eligible": bool(
                            (gradient_audit_receipt.get("p18_audit") or {}).get("independent_core_discovery_eligible")
                            if isinstance(gradient_audit_receipt, dict)
                            else False
                        ),
                        "cycle_outcome_classification": p18_critic_summary["cycle_outcome_classification"] if p18_critic_summary else None,
                        "discovery_tier": p18_critic_summary["discovery_tier"] if p18_critic_summary else None,
                        "scientific_question": interp.get("scientific_question"),
                        "prior_knowledge_inventory": interp.get("prior_knowledge_inventory"),
                        "hypothesis_origin": interp.get("hypothesis_origin"),
                        "core_generated_discoveries": interp.get("core_generated_discoveries"),
                        "competing_explanations": interp.get("competing_explanations"),
                        "functional_capability_tested": interp.get("functional_capability_tested"),
                        "causal_evidence": interp.get("causal_evidence"),
                        "novel_prediction_evidence": interp.get("novel_prediction_evidence"),
                        "formal_verification_evidence": interp.get("formal_verification_evidence"),
                        "falsification_result": interp.get("falsification_result"),
                        "capability_progress": interp.get("capability_progress"),
                        "information_gain": interp.get("information_gain"),
                        "compute_and_interaction_cost": interp.get("compute_and_interaction_cost"),
                        "next_research_implications": interp.get("next_research_implications"),
                    }
                )
            if "constitution_revision" in goal:
                record["constitution_revision"] = goal["constitution_revision"]
                record["inquiry_evidence"] = inquiry_cycle_evidence(
                    partition_replay=bool(partition_lock),
                    external_transfer=proposal.get("external_knowledge_transfer") is True,
                )
            once_write_json(exp_rec_path, record)

        self.save_status(state, "ARCHIVE")
        manifest_path = cycle_dir / "MANIFEST.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
        else:
            manifest = {
                str(p.relative_to(cycle_dir)): sha_file(p)
                for p in cycle_dir.rglob("*")
                if p.is_file() and p.name != "MANIFEST.json"
            }
            once_write_json(manifest_path, manifest)
        archive_dest = self.paths.research_root / "artifacts" / cycle_id
        self._archive_cycle(cycle_dir, archive_dest, manifest)

        self.save_status(state, "UPDATE_MEMORY")
        completed_record = next((x for x in done_records if x["cycle_id"] == cycle_id), None)
        memory_events = [item for item in ledger.records("MEMORY_REVISION") if item.get("cycle_id") == cycle_id]
        if len(memory_events) > 1 or (completed_record is not None and completed_record != record):
            raise RuntimeError("INTEGRITY_FAILURE:cycle finalization receipt drift")
        self.memory.verify_lineage(allow_pending=completed_record is not None and not memory_events)
        if completed_record is None:
            ledger.add("CYCLE_COMPLETED", record)
        assessment = str(interp.get("assessment") or "").upper()
        falsified_entry = (
            {
                "cycle_id": cycle_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "port_id": port.port_id,
                "assessment": assessment,
                "summary": str(interp.get("interpretation", ""))[:500],
            }
            if "FALSIF" in assessment
            else None
        )
        partial_entry = (
            {
                "cycle_id": cycle_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "port_id": port.port_id,
                "assessment": assessment,
                "summary": str(interp.get("interpretation", ""))[:500],
            }
            if "PARTIAL" in assessment and falsified_entry is None
            else None
        )
        executed_tags = ["new architecture training"] if (research_mode and proposal.get("training")) else None
        impl_entry = f"{proposal['hypothesis_id']} ({port.port_id})" if research_mode else None
        structured_eval: Optional[Dict[str, Any]] = None
        if research_mode and p18_active:
            structured_eval = {
                "cycle_id": cycle_id,
                "hypothesis_id": proposal["hypothesis_id"],
                "port_id": port.port_id,
                "research_domain": proposal.get("research_domain"),
                "verification_domain": proposal.get("verification_domain"),
                "initialization_regime": proposal.get("initialization_regime"),
                "external_knowledge_transfer": proposal.get("external_knowledge_transfer"),
                "independent_core_discovery_eligible": record.get("independent_core_discovery_eligible"),
                "cycle_outcome_classification": record.get("cycle_outcome_classification"),
                "discovery_tier": record.get("discovery_tier"),
                "scientific_question": interp.get("scientific_question"),
                "prior_knowledge_inventory": interp.get("prior_knowledge_inventory"),
                "hypothesis_origin": interp.get("hypothesis_origin"),
                "core_generated_discoveries": interp.get("core_generated_discoveries"),
                "competing_explanations": interp.get("competing_explanations"),
                "functional_capability_tested": interp.get("functional_capability_tested"),
                "causal_evidence": interp.get("causal_evidence"),
                "novel_prediction_evidence": interp.get("novel_prediction_evidence"),
                "formal_verification_evidence": interp.get("formal_verification_evidence"),
                "falsification_result": interp.get("falsification_result"),
                "capability_progress": interp.get("capability_progress"),
                "information_gain": interp.get("information_gain"),
                "compute_and_interaction_cost": interp.get("compute_and_interaction_cost"),
                "next_research_implications": interp.get("next_research_implications"),
                **({"inquiry_evidence": record["inquiry_evidence"],
                    "constitution_revision": record["constitution_revision"]}
                   if "inquiry_evidence" in record else {}),
            }
        confirmed_entry: Dict[str, Any] = {
            "cycle_id": cycle_id,
            "port_id": port.port_id,
            "hypothesis_id": proposal["hypothesis_id"],
            "metrics": actual["metrics"],
            "ablations": actual.get("ablations"),
            "posthoc_evaluation": posthoc_eval,
            "execution_provenance": self.backend.execution_provenance,
            "scope": port.title,
            "critic_assessment": assessment,
            "scientific_verdict": record["scientific_verdict"],
            "result_sha256": sha_file(cycle_dir / "EXECUTOR_RESULT.json"),
        }
        if structured_eval is not None:
            confirmed_entry.update(
                {
                    "cycle_outcome_classification": structured_eval["cycle_outcome_classification"],
                    "discovery_tier": structured_eval["discovery_tier"],
                    "functional_capability_tested": structured_eval["functional_capability_tested"],
                    "hypothesis_origin": structured_eval["hypothesis_origin"],
                    "verification_domain": structured_eval["verification_domain"],
                    "initialization_regime": structured_eval["initialization_regime"],
                }
            )
        rev_num, mem_sha = self.memory.record_cycle_update(
            cycle_id=cycle_id,
            confirmed_entry=confirmed_entry,
            partially_supported_entry=partial_entry,
            falsified_entry=falsified_entry,
            implemented_entry=impl_entry,
            executed_tags=executed_tags,
            next_question=interp.get("next_experiment") or active_rev["next_question"],
            parent_hypothesis_id=proposal["hypothesis_id"],
            structured_evaluation=structured_eval,
        )
        self.memory.verify_lineage()
        memory_event = {"cycle_id": cycle_id, "revision": rev_num, "sha256": mem_sha}
        if not memory_events:
            ledger.add("MEMORY_REVISION", memory_event)
        elif memory_events != [memory_event]:
            raise RuntimeError("INTEGRITY_FAILURE:cycle memory receipt drift")

        self.save_status(state, "SYNC_COORDINATION")
        if claim_key:
            self.coordinator.complete_claim(claim_key, cycle_id=cycle_id, verdict=active_rev["verdict"])
        atomic_write_json(self.paths.research_root / "state/LATEST_RESULT.json", record)
        ledger.export_jsonl(self.paths.research_root / "registry/events_snapshot.jsonl")

        state["completed_cycles"] = len({r["cycle_id"] for r in ledger.records("CYCLE_COMPLETED")})
        state.pop("cycle_path", None)
        self.save_status(state, "DIRECTOR", status="IDLE", reason="CYCLE_COMPLETED")
        self._best_effort_post_sync(stage_label=f"CYCLE_{state['completed_cycles']}_COMPLETED")
        return record

    def _archive_cycle(self, src_dir: Path, dest_dir: Path, manifest: Dict[str, str]) -> None:
        def verify(root: Path) -> None:
            for rel, expected in manifest.items():
                fp = root / rel
                if not fp.is_file() or sha_file(fp) != expected:
                    raise RuntimeError(f"INTEGRITY_FAILURE:archive:{rel}")

        if dest_dir.exists():
            verify(dest_dir)
            return
        pending = dest_dir.with_name(f"{dest_dir.name}.pending-{uuid.uuid4().hex}")
        shutil.copytree(src_dir, pending)
        verify(pending)
        os.replace(pending, dest_dir)
