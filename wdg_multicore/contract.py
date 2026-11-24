"""Common Scientific Evaluation Contract for Heterogeneous ProtoMind Cores.

Extends wdg01b/protocol.py without assuming identical sensor, action, memory,
or inquiry internals across P18 H004, Track B v0.10.10, and InquiryCore.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# --- Capability Status Constants (Section 4) ---
NATIVE_SUPPORTED = "NATIVE_SUPPORTED"
ADAPTER_EXPOSED = "ADAPTER_EXPOSED"
NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
INCOMPATIBLE = "INCOMPATIBLE"
UNVERIFIED = "UNVERIFIED"

CAPABILITY_STATUSES = frozenset({
    NATIVE_SUPPORTED,
    ADAPTER_EXPOSED,
    NOT_IMPLEMENTED,
    INCOMPATIBLE,
    UNVERIFIED,
})

# --- Origin / Attribution Constants (Section 4 & 9) ---
ORIGIN_CORE = "PROTOMIND_CORE_GENERATED"
ORIGIN_HUMAN_PRIOR = "HUMAN_SPECIFIED_PRIOR"
ORIGIN_EXTERNAL_AGENT = "EXTERNAL_RESEARCH_AGENT"
ORIGIN_EVALUATOR_ONLY = "EVALUATOR_ONLY"
ORIGIN_ADAPTER_EXTERNAL = "ADAPTER_EXTERNAL_COMPONENT"

ORIGINS = frozenset({
    ORIGIN_CORE,
    ORIGIN_HUMAN_PRIOR,
    ORIGIN_EXTERNAL_AGENT,
    ORIGIN_EVALUATOR_ONLY,
    ORIGIN_ADAPTER_EXTERNAL,
})

# --- Evaluation Levels (Section 7) ---
LEVEL_1_NATIVE = "LEVEL_1_NATIVE"
LEVEL_2_SHARED_WORLD = "LEVEL_2_SHARED_WORLD"
EVALUATION_LEVELS = frozenset({LEVEL_1_NATIVE, LEVEL_2_SHARED_WORLD})

# --- Initialization Types ---
INIT_COLD_START = "COLD_START"
INIT_ACCUMULATED = "ACCUMULATED_KNOWLEDGE"
INIT_EXTERNAL = "EXTERNALLY_INITIALIZED"
INIT_NO_CORE = "NO_CORE_EXECUTION"
INITIALIZATION_TYPES = frozenset({
    INIT_COLD_START,
    INIT_ACCUMULATED,
    INIT_EXTERNAL,
    INIT_NO_CORE,
})

# --- Required Provenance Keys (Section 9) ---
REQUIRED_PROVENANCE_FIELDS = (
    "core_track",
    "core_source_commit",
    "core_source_sha256",
    "initialization_type",
    "human_specified_priors",
    "external_agent_contributions",
    "observed_history_sha256",
    "question_origin",
    "question_trace_sha256",
    "hypothesis_origin",
    "competing_prediction_trace",
    "pre_prediction_commit_sha256",
    "knowledge_revision",
    "knowledge_state_sha256",
    "revision_dependencies",
    "intervention_trace",
    "actual_environment_result_sha256",
    "independent_evaluation_status",
    "resource_receipt",
)

# Forbidden secret / evaluator-only keys that must NEVER enter Core inputs.
FORBIDDEN_INGRESS_KEYS = frozenset({
    "world_truth",
    "hidden_state",
    "hidden_law",
    "true_relations",
    "true_relation_matrix",
    "true_spec",
    "world_spec",
    "offdiag",
    "true_gamma",
    "true_axes",
    "true_act_perm",
    "surface",
    "sigma",
    "sigma_truth",
    "holdout_truth",
    "future_outcome",
    "future_outcomes",
    "oracle",
    "oracle_best",
    "oracle_actions",
    "goal_truth",
    "evaluator_secret",
    "hmac_key",
    "receipt_key",
    "world_seal_secret",
    "latent",
    "latent_state",
    "tables",
    "switch_at",
    "nonce",
    "in_high_truth",
    "high_mask",
    "probe_noise",
})


class InformationLeakageError(ValueError):
    """Raised fail-closed when private/evaluator-only fields enter Core ingress."""


class UnsupportedCapabilityError(NotImplementedError):
    """Raised fail-closed when an unsupported Core capability is forcibly invoked."""


class ProvenanceViolationError(ValueError):
    """Raised fail-closed when attribution or provenance invariants are violated."""


class TransformIncompatibilityError(ValueError):
    """Raised fail-closed when a shared-world transform fails meaning preservation."""


class CheckpointIntegrityError(ValueError):
    """Raised fail-closed when a checkpoint digest, schema, or version fails verification."""


def canonical_encode(value: Any) -> bytes:
    """Deterministic JSON bytes (compatible with wdg01a.common.encode)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def canonical_digest(value: Any) -> str:
    """SHA-256 hex digest of canonically encoded JSON data."""
    return hashlib.sha256(canonical_encode(value)).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_core_ingress(payload: Any, *, path: str = "root") -> None:
    """Recursively verify that no evaluator-only secret fields enter Core inputs."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            key_l = str(k).strip().lower()
            if key_l in FORBIDDEN_INGRESS_KEYS or key_l.startswith("evaluator_only") or key_l.startswith("secret_"):
                raise InformationLeakageError(
                    f"Forbidden private/evaluator-only key {k!r} detected at {path}"
                )
            audit_core_ingress(v, path=f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, item in enumerate(payload):
            audit_core_ingress(item, path=f"{path}[{i}]")


@dataclass(frozen=True)
class CapabilityEntry:
    status: str
    evidence: str
    notes: str = ""
    adapter_added_component: bool = False

    def __post_init__(self) -> None:
        if self.status not in CAPABILITY_STATUSES:
            raise ValueError(f"Invalid capability status: {self.status!r}")


@dataclass(frozen=True)
class CapabilityMatrix:
    """Structured four-area capability declaration (Section 4 A-D)."""
    core_track: str
    core_variant: str
    core_source_commit: str
    area_a_init_observe: dict[str, CapabilityEntry]
    area_b_question_hypothesis_prediction: dict[str, CapabilityEntry]
    area_c_knowledge_memory_revision: dict[str, CapabilityEntry]
    area_d_evaluation_provenance: dict[str, CapabilityEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_track": self.core_track,
            "core_variant": self.core_variant,
            "core_source_commit": self.core_source_commit,
            "area_a_init_observe": {k: asdict(v) for k, v in self.area_a_init_observe.items()},
            "area_b_question_hypothesis_prediction": {
                k: asdict(v) for k, v in self.area_b_question_hypothesis_prediction.items()
            },
            "area_c_knowledge_memory_revision": {
                k: asdict(v) for k, v in self.area_c_knowledge_memory_revision.items()
            },
            "area_d_evaluation_provenance": {
                k: asdict(v) for k, v in self.area_d_evaluation_provenance.items()
            },
        }


@dataclass(frozen=True)
class PriorManifest:
    """Explicit declaration of initial priors, source pins, and sensor/action schemas."""
    core_track: str
    core_variant: str
    core_source_commit: str
    core_source_sha256: str
    initialization_type: str
    sensor_schema: dict[str, Any]
    action_schema: dict[str, Any]
    human_specified_priors: dict[str, Any]
    external_agent_contributions: dict[str, Any]
    allowed_evaluation_levels: tuple[str, ...] = (LEVEL_1_NATIVE,)
    vendored_files_sha256: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.initialization_type not in INITIALIZATION_TYPES:
            raise ValueError(f"Invalid initialization_type: {self.initialization_type!r}")
        for lvl in self.allowed_evaluation_levels:
            if lvl not in EVALUATION_LEVELS:
                raise ValueError(f"Invalid evaluation level: {lvl!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allowed_evaluation_levels"] = list(self.allowed_evaluation_levels)
        return d


@dataclass(frozen=True)
class ObservationEnvelope:
    """Public numeric observation packet passed to a Core adapter."""
    step: int
    payload: dict[str, Any]
    evaluation_level: str = LEVEL_1_NATIVE
    observation_origin: str = ORIGIN_EVALUATOR_ONLY

    def __post_init__(self) -> None:
        if self.evaluation_level not in EVALUATION_LEVELS:
            raise ValueError(f"Invalid evaluation_level: {self.evaluation_level!r}")
        audit_core_ingress(self.payload, path="observation.payload")


@dataclass(frozen=True)
class EnvironmentTransformContract:
    """Explicit Level 2 Shared-World compatibility check (Section 7)."""
    source_world_schema: dict[str, Any]
    target_core_schema: dict[str, Any]
    transform_name: str
    sensor_semantics_preserved: bool
    action_semantics_preserved: bool
    observability_equivalence: bool
    intervention_equivalence: bool
    no_reward_or_truth_leakage: bool
    prediction_semantics_preserved: bool
    independent_evaluation_rules_preserved: bool
    incompatibility_reasons: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        checks = (
            self.sensor_semantics_preserved,
            self.action_semantics_preserved,
            self.observability_equivalence,
            self.intervention_equivalence,
            self.no_reward_or_truth_leakage,
            self.prediction_semantics_preserved,
            self.independent_evaluation_rules_preserved,
        )
        return "COMPATIBLE" if all(checks) and not self.incompatibility_reasons else INCOMPATIBLE

    def require_compatible(self) -> None:
        if self.status != "COMPATIBLE":
            raise TransformIncompatibilityError(
                f"Transform {self.transform_name!r} is {INCOMPATIBLE}: {list(self.incompatibility_reasons)}"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["incompatibility_reasons"] = list(self.incompatibility_reasons)
        d["status"] = self.status
        return d


def evaluate_shared_world_compatibility(
    world_schema: dict[str, Any],
    core_schema: dict[str, Any],
    *,
    transform_name: str,
    invertible_sensor_bijection: bool = False,
    invertible_action_bijection: bool = False,
    leaks_hidden_truth: bool = False,
) -> EnvironmentTransformContract:
    """Fail-closed semantic compatibility evaluation between a world and a Core schema."""
    reasons: list[str] = []

    w_sdim = world_schema.get("sensor_dim")
    c_sdim = core_schema.get("sensor_dim")
    w_stype = world_schema.get("sensor_dtype")
    c_stype = core_schema.get("sensor_dtype")
    sensor_ok = (w_sdim == c_sdim and w_stype == c_stype) or invertible_sensor_bijection
    if not sensor_ok:
        reasons.append(
            f"sensor mismatch: world({w_sdim}D {w_stype}) vs core({c_sdim}D {c_stype}) without lossless bijection"
        )

    w_acts = world_schema.get("action_count")
    c_acts = core_schema.get("action_count")
    action_ok = (w_acts == c_acts) or invertible_action_bijection
    if not action_ok:
        reasons.append(f"action space mismatch: world({w_acts}) vs core({c_acts})")

    w_stateful = bool(world_schema.get("stateful_transition", False))
    c_stateful = bool(core_schema.get("stateful_transition", False))
    w_menu = bool(world_schema.get("requires_candidate_menu", False))
    c_menu = bool(core_schema.get("requires_candidate_menu", False))
    w_repeat = bool(world_schema.get("requires_repeat_calibration", False))
    c_repeat = bool(core_schema.get("requires_repeat_calibration", False))

    obs_ok = (w_menu == c_menu) and (w_repeat == c_repeat)
    if not obs_ok:
        reasons.append(
            f"observability protocol mismatch: world(menu={w_menu}, repeat={w_repeat}) "
            f"vs core(menu={c_menu}, repeat={c_repeat})"
        )

    int_ok = action_ok and (w_stateful == c_stateful)
    if not int_ok:
        reasons.append(
            f"intervention semantics mismatch: world(stateful={w_stateful}) vs core(stateful={c_stateful})"
        )

    no_leak = not leaks_hidden_truth
    if not no_leak:
        reasons.append("transform exposes hidden world state, true relations, or evaluator truth")

    w_out = (world_schema.get("outcome_dim"), world_schema.get("outcome_dtype"))
    c_out = (core_schema.get("outcome_dim"), core_schema.get("outcome_dtype"))
    pred_ok = (w_out == c_out) and sensor_ok
    if not pred_ok:
        reasons.append(f"prediction outcome semantics mismatch: world{w_out} vs core{c_out}")

    eval_ok = no_leak and bool(world_schema.get("independent_evaluator", True))
    if not eval_ok:
        reasons.append("independent evaluation rules not preserved")

    return EnvironmentTransformContract(
        source_world_schema=dict(world_schema),
        target_core_schema=dict(core_schema),
        transform_name=transform_name,
        sensor_semantics_preserved=sensor_ok,
        action_semantics_preserved=action_ok,
        observability_equivalence=obs_ok,
        intervention_equivalence=int_ok,
        no_reward_or_truth_leakage=no_leak,
        prediction_semantics_preserved=pred_ok,
        independent_evaluation_rules_preserved=eval_ok,
        incompatibility_reasons=tuple(reasons),
    )


@dataclass
class ProvenanceRecord:
    """Section 9 common provenance contract (all 19 required fields)."""
    core_track: str
    core_source_commit: str
    core_source_sha256: str
    initialization_type: str
    human_specified_priors: dict[str, Any]
    external_agent_contributions: dict[str, Any]
    observed_history_sha256: str
    question_origin: str
    question_trace_sha256: str
    hypothesis_origin: str
    competing_prediction_trace: Any
    pre_prediction_commit_sha256: str
    knowledge_revision: int
    knowledge_state_sha256: str
    revision_dependencies: list[dict[str, Any]]
    intervention_trace: list[dict[str, Any]]
    actual_environment_result_sha256: str
    independent_evaluation_status: str
    resource_receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_provenance_record(record: dict[str, Any]) -> None:
    """Fail-closed validation of Section 9 provenance record."""
    missing = [k for k in REQUIRED_PROVENANCE_FIELDS if k not in record]
    if missing:
        raise ProvenanceViolationError(f"Missing required provenance fields: {missing}")

    if record["initialization_type"] not in INITIALIZATION_TYPES:
        raise ProvenanceViolationError(f"Invalid initialization_type: {record['initialization_type']!r}")

    allowed_q_origins = ORIGINS | {NOT_IMPLEMENTED, UNVERIFIED}
    if record["question_origin"] not in allowed_q_origins:
        raise ProvenanceViolationError(f"Invalid question_origin: {record['question_origin']!r}")
    if record["hypothesis_origin"] not in allowed_q_origins:
        raise ProvenanceViolationError(f"Invalid hypothesis_origin: {record['hypothesis_origin']!r}")

    # External agent contributions must never claim PROTOMIND_CORE_GENERATED.
    ext = record.get("external_agent_contributions")
    if isinstance(ext, dict):
        for k, v in ext.items():
            if v == ORIGIN_CORE or (isinstance(v, dict) and v.get("origin") == ORIGIN_CORE):
                raise ProvenanceViolationError(
                    f"External agent contribution {k!r} cannot be attributed to {ORIGIN_CORE}"
                )

    if not isinstance(record["knowledge_revision"], int) or record["knowledge_revision"] < 0:
        raise ProvenanceViolationError("knowledge_revision must be a non-negative integer")

    if not isinstance(record["resource_receipt"], dict):
        raise ProvenanceViolationError("resource_receipt must be a dict")


@runtime_checkable
class MultiCoreAdapter(Protocol):
    """Unified multi-core evaluation adapter protocol (Section 4)."""

    def capabilities(self) -> CapabilityMatrix: ...
    def initialize(self, prior_manifest: PriorManifest, seed: int, **kwargs: Any) -> dict[str, Any]: ...
    def observe(self, observation: ObservationEnvelope) -> dict[str, Any]: ...
    def propose_question(self, context: dict[str, Any] | None = None) -> dict[str, Any]: ...
    def propose_competing_hypotheses(self, context: dict[str, Any]) -> dict[str, Any]: ...
    def choose_intervention(self, context: dict[str, Any], action_budget: int = 1) -> dict[str, Any]: ...
    def predict_before_observation(self, context: dict[str, Any]) -> dict[str, Any]: ...
    def update_from_evidence(self, feedback: dict[str, Any]) -> dict[str, Any]: ...
    def export_knowledge_revision(self) -> dict[str, Any]: ...
    def export_provenance_trace(self) -> dict[str, Any]: ...
    def save_checkpoint(self, path: Path, mode: str = "adapter_full") -> dict[str, Any]: ...
    def load_checkpoint(self, path: Path, mode: str = "adapter_full") -> dict[str, Any]: ...
    def resource_receipt(self) -> dict[str, Any]: ...
