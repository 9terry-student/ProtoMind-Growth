"""ProtoMind-Growth AI-Edison Multi-Core Evaluation Contract & Independent Adapters.

DEVELOPMENT_ONLY instrumentation infrastructure connecting unmodified P18 H004 and
Track B v0.10.10 ProtoMind Cores to independent World Discovery evaluation contracts.
"""
from .contract import (
    ADAPTER_EXPOSED,
    CAPABILITY_STATUSES,
    EVALUATION_LEVELS,
    INCOMPATIBLE,
    INITIALIZATION_TYPES,
    NATIVE_SUPPORTED,
    NOT_IMPLEMENTED,
    ORIGINS,
    REQUIRED_PROVENANCE_FIELDS,
    UNVERIFIED,
    CapabilityEntry,
    CapabilityMatrix,
    EnvironmentTransformContract,
    MultiCoreAdapter,
    ObservationEnvelope,
    PriorManifest,
    ProvenanceRecord,
    audit_core_ingress,
    canonical_digest,
    canonical_encode,
    evaluate_shared_world_compatibility,
    validate_provenance_record,
)

__all__ = [
    "NATIVE_SUPPORTED",
    "ADAPTER_EXPOSED",
    "NOT_IMPLEMENTED",
    "INCOMPATIBLE",
    "UNVERIFIED",
    "CAPABILITY_STATUSES",
    "ORIGINS",
    "EVALUATION_LEVELS",
    "INITIALIZATION_TYPES",
    "REQUIRED_PROVENANCE_FIELDS",
    "CapabilityEntry",
    "CapabilityMatrix",
    "PriorManifest",
    "ObservationEnvelope",
    "EnvironmentTransformContract",
    "ProvenanceRecord",
    "MultiCoreAdapter",
    "canonical_encode",
    "canonical_digest",
    "audit_core_ingress",
    "evaluate_shared_world_compatibility",
    "validate_provenance_record",
]
