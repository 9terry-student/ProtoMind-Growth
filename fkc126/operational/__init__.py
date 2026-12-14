"""Standalone versioned ProtoMind empirical calculation policy candidate based on v1.9.0.

Uses PEP 562 lazy attribute loading so importing `protomind_core.verifier`
never loads `protomind_core.core` or `protomind_core.sk_engine`.
"""

import importlib

__version__ = "1.9.0+joint.learning_from_errors"

_CORE_EXPORTS = {
    "AccessibilityGate",
    "CoreConfig",
    "OnlineTheory",
    "PersistentEndoState",
    "ProtoMindCore",
    "audit_tool_dependencies",
    "bidir_equational_entailed",
    "build_entailment_index",
    "check_equational_entailment",
    "eq_key_str",
    "explain_ground_eq_with_traces",
    "partition_ground_by_laws",
    "run_external_solver",
    "verify_birkhoff_countermodel",
    "verify_conditional_horn_cert",
    "verify_equational_entailment_witness",
    "verify_revision_audit_sequence",
}

_VERIFIER_EXPORTS = {
    "VerifyCache",
    "VerifyStatus",
    "classify_law_weak_vs_ext",
    "dumps_strict_json",
    "expand_dag_to_sk",
    "infer_single_step_witness",
    "is_type_instance",
    "parse_strict_json",
    "pat_has_primitive_ks",
    "run_control_battery",
    "verify_ipc_lemma_library",
    "verify_open_equiv_db",
    "verify_rewrite_trace",
    "verify_sk_dag_nodes",
}

__all__ = ["__version__", *sorted(_CORE_EXPORTS | _VERIFIER_EXPORTS)]


def __getattr__(name):
    if name in _CORE_EXPORTS:
        mod = importlib.import_module(".core", __name__)
        return getattr(mod, name)
    if name in _VERIFIER_EXPORTS:
        mod = importlib.import_module(".verifier", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
