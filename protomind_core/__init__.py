"""Standalone versioned ProtoMind Autonomous Knowledge Expansion Core."""

__version__ = "1.0.0"

from .core import CoreConfig, ProtoMindCore, run_external_uniform_solver
from .verifier import (
    VerifyStatus,
    dumps_strict_json,
    parse_strict_json,
    run_control_battery,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

__all__ = [
    "__version__",
    "CoreConfig",
    "ProtoMindCore",
    "VerifyStatus",
    "dumps_strict_json",
    "parse_strict_json",
    "run_control_battery",
    "run_external_uniform_solver",
    "verify_ipc_lemma_library",
    "verify_open_equiv_db",
    "verify_rewrite_trace",
    "verify_sk_dag_nodes",
]
