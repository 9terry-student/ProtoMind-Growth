
"""Track B v0.5 Relation Identification Diagnostic package.

Distinguishes whether learned Functional Concept Graph edges capture true
cross-action environment interactions or compensate for world-model / node
prediction residuals and observation-history artifacts.
"""

from .evaluator import (
    MODES,
    analytical_interaction_delta,
    assert_env_unchanged,
    intervene_predecessor,
    matched_state_step,
    snapshot_env_state,
)
from .history_diagnostic import analyze_history_artifact
from .predecessor_probe import probe_edge_physical_interaction, probe_state_grid
from .relation_audit import (
    ALLOWED_VERDICTS,
    audit_from_samples,
    audit_v05_run,
    classify_relation,
    compare_with_v05_reference,
)
from .specificity import (
    compute_support_overlap,
    evaluate_edge_specificity,
    resolve_cell_action_map,
)

__version__ = "0.5.1-diagnostic"

__all__ = [
    "ALLOWED_VERDICTS",
    "MODES",
    "analytical_interaction_delta",
    "analyze_history_artifact",
    "assert_env_unchanged",
    "audit_from_samples",
    "audit_v05_run",
    "classify_relation",
    "compare_with_v05_reference",
    "compute_support_overlap",
    "evaluate_edge_specificity",
    "intervene_predecessor",
    "matched_state_step",
    "probe_edge_physical_interaction",
    "probe_state_grid",
    "resolve_cell_action_map",
    "snapshot_env_state",
]

