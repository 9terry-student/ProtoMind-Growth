"""NOUS-QOL v0.1 Closed-Form Core Package (Pure Core: zero world/evaluator imports)."""
from .hss_kse import KnowledgeAtom, SchemaManifold, fit_hss_kse, fit_uncalibrated_sbl, sufficient_stats
from .factorize import (
    convolve_trunc, delay_impulse, pole1_impulse, pole2_impulse,
    hankel_minimal_realization, impulse_from_realization,
    joint_prime_factorize, induce_schema_manifolds,
)
from .quotient_bilinear import (
    behavioral_quotient_distance, state_space_rollout,
    bilinear_residual_expand, discover_quadratic_invariant_tlx,
    project_onto_quadratic_invariant,
)
from .lakatos_dag import EProcessMonitor, ConceptNode, TypedEdge, LakatosKnowledgeDAG
from .dual_inquiry import DualUncertaintyInquirer
