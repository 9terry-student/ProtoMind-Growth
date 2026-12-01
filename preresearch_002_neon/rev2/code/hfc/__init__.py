"""NOUS-HFC (Heterogeneous Functional Concept-Cell Federation) — Pure Core Package (Rev 2)."""
from .exact_kernel import (
    hilbert_seminorm,
    unit_chordal_metric,
    projective_chordal_metric,
    fit_marginal_hss_subspace,
    BoundedAffineEProcess,
    CatoniEProcess,
    merge_e_values_provenance_aware,
    forward_prequential_code_nats,
    counterfactual_forward_credit,
)
from .concept_cell import (
    ConceptCell,
    fit_repr_linear_cell,
    fit_state_dyn_cell,
    fit_event_latch_cell,
    fit_bilinear_rel_cell,
)
from .multi_space_jepa import (
    fit_shared_action_causal_jepa,
    encode_shared_jepa,
    jepa_structural_residual_score,
)
from .functional_federation import (
    FunctionalKnowledgePacket,
    federated_ingest_evidence_gated,
    naive_fedavg_linear,
    naive_fedproto_latent_avg,
    uncalibrated_feddf_distill,
)
from .self_growing_core import (
    NOUSHFCore,
    compile_composite_specialist_from_peers,
    ComputeMatchedFixedMoE,
)
from .distributed_falsification import (
    TypedEdge,
    DistributedFalsificationDAG,
)

__all__ = [
    "hilbert_seminorm",
    "unit_chordal_metric",
    "projective_chordal_metric",
    "fit_marginal_hss_subspace",
    "BoundedAffineEProcess",
    "CatoniEProcess",
    "merge_e_values_provenance_aware",
    "forward_prequential_code_nats",
    "counterfactual_forward_credit",
    "ConceptCell",
    "fit_repr_linear_cell",
    "fit_state_dyn_cell",
    "fit_event_latch_cell",
    "fit_bilinear_rel_cell",
    "fit_shared_action_causal_jepa",
    "encode_shared_jepa",
    "jepa_structural_residual_score",
    "FunctionalKnowledgePacket",
    "federated_ingest_evidence_gated",
    "naive_fedavg_linear",
    "naive_fedproto_latent_avg",
    "uncalibrated_feddf_distill",
    "NOUSHFCore",
    "compile_composite_specialist_from_peers",
    "ComputeMatchedFixedMoE",
    "TypedEdge",
    "DistributedFalsificationDAG",
]
