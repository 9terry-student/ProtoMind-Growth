"""NOUS-QJEPA Revision 1 Pure-Core Closed-Form Package (0 gradient steps, 0 world/evaluator imports)."""
from .spectral_jepa import fit_passive_jepa_spectral, fit_action_causal_qjepa, encode_latent, predict_latent_step
from .marginal_hss import fit_marginal_hss_kse, exact_subspace_log_bf
from .quotient_metric import hilbert_operator_seminorm, unit_sphere_chordal_metric, legacy_nonmetric_d_beh, AnchorQuotientCluster
from .valid_falsification import (
    BoundedAffineBettingEProcess,
    CatoniEProcess,
    LegacyTanhEProcess,
    AutonomousConcept,
    TypedEdgeR1,
    AutonomousLakatosDAG,
)
from .jepa_inquiry import QJEPAAdaptiveInquirer
