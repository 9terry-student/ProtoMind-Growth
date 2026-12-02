"""NOUS-OPERA Core Package (strict P0 boundary: zero eval/ imports)."""
from .types import (
    AuditRecord,
    CellLifecycle,
    DecisionZone,
    GradientAuthorizationError,
    LineageAtom,
    MessageStatus,
    OperatorSignature,
    ProbeDesign,
    Provenance,
    SupportDomain,
)
from .eprocess import (
    DampedLikelihoodRatioEProcess,
    SignBettingEProcess,
    basel_alpha_spend,
    time_uniform_normal_ci_radius,
    vovk_wang_merge,
)
from .operator import (
    FunctionalOperator,
    RealSchurBeliefFilter,
    functional_distance,
    invariance_residual_free_init,
    markov_hankel_signature,
)
from .fom import (
    LikelihoodSiteMessage,
    SignInvariantChildPrior,
    fuse_messages,
    fuse_site_with_gaussian_prior,
    lineage_overlap_fraction,
    poisson_loglinear_site,
    safe_bma_ingest,
    split_covariance_intersection,
)
from .meta_growth import (
    CompositionalCandidate,
    CompositionalLibrary,
    LawSplitRecord,
    MetaSubspaceLearner,
)
from .falsification import (
    DefenseReport,
    GateResult,
    JointPoisonDefender,
    ThreeZonePredictiveGate,
    multistart_private_strain,
)
from .representation import (
    GroundedDualRepresentation,
    WitnessBuffer,
)
from .inquiry import (
    IdentifiabilityInquiry,
    InquiryResult,
    StructuralHypothesis,
    UnidentifiabilityQuery,
)
from .gradient_ledger import (
    ActiveLease,
    GradientAuthorityLedger,
    LedgerSummary,
    PathAuthorization,
    is_authority_locked,
    require_active_lease,
)
from .neural_jepa import (
    GRADIENT_EXECUTION_LOCK,
    GradientLockedNeuralJEPA,
    OwnershipAudit,
    PredictiveOperatorBank,
    REGISTERED_APPROVED_PATHS,
    authorized_gradient_context,
    get_executed_gradient_steps,
    is_gradient_locked,
    record_external_gradient_step,
)
from .neural_opera_g2 import (
    EnergyMatchedOperatorBank,
    ExactMarginalLikelihoodSlabReadout,
    G2OwnershipAudit,
    MarginalLikelihoodFit,
    NeuralOperaG2,
    OperaG2Outputs,
)
from .opera_core import NOUSOperaCore

__all__ = [
    "AuditRecord",
    "CellLifecycle",
    "DecisionZone",
    "GradientAuthorizationError",
    "LineageAtom",
    "MessageStatus",
    "OperatorSignature",
    "ProbeDesign",
    "Provenance",
    "SupportDomain",
    "DampedLikelihoodRatioEProcess",
    "SignBettingEProcess",
    "basel_alpha_spend",
    "time_uniform_normal_ci_radius",
    "vovk_wang_merge",
    "FunctionalOperator",
    "RealSchurBeliefFilter",
    "functional_distance",
    "invariance_residual_free_init",
    "markov_hankel_signature",
    "LikelihoodSiteMessage",
    "SignInvariantChildPrior",
    "fuse_messages",
    "lineage_overlap_fraction",
    "safe_bma_ingest",
    "split_covariance_intersection",
    "CompositionalCandidate",
    "CompositionalLibrary",
    "LawSplitRecord",
    "MetaSubspaceLearner",
    "DefenseReport",
    "GateResult",
    "JointPoisonDefender",
    "ThreeZonePredictiveGate",
    "multistart_private_strain",
    "GroundedDualRepresentation",
    "WitnessBuffer",
    "IdentifiabilityInquiry",
    "InquiryResult",
    "StructuralHypothesis",
    "UnidentifiabilityQuery",
    "GRADIENT_EXECUTION_LOCK",
    "GradientLockedNeuralJEPA",
    "NOUSOperaCore",
]
