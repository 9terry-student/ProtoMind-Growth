from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class Provenance(str, Enum):
    HUMAN_SPECIFIED_PRIOR = "HUMAN_SPECIFIED_PRIOR"
    EXTERNAL_RESEARCH_AGENT = "EXTERNAL_RESEARCH_AGENT"
    CORE_GENERATED = "CORE_GENERATED"
    EVALUATOR_ONLY = "EVALUATOR_ONLY"


class DeficitAction(str, Enum):
    SUFFICIENT = "SUFFICIENT"
    REFINE_EXISTING = "REFINE_EXISTING"
    SYNTHESIZE_NEW = "SYNTHESIZE_NEW"


class CellKind(str, Enum):
    LINEAR_CONCEPT = "LINEAR_CONCEPT"
    BILINEAR_PRODUCT = "BILINEAR_PRODUCT"
    GATED_INTERACTION = "GATED_INTERACTION"
    SPECTRAL_LEARNER = "SPECTRAL_LEARNER"


class CellStatus(str, Enum):
    ACTIVE = "ACTIVE"
    QUARANTINED = "QUARANTINED"
    REVALIDATING = "REVALIDATING"


@dataclass
class SpectralBasis:
    """Unsupervised coordinate-free generalized innovation spectrum (Theorem U2-M1)."""

    eigvecs: np.ndarray          # (d, d) columns v_j, v_i^T Sigma_x v_j = delta_ij
    lambdas: np.ndarray          # (d,) in [0, 1], 1 = unexplained innovation, 0 = known
    mean_x: np.ndarray           # (d,)
    cov_x: np.ndarray            # (d, d)
    cov_unexp: np.ndarray        # (d, d)
    noise_floor: float
    provenance: Provenance = Provenance.CORE_GENERATED


@dataclass
class DeficitDiagnosis:
    """Output of tangent-orthogonal structural deficit test (Theorem U2-M2)."""

    action: DeficitAction
    total_residual_mse: float
    tangent_recoverable_gain: float
    orthogonal_witness_gain: float
    orthogonal_e_value: float
    alpha_threshold: float
    reason: str


@dataclass
class ConceptCell:
    """Heterogeneous predictive/concept learner unit in the Core's DAG library."""

    cell_id: str
    kind: CellKind
    parents: Tuple[str, ...] = ()
    status: CellStatus = CellStatus.ACTIVE
    era_born: int = 0
    # Concept scalar/vector projection weights on base observation+action features (for LINEAR_CONCEPT)
    proj_vec: Optional[np.ndarray] = None
    proj_bias: float = 0.0
    # Predictive map weights from cell feature(s) -> O_{t+1} (or delta residual)
    out_weights: Optional[np.ndarray] = None  # (feat_dim, out_dim)
    out_bias: Optional[np.ndarray] = None     # (out_dim,)
    # Calibration / FFL precision stats
    val_mse: float = 1.0
    precision_weight: float = 1.0
    e_value: float = 1.0
    signature: Optional[np.ndarray] = None
    provenance: Provenance = Provenance.CORE_GENERATED
    metadata: Dict[str, float] = field(default_factory=dict)


@dataclass
class SynthesisOutcome:
    """Record of an autonomous learner synthesis attempt (Theorem U2-M3)."""

    promoted: bool
    cell: Optional[ConceptCell]
    best_e_value: float
    threshold: float
    n_candidates_screened: int
    val_gain_over_library: float
    val_gain_over_random_basis: float
    reason: str


@dataclass
class RevisionOutcome:
    """Record of DAG causal attribution and revision (Theorem U2-M4)."""

    triggered: bool
    quarantined_ids: List[str]
    preserved_ids: List[str]
    active_queries_used: int
    parent_scores: Dict[str, float]
    reason: str
