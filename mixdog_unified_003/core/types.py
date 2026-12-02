from __future__ import annotations

"""Core data structures and provenance taxonomy for NOUS-RKC (UFR-003).

Strictly P0-compliant: zero imports from eval/.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


class Provenance(str, Enum):
    HUMAN_SPECIFIED_PRIOR = "HUMAN_SPECIFIED_PRIOR"
    EXTERNAL_RESEARCH_AGENT = "EXTERNAL_RESEARCH_AGENT"
    CORE_GENERATED = "CORE_GENERATED"
    EVALUATOR_ONLY = "EVALUATOR_ONLY"


@dataclass
class ConceptLearner:
    """A callable functional unit constructed or discovered by the Core.

    Can represent a linear/state concept projection (depth=0) or an experience-induced
    nonlinear Empirical Functional Unit (EFU, depth>=1) built atop prior ConceptLearners.
    """

    learner_id: str
    kind: str  # "linear_concept" | "efu_nonlinear" | "fixed_grammar_cell"
    provenance: Provenance
    depth: int
    parents: Tuple[str, ...]
    predict_fn: Callable[[np.ndarray], np.ndarray]  # maps augmented state/concept dict or array -> (N,)
    eval_signature: Optional[np.ndarray] = None
    e_value: float = 1.0
    status: str = "active"  # "active" | "quarantined"
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CooperationResult:
    """Output of StructuralCooperator distinguishing competing, complementary, and poisoned learners."""

    regime: str  # "single" | "competing_bma" | "complementary_additive"
    active_ids: Tuple[str, ...]
    weights: np.ndarray  # shape (len(active_ids),) or (len(active_ids), out_dim)
    intercept: np.ndarray
    quarantined_ids: Tuple[str, ...]
    revalidated_ids: Tuple[str, ...]
    orth_e_values: Dict[str, float]
    harm_e_values: Dict[str, float]


@dataclass
class DeficitVerdict:
    """Outcome of tangent-space orthogonal deficit discrimination."""

    action: str  # "ADEQUATE" | "REFINE_EXISTING" | "SYNTHESIZE_NEW"
    tangent_gain: float
    orth_gain: float
    orth_e_value: float
    witness_dirs: Optional[np.ndarray] = None


@dataclass
class EraExecutionTrace:
    """Causal execution record for one era inside NOUSRKCCore."""

    era_index: int
    deficit_action: str
    promoted_learner_id: Optional[str]
    promoted_depth: int
    promoted_parents: Tuple[str, ...]
    promoted_e_value: float
    cooperation_regime: str
    active_learner_ids: Tuple[str, ...]
    quarantined_ids: Tuple[str, ...]
    test_mse: float
    extra: Dict[str, Any] = field(default_factory=dict)
