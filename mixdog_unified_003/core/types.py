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
    """A callable functional unit constructed by the Core.

    `predict_fn` maps the (N, len(input_ids)) matrix of its named inputs, in `input_ids` order, to (N,).
    `parents` are the constructed learners among the inputs (state coordinates are not parents).
    """

    learner_id: str
    kind: str  # "efu_nonlinear" | "fixed_grammar_cell"
    provenance: Provenance
    depth: int
    parents: Tuple[str, ...]
    input_ids: Tuple[str, ...]
    predict_fn: Callable[[np.ndarray], np.ndarray]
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
    """Tangent refine test: is the residual predictable inside the span of existing knowledge?

    `residual_cal` / `residual_val` are the remainders after the cal-fitted tangent projection; construction
    is attempted on them. The Core reports SYNTHESIZE_NEW only when a constructed learner is certified.
    """

    action: str  # "ADEQUATE" | "REFINE_EXISTING"
    tangent_gain: float
    tangent_e_value: float
    residual_cal: np.ndarray
    residual_val: np.ndarray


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
