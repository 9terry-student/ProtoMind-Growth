"""Core data structures for P1ST-001 (Phase 1 Single-Tool CO-JEPA).

Strictly observable types only; ZERO evaluator-only fields or imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class EpisodeBatch:
    """Observable sensory-action episodes (no latent states or labels).

    obs: shape (n_episodes, T + 1, obs_dim)
    actions: shape (n_episodes, T), integer action indices in [0, n_actions - 1]
    """

    obs: np.ndarray
    actions: np.ndarray
    n_actions: int

    @property
    def n_episodes(self) -> int:
        return int(self.obs.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[1])

    @property
    def obs_dim(self) -> int:
        return int(self.obs.shape[2])

    def slice_episodes(self, indices: np.ndarray) -> "EpisodeBatch":
        return EpisodeBatch(
            obs=self.obs[indices],
            actions=self.actions[indices],
            n_actions=self.n_actions,
        )


@dataclass(frozen=True)
class AffineOperator:
    """1D orientation-preserving affine operator z' = a * z + b (a > 0)."""

    a: float
    b: float

    def apply(self, z: np.ndarray) -> np.ndarray:
        return self.a * z + self.b

    def compose(self, first: "AffineOperator") -> "AffineOperator":
        """Returns self o first: z -> a_self * (a_first * z + b_first) + b_self."""
        return AffineOperator(
            a=self.a * first.a,
            b=self.a * first.b + self.b,
        )

    def l2_std_distance(self, other: "AffineOperator") -> float:
        """Sign-flip invariant L2(N(0, 1)) distance between two 1D affine maps."""
        return float(np.hypot(self.a - other.a, self.b - other.b))


@dataclass(frozen=True)
class AlgebraicRelations:
    """CORE_GENERATED algebraic relations inferred solely from fitted operators."""

    identities: List[int]
    inverse_pairs: List[Tuple[int, int]]
    commuting_pairs: List[Tuple[int, int]]
    non_commuting_pairs: List[Tuple[int, int]]
    word2_equivalences: List[Tuple[Tuple[int, int], Tuple[int, int], float]]
    tolerance: float


@dataclass
class CoreDiagnostics:
    """Observable-only diagnostics and certification metrics."""

    status: str  # "APPROVED" | "ABSTAIN" | "UNAVAILABLE"
    reason: str
    active_subspace_dim: int = 0
    feature_dim: int = 0
    selected_reg: float = 0.0
    selected_start: str = ""
    monotonic_descent_verified: bool = False
    n_acor_iters: int = 0
    select_score: float = float("inf")
    cert_r2_act: float = float("nan")
    cert_r2_state: float = float("nan")
    cert_r2_comp2: float = float("nan")
    cert_e_act: float = float("nan")
    cert_e_null: float = float("nan")
    cert_e_no_state: float = float("nan")
    provenance: str = "CORE_GENERATED_INDEPENDENT_PROTOTYPE"
    extra: Dict[str, float] = field(default_factory=dict)
