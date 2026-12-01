"""Canonical data types, provenance tags, and interfaces for NOUS-OPERA Core.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple
import numpy as np
from scipy.stats import chi2


class Provenance(str, Enum):
    HUMAN_SPECIFIED_PRIOR = "HUMAN_SPECIFIED_PRIOR"
    EXTERNAL_RESEARCH_AGENT = "EXTERNAL_RESEARCH_AGENT"
    PROTOMIND_CORE_GENERATED = "PROTOMIND_CORE_GENERATED"
    EVALUATOR_ONLY = "EVALUATOR_ONLY"


class CellLifecycle(str, Enum):
    HOLD = "HOLD"
    LIVE = "LIVE"
    RETIRED = "RETIRED"
    QUARANTINED = "QUARANTINED"
    REJECTED = "REJECTED"


class DecisionZone(str, Enum):
    REFINE = "REFINE"
    FALSIFY = "FALSIFY"
    DEFER_IMPRECISE = "DEFER_IMPRECISE"


class MessageStatus(str, Enum):
    """FOM-v2 epistemic status taxonomy."""
    A_OWN_LIKELIHOOD = "A"       # Own-data likelihood site / damped EP cavity; disjoint lineage -> product
    B_CALIBRATED_POST = "B"      # Calibrated posterior/predictive with known overlap -> GLS or Split-CI
    C_UNCALIBRATED = "C"         # Uncalibrated predictive -> inflated Split-CI / HOLD prior only
    D_PROVISIONAL = "D"          # Unverified hypothesis -> prospective e-process gate only


@dataclass(frozen=True)
class LineageAtom:
    """Atomic provenance unit preventing double-counting across federated exchanges."""
    source_id: str
    root_id: int
    episode_id: int
    segment_id: int = 0

    def key(self) -> Tuple[str, int, int, int]:
        return (self.source_id, self.root_id, self.episode_id, self.segment_id)


@dataclass
class SupportDomain:
    """Explicit applicability domain preventing out-of-support extrapolation blowup (R004)."""
    lower: np.ndarray
    upper: np.ndarray
    mean: np.ndarray
    cov_inv: np.ndarray
    mahalanobis_cap: float = 9.0

    def contains(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.atleast_2d(np.asarray(x, dtype=float))
        diff = x_arr - self.mean
        m2 = np.einsum("ni,ij,nj->n", diff, self.cov_inv, diff)
        return m2 <= self.mahalanobis_cap

    def coverage_fraction(self, x: np.ndarray) -> float:
        return float(np.mean(self.contains(x)))

    @classmethod
    def from_samples(
        cls,
        samples: np.ndarray,
        pad: float = 0.05,
        mahalanobis_cap: Optional[float] = None,
        quantile: float = 0.99,
    ) -> "SupportDomain":
        arr = np.atleast_2d(np.asarray(samples, dtype=float))
        n, d = arr.shape
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-6)
        mean = arr.mean(axis=0)
        cov = np.atleast_2d(np.cov(arr, rowvar=False)) if n > 1 else np.eye(d)
        # Mild Ledoit-Wolf-style shrinkage toward scaled identity for small-n/high-d stability
        shrink = min(0.25, float(d) / max(float(n + d), 1.0))
        diag_scale = max(float(np.trace(cov)) / max(d, 1), 1e-4)
        cov = (1.0 - shrink) * cov + shrink * diag_scale * np.eye(d) + 1e-4 * np.eye(d)
        cap = float(chi2.ppf(quantile, df=max(d, 1))) if mahalanobis_cap is None else float(mahalanobis_cap)
        return cls(
            lower=lo - pad * span,
            upper=hi + pad * span,
            mean=mean,
            cov_inv=np.linalg.pinv(cov),
            mahalanobis_cap=cap,
        )


@dataclass
class ProbeDesign:
    """Shared grounded observable/action reference design (ContraMamba M8a GL-invariant)."""
    design_id: str
    probe_inputs: np.ndarray
    action_words: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_probes(self) -> int:
        return int(self.probe_inputs.shape[0])


@dataclass
class OperatorSignature:
    """Gauge-invariant functional signature evaluated strictly on a shared ProbeDesign."""
    operator_id: str
    revision: int
    design_id: str
    mean: np.ndarray                  # (n_probes,) or (n_probes, d_out)
    cov: np.ndarray                   # (n_probes, n_probes) predictive/likelihood covariance
    support: SupportDomain
    lineage: FrozenSet[LineageAtom]
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED
    lipschitz_upper: float = 1.0
    root_count: int = 1               # Independent roots/episodes for cluster-level ESS

    def flat_mean(self) -> np.ndarray:
        return np.asarray(self.mean, dtype=float).reshape(-1)


@dataclass
class AuditRecord:
    """P17 interpretability & causal-trace record."""
    step: int
    event: str
    entity_id: str
    decision: str
    evidence: Dict[str, Any]
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED


class GradientAuthorizationError(PermissionError):
    """Raised when a locked gradient path is invoked without explicit verified user approval."""
