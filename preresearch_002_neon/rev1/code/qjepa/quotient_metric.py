"""NOUS-QJEPA Rev 1 Core Module 3: Revised Quotient Pseudometrics & Anchor-Bounded Concept Balls.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Corrects Rev 0 Theorem 1:
  - Retracts false divergence claim of normalized d_beh (which is strictly <= 2 everywhere,
    saturating at sqrt(2) when ||O_2|| >> ||O_1||).
  - Exposes exact triangle-inequality violation of Rev 0's eps_0-clamped d_beh on the
    explicit near-zero triple (0, eps_0*e_1, sqrt(2)*eps_0*e_1): sqrt(2) > 1 + (sqrt(2)-1)/sqrt(1.5).
  - Defines TWO exact pullback pseudometrics obeying the exact triangle inequality everywhere
    (including 0 and near-0, since any single-argument pullback ||Phi(x) - Phi(y)||_H is exact):
      (1) Unnormalized Hilbert operator seminorm: rho_D(O1, O2) = ||O1 - O2||_{L2(mu_D)}
          (genuinely unbounded on OOD: Theta(M^3) for sin(x) vs x - x^3/6 on [-M, M]).
      (2) Scale-invariant unit-sphere pullback chordal pseudometric:
          rho_bar_D(O1, O2) = ||Phi(O1) - Phi(O2)||_{L2(mu_D)}, Phi(O) = O / max(||O||, eps_0).
  - Anchor-Bounded Quotient Balls prevent cumulative chain-merge drift: every member stays within
    eps_id / 2 of a fixed witness anchor, guaranteeing cluster diameter <= eps_id for ANY merge count!
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def hilbert_operator_seminorm(y1: np.ndarray, y2: np.ndarray) -> float:
    """Exact L2(mu_D) pseudometric rho_D(O1, O2). Satisfies exact triangle inequality; unbounded on OOD."""
    return float(np.sqrt(np.mean((y1 - y2) ** 2)))


def unit_sphere_chordal_metric(y1: np.ndarray, y2: np.ndarray, eps: float = 1e-10) -> float:
    """Exact scale-invariant unit-sphere pseudometric rho_bar_D(O1, O2) = ||y1/||y1|| - y2/||y2||||_L2.
    Satisfies exact triangle inequality on the L2 Hilbert unit sphere!"""
    n1 = max(float(np.sqrt(np.mean(y1 ** 2))), eps)
    n2 = max(float(np.sqrt(np.mean(y2 ** 2))), eps)
    u1 = y1 / n1
    u2 = y2 / n2
    # Sign-invariant or signed? Signed is an exact metric; projective distance min(||u1-u2||, ||u1+u2||)
    # is ALSO an exact metric on RP^{N-1}! We use signed chordal metric here for exact operator direction.
    return float(np.sqrt(np.mean((u1 - u2) ** 2)))


def legacy_nonmetric_d_beh(y1: np.ndarray, y2: np.ndarray, eps: float = 1e-8) -> float:
    """Rev 0 normalized distance preserved strictly for counterexample verification (violates triangle ineq, <= 2)."""
    denom = max(float(np.sqrt(0.5 * (np.mean(y1 ** 2) + np.mean(y2 ** 2)))), eps)
    return float(np.sqrt(np.mean((y1 - y2) ** 2)) / denom)


@dataclass
class AnchorQuotientCluster:
    """Reversible support-indexed concept cluster with hard anchor radius eps_id/2 (zero chain drift!)."""
    cluster_id: str
    anchor_signature: np.ndarray        # fixed canonical behavioral signature on probe set P
    radius_half: float                  # max allowed metric distance to anchor => diameter <= 2*radius_half
    member_ids: list[str] = field(default_factory=list)
    member_signatures: list[np.ndarray] = field(default_factory=list)

    def can_admit(self, sig: np.ndarray) -> bool:
        return unit_sphere_chordal_metric(self.anchor_signature, sig) <= self.radius_half

    def add_member(self, mid: str, sig: np.ndarray) -> bool:
        if not self.can_admit(sig):
            return False
        self.member_ids.append(mid)
        self.member_signatures.append(sig.copy())
        return True

    def max_pairwise_diameter(self) -> float:
        sigs = [self.anchor_signature] + self.member_signatures
        mx = 0.0
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                d = unit_sphere_chordal_metric(sigs[i], sigs[j])
                if d > mx:
                    mx = d
        return mx
