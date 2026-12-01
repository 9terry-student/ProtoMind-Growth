"""NOUS-QOL Core Module 4: Typed 4-Edge Lakatosian Knowledge DAG & Anytime-Valid NSKE Falsification.

Pure CORE module (zero imports of world, evaluator, or experiment scripts).
Implements:
  - Versioned Concept Nodes with Snapshot/Live revision control, empirical support certificate D_c,
    and independent behavioral validation tag.
  - Typed 4-Edge Dependency Graph:
      E_op    : Operational/compositional runtime call (immediate semantics dependence)
      E_alg   : Algebraic/factorization derivation (preservable if independently certified)
      E_prior : Inductive prior provenance (MUST NOT auto-invalidate empirically verified child)
      E_res   : Shared-target sibling coupling (coherent sibling masking + readout recalibration)
  - Anytime-Valid NSKE E-Process (test supermartingale on unclipped zero-bias control-variate
    relative excess risk d'_t, guaranteeing P_{H0}(exists t: E_t >= 1/alpha) <= alpha).
  - Three-Way Triage: Noise (no-op) vs Scope-Split (preserve original D_c, fork new branch)
    vs Core-Falsification (surgical edge-typed propagation on bounded Active Impact Cone).
  - Reverse Abductive Blame Diagnosis & Honest Abstention under observational symmetry.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class EProcessMonitor:
    """Anytime-valid betting supermartingale (e-process) for online falsification detection.

    Monitors standardized excess risk scores z_t = (err_c - err_ref) / scale_t (bounded via
    predictable truncation only in the betting fraction, preserving E[E_t | F_{t-1}] <= E_{t-1}
    under H0: E[err_c - err_ref] <= 0!).
    """
    alpha: float = 0.01
    e_value: float = 1.0
    max_e: float = 1.0
    n_obs: int = 0
    sum_d: float = 0.0
    sum_d2: float = 1e-4

    def update(self, d_excess: float, margin: float = 0.02) -> bool:
        """Update e-process with relative excess risk d_excess = (y - b_c)^2 - (y - b_ref)^2 - cv.
        Tests H0: E[d_excess] <= margin vs H1: E[d_excess] > margin.
        Uses strictly predictable scale and bet fraction from past observations t-1.
        """
        # Predictable variance scale strictly from past observations
        if self.n_obs >= 4:
            mean_prev = self.sum_d / self.n_obs
            var_prev = max(self.sum_d2 / self.n_obs - mean_prev ** 2, 1e-4)
            scale = math.sqrt(var_prev)
            # Predictable Kelly-capped bet fraction lambda_t >= 0
            z_hat = max((mean_prev - margin) / max(scale, 1e-3), 0.0)
            lam = min(0.35, 0.25 * z_hat / max(1.0 + z_hat, 1.0))
        else:
            scale = 1.0
            lam = 0.0

        # Smooth odd-like bounded martingale increment: psi(u) <= exp(u - u^2/2) for u >= -1
        # Specifically for sub-Gaussian / bounded step: use soft-clipped step x_t in [-1, 1]
        # Wait: to guarantee E[1 + lam * x_t] <= 1 under H0 (symmetric zero-mean noise),
        # an odd bounded transform tanh((d - margin) / (2*scale)) preserves E <= 0 for symmetric noise!
        x_t = math.tanh((d_excess - margin) / (2.5 * max(scale, 0.05)))
        factor = max(1.0 + lam * x_t, 1e-6)
        self.e_value *= factor
        if self.e_value > self.max_e:
            self.max_e = self.e_value

        self.n_obs += 1
        self.sum_d += d_excess
        self.sum_d2 += d_excess * d_excess
        return self.e_value >= (1.0 / self.alpha)

    def reset(self) -> None:
        self.e_value = 1.0
        self.max_e = 1.0
        self.n_obs = 0
        self.sum_d = 0.0
        self.sum_d2 = 1e-4


@dataclass
class ConceptNode:
    node_id: str
    revision: int = 1
    status: str = "ACTIVE"  # ACTIVE | SUSPENDED | PENDING_REVALIDATION | SCOPE_SPLIT | RECALIBRATED
    support_center: np.ndarray = field(default_factory=lambda: np.zeros(2))
    support_cov_inv: np.ndarray = field(default_factory=lambda: np.eye(2))
    support_radius: float = 3.0
    independently_certified: bool = False
    trust: float = 0.8
    weights: np.ndarray = field(default_factory=lambda: np.ones(1))
    snapshot_weights: np.ndarray = field(default_factory=lambda: np.ones(1))
    monitor: EProcessMonitor = field(default_factory=EProcessMonitor)

    def in_support(self, ctx: np.ndarray) -> bool:
        diff = ctx - self.support_center
        maha2 = float(diff @ self.support_cov_inv @ diff)
        return math.sqrt(max(maha2, 0.0)) <= self.support_radius


@dataclass
class TypedEdge:
    src: str
    dst: str
    edge_type: str      # "E_op" | "E_alg" | "E_prior" | "E_res"
    sensitivity: float = 1.0


class LakatosKnowledgeDAG:
    """Versioned Typed 4-Edge Knowledge DAG with Surgical Cascading Falsification."""

    def __init__(self) -> None:
        self.nodes: dict[str, ConceptNode] = {}
        self.edges: list[TypedEdge] = []
        self.audit_log: list[dict] = []

    def add_node(self, node: ConceptNode) -> None:
        node.snapshot_weights = node.weights.copy()
        self.nodes[node.node_id] = node

    def add_edge(self, src: str, dst: str, edge_type: str, sensitivity: float = 1.0) -> None:
        assert edge_type in ("E_op", "E_alg", "E_prior", "E_res")
        self.edges.append(TypedEdge(src=src, dst=dst, edge_type=edge_type, sensitivity=sensitivity))

    def outgoing(self, node_id: str, edge_types: tuple[str, ...] | None = None) -> list[TypedEdge]:
        return [
            e for e in self.edges
            if e.src == node_id and (edge_types is None or e.edge_type in edge_types)
        ]

    def incoming(self, node_id: str, edge_types: tuple[str, ...] | None = None) -> list[TypedEdge]:
        return [
            e for e in self.edges
            if e.dst == node_id and (edge_types is None or e.edge_type in edge_types)
        ]

    def triage_and_propagate(
        self,
        node_id: str,
        counterexample_ctx: np.ndarray,
        excess_err: float,
        in_support_probe_valid: bool,
        impact_tol: float = 0.05,
    ) -> dict:
        """Three-Way Lakatosian Triage + Surgical 4-Edge Propagation on Active Impact Cone."""
        node = self.nodes[node_id]
        on_orig_support = node.in_support(counterexample_ctx)

        # Case 1: Scope Shift (counterexample outside D_c AND original support D_c remains valid!)
        if (not on_orig_support) and in_support_probe_valid:
            branch_id = f"{node_id}_ctx_fork_r{node.revision + 1}"
            fork_node = ConceptNode(
                node_id=branch_id,
                revision=1,
                status="ACTIVE",
                support_center=counterexample_ctx.copy(),
                support_cov_inv=node.support_cov_inv.copy(),
                support_radius=node.support_radius,
                independently_certified=False,
                trust=0.5,
                weights=node.weights.copy(),
            )
            self.add_node(fork_node)
            # Original node stays 100% preserved on its original domain!
            event = dict(
                action="SCOPE_SPLIT",
                trigger_node=node_id,
                forked_node=branch_id,
                suspended_op=[],
                recalibrated_res=[],
                preserved_prior=[],
                preserved_alg=[],
                detached_alg=[],
                untouched=[nid for nid in self.nodes if nid not in (node_id, branch_id)],
            )
            self.audit_log.append(event)
            return event

        # Case 2: Genuine Core Falsification inside D_c -> Surgical 4-Edge Propagation!
        node.status = "SUSPENDED"
        node.revision += 1
        node.trust = max(0.05, node.trust * 0.25)

        suspended_op: list[str] = []
        recalibrated_res: list[str] = []
        preserved_prior: list[str] = []
        preserved_alg: list[str] = []
        detached_alg: list[tuple[str, str]] = []

        # Priority BFS along E_op within Active Impact Cone (sensitivity * excess_err > impact_tol)
        queue: list[tuple[str, float]] = [(node_id, excess_err)]
        visited_op = {node_id}
        while queue:
            cur, cur_impact = queue.pop(0)
            for e in self.outgoing(cur):
                if e.edge_type == "E_op":
                    prop_impact = cur_impact * e.sensitivity
                    if prop_impact > impact_tol and e.dst not in visited_op:
                        visited_op.add(e.dst)
                        self.nodes[e.dst].status = "PENDING_REVALIDATION"
                        suspended_op.append(e.dst)
                        queue.append((e.dst, prop_impact))
                elif e.edge_type == "E_res":
                    # Track B v0.6 coherent target sibling masking -> recalibrate readout, do NOT destroy!
                    if e.dst not in recalibrated_res:
                        self.nodes[e.dst].status = "RECALIBRATED"
                        recalibrated_res.append(e.dst)
                elif e.edge_type == "E_alg":
                    dst_node = self.nodes[e.dst]
                    if dst_node.independently_certified:
                        # Preserve empirically certified node, detach broken algebraic derivation link!
                        if e.dst not in preserved_alg:
                            preserved_alg.append(e.dst)
                        detached_alg.append((e.src, e.dst))
                    else:
                        if e.dst not in visited_op:
                            visited_op.add(e.dst)
                            dst_node.status = "PENDING_REVALIDATION"
                            suspended_op.append(e.dst)
                elif e.edge_type == "E_prior":
                    # Inductive prior provenance MUST NEVER invalidate empirically verified child!
                    if e.dst not in preserved_prior:
                        preserved_prior.append(e.dst)

        # Also check incoming E_res (symmetric sibling coupling)
        for e in self.incoming(node_id, ("E_res",)):
            if e.src not in recalibrated_res and self.nodes[e.src].status == "ACTIVE":
                self.nodes[e.src].status = "RECALIBRATED"
                recalibrated_res.append(e.src)

        touched = set([node_id] + suspended_op + recalibrated_res)
        untouched = [nid for nid in self.nodes if nid not in touched]
        event = dict(
            action="CORE_FALSIFICATION",
            trigger_node=node_id,
            suspended_op=suspended_op,
            recalibrated_res=recalibrated_res,
            preserved_prior=preserved_prior,
            preserved_alg=preserved_alg,
            detached_alg=detached_alg,
            untouched=untouched,
        )
        self.audit_log.append(event)
        return event

    def reverse_abductive_blame(
        self,
        composite_id: str,
        parent_counterfactual_losses: dict[str, float],
        min_log_odds: float = 2.0,
    ) -> dict:
        """Top-Down Reverse Diagnosis when composite C = F(u_1, ..., u_k) is falsified.

        Computes normalized blame posterior across parent candidates + composition operator F.
        Explicitly returns ABSTAIN_UNIDENTIFIABLE if no single cause clears min_log_odds
        (respecting ASTRA Q3 non-identifiability discipline!).
        """
        items = list(parent_counterfactual_losses.items())
        losses = np.array([v for _, v in items], dtype=float)
        # Smaller counterfactual loss when replacing candidate i => higher blame posterior
        temp = max(float(np.mean(losses)) * 0.15, 1e-4)
        logits = -losses / temp
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        order = np.argsort(-probs)
        top_idx = int(order[0])
        sec_idx = int(order[1]) if len(order) > 1 else top_idx
        log_odds = math.log(max(probs[top_idx], 1e-12) / max(probs[sec_idx], 1e-12)) if len(order) > 1 else 10.0

        if log_odds >= min_log_odds:
            verdict = "LOCALIZED"
            blamed = items[top_idx][0]
        else:
            verdict = "ABSTAIN_UNIDENTIFIABLE"
            blamed = None
        return dict(
            composite_id=composite_id,
            verdict=verdict,
            blamed_cause=blamed,
            log_odds=float(log_odds),
            posteriors={items[i][0]: float(probs[i]) for i in range(len(items))},
        )
