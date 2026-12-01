"""NOUS-HFC Rev 2 Core Module 6: 6-Edge Distributed Falsification & Selective Plasticity.

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Extends Rev 1's 4-edge Lakatosian DAG to heterogeneous federated learners (Section 8):
  1. E_op    : Runtime functional call / gating dependency -> immediate propagation
  2. E_repr  : Shared JEPA encoder representation dependency -> behavioral re-anchoring on drift!
  3. E_prior : Inductive prior / federated transfer provenance -> NEVER auto-invalidate certified receiver
  4. E_state : Shared operator / persistent state dependency -> state rollout invalidation & resync
  5. E_deriv : Algebraic / logical derivation -> detach broken edge if certified; cascade beyond uncertified!
  6. E_comp  : Joint explanation / sibling & competing hypothesis coupling -> recalibrate siblings + wake competitors!
Plus Provenance-Aware Vovk-Wang E-Merging preventing correlated double-counting across learners!
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
import numpy as np
from .exact_kernel import merge_e_values_provenance_aware
from .concept_cell import ConceptCell


VALID_EDGES = ("E_op", "E_repr", "E_prior", "E_state", "E_deriv", "E_comp")


@dataclass
class TypedEdge:
    src: str
    dst: str
    edge_type: str
    sensitivity: float = 1.0
    active: bool = True


@dataclass
class DistributedFalsificationDAG:
    """Autonomous 6-edge dependency DAG with provenance-aware e-merging & localized revision."""
    cells: dict[str, ConceptCell] = field(default_factory=dict)
    edges: list[TypedEdge] = field(default_factory=list)
    certified_independent: dict[str, bool] = field(default_factory=dict)
    impact_threshold: float = 0.25

    def add_cell(self, cell: ConceptCell, independently_certified: bool = True) -> None:
        self.cells[cell.cell_id] = cell
        self.certified_independent[cell.cell_id] = independently_certified

    def add_edge(self, src: str, dst: str, edge_type: str, sensitivity: float = 1.0) -> None:
        assert edge_type in VALID_EDGES, f"Invalid edge type: {edge_type}"
        self.edges.append(TypedEdge(src=src, dst=dst, edge_type=edge_type, sensitivity=float(sensitivity)))

    def federated_falsification_check(
        self,
        target_id: str,
        witness_e_records: list[tuple[float, set[str]]],
        alpha: float = 0.05,
    ) -> dict:
        """Merge distributed falsification evidence from multiple heterogeneous learners WITHOUT double-counting!"""
        merged_e, mode = merge_e_values_provenance_aware(witness_e_records)
        triggered = merged_e >= (1.0 / alpha)
        return dict(target_id=target_id, merged_e=merged_e, mode=mode, triggered=triggered)

    def handle_shared_encoder_drift(
        self,
        encoder_node_id: str,
        drifted_probes_by_cell: dict[str, np.ndarray],
        reanchor_tol: float = 1e-4,
    ) -> dict:
        """Handle E_repr edge when shared JEPA backbone drifts/rotates!

        Re-anchors downstream cells behaviorally on their frozen witness probes so functional identity
        survives arbitrary coordinate rotation WITHOUT wiping parameters or triggering false falsification!
        """
        reanchored = []
        failed_reanchor = []
        max_err = 0.0
        for e in self.edges:
            if not e.active or e.src != encoder_node_id or e.edge_type != "E_repr":
                continue
            cid = e.dst
            if cid not in self.cells or cid not in drifted_probes_by_cell:
                continue
            err = self.cells[cid].reanchor_after_encoder_drift(drifted_probes_by_cell[cid])
            max_err = max(max_err, err)
            if err <= reanchor_tol:
                reanchored.append(cid)
            else:
                self.cells[cid].status = "SUSPECT"
                failed_reanchor.append(cid)
        return dict(reanchored=reanchored, failed_reanchor=failed_reanchor, max_reanchor_error=float(max_err))

    def propagate_falsification(self, root_id: str, initial_impact: float = 1.0) -> dict:
        """Surgical 6-edge multi-path propagation (localized: zero non-local contamination of unaffected cells!)."""
        if root_id not in self.cells:
            return dict(error="unknown_root")

        self.cells[root_id].status = "SUSPECT"
        self.cells[root_id].plasticity = 1.0  # Unfreeze plasticity ONLY on falsified root!

        cum_impact: dict[str, float] = {root_id: float(initial_impact)}
        queue: deque[str] = deque([root_id])
        suspect_nodes: set[str] = {root_id}
        detached_edges: list[tuple[str, str]] = []
        prior_audited: list[str] = []
        state_resync: list[str] = []
        sibling_recalibrate: list[str] = []
        wake_competitors: list[str] = []

        while queue:
            u = queue.popleft()
            imp_u = cum_impact[u]
            for e in self.edges:
                if not e.active or e.src != u:
                    continue
                v = e.dst
                et = e.edge_type
                if et == "E_prior":
                    # NEVER auto-invalidate empirically certified child!
                    prior_audited.append(v)
                    continue
                if et == "E_comp":
                    # Sibling recalibration OR wake competing HOLD/HISTORICAL hypothesis!
                    if v in self.cells and self.cells[v].status in ("HOLD", "HISTORICAL"):
                        wake_competitors.append(v)
                    else:
                        sibling_recalibrate.append(v)
                    continue
                if et == "E_repr":
                    # Encoder drift handled via behavioral re-anchoring, not blind invalidation
                    continue
                if et == "E_deriv":
                    if self.certified_independent.get(v, False):
                        # Preserve certified child, ACTUALLY detach broken derivation edge!
                        e.active = False
                        detached_edges.append((u, v))
                        continue
                    # Uncertified derivation -> accumulate impact AND enqueue for downstream cascade!
                if et == "E_state":
                    state_resync.append(v)

                # E_op, E_state, or uncertified E_deriv: accumulate multi-path impact
                delta = imp_u * e.sensitivity
                prev = cum_impact.get(v, 0.0)
                new_val = prev + delta
                if new_val > prev + 1e-12:
                    cum_impact[v] = new_val
                    if new_val >= self.impact_threshold and v in self.cells:
                        self.cells[v].status = "SUSPECT"
                        self.cells[v].plasticity = min(1.0, self.cells[v].plasticity + 0.5)
                        suspect_nodes.add(v)
                        queue.append(v)

        # Actually remove detached edges from active list
        self.edges = [e for e in self.edges if e.active]
        unaffected = [
            cid for cid, c in self.cells.items()
            if cid not in suspect_nodes and c.status == "LIVE"
        ]
        return dict(
            root=root_id,
            suspect_nodes=sorted(suspect_nodes),
            unaffected_live_preserved=sorted(unaffected),
            detached_E_deriv_edges=detached_edges,
            prior_audited_preserved=sorted(set(prior_audited)),
            state_resync=sorted(set(state_resync)),
            sibling_recalibrate=sorted(set(sibling_recalibrate)),
            wake_competitors=sorted(set(wake_competitors)),
            cum_impact=cum_impact,
        )
