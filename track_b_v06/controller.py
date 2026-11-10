"""Adaptive Graph Controller for ProtoMind Track B v0.6.

Connects OnlineRelationMonitor states directly to v0.5 Prediction and sequence planning:
- ACTIVE relations are enabled in graph prediction and rollout.
- SUSPENDED relations are masked out from prediction and planning without deleting weights.
- CANDIDATE and PENDING_REVALIDATION relations are conservatively masked until confirmed.
- Reactivated relations are immediately restored to active graph usage.
"""
from collections import Counter
import hashlib
import numpy as np

from track_b_v05.planning import Prediction, best, score
from .monitor import OnlineRelationMonitor


def model_sha256(model) -> str:
    """Compute SHA-256 fingerprint of the frozen v0.5 WorldModel parameters."""
    digest = hashlib.sha256()
    for weight in model.net.state_dict().values():
        digest.update(weight.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class AdaptiveGraphController:
    """Controls active graph edges during prediction and planning based on monitor states."""

    def __init__(
        self,
        model,
        cells,
        monitor: OnlineRelationMonitor | None = None,
        fixed_edges=(),
        coherent_target_masking: bool = False,
    ):
        self.model = model
        self.cells = tuple(cells)
        self.monitor = monitor
        self.fixed_edges = tuple(fixed_edges)
        self.coherent_target_masking = bool(coherent_target_masking)
        self.initial_model_sha256 = model_sha256(model)

        self.node_predictor = Prediction(self.model, self.cells)
        self.fixed_graph_predictor = Prediction(
            self.model,
            self.cells,
            self.monitor.all_tracked_edges() if self.monitor is not None else self.fixed_edges,
        )
        self.predictor = self._build_predictor()
        self.rollout_predictor = self._build_rollout_predictor()

        self.edge_usage_counts = Counter()
        self.step_edge_usage_Counts = Counter()
        self.sync_events: list[dict] = []
        self.total_plans = 0
        self.action_changed_vs_node = 0
        self.action_changed_vs_fixed = 0
        self.first_action_changed_vs_node = 0
        self.first_action_changed_vs_fixed = 0

    def _effective_masked_tokens(self, for_rollout: bool = False) -> set[tuple[int, int]]:
        if self.monitor is None:
            return set()
        masked = set(self.monitor.masked_tokens())
        if for_rollout and self.coherent_target_masking:
            # If any relation into a target cell is currently non-active (SUSPENDED or PENDING_REVALIDATION),
            # co-mask sibling edges into the same target cell during sequence rollout so partial negative
            # offsets do not bias action comparisons toward the uncalibrated transition.
            uncalibrated_targets = {
                rec.target_cell
                for rec in self.monitor.records.values()
                if rec.status != "ACTIVE"
                and rec.predictive_gain is not None
                and rec.predictive_gain < -0.01
            }
            if uncalibrated_targets:
                for rec in self.monitor.records.values():
                    if rec.target_cell in uncalibrated_targets:
                        masked.add(rec.active_edge.token)
        return masked

    def _build_predictor(self) -> Prediction:
        if self.monitor is None:
            return Prediction(self.model, self.cells, self.fixed_edges)
        self.monitor.verify_all_integrity()
        tracked = self.monitor.all_tracked_edges()
        masked = self._effective_masked_tokens(for_rollout=False)
        return Prediction(self.model, self.cells, tracked, masked=masked)

    def _build_rollout_predictor(self) -> Prediction:
        if self.monitor is None:
            return Prediction(self.model, self.cells, self.fixed_edges)
        self.monitor.verify_all_integrity()
        tracked = self.monitor.all_tracked_edges()
        masked = self._effective_masked_tokens(for_rollout=True)
        return Prediction(self.model, self.cells, tracked, masked=masked)

    def sync_with_monitor(self, step: int = 0) -> dict:
        """Synchronize graph edge masking with current OnlineRelationMonitor states."""
        if model_sha256(self.model) != self.initial_model_sha256:
            raise RuntimeError("Original v0.5 WorldModel weights were modified!")
        if self.monitor is None:
            return {"active_tokens": [list(e.token) for e in self.fixed_edges], "masked_tokens": []}

        self.monitor.verify_all_integrity()
        prev_calls = getattr(self, "predictor", None)
        calls = prev_calls.calls if prev_calls else 0
        rows = prev_calls.rows if prev_calls else 0
        r_scores = prev_calls.router_scores if prev_calls else 0
        e_checks = prev_calls.edge_checks if prev_calls else 0

        tracked = self.monitor.all_tracked_edges()
        masked = self._effective_masked_tokens(for_rollout=False)
        rollout_masked = self._effective_masked_tokens(for_rollout=True)
        self.predictor = Prediction(self.model, self.cells, tracked, masked=masked)
        self.rollout_predictor = Prediction(self.model, self.cells, tracked, masked=rollout_masked)
        self.predictor.calls = calls
        self.predictor.rows = rows
        self.predictor.router_scores = r_scores
        self.predictor.edge_checks = e_checks

        active_tokens = [list(e.token) for e in tracked if e.token not in masked]
        masked_tokens = [list(e.token) for e in tracked if e.token in masked]
        event = {
            "step": int(step),
            "active_tokens": active_tokens,
            "masked_tokens": masked_tokens,
            "active_count": len(active_tokens),
            "masked_count": len(masked_tokens),
        }
        self.sync_events.append(event)
        return event

    def predict(self, x: np.ndarray, a: np.ndarray, source: np.ndarray):
        """1-step prediction using currently ACTIVE graph relations."""
        means, target, used = self.predictor.predict(x, a, source)
        for edge_id in used:
            if edge_id > 0:
                self.step_edge_usage_Counts[int(edge_id)] += 1
        return means, target, used

    def rollout(self, start: np.ndarray, sequences):
        """Multi-step trajectory rollout using currently ACTIVE graph relations."""
        res = self.rollout_predictor.rollout(start, sequences)
        self.predictor.calls += self.rollout_predictor.calls
        self.predictor.rows += self.rollout_predictor.rows
        self.predictor.router_scores += self.rollout_predictor.router_scores
        self.predictor.edge_checks += self.rollout_predictor.edge_checks
        self.rollout_predictor.calls = 0
        self.rollout_predictor.rows = 0
        self.rollout_predictor.router_scores = 0
        self.rollout_predictor.edge_checks = 0
        return res

    def plan(self, start: np.ndarray, sequences, axis: int, goal: float) -> dict:
        """Select optimal action sequence under current active graph and record comparisons."""
        roll, nodes, used = self.rollout(start, sequences)
        choice_idx = best(roll, axis, goal)
        chosen_seq = tuple(int(a) for a in sequences[choice_idx])
        chosen_pred = roll[choice_idx]
        chosen_nodes = nodes[choice_idx]
        chosen_edges = used[choice_idx]

        # Compare against Node-only (A) and Fixed v0.5 Graph (B) for action-change tracking
        node_roll, _, _ = self.node_predictor.rollout(start, sequences)
        node_idx = best(node_roll, axis, goal)
        node_seq = tuple(int(a) for a in sequences[node_idx])

        fixed_roll, _, _ = self.fixed_graph_predictor.rollout(start, sequences)
        fixed_idx = best(fixed_roll, axis, goal)
        fixed_seq = tuple(int(a) for a in sequences[fixed_idx])

        self.total_plans += 1
        seq_diff_node = int(chosen_seq != node_seq)
        seq_diff_fixed = int(chosen_seq != fixed_seq)
        first_diff_node = int(chosen_seq[0] != node_seq[0])
        first_diff_fixed = int(chosen_seq[0] != fixed_seq[0])

        self.action_changed_vs_node += seq_diff_node
        self.action_changed_vs_fixed += seq_diff_fixed
        self.first_action_changed_vs_node += first_diff_node
        self.first_action_changed_vs_fixed += first_diff_fixed

        for edge_id in chosen_edges:
            if int(edge_id) > 0:
                self.edge_usage_counts[int(edge_id)] += 1

        return {
            "choice_index": int(choice_idx),
            "actions": chosen_seq,
            "predicted": chosen_pred,
            "nodes": chosen_nodes,
            "edges": chosen_edges,
            "score": float(score(roll, axis, goal)[choice_idx]),
            "node_actions": node_seq,
            "fixed_graph_actions": fixed_seq,
            "changed_vs_node": bool(seq_diff_node),
            "changed_vs_fixed": bool(seq_diff_fixed),
            "first_action_changed_vs_node": bool(first_diff_node),
            "first_action_changed_vs_fixed": bool(first_diff_fixed),
        }

    def budget(self) -> dict:
        return self.predictor.budget()

    def state_dict(self) -> dict:
        return {
            "initial_model_sha256": self.initial_model_sha256,
            "edge_usage_counts": dict(self.edge_usage_counts),
            "step_edge_usage_counts": dict(self.step_edge_usage_Counts),
            "sync_events": list(self.sync_events),
            "total_plans": int(self.total_plans),
            "action_changed_vs_node": int(self.action_changed_vs_node),
            "action_changed_vs_fixed": int(self.action_changed_vs_fixed),
            "first_action_changed_vs_node": int(self.first_action_changed_vs_node),
            "first_action_changed_vs_fixed": int(self.first_action_changed_vs_fixed),
            "budget": self.predictor.budget(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["initial_model_sha256"] != self.initial_model_sha256:
            raise ValueError("Controller model SHA-256 mismatch on restore")
        self.edge_usage_counts = Counter({int(k): int(v) for k, v in state["edge_usage_counts"].items()})
        self.step_edge_usage_Counts = Counter(
            {int(k): int(v) for k, v in state.get("step_edge_usage_counts", {}).items()}
        )
        self.sync_events = list(state["sync_events"])
        self.total_plans = int(state["total_plans"])
        self.action_changed_vs_node = int(state["action_changed_vs_node"])
        self.action_changed_vs_fixed = int(state["action_changed_vs_fixed"])
        self.first_action_changed_vs_node = int(state["first_action_changed_vs_node"])
        self.first_action_changed_vs_fixed = int(state["first_action_changed_vs_fixed"])
        self.sync_with_monitor()
        b = state.get("budget", {})
        self.predictor.calls = int(b.get("batch_calls", 0))
        self.predictor.rows = int(b.get("prediction_rows", 0))
        self.predictor.router_scores = int(b.get("router_scores", 0))
        self.predictor.edge_checks = int(b.get("edge_checks", 0))
