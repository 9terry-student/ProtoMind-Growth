"""Independent Core Adapter for ProtoMind Track B v0.10.10 (commit e21fa5bb).

Wraps unmodified vendored track_b_v101.learner.Learner (and v0.10.10 subclasses
NoAuxSGDLearner, FlexibleDynamicsLearner, CrossAxisLearner) and track_b_v101.planner.choose
without altering learning, relation discovery, or planning algorithms.

Never imports track_b_v101.worlds, generalized_driver_world, ghost_benchmark,
experiment, or tools.v1010_world.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

from .contract import (
    ADAPTER_EXPOSED,
    INIT_COLD_START,
    INIT_EXTERNAL,
    LEVEL_1_NATIVE,
    NATIVE_SUPPORTED,
    NOT_IMPLEMENTED,
    ORIGIN_ADAPTER_EXTERNAL,
    ORIGIN_CORE,
    ORIGIN_EVALUATOR_ONLY,
    ORIGIN_EXTERNAL_AGENT,
    ORIGIN_HUMAN_PRIOR,
    CapabilityEntry,
    CapabilityMatrix,
    CheckpointIntegrityError,
    ObservationEnvelope,
    PriorManifest,
    ProvenanceRecord,
    ProvenanceViolationError,
    UnsupportedCapabilityError,
    audit_core_ingress,
    canonical_digest,
    file_sha256,
    validate_provenance_record,
)
from .isolation import ResourceTracker

VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
TB_VENDOR_DIR = VENDOR_ROOT / "track_b_v1010"
VENDOR_MANIFEST_PATH = VENDOR_ROOT / "VENDOR_MANIFEST.json"

TRACK_B_SOURCE_COMMIT = "e21fa5bb02816df5dd2ea6eb4d9927078783ddac"

LEARNER_KINDS = frozenset({
    "v101_learner",
    "no_aux_sgd",
    "flexible_dynamics",
    "cross_axis_sparse",
    "cross_axis_dense",
})

TRACK_B_NATIVE_WORLD_SCHEMA: dict[str, Any] = {
    "name": "track_b_v1010_native_6d_5act_compositional_world",
    "sensor_dim": 6,
    "sensor_dtype": "float32",
    "action_count": 5,
    "outcome_dim": 6,
    "outcome_dtype": "float32",
    "stateful_transition": True,
    "requires_candidate_menu": False,
    "requires_repeat_calibration": False,
    "independent_evaluator": True,
}


def _ensure_tb_vendor_on_path() -> None:
    p = str(TB_VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_tb_vendor_bundle() -> tuple[str, dict[str, str]]:
    manifest = json.loads(VENDOR_MANIFEST_PATH.read_text(encoding="utf-8"))
    info = manifest["tracks"]["track_b_v1010_learner"]
    file_hashes: dict[str, str] = {}
    for entry in info["files"]:
        fp = TB_VENDOR_DIR / entry["rel_path"]
        actual = file_sha256(fp)
        if actual != entry["sha256"]:
            raise CheckpointIntegrityError(
                f"Vendored Track B file tampered: {entry['rel_path']} expected={entry['sha256']} actual={actual}"
            )
        file_hashes[entry["rel_path"]] = actual
    bundle_sha = canonical_digest(file_hashes)
    if bundle_sha != info["bundle_sha256"]:
        raise CheckpointIntegrityError("Vendored Track B bundle SHA mismatch")
    return bundle_sha, file_hashes


def default_track_b_prior_manifest(
    learner_kind: str = "v101_learner",
    condition: str = "growth",
    pretrained_checkpoint_sha256: str | None = None,
) -> PriorManifest:
    if learner_kind not in LEARNER_KINDS:
        raise ValueError(f"Unknown Track B learner_kind: {learner_kind!r}")
    bundle_sha, file_hashes = _load_tb_vendor_bundle()
    init_type = INIT_EXTERNAL if pretrained_checkpoint_sha256 else INIT_COLD_START
    return PriorManifest(
        core_track="TRACK_B_V0_10_10",
        core_variant=f"{learner_kind}:{condition}",
        core_source_commit=TRACK_B_SOURCE_COMMIT,
        core_source_sha256=bundle_sha,
        initialization_type=init_type,
        sensor_schema={
            "sensor_dim": 6,
            "sensor_dtype": "float32",
            "history_encoding_dim": 28,
            "stateful_transition": True,
            "requires_candidate_menu": False,
            "requires_repeat_calibration": False,
            "outcome_dim": 6,
            "outcome_dtype": "float32",
        },
        action_schema={"action_count": 5, "actions": [0, 1, 2, 3, 4], "pair_slots": "5..29 (20 non-self directed pairs)"},
        human_specified_priors={
            "origin": ORIGIN_HUMAN_PRIOR,
            "learner_kind": learner_kind,
            "condition": condition,
            "slot_routing_family": "30-slot sparse hinge blocks (5 action + 25 directed action-pair slots)",
            "fit_hold_split_rule": "3:1 episode cadence (every 4th episode reserved for internal hold gate)",
            "base_dynamics_family": (
                "zero-initialized gamma + per-axis RBF LUT"
                if learner_kind in ("v101_learner", "no_aux_sgd")
                else "per-axis fit-CV linear vs 1D RBF (+ cross-axis off-diagonal linear coupling in CrossAxisLearner)"
            ),
            "planning_algorithm": "exhaustive 5^H action-sequence rollout via planner.choose()",
            "pretrained_base_checkpoint_sha256": pretrained_checkpoint_sha256,
        },
        external_agent_contributions={
            "goal_specification_and_schedule": ORIGIN_EXTERNAL_AGENT,
            "experiment_protocol": ORIGIN_EXTERNAL_AGENT,
            "adapter_full_state_serialization": ORIGIN_ADAPTER_EXTERNAL,
            "world_laws_and_truth_relations": ORIGIN_EVALUATOR_ONLY,
        },
        allowed_evaluation_levels=(LEVEL_1_NATIVE,),
        vendored_files_sha256=file_hashes,
    )


def track_b_capabilities(learner_kind: str = "v101_learner", condition: str = "growth") -> CapabilityMatrix:
    return CapabilityMatrix(
        core_track="TRACK_B_V0_10_10",
        core_variant=f"{learner_kind}:{condition}",
        core_source_commit=TRACK_B_SOURCE_COMMIT,
        area_a_init_observe={
            "initialize": CapabilityEntry(NATIVE_SUPPORTED, f"{learner_kind} (WorldModel + Learner.__init__)"),
            "record_priors": CapabilityEntry(ADAPTER_EXPOSED, "PriorManifest + VENDOR_MANIFEST.json"),
            "observe": CapabilityEntry(NATIVE_SUPPORTED, "Learner.observe(episode)"),
            "select_action": CapabilityEntry(
                NATIVE_SUPPORTED,
                "track_b_v101.planner.choose(learner, history, horizon, axis, goal, source)",
                notes="Goal-directed planning action over externally supplied (axis, goal, horizon); NOT a Core self-question.",
            ),
            "receive_feedback": CapabilityEntry(NATIVE_SUPPORTED, "Learner.observe(episode) consumes numeric action/outcome episodes"),
            "update_from_experience": CapabilityEntry(NATIVE_SUPPORTED, "Learner.observe() + Learner.grow() every 4 episodes"),
        },
        area_b_question_hypothesis_prediction={
            "propose_question": CapabilityEntry(
                NOT_IMPLEMENTED,
                "Track B v0.10.10 Learner/planner API has no native Core self-question generation method.",
                notes="planner.choose() is strictly a goal-directed action selector and is never reclassified as a self-question.",
            ),
            "propose_competing_hypotheses": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Exposes internal candidate relation-slot evaluations (learner.events) and with-vs-without-relation rollout contrast",
                notes="Native Learner tests candidate hinge relation slots on fit/hold windows; no free-form rival theory generator.",
            ),
            "propose_experiment": CapabilityEntry(
                NOT_IMPLEMENTED,
                "No native Core experiment/probe generator in v0.10.10 Learner/planner; external schedules carry EXTERNAL_RESEARCH_AGENT.",
            ),
            "predict_before_observation": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Learner.predict(x, a, source) and Learner.rollout_sequences(history, seq, source)",
            ),
            "record_question_internal_cause": CapabilityEntry(
                NOT_IMPLEMENTED,
                "Self-questioning is NOT_IMPLEMENTED in Track B v0.10.10.",
            ),
            "open_ended_question_generation": CapabilityEntry(
                NOT_IMPLEMENTED,
                "No open-ended scientific question or hypothesis generator in Track B v0.10.10.",
            ),
        },
        area_c_knowledge_memory_revision={
            "identify_knowledge_state": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Deterministic SHA-256 of net.blocks, gamma, driver_axis, node_lut, discovered_specs, and cross_matrix",
            ),
            "track_knowledge_revision": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Tracks per-episode and per-grow() relation approvals, rejections/holds, prunings, and spec updates",
            ),
            "record_representation_changes": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Learner.snapshot(step), learner.events, learner.discovered, learner.discovered_specs",
            ),
            "preserve_existing_knowledge": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Retains fit/hold episode buffers and quality-gated slot preservation (unless condition='no_preserve')",
            ),
            "reuse_learned_knowledge": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Approved hinge relation blocks and node_lut are invoked in Learner.predict() and rollout_sequences()",
            ),
            "native_checkpoint_restore": CapabilityEntry(
                NOT_IMPLEMENTED,
                "Learner.snapshot() records partial read-only state (weights/specs/node_bank/gamma/driver_axis) with NO restore() method and omits fit/hold/ep_base/discovered/optimizer/rng/cross_matrix.",
            ),
            "adapter_full_state_checkpoint_restore": CapabilityEntry(
                ADAPTER_EXPOSED,
                "TrackBV1010Adapter.save_checkpoint/load_checkpoint(mode='adapter_full')",
                notes="External adapter serialization of full Learner/CrossAxisLearner state including fit/hold/ep_base/discovered/LUT/cross_matrix/optimizer/RNG.",
                adapter_added_component=True,
            ),
        },
        area_d_evaluation_provenance={
            "code_sha_attestation": CapabilityEntry(ADAPTER_EXPOSED, "Byte-exact SHA-256 verified against VENDOR_MANIFEST.json"),
            "raw_history_logging": CapabilityEntry(ADAPTER_EXPOSED, "Full raw episode starts, actions, outcomes + SHA-256 digest"),
            "stage_ingress_isolation": CapabilityEntry(ADAPTER_EXPOSED, "audit_core_ingress + isolated learner worker process"),
            "pre_prediction_seal": CapabilityEntry(ADAPTER_EXPOSED, "SealedEvaluationRegistry append-only SQLite + HMAC receipt"),
            "independent_evaluation": CapabilityEntry(ADAPTER_EXPOSED, "Separate evaluator subprocess PID"),
            "resource_cost_accounting": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Native Learner.budget() + ResourceTracker separating Core CPU vs instrumentation overhead",
            ),
            "origin_attribution_separation": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Separates Core predictions/actions from external goals/schedules and marks self-questioning NOT_IMPLEMENTED",
            ),
        },
    )


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _serialize_torch_obj(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _learner_weights_sha256(learner: Any) -> str:
    h = hashlib.sha256()
    for k in sorted(learner.net.state_dict().keys()):
        arr = learner.net.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(f"net:{k}:{arr.dtype}:{arr.shape}".encode("ascii"))
        h.update(arr.tobytes())
    h.update(b"gamma:" + learner.gamma.tobytes())
    h.update(b"driver:" + learner.driver_axis.tobytes())
    h.update(b"lut:" + learner.node_lut.tobytes())
    cross = getattr(learner, "cross_matrix", None)
    if cross is not None:
        h.update(b"cross:" + np.asarray(cross, dtype=np.float32).tobytes())
    return h.hexdigest()


class TrackBV1010Adapter:
    """Independent adapter over unmodified Track B v0.10.10 Learner + planner.choose."""

    def __init__(
        self,
        learner_kind: str = "v101_learner",
        condition: str = "growth",
    ) -> None:
        if learner_kind not in LEARNER_KINDS:
            raise ValueError(f"Unknown Track B learner_kind: {learner_kind!r}")
        self.learner_kind = learner_kind
        self.condition = condition
        self.tracker = ResourceTracker()
        self.manifest: PriorManifest | None = None
        self.seed: int | None = None
        self.learner: Any = None
        self.observed_episodes: list[dict[str, Any]] = []
        self.knowledge_revision: int = 0
        self.revision_log: list[dict[str, Any]] = []
        self.relation_lifecycle_log: list[dict[str, Any]] = []
        self.planning_trace: list[dict[str, Any]] = []
        self.intervention_trace: list[dict[str, Any]] = []
        self.last_prediction_commit_sha256: str = NOT_IMPLEMENTED
        self.last_eval_result_sha256: str = NOT_IMPLEMENTED
        self.independent_evaluation_status: str = "NOT_YET_EVALUATED"
        self._seen_event_count: int = 0

    def capabilities(self) -> CapabilityMatrix:
        return track_b_capabilities(self.learner_kind, self.condition)

    def _knowledge_state_sha256(self) -> str:
        assert self.learner is not None
        payload = {
            "weights_and_dynamics_sha256": _learner_weights_sha256(self.learner),
            "discovered_slots": sorted(int(k) for k in self.learner.discovered.keys()),
            "discovered_specs": _json_safe(
                {str(k): self.learner.discovered_specs[k] for k in sorted(self.learner.discovered_specs)}
            ),
            "slot_gate": {str(k): float(v) for k, v in sorted(self.learner.slot_gate.items())},
            "use_outcome_node": bool(self.learner.use_outcome_node),
            "episode_count": len(self.learner.curves),
            "history_sha256": canonical_digest(self.observed_episodes),
        }
        return canonical_digest(payload)

    def _relation_state_summary(self) -> dict[str, Any]:
        assert self.learner is not None
        cross = getattr(self.learner, "cross_matrix", None)
        return {
            "stored_relation_slot_count": len(self.learner.discovered),
            "stored_relation_slots": sorted(int(s) for s in self.learner.discovered.keys()),
            "discovered_specs": _json_safe(
                {str(k): self.learner.discovered_specs[k] for k in sorted(self.learner.discovered_specs)}
            ),
            "slot_gate": {str(k): float(v) for k, v in sorted(self.learner.slot_gate.items())},
            "gamma": [float(v) for v in self.learner.gamma],
            "driver_axis": [int(v) for v in self.learner.driver_axis],
            "use_outcome_node": bool(self.learner.use_outcome_node),
            "cross_matrix_nonzero": int(np.count_nonzero(cross)) if cross is not None else 0,
            "note": "stored_relation_slot_count is a memory count, NOT an autonomous concept discovery count.",
        }

    def initialize(self, prior_manifest: PriorManifest, seed: int, **kwargs: Any) -> dict[str, Any]:
        with self.tracker.measure_instrumentation("init_verify"):
            bundle_sha, _ = _load_tb_vendor_bundle()
            if prior_manifest.core_source_sha256 != bundle_sha:
                raise CheckpointIntegrityError("PriorManifest core_source_sha256 mismatch against vendored Track B v0.10.10")
            if prior_manifest.action_schema.get("action_count") != 5:
                raise ValueError("Track B v0.10.10 requires action_count == 5")
            _ensure_tb_vendor_on_path()
            from track_b_origin.world_model import WorldModel
            from track_b_v101.learner import Learner
            from track_b_v101.no_aux_sgd import NoAuxSGDLearner
            from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner
            from tools.v1010_models import CrossAxisLearner

            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            self.manifest = prior_manifest
            self.seed = int(seed)

            model = kwargs.get("base_model")
            cells = tuple(kwargs.get("cells", ()))
            edges = tuple(kwargs.get("edges", ()))
            if model is None:
                torch.manual_seed(self.seed)
                model = WorldModel("cpu")

        with self.tracker.measure_core("init_core"):
            if self.learner_kind == "v101_learner":
                self.learner = Learner(self.condition, model, cells, edges, self.seed)
            elif self.learner_kind == "no_aux_sgd":
                self.learner = NoAuxSGDLearner(model, cells, edges, self.seed)
            elif self.learner_kind == "flexible_dynamics":
                self.learner = FlexibleDynamicsLearner(model, cells, edges, self.seed, enable_relations=True)
            elif self.learner_kind == "cross_axis_sparse":
                self.learner = CrossAxisLearner(model, cells, edges, self.seed, mode="sparse")
            elif self.learner_kind == "cross_axis_dense":
                self.learner = CrossAxisLearner(model, cells, edges, self.seed, mode="dense")

        with self.tracker.measure_instrumentation("init_lineage"):
            self.observed_episodes = []
            self.knowledge_revision = 0
            self.relation_lifecycle_log = []
            self.planning_trace = []
            self.intervention_trace = []
            self._seen_event_count = 0
            init_sha = self._knowledge_state_sha256()
            self.revision_log = [{
                "revision": 0,
                "parent_revision": None,
                "parent_state_sha256": None,
                "state_sha256": init_sha,
                "weights_sha256": _learner_weights_sha256(self.learner),
                "trigger": f"INIT_{prior_manifest.initialization_type}",
                "trigger_observation_sha256": None,
                "relation_changes": {"approved": [], "rejected_or_held": [], "deleted": [], "spec_updated": []},
                "relation_state": self._relation_state_summary(),
                "core_budget": _json_safe(self.learner.budget()),
            }]
            return {
                "core_track": prior_manifest.core_track,
                "learner_kind": self.learner_kind,
                "condition": self.condition,
                "core_source_commit": TRACK_B_SOURCE_COMMIT,
                "core_source_sha256": bundle_sha,
                "knowledge_revision": self.knowledge_revision,
                "knowledge_state_sha256": init_sha,
                "core_budget": _json_safe(self.learner.budget()),
            }

    def observe(self, observation: ObservationEnvelope) -> dict[str, Any]:
        """Observe one numeric episode via unmodified Learner.observe(episode) and track relation lineage."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(observation.payload, path="track_b.observe")
        _ensure_tb_vendor_on_path()
        from track_b_origin.representation import initial
        from track_b_v05.environment import Episode

        p = observation.payload
        identity = str(p["identity"])
        start_obs = np.asarray(p["start_obs"], dtype=np.float32)
        actions = np.asarray(p["actions"], dtype=np.int64)
        outcomes = np.asarray(p["outcomes"], dtype=np.float32)
        if start_obs.shape != (6,):
            raise ValueError(f"Track B requires 6D start_obs, got {start_obs.shape}")
        if actions.ndim != 1 or len(actions) == 0 or np.any((actions < 0) | (actions > 4)):
            raise ValueError("Track B actions must be 1D integers in 0..4")
        if outcomes.shape != (len(actions), 6):
            raise ValueError(f"Track B outcomes shape mismatch: expected ({len(actions)}, 6), got {outcomes.shape}")

        start_hist = initial(start_obs)
        ep = Episode(identity, start_hist, actions, outcomes)

        # Capture pre-update relation state & pre-observation prediction
        with self.tracker.measure_instrumentation("observe_pre_diff"):
            before_disc = set(int(s) for s in self.learner.discovered.keys())
            before_specs = {int(k): _json_safe(v) for k, v in self.learner.discovered_specs.items()}
            before_events_len = len(self.learner.events)
            before_weights_sha = _learner_weights_sha256(self.learner)

        with self.tracker.measure_core("learner_observe"):
            self.learner.observe(ep)

        with self.tracker.measure_instrumentation("observe_post_diff"):
            self.tracker.counts["observations"] += len(actions)
            self.tracker.counts["updates"] += 1
            ep_record = {
                "step": observation.step,
                "identity": identity,
                "start_obs": start_obs.tolist(),
                "actions": actions.tolist(),
                "outcomes": outcomes.tolist(),
                "pre_update_curve": _json_safe(self.learner.curves[-1]),
            }
            ep_sha = canonical_digest(ep_record)
            self.observed_episodes.append({"identity": identity, "sha256": ep_sha, "length": int(len(actions))})

            after_disc = set(int(s) for s in self.learner.discovered.keys())
            after_specs = {int(k): _json_safe(v) for k, v in self.learner.discovered_specs.items()}
            new_events = self.learner.events[before_events_len:]
            self._seen_event_count = len(self.learner.events)

            approved = sorted(after_disc - before_disc)
            deleted = sorted(before_disc - after_disc)
            spec_updated = sorted(
                s for s in (before_disc & after_disc) if before_specs.get(s) != after_specs.get(s)
            )
            rejected_or_held = sorted({
                int(ev["slot"]) for ev in new_events if not ev.get("approved", False)
            })
            rel_changes = {
                "approved": approved,
                "rejected_or_held": rejected_or_held,
                "deleted": deleted,
                "spec_updated": spec_updated,
                "candidate_events_count": len(new_events),
            }
            if new_events or approved or deleted or spec_updated:
                self.relation_lifecycle_log.append({
                    "episode_index": len(self.learner.curves),
                    "episode_identity": identity,
                    **rel_changes,
                })

            after_weights_sha = _learner_weights_sha256(self.learner)
            prev = self.revision_log[-1]
            self.knowledge_revision += 1
            state_sha = self._knowledge_state_sha256()
            entry = {
                "revision": self.knowledge_revision,
                "parent_revision": prev["revision"],
                "parent_state_sha256": prev["state_sha256"],
                "state_sha256": state_sha,
                "weights_sha256": after_weights_sha,
                "weights_changed": after_weights_sha != before_weights_sha,
                "trigger": "EPISODE_OBSERVE_AND_GROW" if len(self.learner.curves) % 4 == 0 else "EPISODE_OBSERVE",
                "trigger_observation_sha256": ep_sha,
                "pre_update_mse": float(self.learner.curves[-1]["mse"]),
                "relation_changes": rel_changes,
                "relation_state": self._relation_state_summary(),
                "core_budget": _json_safe(self.learner.budget()),
            }
            self.revision_log.append(entry)
            return entry

    def propose_question(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Track B v0.10.10 has NO native Core self-question generation API."""
        if context is not None:
            audit_core_ingress(context, path="track_b.propose_question")
            if context.get("strict"):
                raise UnsupportedCapabilityError(
                    "Track B v0.10.10 has no native Core self-question generation API (NOT_IMPLEMENTED)"
                )
            if context.get("claim_origin") == ORIGIN_CORE:
                raise ProvenanceViolationError(
                    "Cannot attribute Track B planning or external prompt to PROTOMIND_CORE_GENERATED self-question"
                )
        return {
            "status": NOT_IMPLEMENTED,
            "origin": None,
            "core_track": "TRACK_B_V0_10_10",
            "reason": (
                "Track B v0.10.10 Learner/planner API does not implement self-question generation. "
                "planner.choose() is a goal-directed action selector and is not reclassified as a research question."
            ),
        }

    def propose_competing_hypotheses(self, context: dict[str, Any]) -> dict[str, Any]:
        """Expose native relation-slot fit/hold candidate evaluations + relation-on vs relation-off contrast."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(context, path="track_b.propose_competing_hypotheses")
        out: dict[str, Any] = {
            "hypothesis_origin": ORIGIN_ADAPTER_EXTERNAL,
            "native_candidate_slot_events": _json_safe(self.learner.events[-20:]),
            "stored_relation_slots": sorted(int(s) for s in self.learner.discovered.keys()),
            "note": "Exposes Learner.events candidate relation tests; Track B v0.10.10 has no open-ended rival theory generator.",
        }
        if "start_obs" in context and "actions" in context:
            pred = self.predict_before_observation({
                "mode": "rollout_with_relation_ablation",
                "start_obs": context["start_obs"],
                "sequences": [context["actions"]],
            })
            out["rollout_contrast"] = pred
        return out

    def _rollout_relation_ablation(self, history: np.ndarray, seq: np.ndarray, source: int = -1) -> tuple[np.ndarray, np.ndarray]:
        """Compute native rollout_sequences() AND same-state zero-relation counterfactual without mutating Core."""
        assert self.learner is not None
        saved_plan_delta = self.learner.plan_delta.copy()
        saved_predict_rows = int(self.learner.predict_rows)
        pred_with = self.learner.rollout_sequences(history, seq, source)

        # Temporarily zero relation blocks (>=5) strictly inside no_grad for counterfactual attribution, then restore exact tensors.
        saved_blocks = {}
        with torch.no_grad():
            for k in list(self.learner.net.blocks.keys()):
                if int(k) >= 5:
                    saved_blocks[k] = self.learner.net.blocks[k].detach().clone()
                    self.learner.net.blocks[k].zero_()
        try:
            self.learner.plan_delta = saved_plan_delta.copy()
            pred_without = self.learner.rollout_sequences(history, seq, source)
        finally:
            with torch.no_grad():
                for k, val in saved_blocks.items():
                    self.learner.net.blocks[k].copy_(val)
            self.learner.plan_delta = saved_plan_delta
            self.learner.predict_rows = saved_predict_rows + len(seq) * seq.shape[1]
        return pred_with, pred_without

    def choose_intervention(self, context: dict[str, Any], action_budget: int = 1) -> dict[str, Any]:
        """Run native planner.choose() on externally specified (start_obs/history, horizon, axis, goal).

        Explicitly distinguishes goal-directed planning from Core self-questioning.
        """
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(context, path="track_b.choose_intervention")
        if context.get("classify_as_core_question"):
            raise ProvenanceViolationError(
                "Track B planner.choose() output MUST NOT be reclassified as a PROTOMIND_CORE_GENERATED question or hypothesis"
            )
        if context.get("external_action") is not None:
            if context.get("claim_origin") == ORIGIN_CORE:
                raise ProvenanceViolationError("External experiment action cannot claim PROTOMIND_CORE_GENERATED")
            item = {
                "step": len(self.intervention_trace),
                "kind": "EXTERNAL_EXPERIMENT_ACTION",
                "action": int(context["external_action"]),
                "origin": ORIGIN_EXTERNAL_AGENT,
            }
            self.intervention_trace.append(item)
            self.tracker.counts["actions"] += 1
            return item

        _ensure_tb_vendor_on_path()
        from itertools import product
        from track_b_origin.representation import initial
        from track_b_v101.planner import choose

        horizon = int(context["horizon"])
        axis = int(context["axis"])
        goal = float(context["goal"])
        source = int(context.get("source", -1))
        if "history" in context:
            history = np.asarray(context["history"], dtype=np.float32)
        else:
            history = initial(np.asarray(context["start_obs"], dtype=np.float32))
        if not (1 <= horizon <= 6) or not (0 <= axis < 6):
            raise ValueError(f"Invalid Track B planning parameters: horizon={horizon}, axis={axis}")

        with self.tracker.measure_core("planner_choose"):
            chosen_action = int(choose(self.learner, history, horizon, axis, goal, source=source))

        # Audit relation contribution to planning without mutating Core weights
        with self.tracker.measure_instrumentation("planning_relation_audit"):
            seq = np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)
            pred_with, pred_without = self._rollout_relation_ablation(history, seq, source=source)
            best_idx_with = int(np.argmin(np.abs(pred_with[:, axis] - goal)))
            best_idx_without = int(np.argmin(np.abs(pred_without[:, axis] - goal)))
            action_without_rel = int(seq[best_idx_without, 0])
            chosen_seq = seq[best_idx_with]
            rel_delta_vec = pred_with[best_idx_with] - pred_without[best_idx_with]
            rel_max_abs = float(np.max(np.abs(rel_delta_vec)))
            # Identify directed action-pair slots traversed by chosen_seq that exist in learner.discovered
            traversed_slots = []
            prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
            for a in chosen_seq:
                if prev_a >= 0:
                    s = int(5 + 5 * prev_a + int(a))
                    if s in self.learner.discovered:
                        traversed_slots.append(s)
                prev_a = int(a)

            plan_record = {
                "step": len(self.planning_trace),
                "kind": "GOAL_DIRECTED_PLANNING_ACTION",
                "goal_origin": ORIGIN_EXTERNAL_AGENT,
                "action_selection_origin": ORIGIN_CORE,
                "is_core_self_question": False,
                "start_state": history[:6].tolist(),
                "horizon": horizon,
                "axis": axis,
                "goal": goal,
                "chosen_action": chosen_action,
                "chosen_sequence": chosen_seq.tolist(),
                "predicted_terminal_with_relations": pred_with[best_idx_with].tolist(),
                "predicted_terminal_without_relations": pred_without[best_idx_with].tolist(),
                "predicted_goal_error_with_relations": float(abs(pred_with[best_idx_with, axis] - goal)),
                "predicted_goal_error_without_relations": float(abs(pred_without[best_idx_without, axis] - goal)),
                "action_without_relations": action_without_rel,
                "relations_changed_first_action": chosen_action != action_without_rel,
                "relation_delta_vector": rel_delta_vec.tolist(),
                "relation_contribution_max_abs": rel_max_abs,
                "traversed_discovered_slots": sorted(set(traversed_slots)),
                "significant_relation_used": bool(rel_max_abs > 0.06 and traversed_slots),
                "knowledge_revision": self.knowledge_revision,
            }
            self.planning_trace.append(plan_record)
            self.intervention_trace.append({
                "step": len(self.intervention_trace),
                "kind": "GOAL_DIRECTED_PLANNING_ACTION",
                "action": chosen_action,
                "sequence": chosen_seq.tolist(),
                "origin": ORIGIN_CORE,
                "goal_origin": ORIGIN_EXTERNAL_AGENT,
            })
            self.tracker.counts["actions"] += 1
            return plan_record

    def predict_before_observation(self, context: dict[str, Any]) -> dict[str, Any]:
        """Pre-observation single-step or multi-step rollout predictions via unmodified Core."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(context, path="track_b.predict_before_observation")
        _ensure_tb_vendor_on_path()
        from track_b_origin.representation import initial

        mode = context.get("mode", "rollout")
        out: dict[str, Any] = {
            "core_track": "TRACK_B_V0_10_10",
            "learner_kind": self.learner_kind,
            "condition": self.condition,
            "knowledge_revision": self.knowledge_revision,
            "knowledge_state_sha256": self._knowledge_state_sha256(),
            "prediction_origin": ORIGIN_CORE,
        }
        if mode == "single_step":
            x = np.asarray(context["histories"], dtype=np.float32)
            a = np.asarray(context["actions"], dtype=np.int64)
            src = np.asarray(context.get("source", [-1] * len(a)), dtype=np.int64)
            with self.tracker.measure_core("predict_single_step"):
                pred, target = self.learner.predict(x, a, src, planning=bool(context.get("planning", False)))
            self.tracker.counts["predictions"] += len(a)
            out["predictions"] = pred.tolist()
            out["targets"] = target.tolist()
            return out

        start_obs = np.asarray(context["start_obs"], dtype=np.float32)
        history = np.asarray(context["history"], dtype=np.float32) if "history" in context else initial(start_obs)
        seq = np.asarray(context["sequences"], dtype=np.int64)
        source = int(context.get("source", -1))

        if mode == "rollout_with_relation_ablation":
            with self.tracker.measure_core("rollout_with_ablation"):
                pred_with, pred_without = self._rollout_relation_ablation(history, seq, source=source)
            self.tracker.counts["predictions"] += len(seq)
            out["predictions_with_relations"] = pred_with.tolist()
            out["predictions_without_relations"] = pred_without.tolist()
            out["max_abs_relation_delta"] = float(np.max(np.abs(pred_with - pred_without)))
            return out

        with self.tracker.measure_core("rollout_sequences"):
            pred = self.learner.rollout_sequences(history, seq, source=source)
        self.tracker.counts["predictions"] += len(seq)
        out["predictions"] = pred.tolist()
        return out

    def update_from_evidence(self, feedback: dict[str, Any]) -> dict[str, Any]:
        """Alias to observe() for episode feedback."""
        audit_core_ingress(feedback, path="track_b.update_from_evidence")
        env = ObservationEnvelope(step=int(feedback.get("step", len(self.observed_episodes))), payload=feedback)
        return self.observe(env)

    def take_native_snapshot(self, step: int | None = None) -> dict[str, Any]:
        """Call unmodified Learner.snapshot(step) and return its metadata."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        s = len(self.observed_episodes) if step is None else int(step)
        with self.tracker.measure_core("native_snapshot"):
            self.learner.snapshot(s)
        return _json_safe(self.learner.knowledge[-1]["metadata"])

    def export_knowledge_revision(self) -> dict[str, Any]:
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        return {
            "core_track": "TRACK_B_V0_10_10",
            "learner_kind": self.learner_kind,
            "condition": self.condition,
            "knowledge_revision": self.knowledge_revision,
            "knowledge_state_sha256": self._knowledge_state_sha256(),
            "weights_sha256": _learner_weights_sha256(self.learner),
            "episode_count": len(self.observed_episodes),
            "history_sha256": canonical_digest(self.observed_episodes),
            "relation_state": self._relation_state_summary(),
            "relation_lifecycle_log": copy.deepcopy(self.relation_lifecycle_log),
            "revision_log": copy.deepcopy(self.revision_log),
            "core_budget": _json_safe(self.learner.budget()),
        }

    def export_provenance_trace(self) -> dict[str, Any]:
        if self.manifest is None or self.learner is None:
            raise RuntimeError("Adapter not initialized")
        rec = ProvenanceRecord(
            core_track=self.manifest.core_track,
            core_source_commit=self.manifest.core_source_commit,
            core_source_sha256=self.manifest.core_source_sha256,
            initialization_type=self.manifest.initialization_type,
            human_specified_priors=dict(self.manifest.human_specified_priors),
            external_agent_contributions=dict(self.manifest.external_agent_contributions),
            observed_history_sha256=canonical_digest(self.observed_episodes),
            question_origin=NOT_IMPLEMENTED,
            question_trace_sha256=NOT_IMPLEMENTED,
            hypothesis_origin=NOT_IMPLEMENTED,
            competing_prediction_trace={
                "status": ADAPTER_EXPOSED,
                "candidate_relation_events_count": len(self.learner.events),
                "planning_relation_ablation_trace": copy.deepcopy(self.planning_trace),
            },
            pre_prediction_commit_sha256=self.last_prediction_commit_sha256,
            knowledge_revision=self.knowledge_revision,
            knowledge_state_sha256=self._knowledge_state_sha256(),
            revision_dependencies=[
                {
                    "revision": r["revision"],
                    "parent_revision": r["parent_revision"],
                    "parent_state_sha256": r["parent_state_sha256"],
                    "trigger": r["trigger"],
                    "trigger_observation_sha256": r["trigger_observation_sha256"],
                    "relation_changes": r["relation_changes"],
                }
                for r in self.revision_log
            ],
            intervention_trace=copy.deepcopy(self.intervention_trace),
            actual_environment_result_sha256=self.last_eval_result_sha256,
            independent_evaluation_status=self.independent_evaluation_status,
            resource_receipt=self.resource_receipt(),
        ).to_dict()
        validate_provenance_record(rec)
        return rec

    def save_checkpoint(self, path: Path, mode: str = "adapter_full") -> dict[str, Any]:
        """Save either native_snapshot_only (partial) or adapter_full (lossless continuation)."""
        if self.learner is None or self.manifest is None:
            raise RuntimeError("Adapter not initialized")
        if mode not in ("native_snapshot_only", "adapter_full"):
            raise ValueError(f"Unsupported Track B checkpoint mode: {mode!r}")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with self.tracker.measure_instrumentation(f"checkpoint_save_{mode}"):
            if mode == "native_snapshot_only":
                self.learner.snapshot(len(self.observed_episodes))
                snap = self.learner.knowledge[-1]
                payload = {
                    "schema": "track_b_v1010_native_snapshot_only_v1",
                    "core_track": "TRACK_B_V0_10_10",
                    "core_source_sha256": self.manifest.core_source_sha256,
                    "learner_kind": self.learner_kind,
                    "condition": self.condition,
                    "snapshot": copy.deepcopy(snap),
                }
            else:
                has_real_opt = isinstance(self.learner.optimizer, torch.optim.Optimizer)
                has_real_sgd = isinstance(getattr(self.learner, "sgd_head", None), torch.nn.Module)
                payload = {
                    "schema": "track_b_v1010_adapter_full_v1",
                    "core_track": "TRACK_B_V0_10_10",
                    "core_source_sha256": self.manifest.core_source_sha256,
                    "learner_kind": self.learner_kind,
                    "condition": self.condition,
                    "seed": self.seed,
                    "net_block_keys": sorted(self.learner.net.blocks.keys(), key=int) if not self.learner.neural else [],
                    "net_state_dict": self.learner.net.state_dict(),
                    "base_model_state": self.learner.base.model.state(),
                    "sgd_head_state_dict": self.learner.sgd_head.state_dict() if has_real_sgd else None,
                    "optimizer_state_dict": self.learner.optimizer.state_dict() if has_real_opt else None,
                    "fit": copy.deepcopy(self.learner.fit),
                    "hold": copy.deepcopy(self.learner.hold),
                    "ep_base": {k: v.copy() for k, v in self.learner.ep_base.items()},
                    "curves": copy.deepcopy(self.learner.curves),
                    "events": copy.deepcopy(self.learner.events),
                    "discovered": dict(self.learner.discovered),
                    "discovered_specs": copy.deepcopy(self.learner.discovered_specs),
                    "best_slot_quality": dict(self.learner.best_slot_quality),
                    "best_slot_eps": copy.deepcopy(self.learner.best_slot_eps),
                    "baseline_slots": sorted(self.learner.baseline_slots),
                    "slot_gate": dict(self.learner.slot_gate),
                    "node_bank_x": {k: v.copy() for k, v in self.learner.node_bank_x.items()},
                    "node_bank_r": {k: v.copy() for k, v in self.learner.node_bank_r.items()},
                    "node_lut": self.learner.node_lut.copy(),
                    "gamma": self.learner.gamma.copy(),
                    "driver_axis": self.learner.driver_axis.copy(),
                    "use_outcome_node": bool(self.learner.use_outcome_node),
                    "plan_delta": self.learner.plan_delta.copy(),
                    "counters": {
                        "updates": int(self.learner.updates),
                        "train_rows": int(self.learner.train_rows),
                        "predict_rows": int(self.learner.predict_rows),
                        "train_seconds": float(self.learner.train_seconds),
                        "gate_rows": int(self.learner.gate_rows),
                        "node_fit_rows": int(self.learner.node_fit_rows),
                        "relation_fit_rows": int(self.learner.relation_fit_rows),
                    },
                    "extra_subclass": {
                        "axis_selected_driver": getattr(self.learner, "axis_selected_driver", None),
                        "axis_driver_confidence": getattr(self.learner, "axis_driver_confidence", None),
                        "axis_linear_offsets": getattr(self.learner, "axis_linear_offsets", None),
                        "cross_matrix": getattr(self.learner, "cross_matrix", None),
                        "cross_source": getattr(self.learner, "cross_source", None),
                        "cross_cv": getattr(self.learner, "cross_cv", None),
                        "cross_rows": getattr(self.learner, "cross_rows", None),
                        "cross_cpu": getattr(self.learner, "cross_cpu", None),
                    },
                    "observed_episodes": copy.deepcopy(self.observed_episodes),
                    "knowledge_revision": self.knowledge_revision,
                    "revision_log": copy.deepcopy(self.revision_log),
                    "relation_lifecycle_log": copy.deepcopy(self.relation_lifecycle_log),
                    "torch_rng_state": torch.get_rng_state(),
                    "numpy_rng_state": self.learner.rng.bit_generator.state,
                }
            raw_bytes = _serialize_torch_obj(payload)
            digest_hex = hashlib.sha256(raw_bytes).hexdigest()
            envelope = {"payload_bytes": raw_bytes, "sha256": digest_hex, "mode": mode}
            torch.save(envelope, target)
            return {
                "path": str(target),
                "mode": mode,
                "checkpoint_sha256": digest_hex,
                "file_sha256": file_sha256(target),
                "full_learning_state_preserved": mode == "adapter_full",
                "origin": ORIGIN_ADAPTER_EXTERNAL,
            }

    def load_checkpoint(self, path: Path, mode: str = "adapter_full") -> dict[str, Any]:
        """Verify integrity SHA-256 and restore Track B checkpoint."""
        if self.learner is None or self.manifest is None:
            raise RuntimeError("Adapter must be initialized before load_checkpoint()")
        target = Path(path)
        with self.tracker.measure_instrumentation(f"checkpoint_load_{mode}"):
            try:
                envelope = torch.load(target, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise CheckpointIntegrityError(f"Unreadable Track B checkpoint: {exc}") from exc
            if not isinstance(envelope, dict) or "payload_bytes" not in envelope or "sha256" not in envelope:
                raise CheckpointIntegrityError("Malformed Track B checkpoint envelope")
            actual_sha = hashlib.sha256(envelope["payload_bytes"]).hexdigest()
            if actual_sha != envelope["sha256"]:
                raise CheckpointIntegrityError(
                    f"Track B checkpoint SHA-256 mismatch: expected={envelope['sha256']} actual={actual_sha}"
                )
            if envelope.get("mode") != mode:
                raise CheckpointIntegrityError(
                    f"Track B checkpoint mode mismatch: expected={mode!r} actual={envelope.get('mode')!r}"
                )
            payload = torch.load(io.BytesIO(envelope["payload_bytes"]), map_location="cpu", weights_only=False)
            if payload.get("core_source_sha256") != self.manifest.core_source_sha256:
                raise CheckpointIntegrityError("Track B checkpoint core_source_sha256 mismatch")

            if mode == "native_snapshot_only":
                snap = payload["snapshot"]
                if not self.learner.neural:
                    for b in snap["metadata"]["blocks"]:
                        self.learner.net.add(int(b["slot"]))
                self.learner.net.load_state_dict(snap["weights"])
                self.learner.slot_gate = dict(snap["slot_gate"])
                self.learner.baseline_slots = set(snap["baseline_slots"])
                self.learner.discovered_specs = copy.deepcopy(snap["discovered_specs"])
                self.learner.node_bank_x = {k: v.copy() for k, v in snap["node_bank_x"].items()}
                self.learner.node_bank_r = {k: v.copy() for k, v in snap["node_bank_r"].items()}
                self.learner.gamma = snap["gamma"].copy()
                self.learner.driver_axis = snap["driver_axis"].copy()
                self.learner.use_outcome_node = bool(snap["use_outcome_node"])
                self.learner.node_lut = self.learner._compile_node_lut(self.learner.node_bank_x, self.learner.node_bank_r)
                # Note: fit/hold/ep_base/discovered/best_slot_quality/optimizer/rng/cross_matrix are NOT in native snapshot!
            else:
                has_real_opt = isinstance(self.learner.optimizer, torch.optim.Optimizer)
                has_real_sgd = isinstance(getattr(self.learner, "sgd_head", None), torch.nn.Module)
                if not self.learner.neural:
                    for sk in payload["net_block_keys"]:
                        slot = int(sk)
                        if str(slot) not in self.learner.net.blocks:
                            self.learner.net.add(slot)
                            if has_real_sgd and str(slot) not in self.learner.sgd_head.blocks:
                                self.learner.sgd_head.add(slot)
                                if has_real_opt:
                                    self.learner.optimizer.add_param_group(
                                        {"params": [self.learner.sgd_head.blocks[str(slot)]]}
                                    )
                self.learner.net.load_state_dict(payload["net_state_dict"])
                self.learner.base.model.restore(payload["base_model_state"])
                if has_real_sgd and payload["sgd_head_state_dict"] is not None:
                    self.learner.sgd_head.load_state_dict(payload["sgd_head_state_dict"])
                if has_real_opt and payload["optimizer_state_dict"] is not None:
                    self.learner.optimizer.load_state_dict(payload["optimizer_state_dict"])
                self.learner.fit = copy.deepcopy(payload["fit"])
                self.learner.hold = copy.deepcopy(payload["hold"])
                self.learner.ep_base = {k: v.copy() for k, v in payload["ep_base"].items()}
                self.learner.curves = copy.deepcopy(payload["curves"])
                self.learner.events = copy.deepcopy(payload["events"])
                self.learner.discovered = dict(payload["discovered"])
                self.learner.discovered_specs = copy.deepcopy(payload["discovered_specs"])
                self.learner.best_slot_quality = dict(payload["best_slot_quality"])
                self.learner.best_slot_eps = copy.deepcopy(payload["best_slot_eps"])
                self.learner.baseline_slots = set(payload["baseline_slots"])
                self.learner.slot_gate = dict(payload["slot_gate"])
                self.learner.node_bank_x = {k: v.copy() for k, v in payload["node_bank_x"].items()}
                self.learner.node_bank_r = {k: v.copy() for k, v in payload["node_bank_r"].items()}
                self.learner.node_lut = payload["node_lut"].copy()
                self.learner.gamma = payload["gamma"].copy()
                self.learner.driver_axis = payload["driver_axis"].copy()
                self.learner.use_outcome_node = bool(payload["use_outcome_node"])
                self.learner.plan_delta = payload["plan_delta"].copy()
                for k, v in payload["counters"].items():
                    setattr(self.learner, k, v)
                for k, v in payload["extra_subclass"].items():
                    if v is not None and hasattr(self.learner, k):
                        setattr(self.learner, k, copy.deepcopy(v))
                self.observed_episodes = copy.deepcopy(payload["observed_episodes"])
                self.knowledge_revision = int(payload["knowledge_revision"])
                self.revision_log = copy.deepcopy(payload["revision_log"])
                self.relation_lifecycle_log = copy.deepcopy(payload["relation_lifecycle_log"])
                torch.set_rng_state(payload["torch_rng_state"])
                self.learner.rng.bit_generator.state = payload["numpy_rng_state"]

            return {
                "restored": True,
                "mode": mode,
                "checkpoint_sha256": actual_sha,
                "knowledge_revision": self.knowledge_revision,
                "knowledge_state_sha256": self._knowledge_state_sha256(),
                "full_learning_state_preserved": mode == "adapter_full",
            }

    def resource_receipt(self) -> dict[str, Any]:
        rec = self.tracker.receipt()
        rec["native_core_budget"] = _json_safe(self.learner.budget()) if self.learner is not None else {}
        return rec
