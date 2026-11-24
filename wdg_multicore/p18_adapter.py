"""Independent Core Adapter for ProtoMind P18 H004 (commit 6222d426).

Wraps unmodified vendored p18_open_concept_h004.learner (Learner, Inquiry, choose,
goal_plan) and p18_open_concept_h002.core (SharedRepresentation, IndependentPredictor)
without altering learning, representation, or question-scoring algorithms.

Never imports p18_open_concept_h004.world or p18_open_concept_h004.evaluator.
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
    audit_core_ingress,
    canonical_digest,
    file_sha256,
    validate_provenance_record,
)
from .isolation import ResourceTracker

VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
P18_VENDOR_DIR = VENDOR_ROOT / "p18_h004"
VENDOR_MANIFEST_PATH = VENDOR_ROOT / "VENDOR_MANIFEST.json"

P18_SOURCE_COMMIT = "6222d4264f450fc1c672ac9f894758eed17b320d"

MODEL_DRIVEN_ARMS = frozenset({
    "BASE",
    "NOISE_ONLY",
    "EPISTEMIC_ONLY",
    "VOI_COMBINED",
    "REP_RANDOM",
    "REP_SIGN",
    "ACTION_ONLY",
    "RIVAL_ACTIVE",
    "PURE_NOISE",
})
NON_CORE_SELECTION_ARMS = frozenset({
    "RANDOM",
    "NEURAL_RANDOM",
    "QUESTION_REPLACE",
    "SCORE_SHUFFLE",
})
ALL_P18_ARMS = MODEL_DRIVEN_ARMS | NON_CORE_SELECTION_ARMS

P18_NATIVE_WORLD_SCHEMA: dict[str, Any] = {
    "name": "p18_h004_native_continuous_menu_world",
    "sensor_dim": 3,
    "sensor_dtype": "float32",
    "action_count": 2,
    "outcome_dim": 1,
    "outcome_dtype": "float32",
    "stateful_transition": False,
    "requires_candidate_menu": True,
    "requires_repeat_calibration": True,
    "independent_evaluator": True,
}


def _ensure_p18_vendor_on_path() -> None:
    p = str(P18_VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_p18_vendor_bundle() -> tuple[str, dict[str, str]]:
    manifest = json.loads(VENDOR_MANIFEST_PATH.read_text(encoding="utf-8"))
    info = manifest["tracks"]["p18_h004_learner"]
    file_hashes: dict[str, str] = {}
    for entry in info["files"]:
        fp = P18_VENDOR_DIR / entry["rel_path"]
        actual = file_sha256(fp)
        if actual != entry["sha256"]:
            raise CheckpointIntegrityError(
                f"Vendored P18 file tampered: {entry['rel_path']} expected={entry['sha256']} actual={actual}"
            )
        file_hashes[entry["rel_path"]] = actual
    bundle_sha = canonical_digest(file_hashes)
    if bundle_sha != info["bundle_sha256"]:
        raise CheckpointIntegrityError("Vendored P18 bundle SHA mismatch")
    return bundle_sha, file_hashes


def default_p18_prior_manifest(
    arm: str = "VOI_COMBINED",
    recipe: dict[str, Any] | None = None,
) -> PriorManifest:
    bundle_sha, file_hashes = _load_p18_vendor_bundle()
    variant = f"p18_h004:{arm}" if recipe is None else f"p18_h004:{arm}:neural_{recipe}"
    return PriorManifest(
        core_track="P18_H004",
        core_variant=variant,
        core_source_commit=P18_SOURCE_COMMIT,
        core_source_sha256=bundle_sha,
        initialization_type=INIT_COLD_START,
        sensor_schema={
            "sensor_dim": 3,
            "sensor_dtype": "float32",
            "requires_candidate_menu": True,
            "requires_repeat_calibration": True,
            "stateful_transition": False,
            "outcome_dim": 1,
            "outcome_dtype": "float32",
        },
        action_schema={"action_count": 2, "actions": [0, 1]},
        human_specified_priors={
            "origin": ORIGIN_HUMAN_PRIOR,
            "architecture": (
                "SharedRepresentation(3->24->1->2, Tanh, 125 params) + "
                "IndependentPredictor(2x(3->12->1), Tanh, 122 params)"
                if recipe is None
                else f"MLP(3->{recipe['width']}->2, Tanh)"
            ),
            "optimizer": "Adam(lr=0.025, cold_steps=90, online_steps=8)" if recipe is None else f"Adam(lr={recipe['rate']})",
            "inquiry_scoring_formula": (
                "1 + gap/(0.1+gap) multiplied by ridge-precision (4I) projected variance reduction "
                "over [1, x, z, z^2] with inverse-distance 4-NN repeat noise estimate (+0.0025)"
            ),
            "arm_policy_selector": arm,
            "h002_lineage_inherited": ["SharedRepresentation", "IndependentPredictor", "predict"],
            "h002_not_used_in_h004_learner": ["ConceptLedger"],
        },
        external_agent_contributions={
            "candidate_menu_generation": ORIGIN_EVALUATOR_ONLY,
            "experiment_protocol_and_arms": ORIGIN_EXTERNAL_AGENT,
            "adapter_state_serialization": ORIGIN_ADAPTER_EXTERNAL,
            "world_laws_and_holdouts": ORIGIN_EVALUATOR_ONLY,
        },
        allowed_evaluation_levels=(LEVEL_1_NATIVE,),
        vendored_files_sha256=file_hashes,
    )


def p18_capabilities(arm: str = "VOI_COMBINED") -> CapabilityMatrix:
    q_supported = NATIVE_SUPPORTED if arm in MODEL_DRIVEN_ARMS else ADAPTER_EXPOSED
    return CapabilityMatrix(
        core_track="P18_H004",
        core_variant=f"p18_h004:{arm}",
        core_source_commit=P18_SOURCE_COMMIT,
        area_a_init_observe={
            "initialize": CapabilityEntry(NATIVE_SUPPORTED, "Learner(seed, recipe) + Inquiry(seed, initial)"),
            "record_priors": CapabilityEntry(ADAPTER_EXPOSED, "PriorManifest + VENDOR_MANIFEST.json"),
            "observe": CapabilityEntry(ADAPTER_EXPOSED, "Buffers calibration & online (x, action, y) rows"),
            "select_action": CapabilityEntry(NATIVE_SUPPORTED, "choose(arm, xs, learner, rows, inquiry, rng)"),
            "receive_feedback": CapabilityEntry(ADAPTER_EXPOSED, "Appends actual (x, action, y) to observed history"),
            "update_from_experience": CapabilityEntry(NATIVE_SUPPORTED, "Learner.update(rows, cold=...)"),
        },
        area_b_question_hypothesis_prediction={
            "propose_question": CapabilityEntry(
                q_supported,
                "Inquiry.scores() + choose() over evaluator-supplied candidate menu",
                notes="Menu selection only; candidate observation menu is supplied externally by evaluator.",
            ),
            "propose_competing_hypotheses": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Learner.predict(xs) returns 2 rival model forecasts (SharedRepresentation vs IndependentPredictor)",
            ),
            "propose_experiment": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Selects (candidate_idx, action) from externally supplied menu",
                notes="Does not invent unconstrained contexts or actions outside supplied menu.",
            ),
            "predict_before_observation": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Learner.predict(xs) and goal_plan(model_predictions)",
            ),
            "record_question_internal_cause": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Inquiry.scores() returns predicted_variance_reduction, variance, disagreement, rival_predictions",
            ),
            "open_ended_question_generation": CapabilityEntry(
                NOT_IMPLEMENTED,
                "H004 requires an externally provided candidate menu xs; no unconstrained question synthesis exists.",
            ),
        },
        area_c_knowledge_memory_revision={
            "identify_knowledge_state": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Deterministic SHA-256 of float32 model state_dicts + optimizer state",
            ),
            "track_knowledge_revision": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Adapter increments knowledge_revision on cold calibration and each online update",
            ),
            "record_representation_changes": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Tracks SharedRepresentation.encoder weights and latent outputs before/after updates",
            ),
            "preserve_existing_knowledge": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Re-trains on full accumulated history list; no dedicated anti-forgetting consolidation mechanism",
            ),
            "reuse_learned_knowledge": CapabilityEntry(
                NATIVE_SUPPORTED,
                "Learner.representation(xs) feeds Inquiry epistemic projection; models feed goal_plan()",
            ),
            "native_checkpoint_restore": CapabilityEntry(
                NOT_IMPLEMENTED,
                "p18_open_concept_h004/learner.py defines no save/restore method; study.py saves model/optim dicts only.",
            ),
            "adapter_full_state_checkpoint_restore": CapabilityEntry(
                ADAPTER_EXPOSED,
                "P18H004Adapter.save_checkpoint/load_checkpoint(mode='adapter_full')",
                notes="External adapter serialization of models, optimizers, Inquiry, history, counters, and torch/numpy RNG.",
                adapter_added_component=True,
            ),
        },
        area_d_evaluation_provenance={
            "code_sha_attestation": CapabilityEntry(ADAPTER_EXPOSED, "Byte-exact SHA-256 verified against VENDOR_MANIFEST.json"),
            "raw_history_logging": CapabilityEntry(ADAPTER_EXPOSED, "Full raw (x, action, y) history + SHA-256 digest"),
            "stage_ingress_isolation": CapabilityEntry(ADAPTER_EXPOSED, "audit_core_ingress + isolated learner worker process"),
            "pre_prediction_seal": CapabilityEntry(ADAPTER_EXPOSED, "SealedEvaluationRegistry append-only SQLite + HMAC receipt"),
            "independent_evaluation": CapabilityEntry(ADAPTER_EXPOSED, "Separate evaluator subprocess PID"),
            "resource_cost_accounting": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Native Learner.cost() + ResourceTracker separating Core CPU vs instrumentation overhead",
            ),
            "origin_attribution_separation": CapabilityEntry(
                ADAPTER_EXPOSED,
                "Strict separation of PROTOMIND_CORE_GENERATED, HUMAN_SPECIFIED_PRIOR, EXTERNAL_RESEARCH_AGENT, EVALUATOR_ONLY",
            ),
        },
    )


def _tensor_bytes_sha256(models) -> str:
    h = hashlib.sha256()
    for idx, model in enumerate(models):
        for k in sorted(model.state_dict().keys()):
            arr = model.state_dict()[k].detach().cpu().contiguous().numpy()
            h.update(f"{idx}:{k}:{arr.dtype}:{arr.shape}".encode("ascii"))
            h.update(arr.tobytes())
    return h.hexdigest()


def _optimizer_bytes_sha256(optimizers) -> str:
    buf = io.BytesIO()
    torch.save([o.state_dict() for o in optimizers], buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _serialize_torch_obj(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


class P18H004Adapter:
    """Independent adapter over unmodified P18 H004 Learner + Inquiry + choose."""

    def __init__(self, arm: str = "VOI_COMBINED", recipe: dict[str, Any] | None = None) -> None:
        if arm not in ALL_P18_ARMS:
            raise ValueError(f"Unknown P18 H004 arm: {arm!r}")
        self.arm = arm
        self.recipe_dict = dict(recipe) if recipe is not None else None
        self.tracker = ResourceTracker()
        self.manifest: PriorManifest | None = None
        self.seed: int | None = None
        self.learner = None
        self.inquiry = None
        self.rng: np.random.Generator | None = None
        self.labels: tuple[str, ...] = ("shared", "independent")
        self.history: list[list[Any]] = []
        self.initial_rows: list[list[Any]] = []
        self.knowledge_revision: int = 0
        self.revision_log: list[dict[str, Any]] = []
        self.question_trace: list[dict[str, Any]] = []
        self.intervention_trace: list[dict[str, Any]] = []
        self.last_question: dict[str, Any] | None = None
        self.last_menu: list[list[float]] | None = None
        self.last_prediction_commit_sha256: str = NOT_IMPLEMENTED
        self.last_eval_result_sha256: str = NOT_IMPLEMENTED
        self.independent_evaluation_status: str = "NOT_YET_EVALUATED"

    def capabilities(self) -> CapabilityMatrix:
        return p18_capabilities(self.arm)

    def _knowledge_state_sha256(self) -> str:
        assert self.learner is not None
        payload = {
            "weights_sha256": _tensor_bytes_sha256(self.learner.models),
            "optimizer_sha256": _optimizer_bytes_sha256(self.learner.optimizers),
            "updates": int(self.learner.updates),
            "history_len": len(self.history),
            "history_sha256": canonical_digest(self.history),
            "inquiry_initialized": self.inquiry is not None,
        }
        return canonical_digest(payload)

    def initialize(self, prior_manifest: PriorManifest, seed: int, **kwargs: Any) -> dict[str, Any]:
        with self.tracker.measure_instrumentation("init_verify"):
            bundle_sha, _ = _load_p18_vendor_bundle()
            if prior_manifest.core_source_sha256 != bundle_sha:
                raise CheckpointIntegrityError("PriorManifest core_source_sha256 mismatch against vendored P18 H004")
            if prior_manifest.action_schema.get("action_count") != 2:
                raise ValueError("P18 H004 requires action_count == 2")
            _ensure_p18_vendor_on_path()
            from p18_open_concept_h004.learner import Learner, NeuralRecipe

            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            self.manifest = prior_manifest
            self.seed = int(seed)
            recipe_obj = None
            if self.recipe_dict is not None:
                recipe_obj = NeuralRecipe(tuple(self.recipe_dict["width"]), float(self.recipe_dict["rate"]))
                self.labels = ("neural",)
            else:
                self.labels = ("shared", "independent")

        with self.tracker.measure_core("init_core"):
            self.rng = np.random.default_rng(self.seed)
            self.learner = Learner(self.seed, recipe_obj)
            self.inquiry = None

        with self.tracker.measure_instrumentation("init_lineage"):
            self.history = []
            self.initial_rows = []
            self.knowledge_revision = 0
            init_sha = self._knowledge_state_sha256()
            self.revision_log = [{
                "revision": 0,
                "parent_revision": None,
                "parent_state_sha256": None,
                "state_sha256": init_sha,
                "weights_sha256": _tensor_bytes_sha256(self.learner.models),
                "trigger": "COLD_START_INIT",
                "trigger_observation_sha256": None,
                "trigger_question_sha256": None,
                "core_cost": self.learner.cost(),
            }]
            return {
                "core_track": prior_manifest.core_track,
                "core_source_commit": P18_SOURCE_COMMIT,
                "core_source_sha256": bundle_sha,
                "arm": self.arm,
                "knowledge_revision": self.knowledge_revision,
                "knowledge_state_sha256": init_sha,
                "initial_weights_sha256": self.revision_log[0]["weights_sha256"],
                "core_cost": self.learner.cost(),
            }

    def observe(self, observation: ObservationEnvelope) -> dict[str, Any]:
        """Accept either initial repeated calibration rows or a candidate menu."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(observation.payload, path="p18.observe")
        payload = observation.payload
        kind = payload.get("kind")

        if kind == "initial_calibration":
            rows = payload["rows"]
            if not isinstance(rows, list) or len(rows) == 0 or len(rows) % 4 != 0:
                raise ValueError("P18 H004 initial calibration requires non-empty rows divisible by 4 (2 actions x 2 repeats)")
            for r in rows:
                if len(r) != 3 or len(r[0]) != 3 or int(r[1]) not in (0, 1):
                    raise ValueError("Invalid P18 calibration row format; expected [x3, action in {0,1}, y]")
            _ensure_p18_vendor_on_path()
            from p18_open_concept_h004.learner import Inquiry

            self.initial_rows = [[list(map(float, r[0])), int(r[1]), float(r[2])] for r in rows]
            self.history = copy.deepcopy(self.initial_rows)
            self.tracker.counts["observations"] += len(self.initial_rows)

            with self.tracker.measure_core("cold_init_inquiry_and_fit"):
                self.inquiry = Inquiry(self.seed, self.initial_rows)
                self.learner.update(self.history, cold=True)

            with self.tracker.measure_instrumentation("cold_lineage"):
                prev = self.revision_log[-1]
                self.knowledge_revision += 1
                state_sha = self._knowledge_state_sha256()
                entry = {
                    "revision": self.knowledge_revision,
                    "parent_revision": prev["revision"],
                    "parent_state_sha256": prev["state_sha256"],
                    "state_sha256": state_sha,
                    "weights_sha256": _tensor_bytes_sha256(self.learner.models),
                    "trigger": "COLD_CALIBRATION_UPDATE",
                    "trigger_observation_sha256": canonical_digest(self.initial_rows),
                    "trigger_question_sha256": None,
                    "core_cost": self.learner.cost(),
                }
                self.revision_log.append(entry)
                return entry

        if kind == "candidate_menu":
            menu_xs = payload["observations"]
            if not isinstance(menu_xs, list) or not menu_xs or any(len(x) != 3 for x in menu_xs):
                raise ValueError("P18 candidate menu requires non-empty list of 3D float contexts")
            self.last_menu = [[float(v) for v in x] for x in menu_xs]
            self.tracker.counts["observations"] += len(self.last_menu)
            return {
                "kind": "candidate_menu",
                "step": observation.step,
                "candidate_count": len(self.last_menu),
                "menu_origin": ORIGIN_EVALUATOR_ONLY,
                "menu_sha256": canonical_digest(self.last_menu),
            }

        raise ValueError(f"Unsupported P18 observation kind: {kind!r}")

    def propose_question(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Expose native H004 question scoring & selection over the evaluator-supplied menu."""
        if self.learner is None or self.inquiry is None:
            raise RuntimeError("P18 adapter requires initialize() and initial_calibration before propose_question()")
        if context is not None:
            audit_core_ingress(context, path="p18.propose_question")
            if context.get("open_ended"):
                return {
                    "status": NOT_IMPLEMENTED,
                    "origin": None,
                    "reason": "P18 H004 requires an externally supplied candidate menu; open-ended question generation is NOT_IMPLEMENTED.",
                }
            if "observations" in context:
                self.last_menu = [[float(v) for v in x] for x in context["observations"]]
        if self.last_menu is None:
            raise ValueError("No candidate menu observed; P18 H004 cannot generate questions without an external menu")

        _ensure_p18_vendor_on_path()
        from p18_open_concept_h004.learner import choose

        xs = np.asarray(self.last_menu, dtype=np.float64)
        with self.tracker.measure_core("inquiry_choose"):
            selection, scores, components, rivals = choose(
                self.arm, xs, self.learner, self.history, self.inquiry, self.rng
            )

        with self.tracker.measure_instrumentation("question_trace"):
            candidate_idx, action = int(selection[0]), int(selection[1])
            q_origin = ORIGIN_CORE if self.arm in MODEL_DRIVEN_ARMS else ORIGIN_HUMAN_PRIOR
            record = {
                "status": NATIVE_SUPPORTED if self.arm in MODEL_DRIVEN_ARMS else ADAPTER_EXPOSED,
                "step": len(self.question_trace),
                "arm": self.arm,
                "selected": [candidate_idx, action],
                "selected_context": self.last_menu[candidate_idx],
                "menu_origin": ORIGIN_EVALUATOR_ONLY,
                "menu_sha256": canonical_digest(self.last_menu),
                "formula_origin": ORIGIN_HUMAN_PRIOR,
                "selection_origin": q_origin,
                "open_ended_generation": NOT_IMPLEMENTED,
                "rival_models": list(self.labels),
                "rival_predictions": rivals.tolist(),
                "scores": scores.tolist() if scores is not None else None,
                "selected_score": float(scores[candidate_idx, action]) if scores is not None else None,
                "internal_cause_components": {k: v.tolist() for k, v in components.items()},
                "knowledge_revision_before": self.knowledge_revision,
                "knowledge_state_sha256_before": self._knowledge_state_sha256(),
            }
            record["question_sha256"] = canonical_digest(record)
            self.last_question = record
            self.question_trace.append(record)
            self.tracker.counts["queries"] += 1
            return record

    def propose_competing_hypotheses(self, context: dict[str, Any]) -> dict[str, Any]:
        """Expose rival model predictions (SharedRepresentation vs IndependentPredictor)."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(context, path="p18.propose_competing_hypotheses")
        xs = np.asarray(context["observations"], dtype=np.float64)
        with self.tracker.measure_core("competing_predict"):
            rivals = self.learner.predict(xs)
        gap = np.abs(rivals[0] - rivals[1]) if len(rivals) >= 2 else np.zeros_like(rivals[0])
        return {
            "hypothesis_origin": ORIGIN_CORE,
            "architecture_prior_origin": ORIGIN_HUMAN_PRIOR,
            "rival_models": list(self.labels),
            "rival_predictions": rivals.tolist(),
            "mean_abs_disagreement": float(gap.mean()),
            "knowledge_revision": self.knowledge_revision,
        }

    def choose_intervention(self, context: dict[str, Any], action_budget: int = 1) -> dict[str, Any]:
        """Choose one intervention from the candidate menu (or use already proposed question)."""
        if action_budget != 1:
            raise ValueError("P18 H004 supports single-step menu intervention (action_budget == 1)")
        audit_core_ingress(context, path="p18.choose_intervention")
        if context.get("external_selection") is not None:
            # Explicit externally supplied experiment request: NEVER labeled PROTOMIND_CORE_GENERATED!
            ext_sel = [int(context["external_selection"][0]), int(context["external_selection"][1])]
            if context.get("claim_origin") == ORIGIN_CORE:
                raise ProvenanceViolationError(
                    "External intervention request cannot be labeled PROTOMIND_CORE_GENERATED"
                )
            trace_item = {
                "step": len(self.intervention_trace),
                "selected": ext_sel,
                "origin": ORIGIN_EXTERNAL_AGENT,
                "question_sha256": None,
            }
            self.intervention_trace.append(trace_item)
            self.tracker.counts["actions"] += 1
            return trace_item

        q = self.last_question if (context.get("reuse_last_question") and self.last_question is not None) else self.propose_question(context)
        trace_item = {
            "step": len(self.intervention_trace),
            "selected": list(q["selected"]),
            "origin": q["selection_origin"],
            "question_sha256": q["question_sha256"],
        }
        self.intervention_trace.append(trace_item)
        self.tracker.counts["actions"] += 1
        return trace_item

    def predict_before_observation(self, context: dict[str, Any]) -> dict[str, Any]:
        """Produce pre-observation predictions (and optional two-step goal plans) without updating weights."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(context, path="p18.predict_before_observation")
        _ensure_p18_vendor_on_path()
        from p18_open_concept_h004.learner import goal_plan

        out: dict[str, Any] = {
            "core_track": "P18_H004",
            "arm": self.arm,
            "knowledge_revision": self.knowledge_revision,
            "knowledge_state_sha256": self._knowledge_state_sha256(),
            "prediction_origin": ORIGIN_CORE,
        }
        if "observations" in context:
            xs = np.asarray(context["observations"], dtype=np.float64)
            with self.tracker.measure_core("predict_holdout"):
                preds = self.learner.predict(xs)
                rep = self.learner.representation(xs).tolist() if self.recipe_dict is None else None
            self.tracker.counts["predictions"] += len(xs)
            out["predictions"] = {label: preds[i].tolist() for i, label in enumerate(self.labels)}
            if rep is not None:
                out["learned_latent_representation"] = rep
        if "goal_contexts" in context:
            gx = np.asarray(context["goal_contexts"], dtype=np.float64)
            flat = gx.reshape(-1, 3)
            with self.tracker.measure_core("predict_goals"):
                gp = self.learner.predict(flat).reshape(len(self.labels), len(gx), 3, 2)
                plans = {label: goal_plan(gp[i]) for i, label in enumerate(self.labels)}
            self.tracker.counts["predictions"] += len(flat)
            out["goal_plans"] = plans
        return out

    def update_from_evidence(self, feedback: dict[str, Any]) -> dict[str, Any]:
        """Record actual scalar environment outcome y for chosen (x, action) and update Core."""
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        audit_core_ingress(feedback, path="p18.update_from_evidence")
        x = [float(v) for v in feedback["x"]]
        action = int(feedback["action"])
        y = float(feedback["y"])
        if len(x) != 3 or action not in (0, 1):
            raise ValueError("Invalid P18 feedback row; expected 3D x, action in {0,1}, scalar y")

        diag_x = feedback.get("diagnostic_observations")
        pre_diag = None
        if diag_x is not None:
            with self.tracker.measure_instrumentation("diag_pre"):
                pre_diag = self.learner.predict(np.asarray(diag_x, dtype=np.float64))

        row = [x, action, y]
        self.history.append(row)
        self.tracker.counts["updates"] += 1

        with self.tracker.measure_core("online_update"):
            self.learner.update(self.history, cold=False)

        with self.tracker.measure_instrumentation("update_lineage"):
            post_shift = None
            if diag_x is not None and pre_diag is not None:
                post_diag = self.learner.predict(np.asarray(diag_x, dtype=np.float64))
                post_shift = float(np.mean(np.abs(post_diag - pre_diag)))

            prev = self.revision_log[-1]
            self.knowledge_revision += 1
            state_sha = self._knowledge_state_sha256()
            entry = {
                "revision": self.knowledge_revision,
                "parent_revision": prev["revision"],
                "parent_state_sha256": prev["state_sha256"],
                "state_sha256": state_sha,
                "weights_sha256": _tensor_bytes_sha256(self.learner.models),
                "trigger": "ONLINE_EVIDENCE_UPDATE",
                "trigger_observation_sha256": canonical_digest(row),
                "trigger_question_sha256": self.last_question["question_sha256"] if self.last_question else None,
                "mean_abs_prediction_shift": post_shift,
                "core_cost": self.learner.cost(),
            }
            self.revision_log.append(entry)
            self.last_question = None
            self.last_menu = None
            return entry

    def export_knowledge_revision(self) -> dict[str, Any]:
        if self.learner is None:
            raise RuntimeError("Adapter not initialized")
        return {
            "core_track": "P18_H004",
            "arm": self.arm,
            "knowledge_revision": self.knowledge_revision,
            "knowledge_state_sha256": self._knowledge_state_sha256(),
            "weights_sha256": _tensor_bytes_sha256(self.learner.models),
            "history_length": len(self.history),
            "history_sha256": canonical_digest(self.history),
            "revision_log": copy.deepcopy(self.revision_log),
            "core_cost": self.learner.cost(),
        }

    def export_provenance_trace(self) -> dict[str, Any]:
        if self.manifest is None or self.learner is None:
            raise RuntimeError("Adapter not initialized")
        q_origin = ORIGIN_CORE if self.arm in MODEL_DRIVEN_ARMS else ORIGIN_HUMAN_PRIOR
        if not self.question_trace:
            q_trace_sha = NOT_IMPLEMENTED
        else:
            q_trace_sha = canonical_digest(self.question_trace)
        rec = ProvenanceRecord(
            core_track=self.manifest.core_track,
            core_source_commit=self.manifest.core_source_commit,
            core_source_sha256=self.manifest.core_source_sha256,
            initialization_type=self.manifest.initialization_type,
            human_specified_priors=dict(self.manifest.human_specified_priors),
            external_agent_contributions=dict(self.manifest.external_agent_contributions),
            observed_history_sha256=canonical_digest(self.history),
            question_origin=q_origin,
            question_trace_sha256=q_trace_sha,
            hypothesis_origin=ORIGIN_CORE,
            competing_prediction_trace=[
                {
                    "step": q["step"],
                    "rival_models": q["rival_models"],
                    "selected": q["selected"],
                    "selected_score": q["selected_score"],
                }
                for q in self.question_trace
            ],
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
                    "trigger_question_sha256": r["trigger_question_sha256"],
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
        """Save either weights_only (partial) or adapter_full (lossless continuation) checkpoint."""
        if self.learner is None or self.manifest is None:
            raise RuntimeError("Adapter not initialized")
        if mode not in ("weights_only", "adapter_full"):
            raise ValueError(f"Unsupported P18 checkpoint mode: {mode!r}")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with self.tracker.measure_instrumentation(f"checkpoint_save_{mode}"):
            if mode == "weights_only":
                payload = {
                    "schema": "p18_h004_weights_only_v1",
                    "core_track": "P18_H004",
                    "core_source_sha256": self.manifest.core_source_sha256,
                    "arm": self.arm,
                    "recipe_dict": self.recipe_dict,
                    "models": [m.state_dict() for m in self.learner.models],
                }
            else:
                payload = {
                    "schema": "p18_h004_adapter_full_v1",
                    "core_track": "P18_H004",
                    "core_source_sha256": self.manifest.core_source_sha256,
                    "arm": self.arm,
                    "seed": self.seed,
                    "recipe_dict": self.recipe_dict,
                    "models": [m.state_dict() for m in self.learner.models],
                    "optimizers": [o.state_dict() for o in self.learner.optimizers],
                    "learner_counters": {
                        "updates": self.learner.updates,
                        "sample_steps": self.learner.sample_steps,
                        "dense_train_weight_terms": self.learner.dense_train_weight_terms,
                        "model_contexts": self.learner.model_contexts,
                        "dense_infer_weight_terms": self.learner.dense_infer_weight_terms,
                    },
                    "inquiry": None
                    if self.inquiry is None
                    else {
                        "reference_x": self.inquiry.reference_x.copy(),
                        "repeat_variance": self.inquiry.repeat_variance.copy(),
                        "direction": self.inquiry.direction.copy(),
                    },
                    "history": copy.deepcopy(self.history),
                    "initial_rows": copy.deepcopy(self.initial_rows),
                    "knowledge_revision": self.knowledge_revision,
                    "revision_log": copy.deepcopy(self.revision_log),
                    "torch_rng_state": torch.get_rng_state(),
                    "numpy_rng_state": self.rng.bit_generator.state if self.rng is not None else None,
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
        """Verify integrity SHA-256 and restore checkpoint."""
        if self.learner is None or self.manifest is None:
            raise RuntimeError("Adapter must be initialized before load_checkpoint()")
        target = Path(path)
        with self.tracker.measure_instrumentation(f"checkpoint_load_{mode}"):
            try:
                envelope = torch.load(target, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise CheckpointIntegrityError(f"Unreadable P18 checkpoint: {exc}") from exc
            if not isinstance(envelope, dict) or "payload_bytes" not in envelope or "sha256" not in envelope:
                raise CheckpointIntegrityError("Malformed P18 checkpoint envelope")
            actual_sha = hashlib.sha256(envelope["payload_bytes"]).hexdigest()
            if actual_sha != envelope["sha256"]:
                raise CheckpointIntegrityError(
                    f"P18 checkpoint SHA-256 mismatch: expected={envelope['sha256']} actual={actual_sha}"
                )
            if envelope.get("mode") != mode:
                raise CheckpointIntegrityError(
                    f"P18 checkpoint mode mismatch: expected={mode!r} actual={envelope.get('mode')!r}"
                )
            payload = torch.load(io.BytesIO(envelope["payload_bytes"]), map_location="cpu", weights_only=False)
            if payload.get("core_source_sha256") != self.manifest.core_source_sha256:
                raise CheckpointIntegrityError("P18 checkpoint core_source_sha256 mismatch")

            for m, sd in zip(self.learner.models, payload["models"], strict=True):
                m.load_state_dict(sd)

            if mode == "adapter_full":
                for o, sd in zip(self.learner.optimizers, payload["optimizers"], strict=True):
                    o.load_state_dict(sd)
                for k, v in payload["learner_counters"].items():
                    setattr(self.learner, k, int(v))
                self.history = copy.deepcopy(payload["history"])
                self.initial_rows = copy.deepcopy(payload["initial_rows"])
                self.knowledge_revision = int(payload["knowledge_revision"])
                self.revision_log = copy.deepcopy(payload["revision_log"])
                if payload["inquiry"] is not None:
                    _ensure_p18_vendor_on_path()
                    from p18_open_concept_h004.learner import Inquiry

                    inq = Inquiry.__new__(Inquiry)
                    inq.reference_x = payload["inquiry"]["reference_x"].copy()
                    inq.repeat_variance = payload["inquiry"]["repeat_variance"].copy()
                    inq.direction = payload["inquiry"]["direction"].copy()
                    self.inquiry = inq
                else:
                    self.inquiry = None
                torch.set_rng_state(payload["torch_rng_state"])
                if payload["numpy_rng_state"] is not None:
                    self.rng = np.random.default_rng()
                    self.rng.bit_generator.state = payload["numpy_rng_state"]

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
        rec["native_core_cost"] = self.learner.cost() if self.learner is not None else {}
        return rec
