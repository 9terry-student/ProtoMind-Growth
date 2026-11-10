
"""Phase C & D: Physical-Learned Correspondence, Multi-Mechanism Classification, and v0.5 Suite Audit.

Methodological guarantees:
1. No fake NumPy fallback for WorldModel: if PyTorch or `graph_checkpoint.pt` cannot be
   loaded for a v0.5 run directory, model-based classification is NOT performed and
   is recorded as `MODEL_NOT_AVAILABLE`.
2. Data independence tracking: re-analyzing `edge_hold` (which was used in v0.5 approval)
   or `final` (used in v0.5 reporting) is explicitly labeled `EXPLORATORY_REANALYSIS`.
   Confirming a diagnostic rule requires a fresh `INDEPENDENT_DIAGNOSTIC_HOLD` stream
   collected with a disjoint seed and verified via `independent()`.
3. Physical predecessor intervention is applied ONLY to the E5 family; other environments
   (such as `E2`) are marked `NOT_APPLICABLE`.
4. Evaluator ground-truth comparisons are explicitly marked `EVALUATOR_AUDIT`.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from track_b_origin.concepts import Cell
from track_b_origin.environment import OBS
from track_b_v05.core import Edge, effect, independent, rows_for, support, validate_fit
from track_b_v05.environment import Episode, collect

from .history_diagnostic import analyze_history_artifact
from .predecessor_probe import E5_FAMILY, probe_edge_physical_interaction, probe_state_grid
from .specificity import evaluate_edge_specificity, resolve_cell_action_map

try:
    from track_b_v05.planning import Samples
except ImportError:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Samples:
        x: np.ndarray
        a: np.ndarray
        y: np.ndarray
        ids: np.ndarray
        source: np.ndarray
        target: np.ndarray
        residual: np.ndarray
        scoring_transform: np.ndarray | None = None


ALLOWED_VERDICTS = (
    "PREDICTIVE_CORRECTION_SUPPORTED",
    "ACTION_INTERACTION_SUPPORTED",
    "RESIDUAL_OR_HISTORY_EXPLANATION_SUPPORTED",
    "MIXED_EVIDENCE",
    "INSUFFICIENT_OVERLAP",
    "UNIDENTIFIED",
    "MODEL_NOT_AVAILABLE",
    "NOT_APPLICABLE",
)


def _encode_json(value) -> str:
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)

    return json.dumps(value, default=convert, allow_nan=False, indent=2)


def write_diagnostic_json(path: Path, value) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(_encode_json(value) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_independent_experience(out_dir: Path, episodes, seed: int) -> dict:
    """Archive evaluator-only fresh episodes as deterministic JSONL GZIP for P17 provenance."""
    out_dir = Path(out_dir)
    path = out_dir / "independent_diagnostic_hold.jsonl.gz"
    count = 0
    with path.open("wb") as target:
        with gzip.GzipFile(fileobj=target, mode="wb", mtime=0, filename="") as packed:
            for ep in episodes:
                for identity, history, action, observed in zip(
                    ep.ids, ep.histories(), ep.actions, ep.outcomes, strict=True
                ):
                    record = {
                        "id": identity,
                        "role": "independent_diagnostic_hold",
                        "history": history.tolist(),
                        "action": int(action),
                        "observed": observed.tolist(),
                    }
                    packed.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))
                    count += 1
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed": int(seed),
        "episode_count": len(episodes),
        "experience_count": count,
        "data_regime": "INDEPENDENT_DIAGNOSTIC_HOLD",
    }


def load_protocol() -> dict:
    path = Path(__file__).resolve().parent / "protocol.json"
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_physical_alignment(edge: Edge, eval_samples: Samples, physical_probe: dict) -> dict:
    """Compare evaluator ground-truth physical interaction delta with learned edge correction."""
    probe_status = physical_probe.get("status", "UNAVAILABLE")
    if probe_status == "NOT_APPLICABLE":
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "status": "NOT_APPLICABLE",
            "reason": physical_probe.get("reason"),
            "support_rows": 0,
            "has_physical_interaction": None,
            "physical_mean_l2": None,
            "physical_max_abs": None,
            "learned_edge_mean_l2": None,
            "direction_cosine": None,
            "dominant_axis": None,
            "dominant_axis_sign_agreement": None,
            "effect_magnitude_rmse": None,
            "effect_mae": None,
            "node_only_mse_on_pair": None,
            "with_edge_mse_on_pair": None,
        }

    u, v = int(edge.source[0]), int(edge.target[0])
    on_mask = rows_for(eval_samples.source, eval_samples.target, (u, v))
    x_on = eval_samples.x[on_mask]
    r_on = eval_samples.residual[on_mask]
    y_on = eval_samples.y[on_mask]
    node_pred_on = y_on - r_on
    edge_delta = effect(x_on, edge) if len(x_on) else np.zeros((0, OBS), dtype=np.float64)
    edge_pred_on = node_pred_on + edge_delta

    sup_mask = support(x_on, edge) if len(x_on) else np.zeros(0, dtype=bool)
    phys_deltas = physical_probe.get("physical_deltas")

    if phys_deltas is None or len(x_on) == 0:
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "status": probe_status,
            "support_rows": int(sup_mask.sum()),
            "has_physical_interaction": physical_probe.get("has_physical_interaction"),
            "physical_mean_l2": None,
            "physical_max_abs": None,
            "learned_edge_mean_l2": None,
            "direction_cosine": None,
            "dominant_axis": None,
            "dominant_axis_sign_agreement": None,
            "effect_magnitude_rmse": None,
            "effect_mae": None,
            "node_only_mse_on_pair": None,
            "with_edge_mse_on_pair": None,
        }

    phys_arr = np.asarray(phys_deltas, dtype=np.float64)
    if not sup_mask.any():
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "status": "INSUFFICIENT_SUPPORT",
            "support_rows": 0,
            "has_physical_interaction": None,
            "physical_mean_l2": None,
            "physical_max_abs": None,
            "direction_cosine": None,
            "dominant_axis": None,
            "dominant_axis_sign_agreement": None,
            "effect_magnitude_rmse": None,
            "effect_mae": None,
            "node_only_mse_on_pair": None,
            "with_edge_mse_on_pair": None,
        }
    active = sup_mask
    e_act = edge_delta[active]
    p_act = phys_arr[active]

    rmse = float(np.sqrt(np.mean(np.square(e_act - p_act))))
    mae = float(np.mean(np.abs(e_act - p_act)))

    flat_e = e_act.reshape(-1)
    flat_p = p_act.reshape(-1)
    norm_e = float(np.linalg.norm(flat_e))
    norm_p = float(np.linalg.norm(flat_p))

    if norm_e > 1e-8 and norm_p > 1e-8:
        cosine = float(np.dot(flat_e, flat_p) / (norm_e * norm_p))
    else:
        cosine = None

    dom_axis = physical_probe.get("dominant_axis")
    if dom_axis is not None:
        active_phys = np.abs(p_act[:, int(dom_axis)]) > 1e-5
        if active_phys.any():
            sign_agree = float(
                np.mean(np.sign(e_act[active_phys, int(dom_axis)]) == np.sign(p_act[active_phys, int(dom_axis)]))
            )
        else:
            sign_agree = None
    else:
        sign_agree = None

    return {
        "audit_type": "EVALUATOR_AUDIT",
        "agent_discovered_causal_knowledge": False,
        "status": "ALIGNED_EVALUATION",
        "support_rows": int(sup_mask.sum()),
        "state_bounds": {"lower": list(edge.lower), "upper": list(edge.upper)},
        "has_physical_interaction": bool(physical_probe.get("has_physical_interaction", False)),
        "physical_mean_l2": float(physical_probe.get("mean_l2_delta", 0.0)),
        "physical_max_abs": float(physical_probe.get("max_abs_delta", 0.0)),
        "learned_edge_mean_l2": float(np.mean(np.linalg.norm(e_act, axis=1))),
        "direction_cosine": cosine,
        "dominant_axis": dom_axis,
        "dominant_axis_sign_agreement": sign_agree,
        "effect_magnitude_rmse": rmse,
        "effect_mae": mae,
        "node_only_mse_on_pair": float(np.mean(np.square(y_on - node_pred_on))),
        "with_edge_mse_on_pair": float(np.mean(np.square(y_on - edge_pred_on))),
    }


def classify_relation(
    edge: Edge,
    endpoint_info: dict,
    specificity_res: dict,
    history_res: dict,
    alignment_res: dict,
    behavioral_res: dict | None = None,
    protocol: dict | None = None,
    data_regime: str = "EXPLORATORY_REANALYSIS",
) -> dict:
    """Assign separate mechanism support flags and a primary diagnostic verdict.

    Strict rules:
    - Any None required comparison statistic is NEVER treated as positive support.
    - MIXED_EVIDENCE is used ONLY when both action interaction and residual/history
      explanations are positively supported at the same time.
    - Lack of evidence or missing comparison statistics yields UNIDENTIFIED.
    - If physical alignment is NOT_APPLICABLE (e.g. E2), physical interaction claims
      are not made; only predictive/residual/specificity evidence is evaluated.
    """
    protocol = protocol or load_protocol()
    thresh = protocol["thresholds"]

    if endpoint_info.get("mapping_status") != "IDENTIFIED":
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "data_regime": data_regime,
            "verdict": "UNIDENTIFIED",
            "supported_mechanisms": [],
            "predictive_correction_supported": False,
            "action_interaction_supported": False,
            "residual_or_history_explanation_supported": False,
            "rationale": endpoint_info.get("reason") or "cell_to_action_correspondence_unidentified",
            "behavioral_impact": behavioral_res or {},
        }

    if specificity_res.get("overlap_status") == "INSUFFICIENT_OVERLAP":
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "data_regime": data_regime,
            "verdict": "INSUFFICIENT_OVERLAP",
            "supported_mechanisms": [],
            "predictive_correction_supported": False,
            "action_interaction_supported": False,
            "residual_or_history_explanation_supported": False,
            "rationale": "insufficient_common_state_support_between_on_and_off_source",
            "behavioral_impact": behavioral_res or {},
        }

    on_stats = specificity_res.get("on_source_statistics", {})
    on_gain = specificity_res.get("on_source_hold_gain")
    before = on_stats.get("before")
    se = on_stats.get("uncertainty")

    predictive_supported = bool(
        on_gain is not None
        and before is not None
        and se is not None
        and on_stats.get("rows", 0) >= thresh["min_on_source_rows"]
        and on_stats.get("episodes", 0) >= thresh["min_on_source_episodes"]
        and on_gain > max(
            thresh["min_predictive_gain"],
            thresh["min_relative_predictive_gain"] * before,
            thresh["se_multiplier"] * se,
        )
    )

    phys_applicable = alignment_res.get("status") == "ALIGNED_EVALUATION"
    has_phys = alignment_res.get("has_physical_interaction")
    phys_l2 = alignment_res.get("physical_mean_l2")
    cosine = alignment_res.get("direction_cosine")
    sign_agree = alignment_res.get("dominant_axis_sign_agreement")
    spec_gain = specificity_res.get("pair_specificity_gain")
    excess_other = specificity_res.get("excess_over_other_source_control")

    interaction_supported = bool(
        phys_applicable
        and has_phys is True
        and on_gain is not None
        and on_gain > 0.0
        and phys_l2 is not None
        and phys_l2 >= thresh["min_physical_interaction_abs"]
        and cosine is not None
        and cosine >= thresh["min_direction_cosine"]
        and sign_agree is not None
        and sign_agree >= 0.70
        and spec_gain is not None
        and spec_gain > thresh["control_margin"]
        and excess_other is not None
        and excess_other > thresh["control_margin"]
    )

    other_gain = specificity_res.get("other_source_control_gain")
    off_gain = specificity_res.get("off_source_hold_gain")
    unexplained_env_ratio = (
        history_res.get("empirical_transition_contrast", {}).get("edge_power_unexplained_by_env_ratio")
    )

    other_explains_fraction = (
        (other_gain / max(on_gain, 1e-12))
        if (on_gain is not None and on_gain > 0.0 and other_gain is not None)
        else None
    )
    off_positive_transfer = (
        (off_gain / max(on_gain, 1e-12))
        if (on_gain is not None and on_gain > 0.0 and off_gain is not None)
        else None
    )

    residual_or_history_supported = bool(
        on_gain is not None
        and on_gain > 0.0
        and (
            (other_explains_fraction is not None and other_explains_fraction >= thresh["residual_explanation_ratio_cutoff"])
            or (off_positive_transfer is not None and off_positive_transfer >= thresh["residual_explanation_ratio_cutoff"])
            or (
                unexplained_env_ratio is not None
                and unexplained_env_ratio >= 0.65
                and not interaction_supported
            )
        )
    )

    mechanisms = []
    if predictive_supported:
        mechanisms.append("PREDICTIVE_CORRECTION_SUPPORTED")
    if interaction_supported:
        mechanisms.append("ACTION_INTERACTION_SUPPORTED")
    if residual_or_history_supported:
        mechanisms.append("RESIDUAL_OR_HISTORY_EXPLANATION_SUPPORTED")

    if interaction_supported and residual_or_history_supported:
        verdict = "MIXED_EVIDENCE"
        rationale = "both_physical_interaction_and_residual_explanation_simultaneously_supported"
    elif interaction_supported:
        verdict = "ACTION_INTERACTION_SUPPORTED"
        rationale = "aligned_with_neutral_baseline_physical_effect_and_specific_over_controls"
    elif residual_or_history_supported:
        verdict = "RESIDUAL_OR_HISTORY_EXPLANATION_SUPPORTED"
        rationale = (
            "zero_physical_predecessor_interaction_vs_neutral_baseline"
            if (phys_applicable and has_phys is False)
            else "explained_by_non_source_target_residual_or_history_bias"
        )
    elif predictive_supported:
        verdict = "PREDICTIVE_CORRECTION_SUPPORTED"
        rationale = "predictive_gain_supported_without_specific_interaction_or_residual_attribution"
    else:
        verdict = "UNIDENTIFIED"
        rationale = "insufficient_or_inconclusive_statistical_evidence_for_any_mechanism"

    assert verdict in ALLOWED_VERDICTS
    return {
        "audit_type": "EVALUATOR_AUDIT",
        "data_regime": data_regime,
        "verdict": verdict,
        "supported_mechanisms": mechanisms,
        "predictive_correction_supported": predictive_supported,
        "action_interaction_supported": interaction_supported,
        "residual_or_history_explanation_supported": residual_or_history_supported,
        "physical_intervention_applicable": phys_applicable,
        "designed_physical_interaction_observed": has_phys if phys_applicable else None,
        "rationale": rationale,
        "behavioral_impact": behavioral_res or {},
    }


def audit_from_samples(
    kind: str,
    cells,
    edges,
    fit_samples: Samples,
    eval_samples: Samples,
    data_regime: str = "EXPLORATORY_REANALYSIS",
    interventions_map: dict | None = None,
    usage_map: dict | None = None,
    predictor=None,
    seed: int = 8101,
) -> tuple[dict, dict, dict]:
    """Run Diagnostics A-D on `fit_samples` and `eval_samples` with explicit `data_regime` tracking."""
    protocol = load_protocol()
    cell_map = resolve_cell_action_map(
        cells,
        samples=fit_samples,
        min_purity=protocol["thresholds"]["min_cell_action_purity"],
    )
    grid_probe = probe_state_grid(kind, seed=seed, num_states=24)

    diagnostics_list = []
    classifications_list = []

    for edge in edges:
        src_info = cell_map.get(tuple(edge.source), {"action": None, "status": "UNIDENTIFIED"})
        tgt_info = cell_map.get(tuple(edge.target), {"action": None, "status": "UNIDENTIFIED"})
        both_identified = src_info.get("status") == "IDENTIFIED" and tgt_info.get("status") == "IDENTIFIED"
        endpoint_info = {
            "source_cell": list(edge.source),
            "target_cell": list(edge.target),
            "source_action": src_info.get("action") if both_identified else None,
            "target_action": tgt_info.get("action") if both_identified else None,
            "source_cell_info": src_info,
            "target_cell_info": tgt_info,
            "mapping_status": "IDENTIFIED" if both_identified else "UNIDENTIFIED",
            "reason": None if both_identified else "ambiguous_or_missing_endpoint_cell_action",
        }

        spec = evaluate_edge_specificity(
            edge,
            fit_samples,
            eval_samples,
            min_rows=protocol["thresholds"]["min_on_source_rows"],
            min_episodes=protocol["thresholds"]["min_on_source_episodes"],
            min_overlap_rows=protocol["thresholds"]["min_off_source_overlap_rows"],
            min_overlap_episodes=protocol["thresholds"]["min_off_source_overlap_episodes"],
            min_ess=protocol["thresholds"]["min_effective_matched_sample_size"],
        )

        hist = analyze_history_artifact(
            edge,
            fit_samples,
            eval_samples,
            predictor=predictor,
            neighbor_radius=protocol["thresholds"]["history_neighbor_radius"],
        )

        u, v = int(edge.source[0]), int(edge.target[0])
        on_eval_mask = rows_for(eval_samples.source, eval_samples.target, (u, v))
        phys_probe = probe_edge_physical_interaction(
            kind,
            endpoint_info["source_action"],
            endpoint_info["target_action"],
            eval_samples.x[on_eval_mask],
            seed=seed,
        )
        align = evaluate_physical_alignment(edge, eval_samples, phys_probe)

        phys_summary = {k: v for k, v in phys_probe.items() if k != "physical_deltas"}
        behav = dict((interventions_map or {}).get(edge.token, {}))
        if usage_map and edge.token in usage_map:
            behav["planning_usage_steps"] = usage_map[edge.token]

        classification = classify_relation(
            edge,
            endpoint_info,
            spec,
            hist,
            align,
            behavioral_res=behav,
            protocol=protocol,
            data_regime=data_regime,
        )

        diag_entry = {
            "audit_type": "EVALUATOR_AUDIT",
            "data_regime": data_regime,
            "is_independent_confirmation": bool(data_regime == "INDEPENDENT_DIAGNOSTIC_HOLD"),
            "edge_id": int(edge.identity),
            "revision": int(edge.revision),
            "token": list(edge.token),
            "method": edge.method,
            "original_v05_status": edge.status,
            "original_v05_reason": edge.validation.get("reason") if isinstance(edge.validation, dict) else None,
            "endpoint_mapping": endpoint_info,
            "provenance": {
                "proposed_at": edge.proposed_at,
                "fit_ids_count": len(edge.fit_ids),
                "original_hold_ids_count": len(edge.hold_ids),
                "evaluated_sample_ids_count": int(on_eval_mask.sum()),
                "fit_ids_sample": list(edge.fit_ids[:5]),
                "hold_ids_sample": list(edge.hold_ids[:5]),
            },
            "diagnostic_A_predecessor_probe": phys_summary,
            "diagnostic_B_specificity": spec,
            "diagnostic_C_history_artifact": hist,
            "diagnostic_D_physical_alignment": align,
            "behavioral_contribution": behav,
            "diagnostic_classification": classification,
        }
        diagnostics_list.append(diag_entry)

        classifications_list.append(
            {
                "audit_type": "EVALUATOR_AUDIT",
                "data_regime": data_regime,
                "edge_id": int(edge.identity),
                "revision": int(edge.revision),
                "source_cell": list(edge.source),
                "target_cell": list(edge.target),
                "action_pair": [endpoint_info["source_action"], endpoint_info["target_action"]],
                "method": edge.method,
                "original_v05_status": edge.status,
                "new_diagnostic_verdict": classification["verdict"],
                "supported_mechanisms": classification["supported_mechanisms"],
                "rationale": classification["rationale"],
                "on_source_hold_gain": spec["on_source_hold_gain"],
                "off_source_hold_gain": spec["off_source_hold_gain"],
                "pair_specificity_gain": spec["pair_specificity_gain"],
                "other_source_control_gain": spec["other_source_control_gain"],
                "physical_direction_cosine": align["direction_cosine"],
                "physical_effect_rmse": align["effect_magnitude_rmse"],
                "fit_experience_ids": list(edge.fit_ids),
                "hold_experience_ids": list(edge.hold_ids),
            }
        )

    approved_v05 = [c for c in classifications_list if c["original_v05_status"] == "APPROVED"]
    verdict_counts_all = dict(Counter(c["new_diagnostic_verdict"] for c in classifications_list))
    verdict_counts_approved = dict(Counter(c["new_diagnostic_verdict"] for c in approved_v05))

    summary = {
        "audit_type": "EVALUATOR_AUDIT",
        "data_regime": data_regime,
        "is_independent_confirmation": bool(data_regime == "INDEPENDENT_DIAGNOSTIC_HOLD"),
        "model_status": "MODEL_LOADED",
        "kind": kind,
        "seed": seed,
        "total_evaluated_edges": len(classifications_list),
        "v05_approved_edges_count": len(approved_v05),
        "verdict_counts_all_candidates": verdict_counts_all,
        "verdict_counts_v05_approved": verdict_counts_approved,
        "designed_0_to_2_edges": [
            c for c in classifications_list if c["action_pair"] == [0, 2] and c["method"] == "interaction"
        ],
        "physical_grid_verification": grid_probe,
        "original_v05_results_preserved": True,
    }
    return (
        {"audit_type": "EVALUATOR_AUDIT", "data_regime": data_regime, "kind": kind, "seed": seed, "edges": diagnostics_list},
        {"audit_type": "EVALUATOR_AUDIT", "data_regime": data_regime, "kind": kind, "seed": seed, "classifications": classifications_list},
        summary,
    )


def _guard_output_dir(run_dir: Path | None, out_dir: Path) -> None:
    """Prevent overwriting any existing v0.5 result artifacts."""
    out_resolved = out_dir.resolve()
    if run_dir is not None and (out_resolved == run_dir.resolve() or run_dir.resolve() in out_resolved.parents):
        raise FileExistsError(f"Refusing to write diagnostic outputs into source v0.5 run directory: {run_dir}")
    protected_files = {
        "result.json",
        "functional_graph.json",
        "node_lineage.json",
        "edge_audit.json",
        "planning.json",
        "counterfactual.json",
        "experience.jsonl.gz",
        "experience_index.json",
        "checkpoint.pt",
        "graph_checkpoint.pt",
    }
    if out_resolved.exists():
        existing = {p.name for p in out_resolved.iterdir() if p.is_file()}
        overlap = protected_files.intersection(existing)
        if overlap:
            raise FileExistsError(
                f"Output directory contains protected v0.5 artifacts {sorted(overlap)}: {out_dir}"
            )


def _load_v05_run_metadata_and_model(run_dir: Path, device: str = "cpu") -> dict:
    """Load metadata and attempt to restore the exact v0.5 WorldModel and Prediction object.

    Does NOT substitute persistence or raw observations when PyTorch or `graph_checkpoint.pt`
    is unavailable; instead returns `model_available = False` with `MODEL_NOT_AVAILABLE`.
    """
    result_meta = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    lineage_data = json.loads((run_dir / "node_lineage.json").read_text(encoding="utf-8"))
    graph_data = json.loads((run_dir / "functional_graph.json").read_text(encoding="utf-8"))

    cells = tuple(
        Cell(
            int(c["cell_id"]),
            int(c["revision"]),
            int(c["action"]),
            np.asarray(c["center"], dtype=np.float32),
            float(c["radius"]),
            np.asarray(c["coefficients"], dtype=np.float64),
            tuple(c["fit_experiences"]),
        )
        for c in lineage_data["snapshots"]
    )
    edges = tuple(
        Edge(
            int(e["identity"]),
            int(e["revision"]),
            tuple(e["source"]),
            tuple(e["target"]),
            str(e["method"]),
            str(e["proposed_at"]),
            tuple(e["fit_ids"]),
            tuple(e["hold_ids"]),
            tuple(map(tuple, e["coefficients"])),
            tuple(e["lower"]),
            tuple(e["upper"]),
            float(e["score"]),
            dict(e["validation"]),
            str(e["status"]),
            tuple(e["parent"]) if e.get("parent") else None,
        )
        for e in graph_data["edges"]
        if e["method"] == "interaction"
    )

    interventions_map = {
        tuple(item["edge"]): {k: v for k, v in item.items() if k != "edge"}
        for item in graph_data.get("interventions", [])
    }
    usage_map = {tuple(item["edge"]): int(item["steps"]) for item in graph_data.get("usage", [])}

    ckpt_path = run_dir / "graph_checkpoint.pt"
    if not ckpt_path.is_file():
        return {
            "model_available": False,
            "reason": "graph_checkpoint_pt_missing",
            "result_meta": result_meta,
            "cells": cells,
            "edges": edges,
            "interventions_map": interventions_map,
            "usage_map": usage_map,
        }

    try:
        import torch
        from track_b_origin.world_model import WorldModel
        from track_b_v05.planning import Prediction
    except ImportError as exc:
        return {
            "model_available": False,
            "reason": f"pytorch_unavailable: {exc}",
            "result_meta": result_meta,
            "cells": cells,
            "edges": edges,
            "interventions_map": interventions_map,
            "usage_map": usage_map,
        }

    parts = {"edge_fit": {}, "edge_hold": {}, "final": {}}
    all_recorded_ids = []
    with gzip.open(run_dir / "experience.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            all_recorded_ids.append(row["id"])
            if row["role"] in parts:
                ep_id = row["id"].rsplit("/", 1)[0]
                parts[row["role"]].setdefault(ep_id, []).append(row)

    episodes = {
        role: tuple(
            Episode(
                ep_id,
                np.asarray(rows[0]["history"], dtype=np.float32),
                np.array([r["action"] for r in rows], dtype=int),
                np.array([r["observed"] for r in rows], dtype=np.float32),
            )
            for ep_id, rows in ep_map.items()
        )
        for role, ep_map in parts.items()
    }

    checkpoint_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if checkpoint_blob.get("schema") != 1 or "state" not in checkpoint_blob:
        raise ValueError("Incompatible v0.5 graph checkpoint schema")
    payload = checkpoint_blob["state"]
    model = WorldModel(device)
    model.restore(payload["model"])
    predictor = Prediction(model, cells)
    samples = {role: predictor.samples(eps) for role, eps in episodes.items()}

    # Collect a fresh, independent diagnostic hold stream with a disjoint seed
    kind = str(result_meta["kind"])
    seed = int(result_meta["seeds"][1])
    indep_seed = seed + 500_000
    indep_episodes = tuple(collect(kind, indep_seed, f"diagnostic_independent_hold/{kind}/{indep_seed}", 96))
    indep_ids = tuple(i for ep in indep_episodes for i in ep.ids)
    independent(tuple(all_recorded_ids), indep_ids)
    samples["independent_diagnostic_hold"] = predictor.samples(indep_episodes)

    return {
        "model_available": True,
        "reason": None,
        "result_meta": result_meta,
        "cells": cells,
        "edges": edges,
        "samples": samples,
        "independent_episodes": indep_episodes,
        "independent_seed": indep_seed,
        "interventions_map": interventions_map,
        "usage_map": usage_map,
        "predictor": predictor,
    }


def audit_v05_run(run_dir: Path, out_dir: Path, device: str = "cpu") -> dict:
    """Audit a single v0.5 run folder without modifying it.

    If PyTorch or `graph_checkpoint.pt` is unavailable, records `MODEL_NOT_AVAILABLE`
    for model-dependent edge classification while still running the pure-NumPy
    environment grid verification (for E5 family).
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    _guard_output_dir(run_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_v05_run_metadata_and_model(run_dir, device=device)
    meta = loaded["result_meta"]
    kind = str(meta["kind"])
    seed = int(meta["seeds"][1])
    edges = loaded["edges"]
    cells = loaded["cells"]

    v05_preserved = {
        "run_folder": run_dir.name,
        "seeds": meta.get("seeds"),
        "node_mse": meta.get("node_mse"),
        "graph_mse": meta.get("graph_mse"),
        "order_mse": meta.get("order_mse"),
        "planning_node": meta.get("planning", {}).get("node"),
        "planning_graph": meta.get("planning", {}).get("graph"),
        "planning_disabled": meta.get("planning", {}).get("disabled"),
        "planning_matched_noncell": meta.get("planning", {}).get("matched_noncell"),
        "edge_only_ablation_arms": {
            k: v for k, v in meta.get("planning", {}).items() if k.startswith("mask:")
        },
    }

    if not loaded["model_available"]:
        cell_map = resolve_cell_action_map(cells, samples=None)
        grid_probe = probe_state_grid(kind, seed=seed, num_states=24)
        classifications_list = []
        diagnostics_list = []
        for edge in edges:
            src_info = cell_map.get(tuple(edge.source), {"action": None, "status": "UNIDENTIFIED"})
            tgt_info = cell_map.get(tuple(edge.target), {"action": None, "status": "UNIDENTIFIED"})
            classifications_list.append(
                {
                    "audit_type": "EVALUATOR_AUDIT",
                    "model_status": "MODEL_NOT_AVAILABLE",
                    "reason": loaded["reason"],
                    "edge_id": int(edge.identity),
                    "revision": int(edge.revision),
                    "source_cell": list(edge.source),
                    "target_cell": list(edge.target),
                    "declared_action_pair": [src_info.get("action"), tgt_info.get("action")],
                    "method": edge.method,
                    "original_v05_status": edge.status,
                    "new_diagnostic_verdict": "MODEL_NOT_AVAILABLE",
                    "supported_mechanisms": [],
                    "fit_experience_ids": list(edge.fit_ids),
                    "hold_experience_ids": list(edge.hold_ids),
                }
            )
            diagnostics_list.append(
                {
                    "audit_type": "EVALUATOR_AUDIT",
                    "model_status": "MODEL_NOT_AVAILABLE",
                    "reason": loaded["reason"],
                    "edge_id": int(edge.identity),
                    "revision": int(edge.revision),
                    "original_v05_status": edge.status,
                    "diagnostic_classification": {
                        "verdict": "MODEL_NOT_AVAILABLE",
                        "supported_mechanisms": [],
                        "rationale": loaded["reason"],
                    },
                }
            )

        approved_v05 = [c for c in classifications_list if c["original_v05_status"] == "APPROVED"]
        summary = {
            "audit_type": "EVALUATOR_AUDIT",
            "model_status": "MODEL_NOT_AVAILABLE",
            "reason": loaded["reason"],
            "kind": kind,
            "seed": seed,
            "total_evaluated_edges": len(classifications_list),
            "v05_approved_edges_count": len(approved_v05),
            "verdict_counts_all_candidates": {"MODEL_NOT_AVAILABLE": len(classifications_list)},
            "verdict_counts_v05_approved": {"MODEL_NOT_AVAILABLE": len(approved_v05)},
            "designed_0_to_2_edges": [
                c for c in classifications_list if c["declared_action_pair"] == [0, 2]
            ],
            "physical_grid_verification": grid_probe,
            "v05_preserved_metrics": v05_preserved,
            "original_v05_results_preserved": True,
        }
        write_diagnostic_json(
            out_dir / "interaction_diagnostics.json",
            {"model_status": "MODEL_NOT_AVAILABLE", "kind": kind, "seed": seed, "edges": diagnostics_list},
        )
        write_diagnostic_json(
            out_dir / "relation_classification.json",
            {"model_status": "MODEL_NOT_AVAILABLE", "kind": kind, "seed": seed, "classifications": classifications_list},
        )
        write_diagnostic_json(out_dir / "diagnostic_summary.json", summary)
        return summary

    samples = loaded["samples"]
    independent_provenance = save_independent_experience(
        out_dir, loaded["independent_episodes"], loaded["independent_seed"]
    )
    # 1. Exploratory reanalysis on the original v0.5 `edge_hold` partition
    exp_diag, exp_cls, exp_summary = audit_from_samples(
        kind=kind,
        cells=cells,
        edges=edges,
        fit_samples=samples["edge_fit"],
        eval_samples=samples["edge_hold"],
        data_regime="EXPLORATORY_REANALYSIS",
        interventions_map=loaded["interventions_map"],
        usage_map=loaded["usage_map"],
        predictor=loaded["predictor"],
        seed=seed,
    )

    # 2. Confirmatory evaluation on the fresh `independent_diagnostic_hold` partition
    ind_diag, ind_cls, ind_summary = audit_from_samples(
        kind=kind,
        cells=cells,
        edges=edges,
        fit_samples=samples["edge_fit"],
        eval_samples=samples["independent_diagnostic_hold"],
        data_regime="INDEPENDENT_DIAGNOSTIC_HOLD",
        interventions_map=loaded["interventions_map"],
        usage_map=loaded["usage_map"],
        predictor=loaded["predictor"],
        seed=seed + 500_000,
    )

    combined_diag = {
        "audit_type": "EVALUATOR_AUDIT",
        "model_status": "MODEL_LOADED",
        "kind": kind,
        "seed": seed,
        "independent_diagnostic_hold": ind_diag,
        "exploratory_reanalysis_on_v05_edge_hold": exp_diag,
    }
    combined_cls = {
        "audit_type": "EVALUATOR_AUDIT",
        "model_status": "MODEL_LOADED",
        "kind": kind,
        "seed": seed,
        "classifications": ind_cls["classifications"],
        "exploratory_edge_hold_classifications": exp_cls["classifications"],
    }
    ind_summary["independent_experience_provenance"] = independent_provenance
    ind_summary["exploratory_edge_hold_verdict_counts_v05_approved"] = exp_summary["verdict_counts_v05_approved"]
    ind_summary["v05_preserved_metrics"] = v05_preserved

    write_diagnostic_json(out_dir / "interaction_diagnostics.json", combined_diag)
    write_diagnostic_json(out_dir / "relation_classification.json", combined_cls)
    write_diagnostic_json(out_dir / "diagnostic_summary.json", ind_summary)
    return ind_summary


def compare_with_v05_reference(suite_dir: Path, out_dir: Path, device: str = "cpu") -> dict:
    """Audit all v0.5 runs in suite_dir and compare against the v0.5 reference baseline (E5 29, E5-Null 27)."""
    suite_dir = Path(suite_dir)
    out_dir = Path(out_dir)
    _guard_output_dir(suite_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol = load_protocol()
    ref_summary = protocol["v05_reference_summary"]

    run_summaries = {}
    all_diagnostics = {}
    all_classifications = {}
    by_env_approved_verdicts = {"E2": Counter(), "E5": Counter(), "E5-Null": Counter()}
    by_env_approved_counts = Counter()
    e5_designed_0_to_2_results = []

    for sub in sorted(suite_dir.iterdir()):
        if not sub.is_dir() or not (sub / "result.json").is_file():
            continue
        run_out = out_dir / sub.name
        summary = audit_v05_run(sub, run_out, device=device)
        run_summaries[sub.name] = summary
        all_diagnostics[sub.name] = json.loads((run_out / "interaction_diagnostics.json").read_text(encoding="utf-8"))
        all_classifications[sub.name] = json.loads((run_out / "relation_classification.json").read_text(encoding="utf-8"))

        kind = summary["kind"]
        by_env_approved_counts[kind] += summary["v05_approved_edges_count"]
        for verdict, cnt in summary["verdict_counts_v05_approved"].items():
            by_env_approved_verdicts.setdefault(kind, Counter())[verdict] += cnt
        if kind == "E5":
            for item in summary["designed_0_to_2_edges"]:
                e5_designed_0_to_2_results.append({"run": sub.name, **item})

    suite_summary = {
        "audit_type": "EVALUATOR_AUDIT",
        "suite_directory": str(suite_dir),
        "runs_audited": len(run_summaries),
        "v05_reference_targets": ref_summary,
        "observed_v05_approved_counts_by_env": dict(by_env_approved_counts),
        "new_verdict_breakdown_of_v05_approved_by_env": {
            k: dict(v) for k, v in by_env_approved_verdicts.items()
        },
        "e5_designed_0_to_2_across_seeds": e5_designed_0_to_2_results,
        "per_run_summaries": run_summaries,
        "original_v05_results_preserved": True,
    }

    write_diagnostic_json(out_dir / "interaction_diagnostics.json", {"runs": all_diagnostics})
    write_diagnostic_json(out_dir / "relation_classification.json", {"runs": all_classifications})
    write_diagnostic_json(out_dir / "diagnostic_summary.json", suite_summary)
    return suite_summary

