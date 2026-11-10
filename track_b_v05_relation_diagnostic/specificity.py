
"""Phase B: On-Source / Off-Source Specificity and Functional Cell-Action Mapping.

Guarantees:
- Never assumes cell_id == action_id.
- Requires actual routed samples (`routed_rows >= min_routed_rows`) to confirm
  Cell-Action correspondence; otherwise returns `status = "UNIDENTIFIED"`.
- Evaluates state-space support overlap and holds verdict as `INSUFFICIENT_OVERLAP`
  when common support is absent or below sample/episode thresholds.
"""
from math import sqrt
import numpy as np

from track_b_origin.environment import OBS
from track_b_v05.core import (
    Edge,
    effect,
    features,
    fit_coefficients,
    independent,
    rows_for,
    support,
    validate_fit,
)


def resolve_cell_action_map(
    cells_or_snapshots,
    samples=None,
    min_purity: float = 0.98,
    min_routed_rows: int = 1,
) -> dict:
    """Verify functional correspondence between (cell_id, revision) and environment action ID.

    Requires empirical routing observations (`samples` with `routed_rows >= min_routed_rows`).
    Without routed observations, marks correspondence as `UNIDENTIFIED`.
    """
    mapping = {}
    for item in cells_or_snapshots:
        if hasattr(item, "identity") and hasattr(item, "revision") and hasattr(item, "action"):
            cid, rev, declared_action = int(item.identity), int(item.revision), int(item.action)
        elif isinstance(item, dict):
            cid = int(item.get("cell_id", item.get("identity", -1)))
            rev = int(item.get("revision", 1))
            declared_action = item.get("action", None)
            if declared_action is not None:
                declared_action = int(declared_action)
        else:
            continue

        if cid < 0 or declared_action is None:
            mapping[(cid, rev)] = {
                "cell": (cid, rev),
                "action": None,
                "declared_action": declared_action,
                "routed_rows": 0,
                "status": "UNIDENTIFIED",
                "reason": "missing_action_metadata",
            }
            continue

        if samples is None or not hasattr(samples, "target") or not hasattr(samples, "a"):
            mapping[(cid, rev)] = {
                "cell": (cid, rev),
                "action": None,
                "declared_action": declared_action,
                "routed_rows": 0,
                "status": "UNIDENTIFIED",
                "reason": "no_routed_samples_to_verify_cell_action",
            }
            continue

        mask = samples.target == cid
        routed_rows = int(mask.sum())
        if routed_rows < min_routed_rows:
            mapping[(cid, rev)] = {
                "cell": (cid, rev),
                "action": None,
                "declared_action": declared_action,
                "routed_rows": routed_rows,
                "status": "UNIDENTIFIED",
                "reason": "insufficient_routed_samples_for_cell",
            }
            continue

        observed_actions = samples.a[mask]
        purity = float(np.mean(observed_actions == declared_action))
        if purity < min_purity:
            mapping[(cid, rev)] = {
                "cell": (cid, rev),
                "action": None,
                "declared_action": declared_action,
                "action_purity": purity,
                "routed_rows": routed_rows,
                "status": "UNIDENTIFIED",
                "reason": "impure_action_routing",
            }
        else:
            mapping[(cid, rev)] = {
                "cell": (cid, rev),
                "action": declared_action,
                "declared_action": declared_action,
                "action_purity": purity,
                "routed_rows": routed_rows,
                "status": "IDENTIFIED",
                "cell_id_equals_action_id": bool(cid == declared_action),
            }
    return mapping


def compute_support_overlap(x_on: np.ndarray, x_off: np.ndarray, edge: Edge) -> dict:
    in_sup_on = support(x_on, edge) if len(x_on) else np.zeros(0, dtype=bool)
    in_sup_off = support(x_off, edge) if len(x_off) else np.zeros(0, dtype=bool)
    n_on_sup = int(in_sup_on.sum())
    n_off_sup = int(in_sup_off.sum())

    if n_on_sup == 0 or n_off_sup == 0:
        return {
            "n_on_total": len(x_on),
            "n_off_total": len(x_off),
            "n_on_in_support": n_on_sup,
            "n_off_in_support": n_off_sup,
            "off_in_support_ratio": float(n_off_sup / len(x_off)) if len(x_off) else 0.0,
            "coordinate_box_overlap": 0.0,
            "effective_matched_sample_size": 0.0,
            "median_nn_distance": None,
            "matching_weights": np.zeros(len(x_off), dtype=np.float64),
        }

    obs_on = x_on[in_sup_on, :OBS].astype(np.float64)
    obs_off = x_off[in_sup_off, :OBS].astype(np.float64)

    on_min, on_max = obs_on.min(axis=0), obs_on.max(axis=0)
    off_min, off_max = obs_off.min(axis=0), obs_off.max(axis=0)
    inter = np.maximum(0.0, np.minimum(on_max, off_max) - np.maximum(on_min, off_min))
    union = np.maximum(on_max, off_max) - np.minimum(on_min, off_min) + 1e-12
    box_overlap = float(np.mean(inter / union))

    diffs = obs_off[:, None, :] - obs_on[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    nn_dists = dists.min(axis=1)
    median_nn = float(np.median(nn_dists))

    scale = max(float(np.std(obs_on)), 0.25)
    bandwidth = scale * np.sqrt(OBS) * 0.55
    kernel = np.exp(-0.5 * (dists / max(bandwidth, 1e-6)) ** 2).mean(axis=1)

    on_pair_dists = np.linalg.norm(obs_on[:, None, :] - obs_on[None, :, :], axis=-1)
    cutoff = max(1.25 * float(np.percentile(on_pair_dists, 75)), 0.35)
    kernel = np.where(nn_dists <= cutoff, kernel, 0.0)

    w_sum = float(kernel.sum())
    if w_sum > 1e-12:
        norm_w = kernel / w_sum
        ess = float(1.0 / np.sum(norm_w ** 2))
    else:
        norm_w = np.zeros_like(kernel)
        ess = 0.0

    full_weights = np.zeros(len(x_off), dtype=np.float64)
    full_weights[in_sup_off] = norm_w

    return {
        "n_on_total": len(x_on),
        "n_off_total": len(x_off),
        "n_on_in_support": n_on_sup,
        "n_off_in_support": n_off_sup,
        "off_in_support_ratio": float(n_off_sup / len(x_off)),
        "coordinate_box_overlap": box_overlap,
        "effective_matched_sample_size": ess,
        "median_nn_distance": median_nn,
        "matching_weights": full_weights,
    }


def _weighted_gain_stats(prediction: np.ndarray, residual: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> dict:
    if len(ids) == 0 or float(weights.sum()) <= 1e-12:
        return {"before": None, "after": None, "gain": None, "uncertainty": None, "effective_episodes": 0.0}
    w = weights / float(weights.sum())
    before_row = np.square(residual).mean(axis=1)
    after_row = np.square(residual - prediction).mean(axis=1)
    gain_row = before_row - after_row

    episodes = np.array([i.rsplit("/", 1)[0] for i in ids])
    unique_eps = np.unique(episodes)
    ep_weights, ep_gains = [], []
    for ep in unique_eps:
        mask = episodes == ep
        w_ep = float(w[mask].sum())
        if w_ep > 1e-12:
            ep_weights.append(w_ep)
            ep_gains.append(float(np.sum(w[mask] * gain_row[mask]) / w_ep))
    ep_weights_arr = np.asarray(ep_weights, dtype=np.float64)
    ep_gains_arr = np.asarray(ep_gains, dtype=np.float64)
    eff_eps = float(1.0 / np.sum(ep_weights_arr ** 2)) if len(ep_weights_arr) else 0.0
    mean_gain = float(np.sum(w * gain_row))
    if len(ep_gains_arr) > 1 and eff_eps > 1.0:
        var = float(np.sum(ep_weights_arr * (ep_gains_arr - mean_gain) ** 2))
        se = sqrt(max(var, 0.0) / max(eff_eps, 1.0))
    else:
        se = None
    return {
        "before": float(np.sum(w * before_row)),
        "after": float(np.sum(w * after_row)),
        "gain": mean_gain,
        "uncertainty": se,
        "effective_episodes": eff_eps,
        "active_episodes": len(ep_weights_arr),
    }


def evaluate_edge_specificity(
    edge: Edge,
    fit_samples,
    hold_samples,
    min_rows: int = 16,
    min_episodes: int = 8,
    min_overlap_rows: int = 12,
    min_overlap_episodes: int = 6,
    min_ess: float = 8.0,
) -> dict:
    independent(fit_samples.ids, hold_samples.ids)
    u, v = int(edge.source[0]), int(edge.target[0])

    on_hold_mask = rows_for(hold_samples.source, hold_samples.target, (u, v))
    off_hold_mask = (hold_samples.source != u) & (hold_samples.source >= 0) & (hold_samples.target == v)

    x_on, r_on, ids_on = hold_samples.x[on_hold_mask], hold_samples.residual[on_hold_mask], hold_samples.ids[on_hold_mask]
    x_off, r_off, ids_off = hold_samples.x[off_hold_mask], hold_samples.residual[off_hold_mask], hold_samples.ids[off_hold_mask]

    if set(ids_on).intersection(set(ids_off)):
        raise ValueError("On-source and off-source hold sample IDs must be strictly disjoint")

    pred_on = effect(x_on, edge) if len(x_on) else np.zeros_like(r_on)
    on_stats = validate_fit(pred_on, r_on, ids_on)

    pred_off = effect(x_off, edge) if len(x_off) else np.zeros_like(r_off)
    off_raw_stats = validate_fit(pred_off, r_off, ids_off)

    overlap = compute_support_overlap(x_on, x_off, edge)
    weights = overlap.pop("matching_weights")

    in_sup_off = support(x_off, edge) if len(x_off) else np.zeros(0, dtype=bool)
    off_sup_stats = validate_fit(pred_off[in_sup_off], r_off[in_sup_off], ids_off[in_sup_off])
    off_matched_stats = _weighted_gain_stats(pred_off, r_off, ids_off, weights)

    off_fit_mask = (fit_samples.source != u) & (fit_samples.source >= 0) & (fit_samples.target == v)
    off_fit_in_sup = off_fit_mask.copy()
    if off_fit_mask.any():
        sup_mask = support(fit_samples.x[off_fit_mask], edge)
        if int(sup_mask.sum()) >= min_overlap_rows:
            idx = np.flatnonzero(off_fit_mask)[sup_mask]
            off_fit_in_sup = np.zeros_like(off_fit_mask)
            off_fit_in_sup[idx] = True

    if int(off_fit_in_sup.sum()) >= 8 and len(x_on) > 0:
        other_coef = fit_coefficients(fit_samples.x[off_fit_in_sup], fit_samples.residual[off_fit_in_sup])
        other_pred_on = (features(x_on) @ other_coef) * support(x_on, edge)[:, None]
        other_ctrl_stats = validate_fit(other_pred_on, r_on, ids_on)
        other_source_control_gain = other_ctrl_stats["gain"]
    else:
        other_ctrl_stats = {"rows": int(off_fit_in_sup.sum()), "gain": None}
        other_source_control_gain = None

    sufficient_on = (
        on_stats["rows"] >= min_rows
        and on_stats["episodes"] >= min_episodes
        and overlap["n_on_in_support"] >= min_rows
    )
    sufficient_off = (
        overlap["n_off_in_support"] >= min_overlap_rows
        and off_sup_stats["episodes"] >= min_overlap_episodes
        and overlap["effective_matched_sample_size"] >= min_ess
        and overlap["coordinate_box_overlap"] >= 0.15
    )

    overlap_status = "SUFFICIENT_OVERLAP" if (sufficient_on and sufficient_off) else "INSUFFICIENT_OVERLAP"
    on_gain = on_stats["gain"]
    off_gain_matched = off_matched_stats["gain"]
    off_gain_support = off_sup_stats["gain"]

    pair_specificity_gain = (
        float(on_gain - off_gain_matched)
        if (overlap_status == "SUFFICIENT_OVERLAP" and on_gain is not None and off_gain_matched is not None)
        else None
    )
    raw_specificity_gain = (
        float(on_gain - off_gain_support)
        if (on_gain is not None and off_gain_support is not None)
        else None
    )
    excess_over_other_source = (
        float(on_gain - other_source_control_gain)
        if (overlap_status == "SUFFICIENT_OVERLAP" and on_gain is not None and other_source_control_gain is not None)
        else None
    )

    return {
        "edge": edge.token,
        "source_cell": edge.source,
        "target_cell": edge.target,
        "overlap_status": overlap_status,
        "on_source_hold_gain": on_gain,
        "off_source_hold_gain": off_gain_matched if overlap_status == "SUFFICIENT_OVERLAP" else None,
        "off_source_support_unweighted_gain": off_gain_support,
        "off_source_all_raw_gain": off_raw_stats["gain"],
        "pair_specificity_gain": pair_specificity_gain,
        "raw_pair_specificity_gain": raw_specificity_gain,
        "other_source_control_gain": other_source_control_gain,
        "excess_over_other_source_control": excess_over_other_source,
        "support_overlap": overlap,
        "effective_episode_count": {
            "on_source_episodes": on_stats["episodes"],
            "off_source_support_episodes": off_sup_stats["episodes"],
            "off_source_effective_matched_episodes": off_matched_stats["effective_episodes"],
        },
        "on_source_statistics": on_stats,
        "off_source_support_statistics": off_sup_stats,
        "off_source_matched_statistics": off_matched_stats,
        "other_source_control_statistics": other_ctrl_stats,
        "sample_ids": {
            "on_source_hold_ids": list(ids_on),
            "off_source_support_hold_ids": list(ids_off[in_sup_off]),
        },
    }

