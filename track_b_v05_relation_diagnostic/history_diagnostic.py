
"""Phase C: History Artifact and Empirical Transition Residual Decomposition.

Analyzes:
1. Actual state-conditioned environment transition changes (y - x[:, :OBS])
2. Observational contrast between reachable episodes with matched current states
3. Diagnostic sensitivity analysis under synthetic history-tail replacement
4. OOD stress test under zero-masked past history slots.

Methodological constraints:
- Combining a current state s_t from one transition with a past history tail from
  another transition does NOT guarantee physical reachability in the environment.
- Neither synthetic history replacement nor zero-masking is treated as causal
  evidence; both are explicitly recorded as diagnostic sensitivity / OOD analyses.
"""
import numpy as np

from track_b_origin.environment import OBS
from track_b_v05.core import Edge, effect, features, fit_coefficients, rows_for, support


def analyze_history_artifact(
    edge: Edge,
    fit_samples,
    hold_samples,
    predictor=None,
    neighbor_radius: float = 0.45,
) -> dict:
    """Decompose edge residual correction into empirical transition contrast and history sensitivity."""
    u, v = int(edge.source[0]), int(edge.target[0])

    on_fit = rows_for(fit_samples.source, fit_samples.target, (u, v))
    off_fit = (fit_samples.source != u) & (fit_samples.source >= 0) & (fit_samples.target == v)

    on_hold = rows_for(hold_samples.source, hold_samples.target, (u, v))
    off_hold = (hold_samples.source != u) & (hold_samples.source >= 0) & (hold_samples.target == v)

    x_on_h = hold_samples.x[on_hold]
    y_on_h = hold_samples.y[on_hold]
    r_on_h = hold_samples.residual[on_hold]
    model_pred_on_h = y_on_h - r_on_h
    edge_corr_on_h = effect(x_on_h, edge) if len(x_on_h) else np.zeros_like(r_on_h)

    # 1. Empirical environment transition model: delta_y = y - x[:, :OBS]
    emp_transition_diff_l2 = None
    emp_vs_edge_cosine = None
    residual_vs_emp_ratio = None

    if int(on_fit.sum()) >= 8 and int(off_fit.sum()) >= 8 and len(x_on_h) > 0:
        dy_on_fit = fit_samples.y[on_fit] - fit_samples.x[on_fit, :OBS]
        dy_off_fit = fit_samples.y[off_fit] - fit_samples.x[off_fit, :OBS]

        coef_dy_on = fit_coefficients(fit_samples.x[on_fit], dy_on_fit)
        coef_dy_off = fit_coefficients(fit_samples.x[off_fit], dy_off_fit)

        sup_h = support(x_on_h, edge)[:, None]
        phi_h = features(x_on_h)
        pred_dy_on = (phi_h @ coef_dy_on) * sup_h
        pred_dy_off = (phi_h @ coef_dy_off) * sup_h

        emp_diff = pred_dy_on - pred_dy_off
        emp_transition_diff_l2 = float(np.mean(np.linalg.norm(emp_diff, axis=1)))

        flat_emp = emp_diff.reshape(-1)
        flat_edge = edge_corr_on_h.reshape(-1)
        norm_emp = float(np.linalg.norm(flat_emp))
        norm_edge = float(np.linalg.norm(flat_edge))
        if norm_emp > 1e-8 and norm_edge > 1e-8:
            emp_vs_edge_cosine = float(np.dot(flat_emp, flat_edge) / (norm_emp * norm_edge))

        unexplained_by_env = float(np.mean(np.square(edge_corr_on_h - emp_diff)))
        total_edge_power = max(float(np.mean(np.square(edge_corr_on_h))), 1e-12)
        residual_vs_emp_ratio = float(min(1.0, unexplained_by_env / total_edge_power))

    # 2. Observational comparison of actual reached transitions with nearby current states
    x_off_h = hold_samples.x[off_hold]
    y_off_h = hold_samples.y[off_hold]
    r_off_h = hold_samples.residual[off_hold]
    model_pred_off_h = y_off_h - r_off_h

    matched_pairs = []
    swapped_histories = []
    if len(x_on_h) > 0 and len(x_off_h) > 0:
        dists = np.linalg.norm(x_on_h[:, None, :OBS] - x_off_h[None, :, :OBS], axis=-1)
        for i in range(len(x_on_h)):
            j = int(np.argmin(dists[i]))
            dist = float(dists[i, j])
            if dist <= neighbor_radius:
                matched_pairs.append((i, j, dist))
                hybrid = x_on_h[i].copy()
                hybrid[OBS:] = x_off_h[j, OBS:]
                swapped_histories.append(hybrid)

    observed_nearest_state_contrast = {
        "analysis_type": "observational_matched_state_contrast",
        "is_observed_in_episodes": True,
        "used_as_causal_evidence": False,
        "neighbor_radius": neighbor_radius,
        "matched_pair_count": len(matched_pairs),
        "mean_state_match_distance": float(np.mean([d for _, _, d in matched_pairs])) if matched_pairs else None,
        "matched_env_outcome_diff_mse": None,
        "matched_model_prediction_diff_mse": None,
        "matched_residual_diff_mse": None,
    }

    # 3. Synthetic history-tail replacement (sensitivity analysis only; reachability not guaranteed)
    synthetic_history_swap = {
        "analysis_type": "diagnostic_sensitivity_analysis",
        "method": "synthetic_current_state_with_other_episode_history_tail",
        "is_guaranteed_reachable": False,
        "used_as_causal_evidence": False,
        "evaluated_rows": len(swapped_histories),
        "history_swap_model_sensitivity_mse": None,
    }

    if matched_pairs:
        idx_on = [i for i, _, _ in matched_pairs]
        idx_off = [j for _, j, _ in matched_pairs]
        dy_on_m = y_on_h[idx_on] - x_on_h[idx_on, :OBS]
        dy_off_m = y_off_h[idx_off] - x_off_h[idx_off, :OBS]
        dm_on_m = model_pred_on_h[idx_on] - x_on_h[idx_on, :OBS]
        dm_off_m = model_pred_off_h[idx_off] - x_off_h[idx_off, :OBS]
        dr_on_m = r_on_h[idx_on]
        dr_off_m = r_off_h[idx_off]

        observed_nearest_state_contrast["matched_env_outcome_diff_mse"] = float(
            np.mean(np.square(dy_on_m - dy_off_m))
        )
        observed_nearest_state_contrast["matched_model_prediction_diff_mse"] = float(
            np.mean(np.square(dm_on_m - dm_off_m))
        )
        observed_nearest_state_contrast["matched_residual_diff_mse"] = float(
            np.mean(np.square(dr_on_m - dr_off_m))
        )

        if predictor is not None and hasattr(predictor, "nodes"):
            swapped_arr = np.stack(swapped_histories, axis=0)
            actions_arr = hold_samples.a[on_hold][idx_on]
            _, swapped_means, _ = predictor.nodes(swapped_arr, actions_arr)
            orig_means = model_pred_on_h[idx_on]
            synthetic_history_swap["history_swap_model_sensitivity_mse"] = float(
                np.mean(np.square(orig_means - swapped_means))
            )

    # 4. OOD Zero-History Stress Test (strictly non-causal)
    ood_stress = {
        "analysis_type": "ood_stress_test",
        "method": "zero_masked_past_history_slots",
        "is_guaranteed_reachable": False,
        "is_ood_stress_test": True,
        "used_as_causal_evidence": False,
        "zero_history_model_shift_mse": None,
    }
    if predictor is not None and hasattr(predictor, "nodes") and len(x_on_h) > 0:
        zero_hx = x_on_h.copy()
        zero_hx[:, OBS:] = 0.0
        actions_on = hold_samples.a[on_hold]
        _, blind_means, _ = predictor.nodes(zero_hx, actions_on)
        ood_stress["zero_history_model_shift_mse"] = float(np.mean(np.square(model_pred_on_h - blind_means)))

    return {
        "edge": edge.token,
        "empirical_transition_contrast": {
            "source_specific_env_delta_l2": emp_transition_diff_l2,
            "edge_vs_empirical_env_cosine": emp_vs_edge_cosine,
            "edge_power_unexplained_by_env_ratio": residual_vs_emp_ratio,
        },
        "observed_nearest_state_contrast": observed_nearest_state_contrast,
        "synthetic_history_swap_sensitivity": synthetic_history_swap,
        "ood_zero_history_stress_test": ood_stress,
    }

