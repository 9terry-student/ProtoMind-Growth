from dataclasses import replace

import numpy as np
import pytest

from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec
from mixdog_phase1_single_tool_002.core.lc_jepa import CocycleChart
from mixdog_phase1_single_tool_003.core.lc2 import (
    LC2, LC2Config, _reference_action, fit_trajectory_model, structure_outcome,
)
from mixdog_phase1_single_tool_003.eval.lc2_eval import rank_decoder
from mixdog_phase1_single_tool_003.eval.lc2_worlds import build_world_bundle, step_sow9


def test_trajectory_fit_recovers_slopes_despite_noisy_transition_inputs():
    rng = np.random.default_rng(2300002)
    g = np.array([0.8, 1.0, 1.25])
    d = np.array([0.4, -0.25, 0.1])
    actions = rng.integers(0, 3, (300, 5))
    z = np.empty((len(actions), 6))
    z[:, 0] = rng.normal(size=len(actions))
    for t, a in enumerate(actions.T):
        z[:, t+1] = g[a]*z[:, t] + d[a]
    noisy = z+rng.normal(scale=0.45, size=z.shape)
    chart = CocycleChart(np.array([-8.]*4+[8.]*4), np.zeros(4), 0, 101)
    fit = fit_trajectory_model(chart, noisy, actions, 3, LC2Config())
    np.testing.assert_allclose(fit.slopes, g, atol=0.035, rtol=0)
    fixed = fit_trajectory_model(chart, noisy, actions, 3, LC2Config(), initial=fit, fixed={0: 0.9})
    path = LC2()._path(fixed, np.array([[0., 0.], [1., 0.]]), np.zeros((2, 1), dtype=int), fit_initial=False)
    assert path[1, -1]-path[0, -1] == pytest.approx(0.9)


@pytest.mark.parametrize("delta, expected", [
    (0.00000, "STRUCTURE_WITHIN_TOLERANCE_IN_CLASS"),
    (0.00010, "STRUCTURE_INCONCLUSIVE"),
    (0.00025, "STRUCTURE_REJECTED"),
])
def test_structure_uses_both_interval_ends(delta, expected):
    label, interval = structure_outcome(delta+np.tile([-0.0001, 0.0001], 18), LC2Config())
    assert label == expected
    assert interval["lo"] < delta < interval["hi"]


def test_rank_calibration_is_monotone_gauge_invariant():
    values = np.array([-2., -1., 0., 2., 5.])
    target = np.array([1., 2., 5., 7., 11.])
    queries = np.array([-3., -1.5, 0., 2.5, 8.])
    expected = [1., 1.5, 5., 9., 11.]
    np.testing.assert_array_equal(rank_decoder(values, target)(queries), expected)
    np.testing.assert_array_equal(rank_decoder(-np.exp(values), target)(-np.exp(queries)), expected)


def test_reference_action_prefers_mean_squared_motion_over_spread_or_count():
    start = np.array([-10, 10] + [0]*8)
    displacement = np.array([0, 0] + [1]*7 + [2])
    actions = np.array([0, 0] + [1]*7 + [2])[:, None]
    assert _reference_action(np.column_stack((start, start+displacement)), actions, 3) == 2


def test_nonconverged_free_fit_still_attempts_anchored_claims_and_refit():
    cfg = LC2Config()
    cfg = replace(cfg, fit_caps=tuple((k, 1 if k == "free" else v) for k, v in cfg.fit_caps))
    batch = build_world_bundle(2300009, "SOW7_abelian_s001").train.batch
    model = LC2(cfg, fit_refit_candidate=True)
    diag = model.fit(batch)
    assert not diag.profile["free_converged"]
    assert diag.profile["anchor_converged"]
    assert all(path["points"] for path in diag.profile["paths"])
    assert diag.profile["interval_source"] == "PROFILE_ONLY"
    assert diag.status == "STRUCTURE_INCONCLUSIVE"
    assert diag.translation["anchor_converged"]
    assert diag.translation["accepted"] is not None
    assert all(c["sandwich_lo"] is None and c["sandwich_hi"] is None for c in model.coordinate_claim())
    assert {c["scope"] for c in model.coordinate_claim()} == {"conditional_on_learned_measurement"}
    assert all(c["structure_unconfirmed"] is True for c in model.coordinate_claim())
    assert diag.prediction_refit["episodes"] == round(0.8*batch.n_episodes)
    assert diag.prediction_refit["available"]
    pred = model.rollout_latent(batch.obs[:5, 0], batch.actions[:5], refit=True)
    assert np.isfinite(pred).all()


def test_unresolved_translation_widens_intervals_to_include_one_and_flags_claims():
    cfg = LC2Config()
    cfg = replace(cfg, fit_caps=tuple((k, 1 if k in ("translation", "profile") else v) for k, v in cfg.fit_caps))
    batch = build_world_bundle(2300009, "SOW1_s001").train.batch
    model = LC2(cfg)
    diag = model.fit(batch)
    assert diag.status != "STRUCTURE_REJECTED"
    assert diag.translation["anchor_converged"] is True
    assert diag.translation["fit_converged"] is False
    assert diag.translation["accepted"] is None
    claims = model.coordinate_claim()
    assert claims
    assert all(c["translation_reference_unresolved"] is True for c in claims)
    assert all(c["lo"] <= 1.0 and (c["hi"] is None or c["hi"] >= 1.0) for c in claims)
    assert [path["stop"] for path in diag.profile["paths"]] == ["NONCONVERGENCE", "NONCONVERGENCE"]
    assert not any(c["lower_censored"] or c["upper_censored"] for c in claims)


def test_rejected_translation_keeps_slope_claims_that_exclude_one():
    model = LC2()
    diag = model.fit(build_world_bundle(2300009, "SOW1_s001").train.batch)
    assert diag.translation["accepted"] is False
    claims = model.coordinate_claim()
    assert not any(c.get("translation_reference_unresolved") for c in claims)
    assert any(c["lo"] > 1.0 or (c["hi"] is not None and c["hi"] < 1.0) for c in claims)


def test_nonfinite_translation_contrast_is_unresolved_even_if_fits_converge():
    class NonfiniteTranslation(LC2):
        def _fit(self, *args, kind, **kwargs):
            fit = super()._fit(*args, kind=kind, **kwargs)
            if kind == "translation":
                self.translation_fit = fit
            return fit

        def _loss(self, fit, measured, actions):
            if fit is getattr(self, "translation_fit", None):
                return np.full(len(measured), np.nan)
            return super()._loss(fit, measured, actions)

    model = NonfiniteTranslation()
    diag = model.fit(build_world_bundle(2300009, "SOW1_s001").train.batch)
    assert diag.translation["fit_converged"] and diag.translation["anchor_converged"]
    assert diag.translation["accepted"] is None
    assert model.coordinate_claim()
    assert all(c["translation_reference_unresolved"] for c in model.coordinate_claim())


def test_sow9_transition_uses_the_adopted_amplitude():
    spec = create_world_spec("SOW-1", 2300004)
    action = int(np.flatnonzero(spec.action_perm == 5)[0])
    x = np.array([-np.pi/3, np.pi/3])
    np.testing.assert_allclose(step_sow9(spec, x, np.full(2, action)), 0.9*x + [0.3-0.45, 0.3+0.45])


@pytest.mark.parametrize("key", [
    "SOW7_abelian_s001", "SOW8_abelian_s001", "SOW6t_tanh_s001", "SOW6inc_s001",
    "SOW8i_s001", "SOW6_abelian_s008",
])
def test_new_worlds_have_distinct_rendering_and_commuting_dynamics(key):
    bundle = build_world_bundle(2300004, key)
    ds = bundle.eval_id
    u, v = ds.canonical_u[:, :-1], ds.canonical_u[:, 1:]
    observed_actions = ds.batch.actions
    if key == "SOW7_abelian_s001":
        np.testing.assert_allclose(ds.raw_s, np.exp(ds.canonical_u))
        x, y = u, v-u
    elif key == "SOW8_abelian_s001":
        np.testing.assert_array_equal(ds.raw_s, ds.canonical_u)
        assert np.min(u) > -1
        x, y = u, (v+1)/(u+1)
    elif key == "SOW8i_s001":
        np.testing.assert_array_equal(ds.raw_s, ds.canonical_u)
        assert np.min(u) < 0 < np.max(u)
        x, y = u, v/u
    elif key == "SOW6t_tanh_s001":
        np.testing.assert_allclose(ds.raw_s, np.tanh(ds.canonical_u))
        x, y = u, v-u
    elif key == "SOW6_abelian_s008":
        assert bundle.spec.obs_noise_std == 0.08
        x, y = u, v-u
    else:
        np.testing.assert_array_equal(ds.raw_s, ds.canonical_u)
        shifts = [np.median((v-u)[observed_actions == a]) for a in np.argsort(bundle.spec.action_perm)]
        assert shifts[3]/shifts[1] == pytest.approx(np.sqrt(2), rel=1e-14)
        x, y = u, v-u
    for a in np.unique(observed_actions):
        mask = observed_actions == a
        assert np.ptp(x[mask]) > 0.3
        assert np.ptp(y[mask]) < 1e-13
    assert np.ptp(y) > 0.3
