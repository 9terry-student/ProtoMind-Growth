from itertools import product

import numpy as np

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool_003.eval.k1_dynamics_transfer import (
    ABLATED, CORRECT, RANDOM, WRONG, fit_dpr, kill_test,
)


def test_dpr_uses_only_lagged_rows_and_deploys_one_intercept():
    actions = np.array(list(product(range(3), repeat=3)))
    g = np.array([1., 0.5, 1.5])
    d = np.array([1., 0., 0.25])
    z = np.empty((len(actions), 4))
    z[:, 0] = np.linspace(-2, 2, len(actions))
    for t, a in enumerate(actions.T):
        z[:, t + 1] = g[a] * z[:, t] + d[a]
    obs = z.copy()
    obs[:, 0] = 100 + np.arange(len(actions))**2
    obs[:, 1:] += np.array([-2., 2., 3.])[actions]
    model = fit_dpr(EpisodeBatch(obs[..., None], actions, 3), g, d)

    x0 = np.array([[3.], [4.]])
    query = np.array([[1, 0], [1, 0]])
    np.testing.assert_allclose(model.encode(x0), [2., 3.])
    np.testing.assert_allclose(model.rollout_latent(x0, query), [2., 2.5])
    np.testing.assert_allclose(model.rollout_latent(x0, query, ablate_initial=True), [1., 1.])
    assert model.residual_target_ratio > 0


def test_common_fixed_point_is_diagnostic_not_an_abstention():
    actions = np.array(list(product(range(2), repeat=3)))
    g = np.array([0.5, 1.5])
    d = 1 - g
    obs = np.c_[np.full(len(actions), 2.), 1 + np.cumprod(g[actions], axis=1)]
    model = fit_dpr(EpisodeBatch(obs[..., None], actions, 2), g, d)
    np.testing.assert_allclose(model.residual_target_ratio, 0., atol=1e-24)
    assert np.isfinite(model.rollout_latent(obs[:, :1], actions)).all()


def test_kill_rule_requires_five_roots_passing_every_control_inclusively():
    def row(root, ablated):
        metrics = {CORRECT: 0.25, WRONG: 0.5, RANDOM: 0.6, ABLATED: ablated}
        return {"root": root, "children": {"30": {arm: {"k5_nmse": x} for arm, x in metrics.items()}}}

    rows = [row(root, 0.5) for root in range(2303152, 2303156)]
    rows += [row(2303156, 0.49), row(2303157, 0.49)]
    killed = kill_test(rows)
    assert killed["passed"] == 4
    assert killed["outcome"] == "REJECT_DYNAMICS_KNOWLEDGE_SENSORY_TRANSFER"
    assert killed["roots"][-1]["comparisons"][ABLATED]["pass"] is False
    advanced = kill_test(rows[:-1] + [row(2303157, 0.5)])
    assert advanced["passed"] == 5
    assert advanced["outcome"] == "EXPLORATORY_PHENOMENON_ONLY"
