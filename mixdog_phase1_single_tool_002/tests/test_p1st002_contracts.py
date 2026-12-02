"""Non-reporting P1ST-002 evaluator and LC-JEPA boundary contracts."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mixdog_phase1_single_tool.core.types import EpisodeBatch
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes, step_canonical_state
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA
from mixdog_phase1_single_tool_002.eval.ngv_eval import (
    adjudicate,
    clopper_pearson_ci,
    json_compatible,
    paired_bootstrap_ci,
)
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import (
    WORLD_KEYS,
    build_world_bundle,
    sample_with_state_step,
    step_sow5,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("ood", [False, True])
def test_pluggable_sampler_matches_frozen_sow1_bit_for_bit(ood):
    spec = create_world_spec("SOW-1", seed=2200181)
    options = (
        {"ood_nuisance_shift": True, "fixed_actions": np.tile(np.arange(6), (19, 1)),
         "init_u_range": (2.2, 3.2), "noise_std_override": 0.08}
        if ood else {}
    )
    frozen_rng = np.random.default_rng(2200182)
    new_rng = np.random.default_rng(2200182)
    frozen = sample_episodes(spec, 19, 6, frozen_rng, **options)
    actual = sample_with_state_step(spec, 19, 6, new_rng, state_step=step_canonical_state, **options)
    for a, b in (
        (actual.batch.obs, frozen.batch.obs), (actual.batch.actions, frozen.batch.actions),
        (actual.raw_s, frozen.raw_s), (actual.canonical_u, frozen.canonical_u),
        (actual.nuisance, frozen.nuisance), (actual.echo, frozen.echo),
    ):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert new_rng.bit_generator.state == frozen_rng.bit_generator.state


@pytest.mark.parametrize("kappa", [1.0, 4.0])
def test_sow5_warps_only_base_action_five(kappa):
    spec = create_world_spec("SOW-1", 2200183)
    actions = np.tile(np.arange(6), 3)
    u = np.repeat([-1.1, 0.3, 2.0], 6)
    warped = spec.action_perm[actions] == 5
    assert warped.sum() == 3
    v = step_sow5(spec, u, actions, kappa)
    np.testing.assert_array_equal(v[~warped], step_canonical_state(spec, u, actions)[~warped])
    assert np.all(np.diff(v[warped]) > 0)
    np.testing.assert_allclose(
        v[warped] + kappa * np.tanh(v[warped]),
        1.25 * (u[warped] + kappa * np.tanh(u[warped])) + 0.35,
        rtol=0, atol=3e-15,
    )
    assert not np.allclose(v[warped], (1.25 * u + 0.35)[warped])


def test_sow6_data_are_abelian_translations():
    bundle = build_world_bundle(2200184, "SOW6_abelian_s001")
    ds = bundle.eval_id
    increments = np.diff(ds.canonical_u, axis=1)
    for action, base in enumerate(bundle.spec.action_perm):
        observed = increments[ds.batch.actions == action]
        assert len(observed)
        np.testing.assert_allclose(observed, (0, 0.35, -0.35, 0.2, -0.2, 0.5)[base], rtol=0, atol=1e-15)


@pytest.fixture(scope="module")
def fit_example():
    sliced = []

    class RecordingBatch(EpisodeBatch):
        def slice_episodes(self, indices):
            sliced.append(indices.copy())
            return super().slice_episodes(indices)

    bundle = build_world_bundle(2200185, "SOW1_s001")
    train = bundle.train.batch
    model = LCJEPA()
    diag = model.fit(RecordingBatch(train.obs, train.actions, train.n_actions))
    assert diag.status != "UNAVAILABLE", diag.reason
    return model, bundle, sliced


def test_lcjepa_and_measurer_use_the_same_train_episodes(fit_example):
    model, _, sliced = fit_example
    n_train = len(model.measurer_.train_ep_indices_)
    train_slices = [indices for indices in sliced if len(indices) == n_train]
    assert len(train_slices) >= 2
    for indices in train_slices:
        np.testing.assert_array_equal(indices, model.measurer_.train_ep_indices_)


def test_lcjepa_fit_is_deterministic(fit_example):
    first, bundle, _ = fit_example
    second = LCJEPA()
    second.fit(bundle.train.batch)
    from dataclasses import asdict

    assert json_compatible(asdict(first.diagnostics_)) == json_compatible(asdict(second.diagnostics_))
    ds = bundle.eval_id.batch
    np.testing.assert_array_equal(
        first.infer_states(ds.obs, ds.actions, filtered=True),
        second.infer_states(ds.obs, ds.actions, filtered=True),
    )
    np.testing.assert_array_equal(
        first.rollout_latent(ds.obs[:, 0], ds.actions),
        second.rollout_latent(ds.obs[:, 0], ds.actions),
    )


def test_core_imports_without_evaluator():
    subprocess.run([sys.executable, "-c", """
import sys
class NoEvaluator:
    def find_spec(self, fullname, path=None, target=None):
        if "eval" in fullname.split("."):
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoEvaluator())
from mixdog_phase1_single_tool_002.core.lc_jepa import LCJEPA
LCJEPA()
"""], cwd=ROOT, check=True)


def test_all_ngv_arms_run_without_gradient_frameworks():
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-c", """
import sys
class NoAutodiff:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "autograd", "jax", "tensorflow"}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoAutodiff())
from mixdog_phase1_single_tool_002.eval.ngv_eval import evaluate_world
result = evaluate_world(2200186, "SOW1_s001")
assert set(result["arms"]) == {"LC_FULL", "LC_NO_COCYCLE", "LC_NO_REFINE", "B2", "ACOR_V3", "DIRECT_KERNEL"}
assert all(arm["status"] != "UNAVAILABLE" for arm in result["arms"].values())
"""], cwd=ROOT, env=env, check=True)


def test_paired_statistics_reject_partial_pairs():
    assert paired_bootstrap_ci([4.0, 9.0], [2.0, 3.0])["mean"] == 4.0
    assert paired_bootstrap_ci([4.0, 8.0], [2.0, 4.0], log_ratio=True)["mean"] == pytest.approx(np.log(2))
    partial = paired_bootstrap_ci([4.0, None], [2.0, 3.0])
    assert partial == {"n_valid": 1, "n_total": 2, "mean": None, "lo": None, "hi": None}
    assert clopper_pearson_ci(2, 2)["lo"] == pytest.approx(np.sqrt(0.025))
    assert clopper_pearson_ci(1, 1, n_total=2)["rate"] is None


def test_adjudication_uses_numeric_evidence_and_requires_complete_roots():
    def row(root, value):
        arm = {"status": "APPROVED", "metrics": {"slope_mae": value}, "diagnostics": {"cert_action_log_ratio_lo": []}}
        return {"root": root, "worlds": {key: {"action_perm": list(range(6)), "arms": {"LC_FULL": arm}} for key in WORLD_KEYS}}

    results = {"run": {"mode": "smoke", "roots": [2200187, 2200188]}, "roots": [row(2200187, 0.1), row(2200188, 0.1)]}
    rule = {"path": ("SOW1_s001", "arms", "LC_FULL", "metrics", "slope_mae"), "field": "hi", "op": "<", "threshold": 0.2}
    assert adjudicate(results, {"H": (rule,)})["H"]["verdict"] == "SUPPORTED"
    assert adjudicate(results, {"H": (rule,)})["H"]["reporting_status"] == "NON_REPORTING"
    results["roots"][1] = row(2200188, None)
    decision = adjudicate(results, {"H": (rule,)})["H"]
    assert decision["verdict"] == "NOT_SUPPORTED"
    assert decision["evidence"][0]["statistic"]["n_valid"] == 1
    assert decision["evidence"][0]["value"] is None


def test_dev_roots_are_accepted_only_as_the_complete_registered_dev_run():
    from mixdog_phase1_single_tool_002.experiments.run_p1st002_ngv import _registered_roots

    dev = list(range(2200201, 2200225))
    _registered_roots("dev", dev)
    _registered_roots("smoke", [2200225])
    for mode, roots in (("dev", dev[:2]), ("dev", dev[::-1]), ("dev", [*dev, 2200225]), ("smoke", [dev[0]])):
        with pytest.raises(ValueError):
            _registered_roots(mode, roots)
