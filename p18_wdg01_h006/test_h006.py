"""Automated contract, anti-leakage, gradient, and world-property tests for H006."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from .core import Core, Features, OpenTransferMap, Ridge, rodrigues_and_jac
from .evaluator import Session
from .study import Oracle, P, run_sources, target
from .world import World, min_dist_to_signed_perms


def test_learner_cannot_import_private_simulator():
    for name in ("core.py", "neural.py", "study.py"):
        nodes = ast.walk(ast.parse(Path(__file__).with_name(name).read_bytes()))
        for n in nodes:
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator", "world"))
            elif isinstance(n, ast.Import):
                assert all(not a.name.endswith(("evaluator", "world")) for a in n.names)


def test_rodrigues_and_ridge_analytical_gradients():
    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.7, 3)
    R, dR = rodrigues_and_jac(w)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    eps = 1e-6
    for j in range(3):
        wp = w.copy(); wp[j] += eps
        wm = w.copy(); wm[j] -= eps
        fd = (rodrigues_and_jac(wp)[0] - rodrigues_and_jac(wm)[0]) / (2 * eps)
        np.testing.assert_allclose(dR[j], fd, atol=1e-6)

    feat = Features(77)
    ridge = Ridge(feat)
    for _ in range(12):
        ridge.observe([rng.uniform(-1, 1, 3).tolist(), int(rng.integers(3)), rng.normal(0, 1, 2).tolist()])
    X = rng.uniform(-1, 1, (8, 3))
    a_arr = rng.integers(0, 3, 8)
    Y = rng.normal(0, 1, (8, 2))
    M = rng.normal(0, 0.6, (3, 3))
    alpha = [2, 0, 2]
    loss, gM = ridge.loss_and_grad_M(X, a_arr, Y, M, alpha, reg=0.02)
    for i in range(3):
        for j in range(3):
            Mp = M.copy(); Mp[i, j] += eps
            Mm = M.copy(); Mm[i, j] -= eps
            fd = (
                ridge.loss_and_grad_M(X, a_arr, Y, Mp, alpha, reg=0.02)[0]
                - ridge.loss_and_grad_M(X, a_arr, Y, Mm, alpha, reg=0.02)[0]
            ) / (2 * eps)
            assert gM[i, j] == pytest.approx(fd, abs=1e-5)


def test_world_families_outside_h005_candidates_and_identifiability():
    cfg = P["budget"]
    # W1b: continuous orthogonal rotation strictly outside 48 signed perms, actions unchanged vs A
    wA = World(660201, "W1b", "A", cfg)
    wC = World(660201, "W1b", "C", cfg)
    tmap = wC.true_map_to(wA)
    assert tmap["is_orthogonal"]
    assert tmap["min_dist_to_signed_perms"] >= 0.65
    assert tmap["actions"] == [0, 1, 2]

    # W1c_rec: 3rd sensor strictly 0, yet true linear map recovers A coordinates exactly
    wA_r = World(660301, "W1c_rec", "A", cfg)
    wC_r = World(660301, "W1c_rec", "C", cfg)
    x_enc = wC_r.encode(wC_r.holdout)
    np.testing.assert_array_equal(x_enc[:, 2], 0.0)
    M_rec = np.asarray(wC_r.true_map_to(wA_r)["sensor"])
    np.testing.assert_allclose(x_enc @ M_rec, wA_r.encode(wC_r.holdout), atol=1e-10)

    # W1c_unrec: 2 of 3 sensors strictly 0 -> unrecoverable information loss
    wC_u = World(660401, "W1c_unrec", "C", cfg)
    x_enc_u = wC_u.encode(wC_u.holdout)
    np.testing.assert_array_equal(x_enc_u[:, 1:], 0.0)

    # W1d_act: sensor fixed to A, non-bijective action aliasing strictly outside S_3
    wA_d = World(660501, "W1d_act", "A", cfg)
    wC_d = World(660501, "W1d_act", "C", cfg)
    tmap_d = wC_d.true_map_to(wA_d)
    np.testing.assert_allclose(tmap_d["sensor"], np.eye(3), atol=1e-12)
    assert not tmap_d["is_bijective_action"]

    # W1d_cond: conditional aliasing matches partner when z0 <= 0.25 and diverges when z0 > 0.25
    wC_cd = World(660601, "W1d_cond", "C", cfg)
    al = wC_cd.cond_alias["aliased_local"]
    pt = wC_cd.cond_alias["partner_local"]
    x_low = np.array([[-0.5, 0.2, -0.3]])
    x_high = np.array([[0.7, 0.2, -0.3]])
    np.testing.assert_allclose(wC_cd.mean(x_low)[0, al], wC_cd.mean(x_low)[0, pt], atol=1e-12)
    assert np.linalg.norm(wC_cd.mean(x_high)[0, al] - wC_cd.mean(x_high)[0, pt]) > 0.05

    # W1d_joint: BOTH continuous rotation outside signed perms AND non-bijective action aliasing
    wA_j = World(660701, "W1d_joint", "A", cfg)
    wC_j = World(660701, "W1d_joint", "C", cfg)
    tmap_j = wC_j.true_map_to(wA_j)
    assert tmap_j["min_dist_to_signed_perms"] >= 0.65
    assert not tmap_j["is_bijective_action"]

    # W2: marginal mean & std matched closely to A while outside signed perms
    wA_2 = World(660801, "W2", "A", cfg)
    wC_2 = World(660801, "W2", "C", cfg)
    grid = np.random.default_rng(1).uniform(-1, 1, (512, 3))
    yA = wA_2.mean(grid)
    yC = wC_2.mean(grid)
    np.testing.assert_allclose(yC.mean(axis=(0, 1)), yA.mean(axis=(0, 1)), atol=0.05)
    np.testing.assert_allclose(yC.std(axis=(0, 1)), yA.std(axis=(0, 1)), atol=0.05)
    assert wC_2.true_map_to(wA_2)["min_dist_to_signed_perms"] >= 0.65


def test_oracle_diagnose_forbidden_before_seal(tmp_path):
    s = Session(dict(seed=660201, family="W1b", stage="C", source_kind="related", config=P["budget"], path=str(tmp_path)))
    assert "holdout" in s.entry()
    with pytest.raises(ValueError, match="missing forecast"):
        s.menu()
    with pytest.raises(ValueError, match="before first"):
        s.passive()
    with pytest.raises(ValueError, match="oracle_diagnose forbidden"):
        s.oracle_diagnose({})


def test_open_mapping_recovers_continuous_rotation_and_causal_checks(tmp_path):
    torch.set_num_threads(1)
    seed = 660201
    with Oracle() as o:
        core, ctx, fc, src = run_sources(o, tmp_path / "src", seed, "W1b", 66991, "related", {})
        ctrl, _, _, _ = run_sources(o, tmp_path / "unrel", seed, "W1b", 66991, "unrelated", {})
        res = target(
            o,
            tmp_path / "full",
            core,
            seed,
            "W1b",
            "LEARNED_MAP_FULL",
            "related",
            {},
            66991,
            source=src,
            source_contexts=ctx,
            source_predictions=fc,
            initial_trace=src["trace"],
            unrelated_capsule=ctrl.capsule,
            run_oracle_diag=True,
        )
    # Continuity token & causal invariants
    assert {v["runtime_token"] for v in res["lineage"]} == {core.token}
    assert res["unrelated_item_remove_max_abs_diff"] == 0.0
    c24 = res["evaluation"]["scores"]["24"]
    assert c24["selected"] == c24["restore_channel_0"]
    assert c24["selected"]["mse"] < c24["block_both"]["mse"]
    assert c24["selected"]["mse"] < c24["map_perturb"]["mse"]
    assert c24["selected"]["mse"] < c24["content_swap_unrelated"]["mse"]
    # Oracle diagnostic exists and is evaluator-only
    od = res["oracle_diagnostic"]
    assert od["scope"] == "EVALUATOR_ONLY_ORACLE_DIAGNOSTIC"
    assert od["true_mapping_to_A"]["min_dist_to_signed_perms"] >= 0.65
    assert od["scores"]["24"]["ORACLE_MAP_FULL"]["mse"] < od["scores"]["24"]["ORACLE_MAP_BLOCK"]["mse"]
