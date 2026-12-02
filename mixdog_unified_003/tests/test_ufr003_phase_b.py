from __future__ import annotations

import numpy as np

from mixdog_unified_003.core.functional_learner_synthesis import EmpiricalFunctionalSynthesizer
from mixdog_unified_003.core.nous_rkc_core import NOUSRKCCore
from mixdog_unified_003.core.structural_cooperator import StructuralCooperator
from mixdog_unified_003.core.types import ConceptLearner, Provenance
from mixdog_unified_003.eval.ufr003_worlds import generate_cooperation_world


def _learner(lid, inputs, parents, fn):
    return ConceptLearner(lid, "efu_nonlinear", Provenance.CORE_GENERATED, 1 + len(parents), tuple(parents), tuple(inputs), fn)


def test_quarantining_unrelated_learner_keeps_later_learner_on_its_own_inputs():
    core = NOUSRKCCore()
    core.coord_ids = ["s0", "s1"]
    core.constructed_learners = [
        _learner("L1", ["s0"], [], lambda U: 3.0 * U[:, 0]),
        _learner("L2", ["s1"], [], lambda U: U[:, 0] ** 2),
        _learner("L3", ["s1", "L2"], ["L2"], lambda U: U[:, 0] + 10.0 * U[:, 1]),
    ]
    B = np.random.default_rng(999811).normal(size=(50, 2))
    before = core._library_outputs(B)["L3"]
    revalidated, preserved = core.quarantine_and_revalidate(["L1"])
    after = core._library_outputs(B)
    assert revalidated == () and set(preserved) == {"L2", "L3"}
    np.testing.assert_allclose(after["L3"], before)
    assert "L1" not in after


def test_cooperator_admits_strong_candidate_when_lowest_cal_mse_candidate_fails():
    pc, yc, pv, yv, _, _ = generate_cooperation_world(3133720)["complementary"]
    res = StructuralCooperator().fit(pc, yc, pv, yv)
    assert {"L_sub1", "L_sub2", "L_sub3"} <= set(res.active_ids)


def test_valid_complementary_sublearners_are_not_quarantined_for_being_weaker_than_ensemble():
    w = generate_cooperation_world(3133722)
    pc, yc, pv, yv, _, _ = w["poison"]
    res = StructuralCooperator().fit(pc, yc, pv, yv, parent_map=w["parent_map"])
    assert not {"L_sub1", "L_sub2", "L_sub3"} & set(res.quarantined_ids)
    assert "L_poison_gross" in res.quarantined_ids


def test_construct_then_certify_detects_law_orthogonal_to_all_quadratics_and_rejects_noise():
    rng = np.random.default_rng(999812)
    n = 400
    Z = rng.normal(size=(3 * n, 6))
    law = 1.2 * (np.abs(Z[:, 0]) - np.sqrt(2.0 / np.pi)) * Z[:, 1] + rng.normal(0.0, 0.1, size=3 * n)
    noise = rng.normal(0.0, 0.6, size=3 * n)
    ids = [f"s{i}" for i in range(6)]
    synth = EmpiricalFunctionalSynthesizer(alpha=0.02)
    learner, _ = synth.synthesize(ids, {}, Z[:n], law[:n], Z[n:2 * n], law[n:2 * n], "L_law", atom_ids=[])
    assert learner is not None
    pred = learner.predict_fn(Z[2 * n:, [ids.index(i) for i in learner.input_ids]])
    assert np.mean((law[2 * n:] - pred) ** 2) < 0.5 * np.var(law[2 * n:])
    rejected, _ = synth.synthesize(ids, {}, Z[:n], noise[:n], Z[n:2 * n], noise[n:2 * n], "L_noise", atom_ids=[])
    assert rejected is None


def test_residual_already_explained_by_existing_learner_is_not_certified_but_new_structure_is():
    rng = np.random.default_rng(999813)
    n = 400
    Z = rng.normal(size=(3 * n, 6))
    known = (np.abs(Z[:, 0]) - np.sqrt(2.0 / np.pi)) * Z[:, 1]
    C = np.column_stack([Z, known])
    ids = [f"s{i}" for i in range(6)] + ["L1"]
    redundant = 1.5 * known + rng.normal(0.0, 0.1, size=3 * n)
    novel = redundant + 1.2 * np.sin(1.5 * Z[:, 2]) * Z[:, 3]
    cal, val, test = slice(0, n), slice(n, 2 * n), slice(2 * n, 3 * n)
    synth = EmpiricalFunctionalSynthesizer(alpha=0.02)

    def run(r, with_nuisance):
        kw = {"nuisance_cal": C[cal, 6:], "nuisance_val": C[val, 6:]} if with_nuisance else {}
        return synth.synthesize(
            ids, {"L1": 1}, C[cal], r[cal], C[val], r[val], "L_new", coord_ids=ids[:6], atom_ids=["L1"], **kw
        )[0]

    assert run(redundant, False) is not None
    assert run(redundant, True) is None
    learner = run(novel, True)
    assert learner is not None

    def test_mse(cols):
        Xc, Xt = np.column_stack([c[cal] for c in cols]), np.column_stack([c[test] for c in cols])
        A = np.column_stack([Xc, np.ones(n)])
        w = np.linalg.lstsq(A, novel[cal], rcond=None)[0]
        return float(np.mean((novel[test] - np.column_stack([Xt, np.ones(n)]) @ w) ** 2))

    out = learner.predict_fn(C[:, [ids.index(i) for i in learner.input_ids]])
    assert test_mse([known, out]) < 0.5 * test_mse([known])
