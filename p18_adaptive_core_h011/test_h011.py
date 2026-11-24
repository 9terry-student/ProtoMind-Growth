"""Automated Contract, Boundary, Seal-Replay & Mechanism Tests for P18 H011."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from p18_adaptive_core_h011.core import (
    AdaptiveConceptCore,
    SelectiveRevisionConceptCore,
    UncertaintyConceptCore,
)
from p18_adaptive_core_h011.evaluator import PrivateEvalClient
from p18_adaptive_core_h011.study import audit_h011_seeds, read_json


PKG = Path(__file__).resolve().parent


def test_h011_ast_boundary_and_zero_family_or_oracle_leakage():
    """Enforce that core.py and rivals.py NEVER import world/evaluator or accept private parameters."""
    forbidden_mods = {"world", "evaluator", "p18_adaptive_core_h011.world", "p18_adaptive_core_h011.evaluator"}
    forbidden_args = {"family", "shift_time", "hidden_mask", "true_dep"}
    for fn in ("core.py", "rivals.py"):
        tree = ast.parse((PKG / fn).read_text(encoding="utf-8"), filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name not in forbidden_mods, f"{fn} imports forbidden {al.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_mods and not mod.endswith(".world") and not mod.endswith(".evaluator")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = {a.arg for a in node.args.args + node.args.kwonlyargs}
                hit = args & forbidden_args
                assert not hit, f"{fn}:{node.name} accepts forbidden private arg(s): {hit}"


def test_h011_seed_audit_all_144_seeds_zero_overlap():
    proto = read_json(PKG / "H011_PROTOCOL.json")
    audit = audit_h011_seeds(proto)
    assert audit["total_seeds"] == 144
    assert audit["unique_seeds"] == 144
    assert audit["quarantined_771105_excluded"] is True
    assert audit["status"] == "PASS", f"Seed overlaps found: {audit['matches']}"


def test_h011_full_state_seal_restore_and_tamper_rejection():
    with PrivateEvalClient() as ev:
        sid = ev.call("open_p2", seed=999201, family="P2_COMP_REUSE")["sid"]
        rA = ev.call("p2_stage", sid=sid, stage="A", n=48, key=10)["rows"]
        rB = ev.call("p2_stage", sid=sid, stage="B", n=48, key=11)["rows"]
        rC = ev.call("p2_stage", sid=sid, stage="C", n=36, key=12)["rows"]
        ho = ev.call("p2_holdout", sid=sid, stage="C", n=30, key=41)["inputs"]
        ev.call("close_session", sid=sid)

    core = AdaptiveConceptCore(seed=999201, mode="GROWTH_FULL", steps=60)
    core.learn_stage("A", rA)
    core.learn_stage("B", rB)
    core.learn_stage("C", rC)
    sealed = core.seal()
    xs = np.asarray([r["x"] for r in ho], dtype=float)
    as_ = np.asarray([r["a"] for r in ho], dtype=int)
    p1 = core.predict("C", xs, as_)

    # Tamper detection
    bad = json.loads(json.dumps(sealed))
    bad["state"]["blocked_slots"].append(0)
    with pytest.raises(ValueError, match="hash"):
        AdaptiveConceptCore.restore(bad)

    # Exact deterministic replay
    restored = AdaptiveConceptCore.restore(sealed)
    assert restored.seal()["sha256"] == sealed["sha256"]
    p2 = restored.predict("C", xs, as_)
    assert np.allclose(p1, p2, atol=1e-7)


def test_h011_phase3_selective_revision_functional_retention_and_law_return():
    with PrivateEvalClient() as ev:
        sid = ev.call("open_p3", seed=999301, family="P3_LAW_RETURN")["sid"]
        ri = ev.call("p3_stage", sid=sid, phase="init", n=90, key=30)["rows"]
        ra = ev.call("p3_stage", sid=sid, phase="adapt", n=32, key=31)["rows"]
        rr = ev.call("p3_stage", sid=sid, phase="return", n=24, key=32)["rows"]
        ho_i = ev.call("p3_holdout", sid=sid, phase="init", n=60, key=60)["inputs"]
        ev.call("close_session", sid=sid)

    xs = np.asarray([r["x"] for r in ho_i], dtype=float)
    as_ = np.asarray([r["a"] for r in ho_i], dtype=int)
    c = SelectiveRevisionConceptCore(seed=999301, arm="LEARNED_DEP_REVISION")
    c.fit_init(ri)
    pre_p = c.predict(xs, as_)
    rev = c.adapt(ra)
    assert rev["event"] == "SELECTIVE_REVISION"
    assert 2 not in rev["broken_outputs"]  # y2 invariant channel NOT wrongly broken!
    post_p = c.predict(xs, as_)
    # Exact functional preservation on invariant output y2!
    assert float(np.mean((post_p[:, 2] - pre_p[:, 2]) ** 2)) < 1e-10
    # Law return restores archived executable version!
    ret_info = c.check_law_return_and_restore(rr)
    assert ret_info["restored"] is True


def test_h011_phase4_aleatoric_vs_epistemic_separation():
    with PrivateEvalClient() as ev:
        o = ev.call("open_p4", seed=999401, family="P4_UNIDENT_HIDDEN", init_rows=120, menu_size=24, holdout_n=80)
        sid = o["sid"]
        c = UncertaintyConceptCore(seed=999401, arm="ACC_UNCERTAINTY_FULL")
        c.fit(o["init_rows"], steps=140)
        mu, ale, epi = c.predict_with_uncertainty(o["holdout_inputs"])
        held = c.should_hold(o["holdout_inputs"], ale, epi)
        tot = np.sqrt(ale ** 2 + epi ** 2)
        sc = ev.call(
            "p4_score", sid=sid, y_pred=mu.tolist(), total_std=tot.tolist(),
            ale_std=ale.tolist(), epi_std=epi.tolist(), held=held.tolist()
        )
        ev.call("close_session", sid=sid)
    assert sc["mean_ale_unident"] > sc["mean_ale_ident"] * 1.25
    assert sc["hold_rate_unident"] > sc["hold_rate_ident"]
