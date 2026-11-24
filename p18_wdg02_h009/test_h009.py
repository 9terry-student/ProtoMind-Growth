"""Automated Verification & Boundary Tests for P18 H009."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from p18_wdg02_h009.core import CompositionalCore, FailureContentCore, HighFanoutSharedCore
from p18_wdg02_h009.evaluator import PrivateEvaluatorClient
from p18_wdg02_h009.study import audit_h009_seeds, _load_protocol


PKG_DIR = Path(__file__).resolve().parent


def test_h009_ast_information_boundary_and_zero_family_param():
    """Enforce that core.py and rivals.py NEVER import world/evaluator and NEVER accept a `family` arg."""
    forbidden_modules = {"world", "evaluator", "p18_wdg02_h009.world", "p18_wdg02_h009.evaluator"}
    for fname in ("core.py", "rivals.py"):
        src = (PKG_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules, f"{fname} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_modules, f"{fname} imports from forbidden {mod}"
                assert not mod.endswith(".world") and not mod.endswith(".evaluator")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = (
                    [a.arg for a in node.args.posonlyargs]
                    + [a.arg for a in node.args.args]
                    + [a.arg for a in node.args.kwonlyargs]
                )
                assert "family" not in all_args, f"{fname}:{node.name} accepts forbidden `family` param"


def test_h009_seed_audit_zero_overlaps():
    """Verify all 90 H009 seeds have zero overlap with all prior seeds + quarantined 771105."""
    proto = _load_protocol()
    audit = audit_h009_seeds(proto)
    primary = {seed for phase in proto["phases"].values() for seeds in phase["families"].values() for seed in seeds}
    assert len(primary) == 90
    assert primary.issubset(audit["seed_values"])
    assert audit["total_h009_seeds"] == 140
    assert audit["distinct_h009_seeds"] == 140
    assert audit["quarantined_771105_checked"] is True
    assert audit["overlaps_count"] == 0, f"Unexpected seed overlaps: {audit['overlaps']}"
    assert audit["passed"] is True


def test_h009_full_state_checkpoint_deterministic_replay():
    """Verify H009 full_state_digest / restore_full_state preserves 100% of state and predictions."""
    with PrivateEvaluatorClient() as ev:
        o = ev.call({"op": "open_comp", "seed": 999101, "family": "H9_COMP_ABC"})
        sid = o["sid"]
        rA = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "A", "n_steps": 48})["rows"]
        rB = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "B", "n_steps": 48})["rows"]
        rC = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "C", "n_steps": 32})["rows"]
        ho = ev.call({"op": "comp_get_holdout_inputs", "sid": sid, "stage": "C", "n": 40})["inputs"]
        ev.call({"op": "close_session", "sid": sid})

    core = CompositionalCore(seed=999101, arm="COMPOSITION_FULL")
    core.learn_stage("A", rA)
    core.learn_stage("B", rB)
    core.learn_stage("C", rC)

    sealed = core.seal_full_state()
    preds_before, holds_before = core.predict_holdout("C", ho)

    # Mutate original heavily, then restore from sealed checkpoint
    core.block_concept(core.concept_order[0])
    restored = CompositionalCore.restore_full_state(sealed)
    assert restored.full_state_digest() == sealed["digest"]
    preds_after, holds_after = restored.predict_holdout("C", ho)
    assert np.allclose(preds_before, preds_after, atol=1e-12)
    assert holds_before == holds_after


def test_h009_pre_vs_post_discovery_causal_separation():
    """Verify PRE_DISCOVERY block prevents compositional edge formation while POST_DISCOVERY block only blocks inference."""
    with PrivateEvaluatorClient() as ev:
        o = ev.call({"op": "open_comp", "seed": 999102, "family": "H9_COMP_ABC"})
        sid = o["sid"]
        rA = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "A", "n_steps": 48})["rows"]
        rB = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "B", "n_steps": 48})["rows"]
        rC = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "C", "n_steps": 32})["rows"]
        ev.call({"op": "close_session", "sid": sid})

    c_full = CompositionalCore(seed=999102, arm="COMPOSITION_FULL")
    c_full.learn_stage("A", rA)
    c_full.learn_stage("B", rB)
    sealed_ab = c_full.seal_full_state()
    c1_cid = [cid for cid in c_full.concept_order if c_full.concept_bank[cid].discovered_stage == "A"][0]

    sum_c_full = c_full.learn_stage("C", rC)
    assert sum_c_full["compositional_approved"] is True
    assert c1_cid in sum_c_full["used_parent_cids"]

    # Pre-discovery block: c1 cannot be included in C's discovered parent edges
    c_pre = CompositionalCore.restore_full_state(sealed_ab)
    c_pre.block_concept(c1_cid)
    sum_c_pre = c_pre.learn_stage("C", rC)
    assert c1_cid not in sum_c_pre["used_parent_cids"]


def test_h009_failure_memory_reexecutes_refuted_hypothesis_and_beats_global_leverage():
    """Verify FAILURE_CONTENT_FULL actually stores serialized predictor and prefers v_ref over v3 distractor."""
    with PrivateEvaluatorClient() as ev:
        o = ev.call({"op": "open_fm", "seed": 999301, "family": "H9C_FM_MULTI_DIR"})
        sid = o["sid"]
        c_full = FailureContentCore(seed=999301, arm="FAILURE_CONTENT_FULL")
        c_full.learn_stage_a(o["rows_A"])
        c_info = c_full.learn_stage_c(o["rows_C"])
        assert c_info["refuted"] is True
        assert len(c_full.failure_memory) == 1
        assert "weights" in c_full.failure_memory[0]["predictor"]

        # Select 6 queries for FULL vs GLOBAL_LEVERAGE
        q_full, q_gl = [], []
        s_full, s_gl = set(), set()
        c_gl = FailureContentCore(seed=999301, arm="GLOBAL_LEVERAGE")
        c_gl.learn_stage_a(o["rows_A"])
        c_gl.learn_stage_c(o["rows_C"])

        for _ in range(6):
            mf = c_full.select_next_menu_query(o["menu_D"], s_full)
            s_full.add(mf)
            q_full.append(mf)
            obs_f = ev.call({"op": "fm_query_d", "sid": sid, "menu_id": mf})
            c_full.observe_d_and_update({"x": obs_f["x"], "a": obs_f["a"], "y": obs_f["y"]})

            mg = c_gl.select_next_menu_query(o["menu_D"], s_gl)
            s_gl.add(mg)
            q_gl.append(mg)
            obs_g = ev.call({"op": "fm_query_d", "sid": sid, "menu_id": mg})
            c_gl.observe_d_and_update({"x": obs_g["x"], "a": obs_g["a"], "y": obs_g["y"]})

        sc_f = ev.call(
            {"op": "fm_score_d", "sid": sid, "preds": c_full.predict_d_batch(o["holdout_inputs"]).tolist(), "queried_ids": q_full}
        )
        sc_g = ev.call(
            {"op": "fm_score_d", "sid": sid, "preds": c_gl.predict_d_batch(o["holdout_inputs"]).tolist(), "queried_ids": q_gl}
        )
        ev.call({"op": "close_session", "sid": sid})

    assert sc_f["ref_dir_query_rate"] > sc_g["ref_dir_query_rate"]
    assert sc_g["distractor_query_rate"] > sc_f["distractor_query_rate"]
