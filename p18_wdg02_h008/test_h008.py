"""Automated contract, information-boundary, B-checkpoint, 2x2 fairness, failure-memory & scope tests for P18 H008."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from .core import FunctionalConceptCore
from .evaluator import Session
from .rivals import NeuralRivalH8
from .study import Oracle, P, collect_source_data, run_stage_arm
from .world import World


def test_h008_strict_information_boundary_and_zero_family_in_learners():
    """Verify neither world/evaluator imports NOR any `family` parameter exist in core.py or rivals.py."""
    for name in ("core.py", "rivals.py", "study.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_bytes())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith(("evaluator", "world")), f"import leak in {name}"
            elif isinstance(n, ast.Import):
                assert all(not a.name.endswith(("evaluator", "world")) for a in n.names)
    # Stronger than AST import check (H007 3.3 fix!): verify ZERO `family` argument in any function/method of core.py or rivals.py!
    for name in ("core.py", "rivals.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_bytes())
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                arg_names = [a.arg for a in n.args.args + n.args.kwonlyargs]
                assert "family" not in arg_names, f"family parameter leaked into {name}:{n.name}!"


def test_h008_evaluator_exposes_only_public_numeric_goal_weights(tmp_path):
    s = Session(dict(seed=881101, family="H8_E_SHARED", stage="C", config=P["budget"], path=str(tmp_path)))
    ent = s.entry()
    assert list(ent.keys()) == ["holdout"]
    gmeta = s.goal_start("selected", 0)
    assert set(gmeta.keys()) == {"x", "horizon", "reward_weights", "target"}
    assert "family" not in gmeta
    assert len(gmeta["reward_weights"]) == 4


def test_h008_sealed_b_checkpoint_identity_and_genuine_query_path_restore(tmp_path):
    torch.set_num_threads(1)
    with Oracle() as o:
        rows, hold = collect_source_data(o, tmp_path / "src", 881101, "H8_E_SHARED", 88991)
        gc = FunctionalConceptCore(88991, "ckpt-test", P["bounds"], enable_growth=True, enable_revision=True)
        gc.learn_source("A", rows["A"])
        gc.learn_source("B", rows["B"])
        sealed = gc.seal_checkpoint()

        b1 = FunctionalConceptCore.branch_from_checkpoint(sealed, arm="Q_STRUCT_GUIDED")
        b2 = FunctionalConceptCore.branch_from_checkpoint(sealed, arm="Q_PATH_RESTORE")
        assert b1.checkpoint_digest() == sealed["digest"] == b2.checkpoint_digest()
        b2.block_query_paths()
        assert b2.query_struct_path_enabled is False
        b2.restore_query_paths()
        assert b2.query_struct_path_enabled is True
        assert b2.query_path_transitions == ["INIT_ENABLED", "BLOCKED", "RESTORED"]


def test_h008_2x2_fair_revision_and_cause_disambiguation(tmp_path):
    """Verify BOTH STATIC_WITH_REVISION and GROWTH_WITH_REVISION detect & revise on H8_E_SHARED, while H8_F_OUTLIER has 0 false revisions."""
    torch.set_num_threads(1)
    with Oracle() as o:
        rows_e, hold_e = collect_source_data(o, tmp_path / "src_e", 881101, "H8_E_SHARED", 88992)
        g_core = FunctionalConceptCore(88992, "g", P["bounds"], enable_growth=True, enable_revision=True)
        g_core.learn_source("A", rows_e["A"]); g_core.learn_source("B", rows_e["B"])
        s_core = FunctionalConceptCore(88992, "s", P["bounds"], enable_growth=False, enable_revision=True)
        s_core.learn_source("A", rows_e["A"]); s_core.learn_source("B", rows_e["B"])

        rg = run_stage_arm(o, tmp_path / "g_wr", g_core, 881101, "H8_E_SHARED", "C", "GROWTH_WITH_REVISION", {}, 88992, hold_e, run_causal_views=True)
        rs = run_stage_arm(o, tmp_path / "s_wr", s_core, 881101, "H8_E_SHARED", "C", "STATIC_WITH_REVISION", {}, 88992, hold_e, matched_choices=rg["choices"])
        assert len(rg["revision_events"]) >= 1
        assert len(rs["revision_events"]) >= 1
        assert rg["evaluation"]["scores"]["36"]["selected"] == rg["evaluation"]["scores"]["36"]["RESTORE_ORIGINAL"]

        # H8_F_OUTLIER: 0 false revisions
        rows_f, hold_f = collect_source_data(o, tmp_path / "src_f", 881301, "H8_F_OUTLIER", 88993)
        gf = FunctionalConceptCore(88993, "gf", P["bounds"], enable_growth=True, enable_revision=True)
        gf.learn_source("A", rows_f["A"]); gf.learn_source("B", rows_f["B"])
        rf = run_stage_arm(o, tmp_path / "gf", gf, 881301, "H8_F_OUTLIER", "C", "GROWTH_WITH_REVISION", {}, 88993, hold_f)
        assert len(rf["revision_events"]) == 0


def test_h008_failure_memory_reapproval_vs_permanent_rejection_and_scope(tmp_path):
    torch.set_num_threads(1)
    with Oracle() as o:
        # 1. H8_FM_REVALID: refute [0,1] in C -> re-approve in D for FULL, blocked for PERMANENT_REJECTION!
        rows_fm, hold_fm = collect_source_data(o, tmp_path / "src_fm", 883201, "H8_FM_REVALID", 88994)
        gc = FunctionalConceptCore(88994, "fm", P["bounds"], enable_growth=True, enable_revision=True)
        gc.learn_source("A", rows_fm["A"]); gc.learn_source("B", rows_fm["B"])
        run_stage_arm(o, tmp_path / "fm_c", gc, 883201, "H8_FM_REVALID", "C", "STAGE_C", {}, 88994, hold_fm)
        assert len(gc.failure_memory) >= 1
        sealed_c = gc.seal_checkpoint()

        d_full = FunctionalConceptCore.branch_from_checkpoint(sealed_c, arm="FAILURE_MEMORY_FULL", failure_memory_mode="FAILURE_MEMORY_FULL")
        r_full = run_stage_arm(o, tmp_path / "fm_d_full", d_full, 883201, "H8_FM_REVALID", "D", "FAILURE_MEMORY_FULL", {}, 88994, hold_fm)
        d_perm = FunctionalConceptCore.branch_from_checkpoint(sealed_c, arm="PERMANENT_REJECTION", failure_memory_mode="PERMANENT_REJECTION")
        r_perm = run_stage_arm(o, tmp_path / "fm_d_perm", d_perm, 883201, "H8_FM_REVALID", "D", "PERMANENT_REJECTION", {}, 88994, hold_fm)
        assert r_full["dependency_graph"]["failure_memory_reapprovals"] >= 1
        assert r_perm["dependency_graph"]["failure_memory_reapprovals"] == 0

        # 2. H8_D_SCOPE: outputs 0,1 PREDICTIVE_IN_TARGET, outputs 2,3 TARGET_UNIDENTIFIABLE (and valid in source!)
        rows_d, hold_d = collect_source_data(o, tmp_path / "src_d", 883301, "H8_D_SCOPE", 88995)
        gd = FunctionalConceptCore(88995, "scope", P["bounds"], enable_growth=True, enable_revision=True)
        gd.learn_source("A", rows_d["A"]); gd.learn_source("B", rows_d["B"])
        rd = run_stage_arm(o, tmp_path / "scope_c", gd, 883301, "H8_D_SCOPE", "C", "GROWTH_WITH_SCOPE", {}, 88995, hold_d)
        assert rd["dependency_graph"]["channel_scope"][:2] == ["PREDICTIVE_IN_TARGET", "PREDICTIVE_IN_TARGET"]
        assert rd["dependency_graph"]["channel_scope"][2:] == ["TARGET_UNIDENTIFIABLE", "TARGET_UNIDENTIFIABLE"]
